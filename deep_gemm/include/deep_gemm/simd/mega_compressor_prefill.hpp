#pragma once

#include <deep_gemm/simd/mega_compressor.hpp>

namespace deep_gemm::mega_compressor {

template <uint32_t RecordBytes>
__simt_callee__ __aicore__ inline void write_quantized_quad(
    __gm__ uint8_t* record, uint32_t column, FourFloats value) {
    constexpr uint32_t group = RecordBytes == 288 ? 16 : 32;
    float amax = fmaxf(fmaxf(fabsf(value[0]), fabsf(value[1])), fmaxf(fabsf(value[2]), fabsf(value[3])));
    #pragma unroll
    for (uint32_t d = group / 8; d; d /= 2)
        amax = fmaxf(amax, asc_shfl_xor(amax, d));
    if constexpr (RecordBytes == 288) {
        const float scale = fminf(fmaxf(amax, 6.f / 512.f) * (1.f / 6.f), 448.f);
        const uint32_t code = __asc_cvt_float_to_fp8(scale, __ASC_SATFINITE, __ASC_E4M3);
        const float inv = 1.f / positive_e4m3_value(code);
        const uint32_t lo = fp4_pair(value[0] * inv, value[1] * inv);
        const uint32_t hi = fp4_pair(value[2] * inv, value[3] * inv);
        reinterpret_cast<__gm__ uint16_t*>(record)[column / 4] = static_cast<uint16_t>(lo | (hi << 8));
        if (column % group == 0)
            record[256 + column / group] = static_cast<uint8_t>(code);
    } else {
        const float scale = fmaxf(amax, 1.e-4f) * (1.f / 448.f);
        const uint32_t code = ((__float_as_uint(scale) - 1) >> 23) + 1;
        const float inv = __uint_as_float((254u - code) << 23);
        const uint32_t lo = __asc_cvt_float2_to_fp8x2(float2{value[0] * inv, value[1] * inv},
                                                       __ASC_SATFINITE, __ASC_E4M3);
        const uint32_t hi = __asc_cvt_float2_to_fp8x2(float2{value[2] * inv, value[3] * inv},
                                                       __ASC_SATFINITE, __ASC_E4M3);
        reinterpret_cast<__gm__ uint32_t*>(record)[column / 4] = lo | (hi << 16);
        if (column % group == 0)
            record[512 + column / group] = static_cast<uint8_t>(code);
    }
}

// Each lane owns four adjacent features, so one warp covers 128 columns per
// stripe. Projection, BF16 output and cache payload use naturally aligned GM accesses.
template <uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool PackedOwner = false,
          bool StridedNorm = false>
__simt_callee__ __aicore__ inline void process_prefill_row(
    __ubuf__ const Args* a, uint32_t row, __gm__ const float* current,
    __gm__ const float* prev_kv, __gm__ const float* prev_gate,
    __ubuf__ const uint64_t* owner_quads = nullptr, uint32_t owner_stripe = 0) {
    constexpr uint32_t columns_per_warp = kWarpSize * 4;
    constexpr uint32_t stripes = kHeadDim / columns_per_warp;
    const uint32_t lane = threadIdx.x % kWarpSize;
    FourFloats values[stripes];
    #pragma unroll
    for (uint32_t i = 0; i < stripes; ++i) {
        const uint32_t q = i * kWarpSize + lane;
        if constexpr (PackedOwner) {
            static_assert(Ratio == 1);
            const auto remote = reinterpret_cast<__gm__ const uint64_t*>(current);
            const uint64_t bits = i == owner_stripe ? owner_quads[lane] : remote[q];
            values[i] = unpack_bf16_quad(bits);
        } else {
            FourFloats x = reinterpret_cast<__gm__ const FourFloats*>(current)[q];
            if constexpr (Ratio == 2) {
                const FourFloats p = reinterpret_cast<__gm__ const FourFloats*>(prev_kv)[q];
                const FourFloats g0 = reinterpret_cast<__gm__ const FourFloats*>(prev_gate)[q];
                const FourFloats g1 = reinterpret_cast<__gm__ const FourFloats*>(current + kHeadDim)[q];
                #pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    // The maximal score has weight exp(0)=1; evaluate only the other exponential.
                    const float weight = expf(-fabsf(g0[j] - g1[j]));
                    const bool first_max = g0[j] >= g1[j];
                    const float peak = fmaxf(g0[j], g1[j]);
                    const float peak_weight = 1.f + (peak - peak);
                    const float w0 = first_max ? peak_weight : weight;
                    const float w1 = first_max ? weight : peak_weight;
                    x[j] = fmaf(x[j], w1, p[j] * w0) * (1.f / (w0 + w1));
                }
            }
            values[i] = unpack_bf16_quad(pack_bf16_quad(x));
        }
    }
    // One lane owns four adjacent columns of each 128-wide stripe.
    // Match TileLang's four FP32 chains and the pairwise reduction tree.
    float p[4], q[4];
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        p[k] = fmaf(values[2][k], values[2][k], values[0][k] * values[0][k]);
        q[k] = fmaf(values[3][k], values[3][k], values[1][k] * values[1][k]);
    }
    float sum = (((p[0] + p[1]) + q[0]) + q[1]) + (((p[2] + p[3]) + q[2]) + q[3]);
    #pragma unroll
    for (uint32_t d = 1; d < kWarpSize; d *= 2)
        sum += asc_shfl_xor(sum, d);
    const float mean = fmaf(sum, 1.f / kHeadDim, a->eps);
    float rstd = 1.f / sqrtf(mean);
    const float z = mean * rstd;
    const float err = fmaf(-z, rstd, 1.f) - fmaf(mean, rstd, -z) * rstd;
    rstd = fmaf(0.5f * rstd, err, rstd);
    const auto gamma = reinterpret_cast<__gm__ const uint64_t*>(a->gamma);
    const auto out = reinterpret_cast<__gm__ uint64_t*>(a->out) + uint64_t(row) * (kHeadDim / 4);
    #pragma unroll
    for (uint32_t i = 0; i < stripes; ++i) {
        const uint32_t q = i * kWarpSize + lane;
        const FourFloats w = unpack_bf16_quad(gamma[q]);
        const uint64_t bits = pack_bf16_quad((values[i] * rstd) * w);
        out[q] = bits;
        values[i] = unpack_bf16_quad(bits);
    }
    const int32_t slot = reinterpret_cast<__gm__ const int32_t*>(a->slots)[row];
    if (slot < 0 || uint64_t(slot) >= uint64_t(a->pages) * a->page_size)
        return;
    const int64_t pos = a->pos64 ? reinterpret_cast<__gm__ const int64_t*>(a->positions)[row]
                                 : reinterpret_cast<__gm__ const int32_t*>(a->positions)[row];
    if (pos < 0 || uint64_t(pos) >= a->trig_rows)
        return;
    const auto trig = reinterpret_cast<__gm__ const float*>(a->trig) + uint64_t(pos) * RotaryDim;
    auto record = reinterpret_cast<__gm__ uint8_t*>(a->cache)
                + uint64_t(slot / a->page_size) * a->page_stride
                + uint64_t(slot % a->page_size) * RecordBytes;
    #pragma unroll
    for (uint32_t i = 0; i < stripes; ++i) {
        const uint32_t c = i * columns_per_warp + lane * 4;
        FourFloats v = values[i];
        if (c >= kHeadDim - RotaryDim) {
            const uint32_t rel = c - (kHeadDim - RotaryDim);
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t angle = Neox ? (rel + j) % (RotaryDim / 2) : (rel + j) / 2;
                const bool high = Neox ? rel >= RotaryDim / 2 : (j & 1) != 0;
                const float partner = Neox ? asc_shfl_xor(values[i][j], RotaryDim / 8) : values[i][j ^ 1u];
                const float co = trig[angle], si = trig[angle + RotaryDim / 2];
                v[j] = high ? fmaf(partner, si, values[i][j] * co) : fmaf(values[i][j], co, -partner * si);
            }
            v = unpack_bf16_quad(pack_bf16_quad(v));
        }
        write_quantized_quad<RecordBytes>(record, c, v);
    }
}

template <uint32_t Ratio>
__simt_callee__ __aicore__ inline void partition_prefill(
    __ubuf__ const Args* a, uint32_t& first_request, uint32_t num_vectors, uint32_t& shard, uint32_t& shards) {
    const auto cu = reinterpret_cast<__gm__ const int32_t*>(a->cu);
    const auto cu_out = reinterpret_cast<__gm__ const int32_t*>(a->cu_out);
    // C2 TH prefill: partition the compact output into 32-row AIV ranges.
    // Only use whole ranges per request. Any empty or partial range keeps
    // the original mapping for ALL vectors, including the ring writers.
    if constexpr (Ratio == 2) {
        if (cu && cu_out && a->tokens == 4096 && a->out_rows == 2048 &&
            num_vectors == 64 && a->batch >= 2 && a->batch <= 16) {
            const uint32_t vector = shard * a->batch + first_request;
            uint32_t owner = 0, base = 0, count = 0, prev = 0;
            bool aligned = cu_out[0] == 0;
            for (uint32_t b = 0; b < a->batch; ++b) {
                const uint32_t end = uint32_t(cu_out[b + 1]);
                aligned = aligned && end > prev && end <= a->out_rows && end % 32 == 0;
                if (vector >= prev / 32 && vector < end / 32) {
                    owner = b;
                    base = prev / 32;
                    count = end / 32 - base;
                }
                prev = end;
            }
            if (aligned && prev == a->out_rows) {
                first_request = owner;
                shard = vector - base;
                shards = count;
            }
        }
    }
}

} // namespace deep_gemm::mega_compressor
