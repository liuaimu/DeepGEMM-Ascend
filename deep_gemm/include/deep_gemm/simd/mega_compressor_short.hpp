#pragma once

#include <deep_gemm/simd/mega_compressor.hpp>

namespace deep_gemm::mega_compressor {

// Short decode has at most four completed rows. Cooperating warps divide each
// D512 row rather than leaving seven of the eight warps idle for Bx1 decode.
template <uint32_t Warps, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_callee__ __aicore__ inline void short_decode(
    __ubuf__ const Args* a, uint32_t begin, uint32_t length, uint32_t used, uint32_t start,
    __gm__ const float* scratch, __gm__ const float* ring, uint32_t kv_offset) {
    static_assert(Warps == 2 || Warps == 8);
    static_assert(sizeof(Args) % 32 == 0 && sizeof(Args) + kWarpsPerVector * sizeof(float) <= 256);
    const uint32_t warp = threadIdx.x / kWarpSize, lane = threadIdx.x % kWarpSize;
    const uint32_t first = Ratio - 1 - start % Ratio;
    const auto out = reinterpret_cast<__gm__ bfloat16_t*>(a->out);
    for (uint32_t j = warp; j < length; j += kWarpsPerVector) {
        if (j >= used || j % Ratio != first) {
            auto dst = out + uint64_t(begin + j) * kHeadDim;
            #pragma unroll
            for (uint32_t i = 0; i < kChunks; ++i)
                dst[i * kWarpSize + lane] = __float2bfloat16_rn(0.f);
        }
    }
    if (used <= first)
        return;
    const uint32_t t = first + (warp / Warps) * Ratio;
    const bool live = t < used;
    const uint32_t row = begin + t;
    const uint32_t team_warp = warp % Warps;
    const auto gamma = reinterpret_cast<__gm__ const bfloat16_t*>(a->gamma);
    __gm__ const float* prev_kv = nullptr;
    __gm__ const float* prev_gate = nullptr;
    if constexpr (Ratio == 2) {
        if (live && t == 0) {
            const auto previous = ring + uint64_t((start - 1) % a->ring_size) * (2 * kHeadDim);
            prev_kv = previous + kv_offset;
            prev_gate = previous + (kHeadDim - kv_offset);
        } else if (live) {
            prev_kv = scratch + uint64_t(row - 1) * (2 * kHeadDim);
            prev_gate = prev_kv + kHeadDim;
        }
    }
    constexpr uint32_t pairs = kHeadDim / (2 * kWarpSize * Warps);
    uint32_t columns[2 * pairs];
    float values[2 * pairs];
    float sum = 0.f;
    #pragma unroll
    for (uint32_t i = 0; i < pairs; ++i) {
        const uint32_t pair = i * Warps + team_warp;
        uint32_t lo = 2 * kWarpSize * pair + lane, hi = lo + kWarpSize;
        if constexpr (Neox && RotaryDim == 128) {
            // The last two warps each own both halves of 32 rotary pairs.
            if (pair >= 6) {
                lo = (kHeadDim - RotaryDim) + (pair - 6) * kWarpSize + lane;
                hi = lo + RotaryDim / 2;
            }
        }
        columns[2*i] = lo;
        columns[2*i+1] = hi;
        if (live) {
            const auto curr = scratch + uint64_t(row) * (2 * kHeadDim);
            #pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t c = columns[2*i+h];
                float pooled = curr[c];
                if constexpr (Ratio == 2) {
                    const float g0 = prev_gate[c], g1 = curr[kHeadDim + c];
                    const float peak = fmaxf(g0, g1);
                    const float w0 = expf(g0 - peak), w1 = expf(g1 - peak);
                    pooled = fmaf(curr[c], w1, prev_kv[c] * w0) * (1.f / (w0 + w1));
                }
                const float value = __bfloat162float(__float2bfloat16_rn(pooled));
                values[2*i+h] = value;
                sum = fmaf(value, value, sum);
            }
        }
    }
    #pragma unroll
    for (uint32_t d = kWarpSize / 2; d; d /= 2)
        sum += asc_shfl_xor(sum, d);
    // Every warp participates in the block barrier, including an unused team.
    const auto partial = reinterpret_cast<__ubuf__ volatile float*>(sizeof(Args));
    if (lane == 0)
        partial[warp] = sum;
    asc_syncthreads();
    if (!live)
        return;
    sum = lane < Warps ? partial[(warp - team_warp) + lane] : 0.f;
    #pragma unroll
    for (uint32_t d = Warps / 2; d; d /= 2)
        sum += asc_shfl_xor(sum, d);
    const float rstd = 1.f / sqrtf(asc_shfl(sum, 0) * (1.f / kHeadDim) + a->eps);
    #pragma unroll
    for (uint32_t i = 0; i < 2*pairs; ++i) {
        const uint32_t c = columns[i];
        const auto normalized = __float2bfloat16_rn((values[i] * rstd) * __bfloat162float(gamma[c]));
        out[uint64_t(row) * kHeadDim + c] = normalized;
        values[i] = __bfloat162float(normalized);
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
    for (uint32_t i = 0; i < 2*pairs; ++i) {
        const uint32_t c = columns[i];
        float value = values[i];
        if (c >= kHeadDim - RotaryDim) {
            const uint32_t rel = c - (kHeadDim - RotaryDim);
            const bool high = Neox ? rel >= RotaryDim / 2 : (rel & 1) != 0;
            const uint32_t angle = Neox ? rel % (RotaryDim / 2) : rel / 2;
            const float partner = Neox ? values[i ^ 1u] : asc_shfl_xor(value, 1);
            const float co = trig[angle], si = trig[angle + RotaryDim / 2];
            value = high ? fmaf(partner, si, value * co) : fmaf(value, co, -partner * si);
            value = __bfloat162float(__float2bfloat16_rn(value));
        }
        write_quantized_chunk<RecordBytes>(record, c, value);
    }
}

} // namespace deep_gemm::mega_compressor
