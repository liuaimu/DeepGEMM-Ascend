#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_compressor.hpp>
#include <simt_api/asc_bf16.h>
#include <simt_api/asc_fp8.h>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <simt_api/math_functions.h>

namespace deep_gemm::mega_compressor {

// One warp owns all 512 features of an output row. Each lane holds columns
// lane + 32*i in registers; groups of 16/32 features never cross a warp.
constexpr uint32_t kEpilogueThreads = 256;
constexpr uint32_t kWarpSize = 32;
constexpr uint32_t kWarpsPerVector = kEpilogueThreads / kWarpSize;
constexpr uint32_t kHeadDim = 512;
constexpr uint32_t kChunks = kHeadDim / kWarpSize;

// Both scalar dispatch and SIMT use the full query length, never the compressed length.
__simt_callee__ __aicore__ inline int32_t request_start(__ubuf__ const Args* a, uint32_t b) {
    const auto k = reinterpret_cast<__gm__ const int32_t*>(a->starts);
    if (!a->start_pos_is_cu_k) return k[b];
    const auto q = reinterpret_cast<__gm__ const int32_t*>(a->cu);
    return (k[b + 1] - k[b]) - (q[b + 1] - q[b]);
}

using FourFloats = float __attribute__((ext_vector_type(4), may_alias));

__simt_callee__ __aicore__ inline FourFloats unpack_bf16_quad(uint64_t bits) {
    const float2 lo = __bfloat1622float2(__builtin_bit_cast(bfloat16x2_t, static_cast<uint32_t>(bits)));
    const float2 hi = __bfloat1622float2(__builtin_bit_cast(bfloat16x2_t, static_cast<uint32_t>(bits >> 32)));
    return FourFloats{lo.x, lo.y, hi.x, hi.y};
}

__simt_callee__ __aicore__ inline uint64_t pack_bf16_quad(FourFloats x) {
    const uint32_t lo = __builtin_bit_cast(uint32_t, __floats2bfloat162_rn(x[0], x[1]));
    const uint32_t hi = __builtin_bit_cast(uint32_t, __floats2bfloat162_rn(x[2], x[3]));
    return lo | (uint64_t(hi) << 32);
}

// In [0,2], [2,4], [4,6] the E2M1 level spacing is .5, 1, 2.
// Scaling by its exact reciprocal before one integer RN-even conversion
// handles every midpoint directly in FP32, including signed zero.
__simt_callee__ __aicore__ inline uint32_t encode_e2m1_rne(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t magnitude = min(bits & 0x7fffffffu, 0x40c00000u);
    const uint32_t band = max(magnitude >> 23, 127u) - 127u;
    const float inverse_spacing = __uint_as_float((128u - band) << 23);
    const uint32_t level = 2 * band + __float2uint_rn(__uint_as_float(magnitude) * inverse_spacing);
    return ((bits >> 28) & 8u) | level;
}

__simt_callee__ __aicore__ inline uint8_t fp4_pair(float x, float y) {
    return static_cast<uint8_t>(encode_e2m1_rne(x) | (encode_e2m1_rne(y) << 4));
}

__simt_callee__ __aicore__ inline uint32_t encode_e2m1(float value) {
    const uint32_t bits = __float_as_uint(value);
    const float x = __uint_as_float(min(bits & 0x7fffffffu, 0x40c00000u));
    // E2M1 nearest-even thresholds for 0, .5, 1, 1.5, 2, 3, 4, 6.
    return ((bits >> 28) & 8u) | static_cast<uint32_t>(
        (x > .25f) + (x >= .75f) + (x > 1.25f) + (x >= 1.75f)
        + (x > 2.5f) + (x >= 3.5f) + (x > 5.f));
}

__simt_callee__ __aicore__ inline float positive_e4m3_value(uint32_t code) {
    const uint32_t exponent = code >> 3;
    const uint32_t mantissa = code & 7;
    return exponent == 0 ? static_cast<float>(mantissa) * (1.f / 512.f)
                         : __uint_as_float(((exponent + 120) << 23) | (mantissa << 20));
}

template <uint32_t RecordBytes>
__simt_callee__ __aicore__ inline void write_quantized_chunk(
    __gm__ uint8_t* record, uint32_t column, float value) {
    static_assert(RecordBytes == 288 || RecordBytes == 528);
    constexpr uint32_t group = RecordBytes == 288 ? 16 : 32;
    float amax = fabsf(value);
    #pragma unroll
    for (uint32_t delta = group / 2; delta > 0; delta /= 2)
        amax = fmaxf(amax, asc_shfl_xor(amax, delta));

    if constexpr (RecordBytes == 288) {
        // Quantize the scale first, then normalize with the exact decoded scale.
        const float scale = fminf(fmaxf(amax, 6.f / 512.f) * (1.f / 6.f), 448.f);
        const uint32_t code = __asc_cvt_float_to_fp8(scale, __ASC_SATFINITE, __ASC_E4M3);
        const uint32_t nibble = encode_e2m1(value * (1.f / positive_e4m3_value(code)));
        const uint32_t partner = asc_shfl_xor(nibble, 1);
        if ((column & 1) == 0)
            record[column / 2] = static_cast<uint8_t>(nibble | (partner << 4));
        if (column % group == 0)
            record[256 + column / group] = static_cast<uint8_t>(code);
    } else {
        const float scale = fmaxf(amax, 1.e-4f) * (1.f / 448.f);
        const uint32_t exponent = ((__float_as_uint(scale) - 1) >> 23) + 1;
        const float inverse = __uint_as_float((254u - exponent) << 23);
        record[column] = __asc_cvt_float_to_fp8(value * inverse, __ASC_SATFINITE, __ASC_E4M3);
        if (column % group == 0)
            record[512 + column / group] = static_cast<uint8_t>(exponent);
    }
}

template <uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, typename Input = float,
          bool Owned = false>
__simt_callee__ __aicore__ inline void process_row(
    __ubuf__ const Args* a, uint32_t out_row, __gm__ const Input* current,
    __gm__ const float* prev_kv, __gm__ const float* prev_gate,
    __ubuf__ const bfloat16_t* local = nullptr, uint32_t stripe = 0) {
    const uint32_t lane = threadIdx.x % kWarpSize;
    const auto gamma = reinterpret_cast<__gm__ const bfloat16_t*>(a->gamma);
    const auto out = reinterpret_cast<__gm__ bfloat16_t*>(a->out) + uint64_t(out_row) * kHeadDim;
    float values[kChunks];
    float sum = 0.f;
    #pragma unroll
    for (uint32_t i = 0; i < kChunks; ++i) {
        const uint32_t c = kWarpSize * i + lane;
        // Keep lane + 32*i and the original FP32 reduction order for both scratch formats.
        float pooled;
        if constexpr (sizeof(Input) == sizeof(bfloat16_t)) {
            static_assert(Ratio == 1);
            if constexpr (Owned) {
                constexpr uint32_t width = kHeadDim / 4;
                pooled = c / width == stripe ? __bfloat162float(local[c % width])
                                             : __bfloat162float(current[c]);
            } else {
                pooled = __bfloat162float(current[c]);
            }
        } else {
            pooled = current[c];
        }
        if constexpr (Ratio == 2) {
            const float gate0 = prev_gate[c], gate1 = current[kHeadDim + c];
            const float peak = fmaxf(gate0, gate1);
            const float w0 = expf(gate0 - peak), w1 = expf(gate1 - peak);
            pooled = fmaf(current[c], w1, prev_kv[c] * w0) * (1.f / (w0 + w1));
        }
        values[i] = __bfloat162float(__float2bfloat16_rn(pooled));
        sum = fmaf(values[i], values[i], sum);
    }
    if (!a->gamma) {
        #pragma unroll
        for (uint32_t i = 0; i < kChunks; ++i)
            out[kWarpSize * i + lane] = __float2bfloat16_rn(values[i]);
        return;
    }
    #pragma unroll
    for (uint32_t delta = kWarpSize / 2; delta > 0; delta /= 2)
        sum += asc_shfl_xor(sum, delta);
    const float rstd = 1.f / sqrtf(sum * (1.f / kHeadDim) + a->eps);
    #pragma unroll
    for (uint32_t i = 0; i < kChunks; ++i) {
        const uint32_t c = kWarpSize * i + lane;
        const auto normalized = __float2bfloat16_rn((values[i] * rstd) * __bfloat162float(gamma[c]));
        out[c] = normalized;
        values[i] = __bfloat162float(normalized);
    }

    const int32_t slot = reinterpret_cast<__gm__ const int32_t*>(a->slots)[out_row];
    if (slot < 0 || uint64_t(slot) >= uint64_t(a->pages) * a->page_size)
        return;
    const int64_t position = a->pos64 ? reinterpret_cast<__gm__ const int64_t*>(a->positions)[out_row]
                                      : reinterpret_cast<__gm__ const int32_t*>(a->positions)[out_row];
    if (position < 0 || uint64_t(position) >= a->trig_rows)
        return;
    const auto trig = reinterpret_cast<__gm__ const float*>(a->trig) + uint64_t(position) * RotaryDim;
    const auto record = reinterpret_cast<__gm__ uint8_t*>(a->cache)
                      + uint64_t(slot / a->page_size) * a->page_stride
                      + uint64_t(slot % a->page_size) * RecordBytes;
    static_assert(RotaryDim == 64 || RotaryDim == 128);
    constexpr uint32_t first = (kHeadDim - RotaryDim) / kWarpSize;
    #pragma unroll
    for (uint32_t i = 0; i < kChunks; ++i) {
        const uint32_t c = kWarpSize * i + lane;
        float value = values[i];
        if (i >= first) {
            const uint32_t rel = c - first * kWarpSize;
            const uint32_t angle = Neox ? rel % (RotaryDim / 2) : rel / 2;
            const bool high = Neox ? rel >= RotaryDim / 2 : (rel & 1) != 0;
            const float partner = Neox ? values[first + ((i - first) ^ (RotaryDim / (2 * kWarpSize)))]
                                       : asc_shfl_xor(value, 1);
            const float cosine = trig[angle], sine = trig[RotaryDim / 2 + angle];
            value = high ? fmaf(partner, sine, value * cosine)
                         : fmaf(value, cosine, -partner * sine);
            value = __bfloat162float(__float2bfloat16_rn(value));
        }
        write_quantized_chunk<RecordBytes>(record, c, value);
    }
}

// Phase-specific definitions come from the respective JIT entry. Per-token
// output may use short Decode, whereas compressed output uses compact shards.
template <uint32_t Warps, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_callee__ __aicore__ inline void short_decode(
    __ubuf__ const Args* a, uint32_t begin, uint32_t length, uint32_t used, uint32_t start,
    __gm__ const float* scratch, __gm__ const float* ring, uint32_t kv_offset);

template <uint32_t Ratio>
__simt_callee__ __aicore__ inline void partition_prefill(
    __ubuf__ const Args* a, uint32_t& first_request, uint32_t num_vectors, uint32_t& shard, uint32_t& shards);

template <uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool Compact = false>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void epilogue_vf(
    __ubuf__ const Args* a, uint32_t first_request, uint32_t num_vectors,
    uint32_t shard, uint32_t shards) {
    static_assert(Ratio == 1 || Ratio == 2);
    const uint32_t thread = threadIdx.x, lane = thread % kWarpSize, warp = thread / kWarpSize;
    const auto scratch = reinterpret_cast<__gm__ const float*>(a->scratch);
    const auto cu = reinterpret_cast<__gm__ const int32_t*>(a->cu);
    const auto cu_out = reinterpret_cast<__gm__ const int32_t*>(a->cu_out);
    if constexpr (Compact && Ratio == 2)
        partition_prefill<Ratio>(a, first_request, num_vectors, shard, shards);
    for (uint32_t b = first_request; b < a->batch; b += num_vectors) {
#if defined(DG_MFI_GROUP_C2) && DG_MFI_GROUP_C2
        // The physical graph bucket may include padding and partial requests.
        // Each state ID owns one consecutive run. Assign it to the vector for
        // its first row, so reads of the preceding ring slot precede all writes.
        const auto valid = reinterpret_cast<__gm__ const uint8_t*>(a->used);
        const auto block_ids = reinterpret_cast<__gm__ const int32_t*>(a->blocks);
        const uint32_t begin = b;
        if (!valid[b]) {
            auto dst = reinterpret_cast<__gm__ bfloat16_t*>(a->out) + uint64_t(b) * kHeadDim;
            for (uint32_t c = thread; c < kHeadDim; c += kEpilogueThreads)
                dst[c] = __float2bfloat16_rn(0.f);
            continue;
        }
        if (b && valid[b - 1] && block_ids[b - 1] == block_ids[b])
            continue;
        uint32_t end = begin + 1;
        while (end < a->tokens && valid[end] && block_ids[end] == block_ids[begin])
            ++end;
        const uint32_t used = end - begin;
#else
        const uint32_t begin = cu ? uint32_t(cu[b]) : b * (a->tokens / a->batch);
        const uint32_t end = cu ? uint32_t(cu[b + 1]) : (b + 1) * (a->tokens / a->batch);
        const uint32_t used = a->used ? uint32_t(reinterpret_cast<__gm__ const int32_t*>(a->used)[b]) : end - begin;
#endif
        const uint32_t out_begin = cu_out ? uint32_t(cu_out[b]) : begin;
        const uint32_t out_end = cu_out ? uint32_t(cu_out[b + 1]) : end;
        if (end < begin || end > a->tokens || out_end < out_begin || out_end > a->out_rows)
            continue;
        const int32_t start0 = request_start(a, b);
        if (used > end - begin || start0 < 0)
            continue;
        const uint32_t start = uint32_t(start0);
        const uint32_t first_boundary = Ratio - 1 - start % Ratio;
        __gm__ float* ring = nullptr;
        if (a->state && used != 0) {
            const auto blocks = reinterpret_cast<__gm__ const int32_t*>(a->blocks);
            const uint32_t block = uint32_t(blocks[a->blocks_per_token ? begin : b]);
            if (block >= a->state_blocks)
                continue;
            ring = reinterpret_cast<__gm__ float*>(a->state) + uint64_t(block) * a->state_stride;
        }
        const uint32_t kv_offset = a->state_gate_first ? kHeadDim : 0;
        bool handled = false;
        if constexpr (!Compact) {
            const uint32_t groups = (start % Ratio + used) / Ratio;
            if (!cu_out && end - begin <= 8 && groups <= 4) {
                if (groups <= 1)
                    short_decode<8, Ratio, RecordBytes, RotaryDim, Neox>(
                        a, begin, end - begin, used, start, scratch, ring, kv_offset);
                else
                    short_decode<2, Ratio, RecordBytes, RotaryDim, Neox>(
                        a, begin, end - begin, used, start, scratch, ring, kv_offset);
                // Protect the shared warp sums if the same vector takes another request.
                // With a ring, the publication barrier below already serves this purpose.
                if (!ring && b + num_vectors < a->batch)
                    asc_syncthreads();
                handled = true;
            }
        }
        if (!handled) for (uint32_t j = shard * kWarpsPerVector + warp; j < out_end - out_begin;
             j += shards * kWarpsPerVector) {
            const uint64_t t = cu_out ? uint64_t(j) * Ratio + first_boundary : j;
            if (t >= used || (start + t + 1) % Ratio != 0) {
                const auto dst = reinterpret_cast<__gm__ bfloat16_t*>(a->out)
                               + uint64_t(out_begin + j) * kHeadDim;
                #pragma unroll
                for (uint32_t i = 0; i < kChunks; ++i)
                    dst[kWarpSize * i + lane] = __float2bfloat16_rn(0.f);
                continue;
            }
            const auto current = scratch + (uint64_t(begin) + t) * (2 * kHeadDim);
            __gm__ const float* prev_kv = nullptr;
            __gm__ const float* prev_gate = nullptr;
            if constexpr (Ratio == 2) {
                if (t == 0) {
                    const auto prev = ring + uint64_t((start - 1) % a->ring_size) * (2 * kHeadDim);
                    prev_kv = prev + kv_offset;
                    prev_gate = prev + kHeadDim - kv_offset;
                } else {
                    prev_kv = current - 2 * kHeadDim;
                    prev_gate = current - kHeadDim;
                }
            }
            process_row<Ratio, RecordBytes, RotaryDim, Neox>(a, out_begin + j, current, prev_kv, prev_gate);
        }

        // Only row zero can read a prior invocation's ring. Shard zero owns
        // that row and is the sole ring writer. Other shards consume scratch.
        if (shard == 0 && ring) {
            asc_syncthreads();
            const uint32_t retain = min(used, a->ring_size);
            for (uint32_t t = used - retain; t < used; ++t) {
                const auto src = scratch + (uint64_t(begin) + t) * (2 * kHeadDim);
                const auto dst = ring + ((uint64_t(start) + t) % a->ring_size) * (2 * kHeadDim);
                #pragma unroll
                for (uint32_t i = 0; i < kHeadDim / kEpilogueThreads; ++i) {
                    const uint32_t c = thread + i * kEpilogueThreads;
                    dst[kv_offset + c] = src[c];
                    dst[kHeadDim - kv_offset + c] = src[kHeadDim + c];
                }
            }
        }
    }
}

template <uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool Compact = false>
__aicore__ inline void run_epilogue(const Args& a, uint32_t vector_idx, uint32_t num_vectors) {
    const bool share = a.cu_out && a.batch && a.batch < num_vectors;
    if (!share && vector_idx >= a.batch)
        return;
    const uint32_t request = share ? vector_idx % a.batch : vector_idx;
    const uint32_t shard = share ? vector_idx / a.batch : 0;
    const uint32_t shards = share ? (num_vectors - 1 - request) / a.batch + 1 : 1;
    // A request can retain valid ring entries even when it emits zero rows.
    if (shard != 0 && shard * kWarpsPerVector >= a.out_rows)
        return;
    // The mixed launch's replicated argument record is small. Pass it through UB
    // so the VF receives the scheduler arguments and no scalar-stack pointer.
    using ArgWord [[gnu::may_alias]] = uint64_t;
    static_assert(sizeof(Args) % sizeof(ArgWord) == 0 && alignof(Args) >= alignof(ArgWord));
    const auto src = reinterpret_cast<const ArgWord*>(&a);
    const auto dst = reinterpret_cast<__ubuf__ ArgWord*>(0);
    #pragma unroll
    for (uint32_t i = 0; i < sizeof(Args) / sizeof(ArgWord); ++i)
        dst[i] = src[i];
    asc_sync_pipe(PIPE_ALL);
    asc_vf_call<epilogue_vf<Ratio, RecordBytes, RotaryDim, Neox, Compact>>(
        cce::dim3(kEpilogueThreads), reinterpret_cast<__ubuf__ const Args*>(dst),
        request, num_vectors, shard, shards);
    asc_sync_pipe(PIPE_ALL);
}

} // namespace deep_gemm::mega_compressor
