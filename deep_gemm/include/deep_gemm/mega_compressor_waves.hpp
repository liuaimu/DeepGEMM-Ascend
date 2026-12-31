#pragma once

#include <deep_gemm/mega_compressor_common.hpp>
#include <deep_gemm/simd/mega_compressor_prefill.hpp>

namespace deep_gemm::mega_compressor {

// Only complete rows below 'last' have been published. Previous waves retain
// their projection rows in scratch, including the one needed by an odd start.
template <uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void prefill_wave_vf(
    __ubuf__ const Args* a, uint32_t first, uint32_t last, uint32_t vec, uint32_t vectors) {
    const auto seq = reinterpret_cast<__gm__ const int32_t*>(a->cu);
    const auto out = reinterpret_cast<__gm__ const int32_t*>(a->cu_out);
    const uint32_t begin = seq ? uint32_t(seq[0]) : 0, end = seq ? uint32_t(seq[1]) : a->tokens;
    const uint32_t out_begin = uint32_t(out[0]), out_end = uint32_t(out[1]);
    if (end < begin || end > a->tokens || out_end < out_begin || out_end > a->out_rows) return;
    const int32_t start0 = request_start(a, 0);
    const uint32_t used = a->used ? uint32_t(reinterpret_cast<__gm__ const int32_t*>(a->used)[0]) : end - begin;
    if (start0 < 0 || used > end - begin) return;
    const uint32_t start = uint32_t(start0), boundary = (Ratio - 1) - start % Ratio;
    const uint32_t kv_offset = a->state_gate_first ? kHeadDim : 0;
    __gm__ float* ring = nullptr;
    if (a->state && used) {
        const auto blocks = reinterpret_cast<__gm__ const int32_t*>(a->blocks);
        const uint32_t block = uint32_t(blocks[a->blocks_per_token ? begin : 0]);
        if (block >= a->state_blocks) return;
        ring = reinterpret_cast<__gm__ float*>(a->state) + uint64_t(block) * a->state_stride;
    }
    const uint64_t first_boundary = uint64_t(begin) + boundary;
    const uint64_t count = out_end - out_begin;
    const uint64_t lo = first <= first_boundary ? 0 : (first - first_boundary + Ratio - 1) / Ratio;
    const uint64_t upper = last <= first_boundary ? 0 : (last - first_boundary + Ratio - 1) / Ratio;
    const uint64_t hi = last == a->tokens || upper > count ? count : upper;
    const auto projected = reinterpret_cast<__gm__ const float*>(a->scratch);
    const uint32_t thread = threadIdx.x, lane = thread % kWarpSize, warp = thread / kWarpSize;
    // Interleave warps across Vector cores so short final waves use every core.
    for (uint64_t j = lo + warp * vectors + vec; j < hi; j += vectors * kWarpsPerVector) {
        const uint64_t t = j * Ratio + boundary;
        const uint32_t row = out_begin + uint32_t(j);
        if (t >= used) {
            const auto dst = reinterpret_cast<__gm__ bfloat16_t*>(a->out) + uint64_t(row) * kHeadDim;
            #pragma unroll
            for (uint32_t i = 0; i < kChunks; ++i) dst[i * kWarpSize + lane] = __float2bfloat16_rn(0.f);
        } else {
            const auto current = projected + (begin + t) * (2 * kHeadDim);
            __gm__ const float* previous_kv = nullptr;
            __gm__ const float* previous_gate = nullptr;
            if constexpr (Ratio == 2) {
                if (t) {
                    previous_kv = current - 2 * kHeadDim;
                    previous_gate = current - kHeadDim;
                } else {
                    const auto prev = ring + uint64_t((start - 1) % a->ring_size) * (2 * kHeadDim);
                    previous_kv = prev + kv_offset;
                    previous_gate = prev + kHeadDim - kv_offset;
                }
            }
            if (((a->scratch | a->state) & 15u) == 0 && (a->state_stride & 3u) == 0 &&
                ((a->gamma | a->out) & 7u) == 0 && ((a->cache | a->page_stride) & 3u) == 0)
                process_prefill_row<Ratio, RecordBytes, RotaryDim, Neox>(a, row, current, previous_kv, previous_gate);
            else
                process_row<Ratio, RecordBytes, RotaryDim, Neox>(a, row, current, previous_kv, previous_gate);
        }
    }
    // Shard zero consumes any previous invocation history. Only that same
    // shard mutates the ring after it has consumed the final wave.
    if (last == a->tokens && vec == 0 && ring) {
        asc_syncthreads();
        const uint32_t retain = min(used, a->ring_size);
        for (uint32_t t = used - retain; t < used; ++t) {
            const auto src = projected + (uint64_t(begin) + t) * (2 * kHeadDim);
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

template <uint32_t Hidden, uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__aicore__ inline void run_prefill_waves(const Args& a) {
    constexpr uint32_t wave_rows = 1024;
    if DG_IS_AIV { copy_prefill_args_to_ub(a); }
    for (uint32_t first = 0, wave = 0; first < a.tokens; ++wave) {
        const uint32_t last = first + min(wave_rows, a.tokens - first);
        const uint32_t parity = wave & 1u;
        if DG_IS_AIC {
            project<Hidden, Cores, 128, 256, 64, 256>(a, first, last);
            // Balance each parity with both consumers before reusing its signal.
            if (wave >= 2) {
                wait_intra_block(PIPE_FIX, 0, 2 + parity);
                wait_intra_block(PIPE_FIX, 1, 2 + parity);
            }
            asc_sync_inter_arrive(PIPE_FIX, parity);
            asc_sync_inter_wait(PIPE_FIX, parity);
            set_intra_block(PIPE_FIX, 0, parity);
            set_intra_block(PIPE_FIX, 1, parity);
        } else {
            const uint32_t sub = asc_get_sub_block_id();
            wait_intra_block(PIPE_V, sub, parity);
            asc_vf_call<prefill_wave_vf<Ratio, RecordBytes, RotaryDim, Neox>>(
                cce::dim3(kEpilogueThreads), reinterpret_cast<__ubuf__ const Args*>(0),
                first, last, asc_get_block_idx() * 2 + sub, Cores * 2);
            asc_sync_pipe(PIPE_ALL);
            if (a.tokens - last > wave_rows)
                set_intra_block(PIPE_V, sub, 2 + parity);
        }
        first = last;
    }
}

template <uint32_t Hidden, uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__aicore__ __forceinline__ void run_generic_kv(const Args& a) {
    if constexpr (Hidden == 5120) {
        if (a.gamma && a.batch == 1 && a.cu_out && a.tokens >= 1024) {
            run_prefill_waves<Hidden, Cores, Ratio, RecordBytes, RotaryDim, Neox>(a);
            return;
        }
    }
    if DG_IS_AIC {
        project_generic<Hidden, Cores>(a);
        publish_projection();
    } else {
        consume_projection<Cores, Ratio, RecordBytes, RotaryDim, Neox, Ratio == 2>(a);
    }
}

} // namespace deep_gemm::mega_compressor
