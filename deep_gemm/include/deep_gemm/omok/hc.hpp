#pragma once

#include <deep_gemm/mega_mhc.hpp>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>
#include <simt_api/asc_bf16.h>

namespace deep_gemm::omok::hc {

using Record = __gm__ const uint64_t*;
using Trunk = __gm__ bfloat16_t*;
using Scratch = __gm__ uint8_t*;
constexpr uint32_t hidden = 5120, lanes = 4, words = 12, threads = 256;
constexpr uint32_t max_rows = 384;  // 3 resident M32 blocks on each of 4 owners

constexpr __aicore__ uint64_t scratch_bytes(uint32_t rows) {
    return aligned(uint64_t(rows), uint64_t(64)) * (8 * 26 + 48) * sizeof(float);
}

// Current mixes are kept at the front of the allocation across attention,
// Engram, snapshot capture and FFN. The second bank holds inputs to MegaMHC.
struct State {
    __gm__ float* current;
    __gm__ float* previous;
    __gm__ float* workspace;
    uint32_t pitch;

    __aicore__ State(Scratch scratch, uint32_t rows)
        : current(reinterpret_cast<__gm__ float*>(scratch)),
          previous(current + aligned(rows, 64u) * 24),
          workspace(previous + aligned(rows, 64u) * 24), pitch(aligned(rows, 64u)) {}
};

enum class Mode { Expand, Post, Finish };

template <Mode mode>
__simt_vf__ __aicore__ __launch_bounds__(256) inline void boundary(
        Trunk r, Trunk x, __gm__ float* mix, uint32_t pitch, uint32_t rows, uint32_t aiv) {
    for (uint32_t i = aiv * threads + threadIdx.x; i < rows * hidden; i += kNumAIVs * threads) {
        const uint32_t t = i / hidden;
        const auto p = r + t * lanes * hidden + i % hidden;
        if constexpr (mode == Mode::Expand) {
            const auto v = x[i];
            #pragma unroll
            for (uint32_t j = 0; j < lanes; ++j) p[j * hidden] = v;
        } else {
            // Read fresh GM data after the preceding MTE3 or SIMT stores.
            // Earlier stages of this launch can have accessed the same lines.
            float old[4];
            #pragma unroll
            for (uint32_t j = 0; j < lanes; ++j) old[j] = __bfloat162float(asc_ldcg(p + j * hidden));
            if constexpr (mode == Mode::Post) {
                const float v = __bfloat162float(asc_ldcg(x + i));
                const auto post = mix + 4 * pitch + 4 * t;
                const auto comb = mix + 8 * pitch + 16 * t;
                #pragma unroll
                for (uint32_t j = 0; j < lanes; ++j) {
                    float acc = 0.f;
                    #pragma unroll
                    for (uint32_t k = 0; k < lanes; ++k) acc += old[k] * asc_ldcg(comb + 4 * k + j);
                    p[j * hidden] = __float2bfloat16_rn(acc + asc_ldcg(post + j) * v);
                }
            } else {
                float acc = 0.f;
                #pragma unroll
                for (uint32_t j = 0; j < lanes; ++j) acc += old[j] * asc_ldcg(mix + 4 * t + j);
                x[i] = __float2bfloat16_rn(acc); // LM head owns final RMSNorm
            }
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void stage_mix(
        __gm__ float* previous, __gm__ float* current, Trunk x, uint32_t pitch,
        uint32_t rows, uint32_t aiv, uint32_t first, uint32_t fused_post) {
    const uint32_t tid = aiv * threads + threadIdx.x;
    // Each sublayer rewrites current via MTE3 at the same addresses. A cached
    // SIMT load can return an older sublayer's coefficients from the third sublayer on.
    for (uint32_t i = tid; i < 24 * pitch; i += kNumAIVs * threads) {
        if (i < 4 * pitch) {
            previous[i] = first || i >= 4 * rows ? float(i % 4 == 0) : asc_ldcg(current + i);
        } else if (fused_post && (i < 8 * pitch ? i - 4 * pitch < 4 * rows : i - 8 * pitch < 16 * rows)) {
            previous[i] = asc_ldcg(current + i);
        } else {
            // First sublayer or a materialized post (e.g. before Engram).
            previous[i] = float(i >= 8 * pitch && (i % 16) % 5 == 0);
        }
    }
    if (!fused_post)
        for (uint32_t i = tid; i < rows * hidden; i += kNumAIVs * threads)
            x[i] = __float2bfloat16_rn(0.f);
}

__aicore__ inline float value(Record r, uint32_t slot) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(r[slot]));
}

template <typename Barrier>
__aicore__ inline void update(Record r, Trunk residual, Trunk x, Scratch scratch, uint32_t rows,
                              bool first, bool fused_post, const Barrier& barrier) {
    const State s{scratch, rows};
    if DG_IS_AIV {
        asc_vf_call<stage_mix>(cce::dim3(threads), s.previous, s.current, x, s.pitch, rows,
            uint32_t(2 * asc_get_block_idx() + asc_get_sub_block_id()), uint32_t(first), uint32_t(fused_post));
    }
    barrier();
    const uintptr_t old = __builtin_bit_cast(uintptr_t, s.previous);
    const uintptr_t cur = __builtin_bit_cast(uintptr_t, s.current);
    const uintptr_t trunk = __builtin_bit_cast(uintptr_t, residual);
    const uintptr_t branch = __builtin_bit_cast(uintptr_t, x);
    const uint64_t lane_bytes = uint64_t(s.pitch) * 4 * sizeof(float);
    // Each split owns the same H columns for reading the old residual and
    // writing the new one. Old coefficients live in a disjoint bank.
    const deep_gemm::layout::mega_mhc::KernelArgs args{
        {4 * hidden, trunk}, {4 * hidden, r[0]}, s.workspace,
        {rows, {hidden, r[3]}, {4 * hidden, trunk}, value(r, 9), value(r, 10),
         {hidden, branch}, {hidden, 0}, {hidden / 64, 0}, 0},
        {hidden, branch}, {4, old}, {4, old + lane_bytes}, {4, old + 2 * lane_bytes, 16},
        {{3, r[1]}, {24, r[2]}, {4, cur}, {4, cur + lane_bytes}, {4, cur + 2 * lane_bytes, 16},
         value(r, 4), value(r, 5), value(r, 6), value(r, 7), static_cast<uint32_t>(r[8])}};
    // On dav-3510, OMOK's Mix AIVs corrupted block Y at UB byte 3040
    // (H=1280, row 1 column 240). Leave low UB clear during the block drain.
    // The standalone MegaMHC kernel retains its original base of zero.
    constexpr uint32_t norm_block_ub_base_bytes = 8 * 1024;
    mega_mhc::run_mega_mhc<20480, 1280, 3, false, true, false, 16, false, 32, false, false,
                            void, norm_block_ub_base_bytes>(args);
    // The non-Gate schedule seeds one residual and four X slots on each
    // AIV, plus two UB handoffs per AIV on the paired AIC.
    if DG_IS_AIC {
        wait_intra_blocks<PIPE_FIX, 2, 5>(0);
        wait_intra_blocks<PIPE_FIX, 2, 5>(1);
    } else {
        wait_intra_blocks<PIPE_MTE3, 5>(asc_get_sub_block_id());
    }
    barrier();
}

template <typename Barrier>
__aicore__ inline void pre(Record r, Trunk residual, Trunk x, Scratch scratch, uint32_t rows,
                          bool first, const Barrier& barrier) {
    update(r, residual, x, scratch, rows, first, false, barrier);
}

template <typename Barrier>
__aicore__ inline void transition(Record next, Trunk residual, Trunk x, Scratch scratch,
                                 uint32_t rows, const Barrier& barrier) {
    update(next, residual, x, scratch, rows, false, true, barrier);
}

template <Mode mode, typename Barrier>
__aicore__ inline void apply(Trunk residual, Trunk x, Scratch scratch, uint32_t rows, const Barrier& barrier) {
    if DG_IS_AIV {
        asc_vf_call<boundary<mode>>(cce::dim3(threads), residual, x, reinterpret_cast<__gm__ float*>(scratch),
            aligned(rows, 64u), rows, uint32_t(2 * asc_get_block_idx() + asc_get_sub_block_id()));
    }
    barrier();
}

template <typename Barrier>
__aicore__ inline void expand(Trunk residual, Trunk x, uint32_t rows, const Barrier& barrier) {
    apply<Mode::Expand>(residual, x, nullptr, rows, barrier);
}

template <typename Barrier>
__aicore__ inline void post(Record, Trunk residual, Trunk x, Scratch scratch, uint32_t rows, const Barrier& barrier) {
    apply<Mode::Post>(residual, x, scratch, rows, barrier);
}

template <typename Barrier>
__aicore__ inline void finish(Record, Trunk residual, Trunk x, Scratch scratch, uint32_t rows, const Barrier& barrier) {
    apply<Mode::Finish>(residual, x, scratch, rows, barrier);
}

} // namespace deep_gemm::omok::hc
