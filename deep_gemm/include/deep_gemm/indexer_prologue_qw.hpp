#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/simd/indexer_prologue_qw.hpp>

namespace deep_gemm::ipqw {

// FRACTAL_NZ weights are stored as [K/C0, N/16, 16, C0], C0 = 32 bytes.
// Describing both NZ tensors in bytes also handles BF16's 16-element C0.
template <typename T>
__aicore__ inline void load_nz_weight(l1_ptr<T> dst, __gm__ T* weight, uint32_t weight_rows,
                                      uint32_t first_n, uint32_t first_k) {
    constexpr uint32_t c0 = get_frac_k<T>();
    const auto address = reinterpret_cast<uintptr_t>(weight + uint64_t(first_k) * weight_rows + first_n * c0);
    const l1_ptr<uint8_t> bytes(dst.shape_mn, dst.shape_k * sizeof(T), dst.addr);
    copy_gm_to_l1<true>(bytes, gm_ptr<uint8_t>(weight_rows * 32, address),
                        dst.shape_mn, bytes.shape_k, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 1, weight_rows);
}

// One block owns the full reduction for a [64,128] Q-head tile or [64,32] W tile.
// The Q operands and their MX scales fit in L1 across the entire reduction.
template <bool kQ, uint32_t kM, typename T>
__aicore__ inline void project(__gm__ T* x, __gm__ T* weight, __gm__ int16_t* x_sf,
                               __gm__ int16_t* weight_sf, uint32_t row, uint32_t head,
                               uint32_t live_rows) {
    constexpr uint32_t kN = kQ ? 128 : 32;
    constexpr uint32_t kK = kQ ? 1280 : 5120;
    constexpr uint32_t kWeightRows = kQ ? 32 * kN : kN;
    constexpr uint32_t kL1K = kQ ? kK : 1024;
    constexpr uint32_t kL0K = 256;
    constexpr uint32_t kScalePairs = kL1K / MX_SF_DIVISOR;
    constexpr uint32_t kL1Stages = kQ ? 1 : 2;
    constexpr uint32_t kL0Stages = 2;
    constexpr l1_ptr<T> a1(kM, kL1K);
    constexpr l1_ptr<T> b1(kN, kL1K, a1.offset(kL1Stages));
    constexpr l1_ptr<int16_t> as1(kM, kScalePairs, b1.offset(kL1Stages));
    constexpr l1_ptr<int16_t> bs1(kN, kScalePairs, as1.offset(1));
    constexpr l0a_ptr<T> a0(kM, kL0K);
    constexpr l0b_ptr<T> b0(kN, kL0K);
    constexpr l0c_ptr<float> c0(kM, kN);
    static_assert((kQ ? bs1.offset(1) : b1.offset(kL1Stages)) <= L1SizeBytes);
    static_assert(a0.offset(kL0Stages) <= L0ASizeBytes && b0.offset(kL0Stages) <= L0BSizeBytes);
    static_assert(c0.offset(1) <= L0CSizeBytes);
    static_assert(kK % kL1K == 0 && kL1K % kL0K == 0);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> l1_ready{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const gm_ptr<T> input(kK, reinterpret_cast<uintptr_t>(x));
    notify<PIPE_MTE1, PIPE_MTE2, kL1Stages>(l1_free);
    notify<PIPE_M, PIPE_MTE1, kL0Stages>(l0_free);
    for (uint32_t k = 0; k < kK; k += kL1K) {
        const uint32_t l1 = (k / kL1K) % kL1Stages;
        wait(l1_free, l1);
        copy_gm_to_l1(a1[l1], input.index(row, k), live_rows, kL1K, cache);
        load_nz_weight(b1[l1], weight, kWeightRows, head * kN, k);
        if constexpr (kQ) {
            const gm_ptr<int16_t> sa(kScalePairs, reinterpret_cast<uintptr_t>(x_sf));
            const gm_ptr<int16_t> sb(kScalePairs, reinterpret_cast<uintptr_t>(weight_sf));
            copy_gm_to_l1_mx(as1, sa.index(row, 0), live_rows, kScalePairs, cache);
            copy_gm_to_l1_mx(bs1, sb.index(head * kN, 0), kN, kScalePairs, cache);
        }
        notify(l1_ready, l1);
        wait(l1_ready, l1);
        for (uint32_t inner = 0; inner < kL1K; inner += kL0K) {
            const uint32_t l0 = ((k + inner) / kL0K) % kL0Stages;
            wait(l0_free, l0);
            copy_l1_to_l0a(a0[l0], a1[l1], 0, inner);
            copy_l1_to_l0b(b0[l0], b1[l1], 0, inner);
            if constexpr (kQ) {
                copy_l1_to_l0a_mx(a0[l0], as1, 0, inner / MX_SF_DIVISOR, kL0K);
                copy_l1_to_l0b_mx(b0[l0], bs1, 0, inner / MX_SF_DIVISOR, kL0K);
            }
            notify(l0_ready, l0);
            wait(l0_ready, l0);
            const auto flag = k + inner + kL0K == kK ? asc_unit_flag_mode::ENABLE_UPDATE
                                                     : asc_unit_flag_mode::ENABLE_KEEP;
            // Invalid tail rows are internal padding. Only live rows enter or leave GM.
            mad(c0, a0[l0], b0[l0], kM, kN, kL0K, flag, k + inner == 0);
            notify(l0_free, l0);
        }
        notify(l1_free, l1);
    }
    wait<PIPE_M, PIPE_MTE1, kL0Stages>(l0_free);
    wait<PIPE_MTE1, PIPE_MTE2, kL1Stages>(l1_free);
    copy_l0c_to_ub(ub_ptr<float>(kM / 2, kN), c0, kM, kN,
                   asc_dual_dst_mode::DUAL_DST_SPLIT_M);
}

template <uint32_t kBlockM>
__global__ __mix__(1, 2) void indexer_prologue_qw_impl(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb,
    __gm__ bfloat16_t* ww, __gm__ int16_t* descale_qr, __gm__ int16_t* descale_wqb,
    __gm__ float* rope_sin, __gm__ float* rope_cos, __gm__ uint8_t* q,
    __gm__ uint8_t* descale_q, __gm__ float* w, uint32_t tokens, float softmax_scale
) {
    static_assert(kBlockM == 64);
    constexpr uint32_t kHeads = 32;
    constexpr uint32_t kHalf = kBlockM / 2;
    constexpr uint32_t kReady = 0, kConsumed = 1;
    asc_init();
    const uint32_t tasks = ceil_div(tokens, kBlockM) * (kHeads + 1);
    for (uint32_t task = block_idx; task < tasks; task += get_block_num()) {
        const uint32_t start = task / (kHeads + 1) * kBlockM;
        const uint32_t head = task % (kHeads + 1);
        const uint32_t rows = min(tokens - start, kBlockM);
        if DG_IS_AIC {
            if (head == kHeads)
                project<false, kBlockM>(x, ww, nullptr, nullptr, start, 0, rows);
            else
                project<true, kBlockM>(qr, wqb, descale_qr, descale_wqb, start, head, rows);
            set_intra_block(PIPE_FIX, 0, kReady);
            set_intra_block(PIPE_FIX, 1, kReady);
            wait_intra_block(PIPE_FIX, 0, kConsumed);
            wait_intra_block(PIPE_FIX, 1, kConsumed);
        } else {
            const uint32_t sub = asc_get_sub_block_id();
            wait_intra_block(PIPE_V, sub, kReady);
            if (sub * kHalf < rows) {
                const uint32_t valid = min(rows - sub * kHalf, kHalf);
                const uint64_t first = start + sub * kHalf;
                auto* scores = reinterpret_cast<__ubuf__ float*>(0);
                if (head == kHeads) {
                    finish_w(scores, w + first * kHeads, softmax_scale, valid);
                } else {
                    const uint64_t token_head = first * kHeads + head;
                    finish_q(scores, rope_sin + first * 64, rope_cos + first * 64,
                             q + token_head * 64, descale_q + token_head * 4, valid);
                }
            }
            set_intra_block(PIPE_V, sub, kConsumed);
        }
    }
}

} // namespace deep_gemm::ipqw
