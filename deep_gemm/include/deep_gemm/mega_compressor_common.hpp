#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_compressor.hpp>
#include <deep_gemm/scheduler.hpp>
#include <deep_gemm/simd/mega_compressor.hpp>

namespace deep_gemm::mega_compressor {

__aicore__ inline void copy_prefill_args_to_ub(const Args& args) {
    using Word [[gnu::may_alias]] = uint64_t;
    static_assert(sizeof(Args) % sizeof(Word) == 0 && alignof(Args) >= alignof(Word));
    const auto src = reinterpret_cast<const Word*>(&args);
    const auto dst = reinterpret_cast<__ubuf__ Word*>(0);
    #pragma unroll
    for (uint32_t i = 0; i < sizeof(Args) / sizeof(Word); ++i)
        dst[i] = src[i];
    asc_sync_pipe(PIPE_ALL);
}

// GM scratch is token-major [KV(512), gate(512)]. Each tile has one writer
// and accumulates the entire hidden dimension in FP32 on its owning Cube.
template <uint32_t Hidden, uint32_t Cores, uint32_t kM, uint32_t kN,
          uint32_t kMadK = 128, uint32_t kStep = 512, bool Index = false, bool IndexBF16 = false>
__aicore__ __forceinline__ void project(const Args& a, uint32_t first = 0, uint32_t last = 0xffffffffu, uintptr_t w_index = 0, uintptr_t index_out = 0) {
    static_assert(Hidden > 0 && Hidden % 128 == 0 && Cores > 0);
    static_assert(kM % FRAC_MN == 0 && 512 % kN == 0 && kN % FRAC_MN == 0);
    constexpr uint32_t kStages = 2;
    constexpr uint32_t kK = Hidden % kStep == 0 ? kStep : (Hidden % 256 == 0 ? 256 : 128);
    static_assert(kK % kMadK == 0);
    constexpr l1_ptr<bfloat16_t> l1a(kM, kK);
    constexpr l1_ptr<bfloat16_t> l1b(kN, kK, l1a.offset(kStages));
    constexpr l0a_ptr<bfloat16_t> l0a(kM, kMadK);
    constexpr l0b_ptr<bfloat16_t> l0b(kN, kMadK);
    constexpr l0c_ptr<float> l0c(kM, kN);
    static_assert(l1b.offset(kStages) <= L1SizeBytes && l0c.offset(1) <= L0CSizeBytes);
    static_assert(l0a.offset(kStages) <= L0ASizeBytes && l0b.offset(kStages) <= L0BSizeBytes);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> l1_ready{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    notify<PIPE_MTE1, PIPE_MTE2, kStages>(l1_free);
    notify<PIPE_M, PIPE_MTE1, kStages>(l0_free);

    const gm_ptr<bfloat16_t> x(Hidden, a.x);
    static_assert(!Index || kN == 32);
    using DstT = std::conditional_t<Index && IndexBF16, bfloat16_t, float>;
    const gm_ptr<DstT> dst(Index ? 32 : 1024, Index ? index_out : a.scratch);
    const uint32_t tiles_n = Index ? 1u : (a.wgate ? 1024u : 512u) / kN;
    last = min(last, a.tokens);
    const uint64_t tasks = ceil_div(uint64_t(last - first), kM) * tiles_n;
    for (uint64_t task = asc_get_block_idx(); task < tasks; task += Cores) {
        const uint32_t tile_m = Index ? uint32_t(task) : uint32_t(a.wgate ? task / (1024 / kN) : task / (512 / kN));
        const uint32_t row = first + tile_m * kM;
        const uint32_t col = uint32_t(task & (tiles_n - 1)) * kN;
        const uint32_t rows = min(kM, last - row);
        const gm_ptr<bfloat16_t> w(Hidden, Index ? w_index : (col < 512 ? a.wkv : a.wgate));
        const auto wt = w.index(col % 512, 0);
        const auto acc = l0c.as_mad_aligned(rows, kN);
        for (uint32_t k = 0; k < Hidden; k += kK) {
            const uint32_t l1 = k / kK % kStages;
            wait(l1_free, l1);
            copy_gm_to_l1(l1a[l1], x.index(row, k), rows, kK);
            copy_gm_to_l1(l1b[l1], wt.index(0, k), kN, kK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            notify(l1_ready, l1);
            wait(l1_ready, l1);
            for (uint32_t inner = 0; inner < kK; inner += kMadK) {
                const uint32_t stage = (k + inner) / kMadK % kStages;
                const auto at = l0a[stage].as_mad_aligned(rows, kMadK);
                wait(l0_free, stage);
                copy_l1_to_l0a(at, l1a[l1], 0, inner);
                copy_l1_to_l0b(l0b[stage], l1b[l1], 0, inner);
                notify(l0_ready, stage);
                wait(l0_ready, stage);
                const auto flag = k + inner + kMadK == Hidden
                    ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
                mad(acc, at, l0b[stage], rows, kN, kMadK, flag, k + inner == 0);
                notify(l0_free, stage);
            }
            notify(l1_free, l1);
        }
        copy_l0c_to_gm(dst.index(row, col).ptr(), acc, rows, kN, dst.stride_outer);
    }
    wait<PIPE_MTE1, PIPE_MTE2, kStages>(l1_free);
    wait<PIPE_M, PIPE_MTE1, kStages>(l0_free);
}

// Generic projection for shapes outside the phase-specific fast paths.
template <uint32_t Hidden, uint32_t Cores>
__aicore__ __forceinline__ void project_generic(const Args& a) {
    if constexpr (Hidden == 5120) {
        if (a.tokens == 96)
            project<Hidden, Cores, 48, 64, 256, 1024>(a);
        else if (a.tokens >= 512)
            project<Hidden, Cores, 128, 128>(a);
        else
            project<Hidden, Cores, 64, 32>(a);
    } else {
        project<Hidden, Cores, 64, 32>(a);
    }
}

__aicore__ __forceinline__ void publish_projection() {
    // Even idle Cubes join: a single compressed row spans multiple producers.
    asc_sync_inter_arrive(PIPE_FIX, 0);
    asc_sync_inter_wait(PIPE_FIX, 0);
    set_intra_block(PIPE_FIX, 0, 0);
    set_intra_block(PIPE_FIX, 1, 0);
}

template <uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool Compact = false>
__aicore__ __forceinline__ void consume_projection(const Args& a) {
    const uint32_t sub = asc_get_sub_block_id();
    wait_intra_block(PIPE_MTE2, sub, 0);
    constexpr PipeEvent<PIPE_MTE2, PIPE_V> projected{0};
    notify(projected);
    wait(projected);
    run_epilogue<Ratio, RecordBytes, RotaryDim, Neox, Compact>(a, asc_get_block_idx() * 2 + sub, Cores * 2);
}

} // namespace deep_gemm::mega_compressor
