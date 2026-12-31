#pragma once

#include <deep_gemm/omok/moe/layout.hpp>
#include <deep_gemm/mega_gate.hpp>
#include <deep_gemm/mega_moe.hpp>
#include <deep_gemm/m2_prepare.hpp>

namespace deep_gemm::omok::moe {

using Record = __gm__ const uint64_t*;

struct Args {
    __gm__ bfloat16_t* x;
    __gm__ bfloat16_t* y;
    __gm__ int32_t* expert_count;
    mega_moe::layout::Weights weights;
    deep_gemm::layout::SymBuffer sym;
    float activation_clamp;
};

template <class T>
__aicore__ inline __gm__ T* field(Record record, Slot slot) {
    return __builtin_bit_cast(__gm__ T*, record[slot]);
}

__aicore__ inline float scalar(Record record, Slot slot) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(record[slot]));
}

__aicore__ inline Args bind(Record r, __gm__ bfloat16_t* x, __gm__ bfloat16_t* y) {
    return {x, y, field<int32_t>(r, Stats),
            {{field<uint8_t>(r, L1), field<int16_t>(r, L1Scale)},
             {field<uint8_t>(r, L2), field<int16_t>(r, L2Scale)},
             {field<uint8_t>(r, SharedL1), field<int16_t>(r, SharedL1Scale)},
             {field<uint8_t>(r, SharedL2), field<int16_t>(r, SharedL2Scale)}},
            {static_cast<int64_t>(r[Base]), static_cast<uint32_t>(r[Rank]), field<int64_t>(r, Offsets)},
            scalar(r, Clamp)};
}

template <bool Draft>
__aicore__ inline void route(Record record, const Args& args, __gm__ float* scratch, uint32_t rows) {
    using P = Plan<Draft>;
    const uint64_t base = static_cast<uint64_t>(args.sym.base);
    constexpr uint32_t k = P::hidden / P::splits;
    // The gate scores logical experts only. The existing VF performs sqrtsoftplus,
    // masking, optional random routing and replica selection before EP dispatch.
    const mega_gate::layout::KernelArgs<bfloat16_t> gate{
        {P::hidden, __builtin_bit_cast(uintptr_t, args.x), k},
        {P::hidden, record[Router], k},
        {P::logical * P::splits, __builtin_bit_cast(uintptr_t, scratch), P::logical},
        rows,
        {field<float>(record, Bias), nullptr, nullptr, field<bool>(record, Valid), nullptr,
         field<int32_t>(record, PhysicalMap), field<int32_t>(record, ReplicaCount),
         P::ws.input.topk_idx.get_ptr(base), nullptr, P::ws.input.topk_weights.get_ptr(base),
         field<bool>(record, Random), P::topk, 33, args.sym.rank_idx, scalar(record, Factor)}};
    // Multi-wave scheduler works for partial waves too. The 4-split FP32
    // scratch is token-major. Do not alias it with quantization or EP state.
    // T96/T80 use two rows per AIV in the native Gate launcher. Larger
    // batches iterate over multiple pairs, including the last partial pair.
    constexpr uint32_t rows_per_tile = 2;
    mega_gate::run_mega_gate<P::logical, k, 64, 128, 256, 64, 128, 128, 2, 2, kNumAICores,
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        P::topk, 0, 33, true, false, true, false, true, false, true, rows_per_tile, P::splits, true>(gate);
    // A standalone launch drops the final two parity tokens. Retire them here
    // before the MoE uses the same intra-block IDs in the persistent launch.
    if DG_IS_AIC {
        wait<PIPE_MTE1, PIPE_MTE2, 2>(mega_gate::kL1Empty);
        wait<PIPE_M, PIPE_MTE1, 2>(mega_gate::kL0Empty);
        wait_intra_blocks<PIPE_FIX, 2>(0);
        wait_intra_blocks<PIPE_FIX, 2>(1);
    }
}

template <bool Draft>
__aicore__ inline void prepare(const Args& args, uint32_t rows) {
    using P = Plan<Draft>;
    if DG_IS_AIV {
        const uint32_t aiv = 2 * block_idx + asc_get_sub_block_id();
        const gm_ptr<bfloat16_t> x{P::hidden, __builtin_bit_cast(uintptr_t, args.x)};
        const uintptr_t base = static_cast<uintptr_t>(args.sym.base);
        // Reuse native MX32 RNE implementations of scale_alg 0 (E2M1) and
        // scale_alg 1 (E4M3). Both pass through the same per-core UB storage.
        m2_prepare::PrepareInputs<true>::quantize_input<P::hidden, P::hidden, P::linear1_fp4>(
            x, base + P::ws.input.acts.data.offset, base + P::ws.input.acts.sf.offset,
            rows, aiv, kNumAIVs);
        asc_sync_pipe(PIPE_ALL);
        m2_prepare::PrepareInputs<true>::quantize_input<P::hidden, P::hidden, !P::shared_w8a8>(
            x, base + P::ws.shared_l1_acts.data.offset, base + P::ws.shared_l1_acts.sf.offset,
            rows, aiv, kNumAIVs);
    }
}

// Only the low-latency, direct W4A4 / shared W8A8 schedule has this credit
// balance. A generic pipe barrier cannot consume leftover event tokens.
template <bool Draft>
__aicore__ inline void retire() {
    using namespace deep_gemm::mega_moe;
    using P = Plan<Draft>;
    static_assert(!kFreeAIV0<P::ws> && !kPullWithWeights<P::ws, true, false>);
    if DG_IS_AIC {
        wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
        wait<PIPE_MTE1, PIPE_MTE2, 4>(kSFEmpty);
        wait_intra_block<PIPE_FIX, 1, kNumEpilogueStages>(kLinear1Empty);
        wait_intra_block<PIPE_FIX, 1, kNumEpilogueStages>(kLinear2Empty);
    } else {
        if (asc_get_sub_block_id() == 1) {
            wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
            wait<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
        }
        wait<PIPE_MTE3, PIPE_MTE2, final_reduce_stages<P::ws, bfloat16_t>()>(kReduceEmpty);
    }
}

template <bool Draft, typename Barrier>
__aicore__ inline void run(const Args& a, uint32_t rows, const Barrier& barrier) {
    using P = Plan<Draft>;
    prepare<Draft>(a, rows);
    barrier();
    mega_moe::run_mega_moe<P::ranks, P::physical, 1, P::capacity, P::topk,
                           P::hidden, P::intermediate, P::low_latency, P::progress, bfloat16_t,
                           P::fused_rmsnorm, P::linear1_fp4, P::linear2_fp4,
                           P::shared_w8a8, P::direct_routed_fp4,
                           false, false, false, false, false, false, false,
                           /*kDirectCounts=*/true>(
        a.y, a.expert_count, a.weights, rows, a.activation_clamp, 10.f, 10.f,
        a.sym, nullptr, 0.f);
    retire<Draft>();
    barrier();
}

// All 32 AICs and 64 AIVs call in identical order, including padded slots.
// Caller owns asc_init(), the initial input-ready fence, and graph admission.
template <bool Draft, typename Barrier>
__aicore__ inline void run_ffn(Record record, __gm__ bfloat16_t* x, __gm__ bfloat16_t* y,
                              __gm__ float* scratch, uint32_t rows, const Barrier& barrier) {
    const Args a = bind(record, x, y);
    route<Draft>(record, a, scratch, rows);
    barrier();
    run<Draft>(a, rows, barrier);
}

} // namespace deep_gemm::omok::moe
