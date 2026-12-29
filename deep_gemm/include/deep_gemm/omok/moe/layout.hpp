#pragma once

#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::omok::moe {

// One record per layer. All addresses refer to this rank's NPU, including
// the *array* of signed peer offsets. Float slots use the low 32 bits.
enum Slot : uint32_t {
    L1, L1Scale, L2, L2Scale, SharedL1, SharedL1Scale, SharedL2, SharedL2Scale,
    Router, Bias, Valid, Random, PhysicalMap, ReplicaCount, Stats, Base, Offsets,
    Rank, Factor, Clamp, Words
};
static_assert(Words == 20);

template <bool Draft>
struct Plan {
    static constexpr uint32_t logical = Draft ? 128 : 384;
    static constexpr uint32_t physical = logical + 32;
    static constexpr uint32_t topk = Draft ? 3 : 6;
    static constexpr uint32_t width = Draft ? 5 : 6;
    static constexpr uint32_t ranks = 8, hidden = 5120, intermediate = 2304;
    static constexpr uint32_t capacity = 4096, splits = 4;
    static constexpr uint32_t local = physical / ranks;
    // Match both native MegaMoE W4A4 symbols in the 209 C_fused_W4A4 trace.
    // FP4 here selects E2M1 activations AND the packed expert weights.
    static constexpr bool linear1_fp4 = true, linear2_fp4 = true;
    static constexpr bool shared_w8a8 = true, direct_routed_fp4 = true;
    static constexpr bool low_latency = true, fused_rmsnorm = false;
    // DeepInfer allocates Target first. Draft borrows that object's progress
    // stride even though it has only 20 local physical slots.
    static constexpr mega_moe::layout::Config config{
        ranks, physical, 1, capacity, topk, hidden, intermediate, linear1_fp4, linear2_fp4, shared_w8a8};
    static_assert(config.linear1_fp4 && config.linear2_fp4 && config.shared_w8a8 && !config.routed_w8a8);
    static constexpr uint32_t progress = mega_moe::layout::Config{
        ranks, 416, 1, capacity, 6, hidden, intermediate, linear1_fp4, linear2_fp4, shared_w8a8
    }.get_num_max_progress_blocks();
    static constexpr mega_moe::layout::Workspace ws{config, progress};
    static_assert(progress == 1604 && progress >= config.get_num_max_progress_blocks());
    static_assert(capacity <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    // Match launch_mega_moe's direct-routed-FP4 choice on every accepted shape.
    static constexpr uint32_t max_direct_rows = local * mega_moe::layout::BLOCK_M / (2 * topk);
    static constexpr __aicore__ bool supports(uint32_t rows) {
        return rows > 0 && rows % width == 0 && rows <= max_direct_rows && rows <= capacity;
    }
};

} // namespace deep_gemm::omok::moe
