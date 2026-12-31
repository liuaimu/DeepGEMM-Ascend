#pragma once

#include <deep_gemm/omok/barrier.hpp>
#include <deep_gemm/omok/moe/step.hpp>

namespace deep_gemm::omok::moe {

// Test re-entry into the same EP arena and event IDs in ONE hardware launch.
template <bool Draft>
__global__ __mix__(1, 2) void ffn_kernel(__gm__ const uint64_t* record, __gm__ bfloat16_t* x,
                                         __gm__ bfloat16_t* y, __gm__ float* scratch,
                                         uint32_t rows, uint32_t repeats) {
    asc_init();
    for (uint32_t i = 0; i < repeats; ++i)
        run_ffn<Draft>(record, x, y, scratch, rows, Barrier{});
}

} // namespace deep_gemm::omok::moe
