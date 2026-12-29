#pragma once

#include <deep_gemm/bf16_gemm.hpp>
#include <deep_gemm/fp8_gemm.hpp>

namespace deep_gemm::omok {

// These are device calls. In a persistent launch the next projection will
// reuse the same events, so retire even the flags of idle Cube blocks.
constexpr auto load_policy = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
constexpr auto store_policy = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;

__aicore__ inline void fp8_nt(__gm__ float8_e4m3_t* a, __gm__ int16_t* as,
                              __gm__ float8_e4m3_t* b, __gm__ int16_t* bs,
                              __gm__ bfloat16_t* y, uint32_t m, uint32_t n, uint32_t k) {
    if DG_IS_AIC {
        fp8_gemm_body<Major::K, Major::K, 0, 0, 0, 64, 128, 256, 64, 128, 128,
            2, 2, 2, 2, 2, 32, load_policy, load_policy, store_policy, false, GemmType::Normal,
            float8_e4m3_t, bfloat16_t, epilogue::operators::Identity, 16, true>(
                {k, reinterpret_cast<uintptr_t>(a)}, {k, reinterpret_cast<uintptr_t>(b)}, as, bs,
                {n, reinterpret_cast<uintptr_t>(y)}, m, n, k, nullptr, 1, {});
        wait_flags<PIPE_M, PIPE_MTE1, 2>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, 4>();
    }
}

template <typename Output>
__aicore__ inline void bf16_nt(__gm__ bfloat16_t* a, __gm__ bfloat16_t* b, __gm__ Output* y,
                               uint32_t m, uint32_t n, uint32_t k) {
    if DG_IS_AIC {
        bf16_gemm_body<Major::K, Major::K, 0, 0, 0, 64, 128, 128, 64, 128, 64,
            2, 2, 2, 32, load_policy, load_policy, store_policy, false, GemmType::Normal,
            Output, epilogue::operators::Identity, 16, true>(
                {k, reinterpret_cast<uintptr_t>(a)}, {k, reinterpret_cast<uintptr_t>(b)},
                {n, reinterpret_cast<uintptr_t>(y)}, m, n, k, nullptr, 1, {});
        wait_flags<PIPE_M, PIPE_MTE1, 2>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, 2>();
    }
}

} // namespace deep_gemm::omok
