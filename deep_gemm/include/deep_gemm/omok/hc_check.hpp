#pragma once

#include <deep_gemm/omok/barrier.hpp>
#include <deep_gemm/omok/hc.hpp>

namespace deep_gemm::omok::hc {

// Replay the two bound sublayers, feeding the preceding normalized output back
// as the branch input. The test alone uses reserved word 11 of the first record.
// Unmodified records (zero) retain the original two-sublayer behavior.
template <bool Fused>
__global__ __mix__(1, 2) void hc_check(__gm__ const uint64_t* record, __gm__ bfloat16_t* residual,
                                      __gm__ bfloat16_t* x, __gm__ uint8_t* scratch, uint32_t rows) {
    asc_init();
    const Barrier sync{};
    expand(residual, x, rows, sync);
    pre(record, residual, x, scratch, rows, true, sync);
    const uint64_t requested = record[11];
    const uint32_t count = requested == 4 || requested == 8 ? uint32_t(requested) : 2;
    #pragma unroll 1
    for (uint32_t i = 1; i < count; ++i) {
        const auto next = record + (i % 2) * words;
        if constexpr (Fused) {
            transition(next, residual, x, scratch, rows, sync);
        } else {
            post(record + ((i - 1) % 2) * words, residual, x, scratch, rows, sync);
            pre(next, residual, x, scratch, rows, false, sync);
        }
    }
    post(record + words, residual, x, scratch, rows, sync);
    finish(record + words, residual, x, scratch, rows, sync);
}

} // namespace deep_gemm::omok::hc
