#pragma once

#include <deep_gemm/omok/barrier.hpp>
#include <deep_gemm/omok/hc.hpp>

namespace deep_gemm::omok::hc {

// A deterministic two-sublayer replay. Use the preceding normalized output
// as the branch input; leave both the final trunk and the LM input observable.
template <bool Fused>
__global__ __mix__(1, 2) void hc_check(__gm__ const uint64_t* record, __gm__ bfloat16_t* residual,
                                      __gm__ bfloat16_t* x, __gm__ uint8_t* scratch, uint32_t rows) {
    asc_init();
    const Barrier sync{};
    expand(residual, x, rows, sync);
    pre(record, residual, x, scratch, rows, true, sync);
    if constexpr (Fused) {
        transition(record + words, residual, x, scratch, rows, sync);
    } else {
        post(record, residual, x, scratch, rows, sync);
        pre(record + words, residual, x, scratch, rows, false, sync);
    }
    post(record + words, residual, x, scratch, rows, sync);
    finish(record + words, residual, x, scratch, rows, sync);
}

} // namespace deep_gemm::omok::hc
