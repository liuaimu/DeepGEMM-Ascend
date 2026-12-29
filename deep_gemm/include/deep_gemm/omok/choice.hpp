#pragma once
#include <deep_gemm/omok/round.hpp>
#ifdef __CCE__
#include <simt_api/asc_simt.h>
#define DG_CHOICE_FN __simt_callee__ __aicore__ inline
#else
#include <cmath>
#define DG_CHOICE_FN inline
#endif

namespace deep_gemm::omok {

// A partial stores a stable online normalizer relative to its maximum. Token
// id is the secondary key, independent of which AIV saw the tie first.
struct Choice { float high, sum; int id; };
constexpr int parts = 128;
DG_CHOICE_FN Choice merge(Choice a, Choice b) {
    if (b.sum == 0) return a;
    if (a.sum == 0) return b;
    if (wins(b.high,b.id,a.high,a.id)) {
        b.sum += a.sum*expf(a.high-b.high);
        return b;
    }
    a.sum += b.sum*expf(b.high-a.high);
    return a;
}

} // namespace deep_gemm::omok
#undef DG_CHOICE_FN
