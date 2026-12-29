// c++ -std=c++20 -I deep_gemm/include -c tests/omok/test_components.cpp
#include <deep_gemm/omok/moe/layout.hpp>
#include <deep_gemm/omok/paged_slots.hpp>

using namespace deep_gemm::omok;

constexpr bool shapes() {
    for (int b = 1; b <= 64; ++b) {
        if (!moe::Plan<false>::supports(6*b) || !moe::Plan<true>::supports(5*b))
            return false;
    }
    return !moe::Plan<false>::supports(95) && !moe::Plan<true>::supports(96)
        && !moe::Plan<false>::supports(0) && !moe::Plan<true>::supports(4095);
}

constexpr bool slots() {
    using paged_mqa::physical_slot;
    // Request 1 starts at query 6, not at query 1.
    constexpr int32_t table[7][3] = {{0}, {1}, {2}, {3}, {4}, {5}, {7, 4, 2}};
    constexpr int32_t candidates[] = {15, 16, 32};
    const auto compact = [&](int i) {
        return physical_slot(i, 259, 19, candidates, table[6], 3, 8, 128);
    };
    return compact(7) == 7*128+127 && compact(8) == 4*128 && compact(18) == 2*128+2
        && compact(-1) == -1 && compact(19) == -1 && compact(INT32_MAX) == -1
        && physical_slot(128, 129, 0, nullptr, table[6], 3, 8, 64) == 2*64
        && physical_slot(128, 128, 0, nullptr, table[6], 3, 8, 64) == -1
        && physical_slot(128, 129, 0, nullptr, table[6], 2, 8, 64) == -1
        && physical_slot(0, 1, 0, nullptr, table[6], 3, 7, 64) == -1
        && physical_slot(0, 0, 0, nullptr, nullptr, 0, 0, 128) == -1;
}
static_assert(shapes() && slots());
static_assert(moe::Plan<false>::ws.num_aligned_bytes >= moe::Plan<true>::ws.num_aligned_bytes);
