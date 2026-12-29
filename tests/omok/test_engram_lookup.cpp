// c++ -std=c++20 -I deep_gemm/include tests/omok/test_engram_lookup.cpp && ./a.out
#include <cassert>
#include <deep_gemm/omok/engram_lookup.hpp>

using deep_gemm::omok::engram::lookup;

int main() {
    uint32_t ids[] = {12004, 17, 991, 71324};
    const uint64_t salts[] = {1491428645161ull, 633294755441ull, 300927951119ull, 3028949013017ull};
    // Independently evaluated full-width XOR products modulo 101.
    const uint32_t remainder[] = {40, 36, 44};
    for (uint32_t col = 0; col < 24; ++col) {
        const auto hit = lookup(ids, salts, col, 8, 101, col * 101, 303, 48000800);
        const auto global_row = col * 101 + remainder[col / 8];
        assert(hit.owner == global_row / 303);
        assert(hit.entry == 48000800 + global_row % 303);
    }

    // Every shard boundary and a changed row in the same storage.
    ids[0] = ids[1] = 0;
    for (uint32_t rank = 0; rank < 8; ++rank) {
        for (uint32_t row : {0u, 302u}) {
            auto hit = lookup(ids, salts, 0, 8, 101, rank * 303 + row, 303, 0);
            assert(hit.owner == rank && hit.entry == row);
        }
    }
}
