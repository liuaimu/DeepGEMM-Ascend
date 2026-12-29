#pragma once

#include <deep_gemm/common.hpp>
#ifdef DG_DEVICE_CODE
#include <deep_gemm/ascend.hpp>
#endif

namespace deep_gemm::omok::engram {

struct Lookup {
    uint32_t owner;
    uint64_t entry;
};

// Column groups correspond to n-gram lengths 2, 3, ..., G. Offsets are
// per-layer global rows. Prefix is measured in local rows of earlier layers.
__aicore__ inline Lookup lookup(__gm__ uint32_t* ids, __gm__ const uint64_t* multipliers,
                                uint32_t col, uint32_t heads, uint32_t prime, uint32_t offset,
                                uint32_t local, uint64_t prefix) {
    uint64_t hash = 0;
    for (uint32_t j = 0; j < 2 + col / heads; ++j) {
#ifdef DG_DEVICE_CODE
        // Input IDs can be renewed in-place between consecutive launches.
        const uint32_t token = asc_load_dev(ids + j);
#else
        const uint32_t token = ids[j];
#endif
        hash ^= static_cast<uint64_t>(token) * multipliers[j];
    }
    const uint32_t index = hash % prime + offset;
    return {index / local, prefix + index % local};
}

} // namespace deep_gemm::omok::engram
