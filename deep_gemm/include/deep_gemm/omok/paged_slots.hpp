#pragma once
#include <deep_gemm/common.hpp>
#ifdef DG_DEVICE_CODE
#include <simt_api/device_functions.h>
#endif

namespace deep_gemm::omok::paged_mqa {

#ifdef DG_DEVICE_CODE
__simt_callee__ __aicore__ inline int32_t slot_value(__gm__ const int32_t* p) {
    return asc_ldcg(const_cast<__gm__ int32_t*>(p));
}
#else
constexpr int32_t slot_value(const int32_t* p) { return *p; }
#endif

// Both the page table and candidates are already sliced to this query.
// Candidate rows are sorted block IDs, with the final block possibly partial.
#ifdef DG_DEVICE_CODE
__simt_callee__ __aicore__ inline
#else
constexpr
#endif
int32_t physical_slot(int32_t selected, int32_t length, uint32_t compact_length,
                      __gm__ const int32_t* blocks, __gm__ const int32_t* table,
                      uint32_t cols, uint32_t pages, uint32_t page) {
    if (selected < 0 || length <= 0)
        return -1;
    uint32_t token = static_cast<uint32_t>(selected);
    if (blocks != nullptr) {
        if (token >= compact_length || token >= 16384u)
            return -1;
        const int32_t block = slot_value(blocks + token / 8);
        if (block < 0 || block > (length - 1) / 8)
            return -1;
        token = static_cast<uint32_t>(block) * 8 + token % 8;
    }
    if (token >= static_cast<uint32_t>(length) || token / page >= cols)
        return -1;
    const uint32_t physical = static_cast<uint32_t>(slot_value(table + token / page));
    if (physical >= pages)
        return -1;
    return static_cast<int32_t>(physical * page + token % page);
}

} // namespace deep_gemm::omok::paged_mqa
