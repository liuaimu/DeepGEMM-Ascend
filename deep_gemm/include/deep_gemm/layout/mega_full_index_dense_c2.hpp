#pragma once

#include <deep_gemm/layout/mega_full_index_decode_c2.hpp>

namespace deep_gemm::index_prolog {

// Separate argument record and JIT entry. The paged operator keeps its ABI.
#if defined(DG_MFI_RAW_C2_POSITIONS)
inline constexpr uint32_t kDensePositionShift = 1;
#else
inline constexpr uint32_t kDensePositionShift = 0;
#endif

struct DenseC2Args {
    DecodeC2Args base;
    uintptr_t dense_k, dense_sf;
    uint32_t capacity;
};
static_assert(sizeof(DenseC2Args) <= 512);

// Persistent, request-major mirror for C1 and NextN C2.
struct LinearIndexArgs {
    DecodeC2Args base;
    uintptr_t dense_k, dense_sf, starts, slots;
    uint32_t capacity;
};
static_assert(sizeof(LinearIndexArgs) <= 512);

} // namespace deep_gemm::index_prolog
