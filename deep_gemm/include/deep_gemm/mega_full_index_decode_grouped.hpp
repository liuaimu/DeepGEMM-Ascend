#pragma once

#include <deep_gemm/mega_full_index_paged.hpp>
#include <deep_gemm/mega_compressor.hpp>

namespace deep_gemm::index_prolog {

// Distinct JIT entry: the B16x6 projection and its scheduling shortcuts assume
// exactly 96 rows. Here the projection, K store and MQA share the physical T.
template <bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows,
          uint32_t Page, uint32_t Mode, uint32_t CandidateBlock = 0>
__global__ __mix__(1, 2) void mega_full_index_decode_grouped(DecodeC2Args) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    constexpr uint32_t T = DG_MFI_DECODE_ROWS;
    static_assert(T >= 32 && T <= 384 && T % 4 == 0);
    static_assert(Rows > 0 && (Rows <= 8 || Rows == 32));
    asc_init();
    const auto& a = get_replicated_args<DecodeC2Args>();
#if DG_MFI_GROUP_C2
    static_assert(CandidateBlock == 0);
    if DG_IS_AIC {
        mega_compressor::project_generic<5120, 32>(a.kv);
        mega_compressor::publish_projection();
    } else {
        mega_compressor::consume_projection<32, 2, 288, 64, false>(a.kv);
    }
#else
    mega_compressor::run_c1<5120, 32, 1, 288, 64, false>(a.kv);
#endif
    finish_fixed_index<T, NZ, Pos64, Dr, NeoX, Rows, Page, Mode, false, false, false, CandidateBlock>(a);
#endif
}

} // namespace deep_gemm::index_prolog
