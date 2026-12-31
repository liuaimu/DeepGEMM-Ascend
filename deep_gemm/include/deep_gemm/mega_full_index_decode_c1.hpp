#pragma once

#include <deep_gemm/mega_full_index_paged.hpp>
#include <deep_gemm/mega_compressor.hpp>

namespace deep_gemm::index_prolog {

template <bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, uint32_t Page, uint32_t Mode, uint32_t CandidateBlock = 0>
__global__ __mix__(1, 2) void mega_full_index_decode_c1(DecodeC2Args) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    asc_init();
    const auto& a = get_replicated_args<DecodeC2Args>();
    mega_compressor::run_c1<5120, 32, 1, 288, 64, false>(a.kv);
    finish_fixed_index<96, NZ, Pos64, Dr, NeoX, Rows, Page, Mode, false, false, false, CandidateBlock>(a);
#endif
}

} // namespace deep_gemm::index_prolog
