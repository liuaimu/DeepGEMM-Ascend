#pragma once

#include <deep_gemm/mega_full_index_paged.hpp>
#include <deep_gemm/mega_compressor_prefill_c2.hpp>

namespace deep_gemm::index_prolog {

template <bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, uint32_t Page, uint32_t Mode,
          bool PreferLowerIndex = false>
__global__ __mix__(1, 2) void mega_full_index_prefill_c2(DecodeC2Args) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    asc_init();
    const auto& a = get_replicated_args<DecodeC2Args>();
    const mega_compressor::LaunchArgs args{a.kv, 0, 0};
    bool released = false;
    mega_compressor::run_prefill_kv<5120, 32, 2, 288, 64, false, false>(args, (Mode == 1 || Mode == 2) && Dr == 64 && Page == 64 ? &released : nullptr);
    finish_fixed_index<4096, NZ, Pos64, Dr, NeoX, Rows, Page, Mode, true, false, true, 0, PreferLowerIndex>(a, released);
#endif
}

} // namespace deep_gemm::index_prolog
