#pragma once

#define DG_G6_DENSE 1
#define DG_G7_MIRROR 1
#include <deep_gemm/layout/mega_full_index_dense_c2.hpp>
#include <deep_gemm/dense_history.hpp>
#include <deep_gemm/mega_full_index_paged.hpp>
#include <deep_gemm/mega_compressor_prefill_c2.hpp>

namespace deep_gemm::index_prolog {

template <bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, uint32_t Page, uint32_t Mode,
          bool PreferLowerIndex = false>
__global__ __mix__(1, 2) void mega_full_index_prefill_c2_dense(DenseC2Args) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    asc_init();
    static_assert(Mode == 2 && Page == 64 && Dr == 64 && PreferLowerIndex);
    const auto& a = get_replicated_args<DenseC2Args>().base;
    const mega_compressor::LaunchArgs args{a.kv, 0, 0};
    if DG_IS_AIV {
        gather_shared<2>(get_replicated_args<DenseC2Args>());
        asc_sync_pipe(PIPE_ALL);
    }
    bool released = false;
    mega_compressor::run_prefill_kv<5120, 32, 2, 288, 64, false, false>(args, (Mode == 1 || Mode == 2) && Dr == 64 && Page == 64 ? &released : nullptr);
    finish_fixed_index<4096, NZ, Pos64, Dr, NeoX, Rows, Page, Mode, true, false, true, 0, PreferLowerIndex>(a, released);
#endif
}

} // namespace deep_gemm::index_prolog
