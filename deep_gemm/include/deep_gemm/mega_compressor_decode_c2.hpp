#pragma once

#include <deep_gemm/mega_compressor_common.hpp>
#include <deep_gemm/simd/mega_compressor_short.hpp>
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include <deep_gemm/simd/mega_compressor_group_decode.hpp>
#include <deep_gemm/simd/mega_compressor_decode_b16.hpp>
#include <deep_gemm/mega_compressor_project_b16.hpp>
#endif

namespace deep_gemm::mega_compressor {

template <uint32_t Hidden, uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool IndexBF16 = false>
__global__ __mix__(1, 2) void mega_compressor_impl_decode_c2(LaunchArgs) {
    asc_init();
    const auto& launch_args = get_replicated_args<LaunchArgs>();
    const auto& a = launch_args.kv;
    static_assert(Ratio == 2);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    constexpr bool kSingleB16 = Hidden == 5120 && Cores == 32 && Ratio == 2 && RotaryDim == 64 &&
                                !Neox && (RecordBytes == 288 || RecordBytes == 528);
    const bool single_b16 = kSingleB16 && a.batch == 16 && a.tokens == 16 && !a.cu && !a.cu_out &&
                            a.state && a.wgate;
#endif
    if DG_IS_AIC {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (kSingleB16 && a.batch == 16 && a.tokens == 96 && !a.cu && !a.cu_out &&
            a.state && a.wgate && a.ring_size > 6)
            project_b16(a);
        else if (single_b16)
            project<Hidden, Cores, 16, 32, 256, 1024>(a);
        else
#endif
            project_generic<Hidden, Cores>(a);
        publish_projection();
    } else {
        const uint32_t sub = asc_get_sub_block_id();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (single_b16) {
            if (2 * asc_get_block_idx() + sub < a.batch)
                run_single_token<RecordBytes, RotaryDim, Neox>(a, sub, Cores * 2);
            else
                // Each idle vector must consume its Cube publication too.
                wait_intra_block(PIPE_MTE2, sub, 0);
            return;
        }
        if constexpr (Hidden == 5120 && RecordBytes == 528 && RotaryDim == 64 && !Neox) {
            if (a.batch == a.tokens && !a.cu && !a.cu_out && a.batch > Cores * 2 && a.batch <= Cores * 4) {
                run_single_token<RecordBytes, RotaryDim, Neox>(a, sub, Cores * 2);
                return;
            }
        }
        const uint32_t groups = decode_groups_per_request(a, Cores * 2);
        if constexpr (Hidden == 5120 && Cores == 32 && RotaryDim == 64 && !Neox &&
                      (RecordBytes == 288 || RecordBytes == 528)) {
            if (a.batch == 16 && a.tokens == 96 && groups == 3 && !a.cu && !a.cu_out &&
                a.state && a.wgate && a.ring_size > 6) {
                run_decode_b16_groups<RecordBytes, RotaryDim, Neox>(a, sub);
                return;
            }
        }
        if (groups) {
            run_decode_groups<RecordBytes, RotaryDim, Neox>(a, groups, sub);
            return;
        }
#endif
        consume_projection<Cores, Ratio, RecordBytes, RotaryDim, Neox>(a);
    }
}

} // namespace deep_gemm::mega_compressor
