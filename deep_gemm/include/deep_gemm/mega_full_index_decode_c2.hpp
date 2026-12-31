#pragma once

#include <deep_gemm/mega_full_index_paged.hpp>
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include <deep_gemm/simd/mega_compressor_short.hpp>
#include <deep_gemm/simd/mega_compressor_group_decode.hpp>
#include <deep_gemm/simd/mega_compressor_decode_b16.hpp>
#include <deep_gemm/mega_compressor_project_b16.hpp>
#endif

namespace deep_gemm::index_prolog {

template <bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, uint32_t Page, uint32_t Mode>
__global__ __mix__(1, 2) void mega_full_index_decode_c2(DecodeC2Args) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    static_assert(Rows > 0 && Rows <= 8);
    asc_init();
    const auto& a = get_replicated_args<DecodeC2Args>();
    const auto& kv = a.kv;
    // Same fixed NextN projection and 48 window + 16 zero-fill teams as Decode C2.
    if DG_IS_AIC {
        mega_compressor::project_b16(kv);
        mega_compressor::publish_projection();
    } else {
        mega_compressor::run_decode_b16_groups<288, 64, false>(kv, asc_get_sub_block_id());
    }

    using Pos = std::conditional_t<Pos64, int64_t, int32_t>;
    AscendC::InitSocState();
    // Q/W reads only the original activations. Let its DMA and MAD pipes
    // run during the compression epilogue, but gate FIX before it can reuse
    // low UB and flag 0. K must wait before the first pre-RoPE GM load.
    if DG_IS_AIC {
        if (Mode != 4 && block_idx < a.k_begin) {
            wait_intra_block(PIPE_FIX, 0, 9);
            wait_intra_block(PIPE_FIX, 1, 9);
        } else {
            decode_rows_ready<9>();
        }
    } else {
        decode_rows_ready<9>();
    }
    if constexpr (Mode == 4) {
        // All positions qualify. K stores are still observable by subsequent layers.
        index_k::run<512, NZ, Pos64, Dr, NeoX, Rows, true>(
            decode_ptr<bfloat16_t>(kv.out), decode_ptr<bfloat16_t>(a.wk), decode_ptr<bfloat16_t>(a.gamma),
            decode_ptr<Pos>(kv.positions), decode_ptr<float>(a.trig), decode_ptr<int32_t>(kv.slots),
            decode_ptr<uint8_t>(a.cache), nullptr, 96, Page, a.pages, a.page_stride, 512, a.w_stride,
            a.trig_stride, a.eps_hi, a.eps_lo, block_idx, get_block_num());
    } else {
        // T=96 assigns W-only cores. The 4 KiB W conversion tile fits above
        // the Q pair output without the generic prologue's 241 KiB offset.
        using Store = qw_sparse::StoreSparseWeightsAt<176 * 1024>;
        run_prolog<512, NZ, Pos64, Dr, NeoX, Rows, Store>(
            decode_ptr<bfloat16_t>(a.x), decode_ptr<float8_e4m3_t>(a.qr), decode_ptr<float8_e4m3_t>(a.wqb),
            decode_ptr<bfloat16_t>(a.ww), decode_ptr<int16_t>(a.qr_sf), decode_ptr<int16_t>(a.wqb_sf),
            decode_ptr<float>(a.sin), decode_ptr<float>(a.cos), decode_ptr<uint8_t>(a.q),
            decode_ptr<uint8_t>(a.q_sf), decode_ptr<bfloat16_t>(a.w), decode_ptr<bfloat16_t>(kv.out),
            decode_ptr<bfloat16_t>(a.wk), decode_ptr<bfloat16_t>(a.gamma), decode_ptr<Pos>(kv.positions),
            decode_ptr<float>(a.trig), decode_ptr<int32_t>(kv.slots), decode_ptr<uint8_t>(a.cache),
            nullptr, 96, 96, a.k_begin, a.scale, Page, a.pages, a.page_stride, 512, a.w_stride, a.trig_stride,
            a.eps_hi, a.eps_lo);
    }
    if constexpr (Page == 64 && Mode == 2) {
        if (a.max_len <= 65536) {
            // Probe the same immutable metadata as the upcoming MQA scheduler.
            const auto touch = [&](uint32_t row) __aicore__ {
                const auto line = (a.lengths + row * sizeof(uint32_t)) & ~uintptr_t{63};
                asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(line), 0);
            };
            touch(64);
        }
    }
    decode_rows_ready<10>();
    decode_select<Page, Mode, /*DecodeC2=*/true>(a);
#endif
}

} // namespace deep_gemm::index_prolog
