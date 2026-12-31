#pragma once

#include <deep_gemm/mega_full_index_paged.hpp>
#include <deep_gemm/mega_compressor.hpp>

namespace deep_gemm::index_prolog {

// The full input owns all KV writes. Only the compact Q/W projection and
// paged MQA use the retained rows. Specialize by algorithm, not exact shape.
template <bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, uint32_t Page, uint32_t Mode,
          bool Split512, uint32_t CandidateBlock>
__global__ __mix__(1, 2) void mega_full_index_prefill_c1_yoco(DecodeC2Args) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    static_assert(Mode <= 2 && CandidateBlock != 0);
    asc_init();
    const auto& a = get_replicated_args<DecodeC2Args>();
    const auto& kv = a.kv;
    mega_compressor::run_c1<5120, 32, 1, 288, 64, false>(kv);

    AscendC::InitSocState();
    decode_rows_ready<9>();
    using Pos = std::conditional_t<Pos64, int64_t, int32_t>;
    using Store = qw_sparse::StoreSparseWeightsAt<176 * 1024>;
    constexpr bool overlap_k = Dr == 64;
    const auto project_qw = [&]() __aicore__ {
        ipqw::run<64, false, Store, 8, false, false, true, Split512>(
            decode_ptr<bfloat16_t>(a.x), decode_ptr<float8_e4m3_t>(a.qr), decode_ptr<float8_e4m3_t>(a.wqb),
            decode_ptr<bfloat16_t>(a.ww), decode_ptr<int16_t>(a.qr_sf), decode_ptr<int16_t>(a.wqb_sf),
            decode_ptr<float>(a.sin), decode_ptr<float>(a.cos), decode_ptr<uint8_t>(a.q),
            decode_ptr<uint8_t>(a.q_sf), decode_ptr<bfloat16_t>(a.w), a.query_rows, a.scale);
    };
    // The larger rotary table needs the original 32-row K layout, which
    // shares low UB and flags with Q. Keep Q first in that case.
    if constexpr (!overlap_k) {
        project_qw();
        asc_sync_pipe(PIPE_ALL);
    }
    index_k::run<512, NZ, Pos64, Dr, NeoX, overlap_k ? 64 : 32, true, overlap_k, overlap_k>(
        decode_ptr<bfloat16_t>(kv.out), decode_ptr<bfloat16_t>(a.wk), decode_ptr<bfloat16_t>(a.gamma),
        decode_ptr<Pos>(kv.positions), decode_ptr<float>(a.trig), decode_ptr<int32_t>(kv.slots),
        decode_ptr<uint8_t>(a.cache), nullptr, kv.out_rows, Page, a.pages, a.page_stride, 512, a.w_stride,
        a.trig_stride, a.eps_hi, a.eps_lo, block_idx, get_block_num());
    if constexpr (overlap_k) {
        // The two K tiles use upper UB and ready flags 4/5. Drain each
        // local pipe independently so Cube can start Q/W in low UB while
        // Vector finishes K. The global join still precedes paged MQA.
        asc_sync_pipe(PIPE_ALL);
        if DG_IS_AIC {
            asc_set_mmad_direction_m();
        }
        project_qw();
    }
    decode_rows_ready<10>();
    // Keep the original compact/fallback program intact. The paired JIT
    // specialization only receives rows with a complete block list.
    if (Mode == 2 || (a.max_len <= 8192 && ceil_div(a.max_len, CandidateBlock) <= a.block_topk)) {
        constexpr bool online = Mode == 2;
        auto* lengths = decode_ptr<uint32_t>(a.lengths);
        const auto make_scheduler = [&](uint32_t core) __aicore__ {
            return PagedMQALogitsScheduler<8, 512, Page, 32, true>(
                core, a.query_rows, lengths, decode_ptr<uint32_t>(a.requests), nullptr,
                decode_ptr<uint32_t>(a.table), a.table_stride, a.page_stride, a.max_len);
        };
        mqa_logits_core_impl<true, 32, 128, 512, 64, 2, 2, 4, Page, false, decltype(make_scheduler),
                             true, true, true, online, 4, false, false, 0, true, false,
                             0, false, online, !online, false, false, true>(
            {64, a.q}, {64, a.cache}, decode_ptr<int16_t>(a.q_sf),
            decode_ptr<int16_t>(a.cache + Page * 64), {32, a.w}, {512, a.tokens}, make_scheduler, 512);
        if DG_IS_AIV {
            auto* packed = reinterpret_cast<__ubuf__ int32_t*>(0);
            if constexpr (online && Split512 && Page == 64 && CandidateBlock == 8) {
                // Split512 bounds Q by 640. Each of 64 vector cores owns at most
                // ten adjacent rows, or 160 KiB at the maximum output width.
                const uint32_t lane = 2 * block_idx + asc_get_sub_block_id();
                const uint32_t first = lane * a.query_rows / 64;
                const uint32_t end = (lane + 1) * a.query_rows / 64;
                const uint32_t k = a.block_topk;
                for (uint32_t row = first; row < end; ++row) {
                    const uint32_t length = min(lengths[row], a.max_len);
                    auto* dst = packed + (row - first) * k;
                    if (!length)
                        mqa_topk::finish_row(nullptr, nullptr, dst, decode_ptr<int32_t>(a.tokens) + row * 512,
                                             0, 512);
                    mqa_topk::pack_all_blocks(dst, ceil_div(length, CandidateBlock), k);
                }
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
                const uint32_t bytes = (end - first) * k * sizeof(int32_t);
                asc_copy_ub2gm_align(decode_ptr<int32_t>(a.candidates) + first * k, packed, 1, bytes,
                                     asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
                asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
                asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
            } else {
                for (uint32_t i = 2 * block_idx + asc_get_sub_block_id(); i < a.query_rows; i += 64) {
                    const uint32_t length = min(lengths[i], a.max_len);
                    if (!length)
                        mqa_topk::finish_row(nullptr, nullptr, packed, decode_ptr<int32_t>(a.tokens) + i * 512,
                                             0, 512);
                    mqa_topk::finish_row<true>(nullptr, nullptr, packed,
                        decode_ptr<int32_t>(a.candidates) + i * a.block_topk,
                        ceil_div(length, CandidateBlock), a.block_topk);
                }
            }
        }
    } else {
        run_mqa_candidate_topk<32, Page, CandidateBlock, true, false, 0, false, 16640>(
            a.query_rows, a.max_len, a.block_topk, 32, a.table_stride, a.page_stride,
            decode_ptr<uint8_t>(a.q), decode_ptr<uint8_t>(a.cache), decode_ptr<int16_t>(a.q_sf), nullptr,
            decode_ptr<bfloat16_t>(a.w), decode_ptr<uint32_t>(a.lengths), decode_ptr<uint32_t>(a.table),
            decode_ptr<uint32_t>(a.requests), decode_ptr<int32_t>(a.tokens), decode_ptr<int32_t>(a.candidates)
#if defined(DG_V6_YOCO_SPLIT)
            , decode_ptr<uint16_t>(kv.scratch)
#endif
        );
    }
#endif
}

} // namespace deep_gemm::index_prolog
