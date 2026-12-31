#pragma once
#include <deep_gemm/omok/projections.hpp>
#include <deep_gemm/omok/compressor.hpp>
#include <deep_gemm/omok/indexer.hpp>
#include <ascend_kernels/prefill/sparse/kernel_body.h>

namespace deep_gemm::omok {

// FlashMLA's host-side FastDivMod constructor computes exactly these two words.
// Keep the division independent of host code and support non-power-of-two rings.
__aicore__ inline FastDivMod divisor(uint32_t d) {
    struct Pair { uint32_t multiplier, shift; };
    uint32_t bits = 1;
    while ((1u << bits) < d) ++bits;
    return __builtin_bit_cast(FastDivMod, (Pair{uint32_t(((1ull << (31+bits)) + d-1)/d),bits-1}));
}

// FlashMLA normally exits its own kernel with all empty-buffer tokens
// returned. The following Wv/O stages reuse these IDs in the same launch.
// Consume each primed token once, including slots untouched by a short row.
template<class K>
__aicore__ inline void retire_mla_events() {
    using Cross = typename K::CrossCoreFlags;
    using Cube = typename K::CubeCoreFlags;
    using Vector = typename K::VectorCoreFlags;
    asc_sync_pipe(PIPE_ALL);
    if DG_IS_AIC {
        #pragma unroll
        for (uint32_t i = 0; i < K::NUM_L1_Q_BUFS; ++i)
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(Cube::L1_Q_EMPTY + i));
        #pragma unroll
        for (uint32_t sub = 0; sub < 2; ++sub) {
            wait_intra_block(PIPE_FIX, sub, Cross::UBUF_P_EMPTY);
            #pragma unroll
            for (uint32_t i = 0; i < K::NUM_OUTPUT_FRAG_BUFS; ++i)
                wait_intra_block(PIPE_FIX, sub, Cross::UBUF_O_FRAG_EMPTY + i);
            #pragma unroll
            for (uint32_t i = 0; i < K::NUM_OUTPUT_FRAGS; ++i)
                wait_intra_block(PIPE_FIX, sub, Cross::UBUF_O_ACCUM_EMPTY + i);
            #pragma unroll
            for (uint32_t i = 0; i < K::NUM_UB_Q_FRAG_BUFS; ++i)
                wait_intra_block(PIPE_MTE1, sub, Cross::UBUF_Q_FRAG_EMPTY + i);
        }
    } else {
        wait_intra_block(PIPE_MTE3, 0, Cross::L1_S_EMPTY);
        #pragma unroll
        for (uint32_t i = 0; i < K::NUM_L1_KV_BUFS; ++i)
            wait_intra_block(PIPE_MTE3, 0, Cross::L1_KV_BUF_EMPTY + i);
        #pragma unroll
        for (uint32_t i = 0; i < K::NUM_ROPE_COS_SIN_BUFS; ++i)
            asc_sync_wait(PIPE_V, PIPE_MTE2, event_t(Vector::ROPE_COS_SIN_BUF_EMPTY + i));
        #pragma unroll
        for (uint32_t i = 0; i < K::NUM_UB_Q_FRAG_BUFS; ++i)
            asc_sync_wait(PIPE_MTE3, PIPE_V, event_t(Vector::Q_FRAG_BUF_EMPTY + i));
    }
}

template<bool FP4, bool Norm>
__aicore__ inline void mla(Record p, Record l, uint32_t rows, I32 positions, I32 indices, int window) {
    using namespace ascend::prefill::sparse_fwd;
    constexpr ModelType extra = FP4 ? ModelType::V41_FP4 : ModelType::V41;
    using K = Kernel<Config{SparseAttnFwdMode::Decode, 64, 640, true, ModelType::V41, extra, true, Norm}>;
    typename K::Params a{};
    a.b = rows; a.s_q = 1; a.h_q = heads; a.h_kv = 1; a.d_qk = a.d_v = dim;
    a.sm_scale = 0.04419417382415922f; a.sm_scale_div_log2 = a.sm_scale * 1.4426950408889634f;
    a.num_blocks = l[Pages]; a.page_block_size = l[PageSize]; a.topk = window;
    a.model_type = ModelType::V41; a.extra_model_type = extra;
    a.q = address<bfloat16_t>(p,Q); a.kv = address<bfloat16_t>(l,Cache);
    a.indices = indices; a.attn_sink = address<float>(l,Sink); a.lse = address<float>(p,LSE);
    a.stride_q_b = heads*dim; a.stride_q_s_q = a.stride_q_h_q = dim;
    a.stride_kv_block = l[PageStride]; a.stride_kv_row = experimental::kKVCacheSlotBytes;
    a.stride_indices_b = a.stride_indices_s_q = window; a.stride_lse_b = a.stride_lse_s_q = heads;
    a.num_sm = 32; a.enable_q_norm = Norm; a.rms_norm_eps = real(p,Epsilon);
    a.token_positions = reinterpret_cast<__gm__ uint32_t*>(positions);
    a.rope_dim = 64; a.cos_sin_cache = address<float>(l,Trig);
    a.n_wv_group = 8; a.wv_group_size = 8; a.num_per_channels = 32;
    a.use_tma_aligned_col_major_sf = a.round_sf = a.use_packed_ue8m0 = true;
    a.out_fp8 = address<float8_e4m3_t>(p,Context); a.out_sf = address<uint32_t>(p,ContextSF);
    a.stride_out_sf_head_dim = (rows+15)/16*16;
    a.stride_out_sf_wv_group = 64*a.stride_out_sf_head_dim;
    a.out_sf_scratchpad = address<uint8_t>(p,ContextTemp);
    if (l[CA]) {
        a.extra_num_blocks = l[CAPages]; a.extra_page_block_size = l[CAPageSize]; a.extra_topk = 512;
        a.extra_kv = address<bfloat16_t>(l,CA); a.extra_indices = address<int32_t>(l,Indices);
        a.stride_extra_kv_block = l[CAPageStride]; a.stride_extra_kv_row = l[CABytes];
        a.stride_extra_indices_b = a.stride_extra_indices_s_q = 512;
    }
    const typename K::AuxParams aux{divisor(a.page_block_size), divisor(l[CA] ? a.extra_page_block_size : 2)};
    // FlashMLA enables scalar caching of UB reads (CTRL[49]). Gate and
    // metadata consume UB written by the vector and DMA pipes immediately.
    const uint64_t saved_ctrl = asc_get_ctrl();
    K::sparse_attn_fwd_kernel_devfunc(a, aux);
    retire_mla_events<K>();
    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(saved_ctrl);
    Barrier{}();
}

template<bool Draft, int Rows>
__aicore__ inline void attention(Record p, Record l, const Io& io, BF x, BF y) {
    auto pos = Draft ? address<int32_t>(p,DraftPos) : io.positions;
    auto slots = Draft ? address<int32_t>(p,DraftSlots) : io.slot_mapping_store_swa;
    BF down = address<bfloat16_t>(p,Down), qa = address<bfloat16_t>(p,QA);
    const uint32_t channels = l[SeparateKV] ? rank_q : rank_q+dim;
    linear<hidden>(p, x, l,WQA, down,Rows,channels);
    norm(p,down,address<bfloat16_t>(l,QNorm),qa,Rows,channels,rank_q);
    BF shared = address<bfloat16_t>(p,Shared);
    if (l[SeparateKV]) {
        linear<hidden>(p,shared,l,WKVS,down,Rows,dim);
        store_keys(p,l,down,dim,Rows,pos,slots);
    } else {
        store_keys(p,l,down+rank_q,channels,Rows,pos,slots);
    }
    if constexpr (!Draft) {
        if (l[Compressor]) {
            auto kv = compressor::run(address<uint64_t>(l,Compressor),l[UseShared] ? shared : x,
                                      io,address<uint8_t>(l,PreRope),Rows,Barrier{});
            (void)kv; // The same arena remains live for layer_index_k_map consumers.
        }
    }
    linear<rank_q>(p,qa,l,WQB,address<bfloat16_t>(p,Q),Rows,heads*dim);
    if constexpr (!Draft) {
        if (l[Indexer]) {
            indexer::run(address<uint64_t>(l,Indexer),x,address<float8_e4m3_t>(p,Quant),address<int16_t>(p,SF),
                         address<bfloat16_t>(l,SourceKV),io,address<int32_t>(l,Indices),
                         address<uint8_t>(p,IndexWork),Rows,Barrier{});
        }
    }
    I32 idx = address<int32_t>(p,Draft ? DraftIndices : WindowSlots);
    int n = Draft ? (p[Window]+steps+63)/64*64 : p[Window];
    if (l[CABytes] == 288) {
        if (l[QBNorm]) mla<true,true>(p,l,Rows,pos,idx,n);
        else mla<true,false>(p,l,Rows,pos,idx,n);
    } else {
        if (l[QBNorm]) mla<false,true>(p,l,Rows,pos,idx,n);
        else mla<false,false>(p,l,Rows,pos,idx,n);
    }
    output_projection<Rows>(p,l,y);
}

} // namespace deep_gemm::omok
