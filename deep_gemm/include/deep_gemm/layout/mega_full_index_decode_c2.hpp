#pragma once

#include <deep_gemm/layout/mega_compressor.hpp>

namespace deep_gemm::index_prolog {

// One replicated record per argument slice. K consumes kv.out and uses the
// same compressed positions and slot mapping as the main cache.
struct DecodeC2Args {
    mega_compressor::Args kv;
    uintptr_t x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q, q_sf, w;
    uintptr_t wk, gamma, trig, cache, lengths, table, requests, tokens;
    uint64_t pages, page_stride, w_stride, trig_stride;
    uint32_t k_begin, table_stride, max_len;
    float scale, eps_hi, eps_lo;
    uintptr_t candidates;
    uint32_t block_topk;
    uint32_t query_rows;  // YOCO uses kv.out_rows for K, query_rows for Q/W and selection.
};
static_assert(sizeof(DecodeC2Args) <= 512);

} // namespace deep_gemm::index_prolog
