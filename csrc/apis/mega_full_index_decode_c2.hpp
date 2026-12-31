#pragma once

#include "index_prolog_selection.hpp"
#include "../jit_kernels/mega_full_index_decode_c2.hpp"

namespace deep_gemm::index_prolog {

static std::pair<torch::Tensor, torch::Tensor> paged_topk_impl(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& latent, const torch::Tensor& wk,
    const torch::Tensor& norm_weight, const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& slots, const torch::Tensor& index_k_cache, float softmax_scale, double eps, bool is_neox,
    const torch::Tensor& context_lens, const torch::Tensor& block_table, uint32_t max_context_len,
    const torch::Tensor& indices, uint32_t topk, const std::optional<torch::Tensor>& schedule_meta,
    bool use_ascend_kv_layout, bool sorted_index,
    const std::optional<torch::Tensor>& candidate_blocks, uint32_t candidate_block_size,
    const mega_compressor::Prepared* compressor, uint32_t fixed_ratio = 0, bool prefer_lower_index = false,
    const torch::Tensor* dense_k = nullptr, const torch::Tensor* dense_sf = nullptr, bool nonpaged_mqa = false,
    const LinearCache& linear = std::nullopt, bool raw_positions = false) {
    if (linear) {
        DJ_HOST_ASSERT(compressor && !dense_k && fixed_ratio <= 1);
        const auto& [keys, sf, starts, destinations] = *linear;
        for (const auto& v : *linear) {
            DJ_HOST_ASSERT(v.device() == qr.device() && v.is_contiguous());
            for (const auto* src : {&index_k_cache, &block_table, &context_lens, &indices, &slots,
                                    &positions, &x, &qr, &latent, &wk, &wqb, &ww, &norm_weight,
                                    &cos_sin_cache, &descale_qr, &descale_wqb, &rope_sin, &rope_cos}) {
                // DeepInfer uses one request-major offset vector for both read-only
                // inputs. No other overlap (including shifted views) is permitted.
                if (&v != &starts || src != &indices || !starts.is_same(indices))
                    DJ_HOST_ASSERT(!v.is_alias_of(*src));
            }
            DJ_HOST_ASSERT(!candidate_blocks || !v.is_alias_of(*candidate_blocks));
            for (const auto& other : *linear)
                DJ_HOST_ASSERT(&other == &v || !v.is_alias_of(other));
        }
        DJ_HOST_ASSERT(keys.dim() == 2 && keys.size(1) == 64 && keys.scalar_type() == torch::kInt8);
        DJ_HOST_ASSERT(keys.size(0) >= max_context_len && keys.size(0) <= INT32_MAX);
        DJ_HOST_ASSERT(sf.sizes() == at::IntArrayRef({keys.size(0), 2}) && sf.scalar_type() == torch::kInt16);
        DJ_HOST_ASSERT(starts.dim() == 1 && starts.numel() == qr.size(0) && starts.scalar_type() == torch::kInt);
        DJ_HOST_ASSERT(destinations.dim() == 1 && destinations.numel() == latent.size(0) &&
                       destinations.scalar_type() == torch::kInt);
    }
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1);
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    DJ_HOST_ASSERT(runtime->get_npu_arch() == 3510, "requires Ascend 950");
    const bool nz = validate_inputs(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                    latent, wk, norm_weight, positions, cos_sin_cache, slots,
                                    index_k_cache, softmax_scale, eps);
    DJ_HOST_ASSERT(!use_ascend_kv_layout && sorted_index, "index_prolog writes logical DATA | SF pages");
    DJ_HOST_ASSERT(topk > 0 && topk <= 4096 && max_context_len <= INT32_MAX);
    DJ_HOST_ASSERT(qr.dim() == 2 && qr.size(0) > 0 && qr.size(0) <= 262144);
    const uint32_t t = qr.size(0), s = latent.size(0), h = latent.size(1);
    const int blocks = runtime->get_num_sms();
    const auto schedule = plan(t, s, h, blocks, runtime->get_npu_arch());
    DJ_HOST_ASSERT(index_k_cache.size(0) > 0 && (index_k_cache.size(1) == 64 || index_k_cache.size(1) == 128));
    const uint32_t page = index_k_cache.size(1);
    DJ_HOST_ASSERT(index_k_cache.storage_offset() % 4 == 0 && index_k_cache.stride(0) % 4 == 0);
    const auto check_table = [&](const torch::Tensor& v) {
        DJ_HOST_ASSERT(v.device() == device && v.scalar_type() == torch::kInt && !v.is_alias_of(index_k_cache));
        if (!meta)
            DJ_HOST_ASSERT(at_npu::native::get_npu_format(v) == ACL_FORMAT_ND);
    };
    check_table(context_lens);
    check_table(block_table);
    check_table(indices);
    DJ_HOST_ASSERT(context_lens.sizes() == at::IntArrayRef({t, 1}) && context_lens.is_contiguous());
    DJ_HOST_ASSERT(indices.sizes() == at::IntArrayRef({t}) && indices.is_contiguous());
    DJ_HOST_ASSERT(block_table.dim() == 2 && block_table.size(0) == t && block_table.stride(1) == 1 &&
                   block_table.stride(0) <= UINT32_MAX && block_table.size(1) >= (max_context_len + page - 1) / page);
    // Whole-row selection partitions T directly. Accept the existing API's metadata for interoperability.
    if (schedule_meta) {
        check_table(*schedule_meta);
        DJ_HOST_ASSERT(schedule_meta->sizes() == at::IntArrayRef({blocks + 1, 2}) && schedule_meta->is_contiguous());
    }
    const auto mode = paged_select_mode(32, topk, max_context_len);
    const bool project_q = mode != 4 || candidate_blocks.has_value();
    const auto a = ipqw::prepare(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                 std::nullopt, std::nullopt, std::nullopt,
                                 /*sparse_format=*/true, /*materialize=*/project_q);
    const auto block_topk = check_candidate_output(candidate_blocks, a.q_result, 32, 128,
                                                                  max_context_len, topk, candidate_block_size);
    if (candidate_blocks) {
        check_table(*candidate_blocks);
        for (const auto* v : {&x, &qr, &wqb, &ww, &descale_qr, &descale_wqb, &rope_sin, &rope_cos,
                              &latent, &wk, &norm_weight, &positions, &cos_sin_cache, &slots,
                              &context_lens, &block_table, &indices})
            DJ_HOST_ASSERT(!candidate_blocks->is_alias_of(*v));
        DJ_HOST_ASSERT(!schedule_meta || !candidate_blocks->is_alias_of(*schedule_meta));
    }
    const uint32_t stride = align(topk, 8u);
    auto tokens = torch::empty_strided({t, topk}, {stride, 1}, qr.options().dtype(torch::kInt));
    DJ_HOST_ASSERT(compressor);
    {
        DJ_HOST_ASSERT(h == 512 && topk == 512 && blocks == 32);
        if (candidate_blocks) {
            DJ_HOST_ASSERT(fixed_ratio == 1 && max_context_len <= 16640u * candidate_block_size);
        }
        DJ_HOST_ASSERT((fixed_ratio == 1 && candidate_blocks && s == 4096 && t < s) ||
                       (s == t && t <= 384 && schedule.rows && (schedule.rows <= 8 || schedule.rows == 32)) ||
                       (t == 4096 && fixed_ratio && s * fixed_ratio == t));
        launch_decode_c2(*compressor, a, wqb, ww, wk, norm_weight, cos_sin_cache, index_k_cache,
                         context_lens, block_table, indices, tokens, schedule, nz, is_neox, page, block_topk ? 0u : mode,
                         softmax_scale, eps, max_context_len, fixed_ratio, t, candidate_blocks, candidate_block_size,
                         block_topk, prefer_lower_index, dense_k, dense_sf, nonpaged_mqa, linear, raw_positions);
        return {tokens, index_k_cache};
    }
}

// DeepInfer allocates disjoint Index K and main KV slices within each physical
// block. With equal byte pitches, checking one period proves all pages disjoint.
static bool separate_cache_pages(const torch::Tensor& main, const torch::Tensor& index) {
    if (!main.is_alias_of(index))
        return true;
    if (main.scalar_type() != torch::kByte || index.scalar_type() != torch::kByte ||
        main.dim() != 4 || index.dim() != 4 || main.size(1) != index.size(1) ||
        (main.size(1) != 64 && main.size(1) != 128) ||
        main.stride(0) != index.stride(0) || main.stride(0) <= 0)
        return false;
    const int64_t pitch = main.stride(0);
    const auto offset = (main.storage_offset() - index.storage_offset()) % pitch;
    const auto gap = offset < 0 ? offset + pitch : offset;
    return gap >= 68 * index.size(1) && pitch - gap >= 288 * main.size(1);
}

static std::pair<torch::Tensor, torch::Tensor> decode_c2(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache, const torch::Tensor& slots,
    const torch::Tensor& index_k_cache, const torch::Tensor& wkv, const torch::Tensor& wgate,
    const torch::Tensor& state_cache, const torch::Tensor& cmp_norm_weight, const torch::Tensor& start_pos,
    const torch::Tensor& cmp_cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const torch::Tensor& state_block_table, const torch::Tensor& valid_token_mask, float norm_eps,
    float softmax_scale, double eps, bool is_neox, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, uint32_t max_context_len, const torch::Tensor& indices,
    uint32_t topk, const std::optional<torch::Tensor>& schedule_meta, const LinearCache& linear,
    uint32_t decode_width) {
    DJ_HOST_ASSERT(x.dim() == 2 && x.size(1) == 5120 && x.is_contiguous() &&
                   qr.dim() == 2 && qr.size(0) == x.size(0) && topk == 512);
    const auto t = x.size(0);
    const bool general = t != 96 || decode_width != 6;
    DJ_HOST_ASSERT(decode_width == 4 || decode_width == 6);
    DJ_HOST_ASSERT(!general || (!linear && t >= 32 && t <= 384 && t % 4 == 0));
    DJ_HOST_ASSERT(cmp_kv_cache.dim() == 4 && cmp_kv_cache.size(3) == 288 &&
                   index_k_cache.dim() == 4 && cmp_kv_cache.size(1) == index_k_cache.size(1) &&
                   cmp_kv_cache.size(0) == index_k_cache.size(0),
                   "main and index cache must share physical slot numbering");
    // Mutable buffers are live across both stages. Reject storage aliases
    // before either stage can change state.
    DJ_HOST_ASSERT(!state_cache.is_alias_of(cmp_kv_cache) && !state_cache.is_alias_of(index_k_cache) &&
                   separate_cache_pages(cmp_kv_cache, index_k_cache));
    for (const auto* dst : {&state_cache, &cmp_kv_cache, &index_k_cache}) {
        for (const auto* src : {&x, &qr, &wqb, &ww,
                                &descale_qr, &descale_wqb, &rope_sin, &rope_cos, &wk, &norm_weight,
                                &positions, &cos_sin_cache, &slots, &wkv, &wgate, &cmp_norm_weight,
                                &start_pos, &cmp_cos_sin_cache, &state_block_table, &valid_token_mask,
                                &context_lens, &block_table, &indices})
            DJ_HOST_ASSERT(!dst->is_alias_of(*src), "distinct mutable cache storage required");
        DJ_HOST_ASSERT(!schedule_meta || !dst->is_alias_of(*schedule_meta));
    }
    const auto cmp = mega_compressor::prepare(
        general ? x.view({t, 1, 5120}) : x.view({16, 6, 5120}), wkv, wgate, state_cache, cmp_norm_weight, start_pos, positions,
        slots, cmp_cos_sin_cache, cmp_kv_cache, state_block_table, std::nullopt, valid_token_mask,
        std::nullopt, 2, norm_eps, false, std::nullopt, std::nullopt, false, false, true, false, general);
    const auto result = paged_topk_impl(
        x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, cmp.output, wk, norm_weight,
        positions, cos_sin_cache, slots, index_k_cache, softmax_scale, eps, is_neox, context_lens,
        block_table, max_context_len, indices, topk, schedule_meta, false, true, std::nullopt, 0, &cmp, 0, false, nullptr, nullptr, false, linear);
    return {result.first, cmp.output};
}

template <bool Prefill, uint32_t Ratio>
static std::pair<torch::Tensor, torch::Tensor> full_index_fixed_impl(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache, const torch::Tensor& slots,
    const torch::Tensor& index_k_cache, const torch::Tensor& wkv, const std::optional<torch::Tensor>& wgate,
    const std::optional<torch::Tensor>& state_cache, const torch::Tensor& cmp_norm_weight, const std::optional<torch::Tensor>& start_pos,
    const torch::Tensor& cmp_cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const std::optional<torch::Tensor>& state_block_table, const std::optional<torch::Tensor>& cu_seqlens, const std::optional<torch::Tensor>& cu_compressed_seqlens, float norm_eps,
    float softmax_scale, double eps, bool is_neox, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, uint32_t max_context_len, const torch::Tensor& indices,
    uint32_t topk, const std::optional<torch::Tensor>& schedule_meta,
    const std::optional<torch::Tensor>& kv_hidden, const std::optional<torch::Tensor>& candidate_blocks,
    uint32_t candidate_block_size, bool prefer_lower_index,
    const torch::Tensor* dense_k, const torch::Tensor* dense_sf, bool nonpaged_mqa = false,
    const LinearCache& linear = std::nullopt, bool raw_positions = false) {
    DJ_HOST_ASSERT(!prefer_lower_index || (Prefill && Ratio == 2));
    DJ_HOST_ASSERT(Ratio == 1 || (!kv_hidden && !candidate_blocks && !candidate_block_size));
    const auto& source = kv_hidden ? *kv_hidden : x;
    DJ_HOST_ASSERT(source.device() == x.device() &&
                   source.scalar_type() == x.scalar_type() && source.is_contiguous());
    DJ_HOST_ASSERT(x.dim() == 2);
    const auto t = Prefill ? 4096 : x.size(0);
    DJ_HOST_ASSERT(Prefill || t == 96 || (!linear && t >= 32 && t <= 384 && t % 4 == 0));
    const auto rows = t / Ratio;
    static_assert(Prefill || Ratio == 1);
    // YOCO retains the complete KV chunk but only the suffix queries per request.
    // The input to Q/W is already compact. Never infer the phase from its length.
    DJ_HOST_ASSERT(source.sizes() == at::IntArrayRef({t, 5120}));
    DJ_HOST_ASSERT(x.dim() == 2 && x.size(1) == 5120);
    const auto queries = x.size(0);
    DJ_HOST_ASSERT(queries == t || (Prefill && Ratio == 1 && kv_hidden && candidate_blocks &&
                                   queries > 0 && queries < t));
    DJ_HOST_ASSERT(qr.dim() == 2 && qr.size(0) == queries &&
                   positions.numel() == rows && topk == 512 && cmp_cos_sin_cache.dim() == 2 &&
                   cmp_cos_sin_cache.size(1) == 64);
    DJ_HOST_ASSERT(cmp_kv_cache.dim() == 4 && cmp_kv_cache.size(3) == 288 && index_k_cache.dim() == 4 &&
                   cmp_kv_cache.size(1) == index_k_cache.size(1) && cmp_kv_cache.size(0) == index_k_cache.size(0));
    DJ_HOST_ASSERT(bool(wgate) == (Ratio == 2) && bool(state_cache) == (Ratio == 2) &&
                   bool(state_block_table) == (Ratio == 2) && bool(cu_seqlens) == Prefill &&
                   bool(cu_compressed_seqlens) == (Ratio == 2) && bool(start_pos) == (!Prefill || Ratio == 2));
    if (Prefill)
        DJ_HOST_ASSERT(cu_seqlens->dim() == 1 && cu_seqlens->numel() >= 2 && cu_seqlens->numel() <= 17);
    const auto check_dst = [&](const torch::Tensor& dst) {
        for (const auto* src : {&x, &qr, &wqb, &ww, &descale_qr, &descale_wqb, &rope_sin, &rope_cos,
                                &source, &wk, &norm_weight, &positions, &cos_sin_cache, &slots, &wkv, &cmp_norm_weight,
                                &cmp_cos_sin_cache, &context_lens, &block_table, &indices})
            DJ_HOST_ASSERT(!dst.is_alias_of(*src));
        for (const auto* src : {&start_pos, &wgate, &state_block_table, &cu_seqlens,
                                &cu_compressed_seqlens, &schedule_meta})
            DJ_HOST_ASSERT(!*src || !dst.is_alias_of(**src));
    };
    if (candidate_blocks) {
        check_dst(*candidate_blocks);
        DJ_HOST_ASSERT(!candidate_blocks->is_alias_of(cmp_kv_cache) && !candidate_blocks->is_alias_of(index_k_cache));
    }
    check_dst(cmp_kv_cache);
    check_dst(index_k_cache);
    DJ_HOST_ASSERT(separate_cache_pages(cmp_kv_cache, index_k_cache));
    if (state_cache) {
        check_dst(*state_cache);
        DJ_HOST_ASSERT(!state_cache->is_alias_of(cmp_kv_cache) && !state_cache->is_alias_of(index_k_cache));
    }
    if (dense_k) {
        // The caller owns the complete contiguous K and scale buffers through all consumers.
        // Prevalidate request starts, emitted positions and unique destinations on the CPU.
        DJ_HOST_ASSERT(dense_sf && Prefill && Ratio == 2 && prefer_lower_index &&
                       index_k_cache.size(1) == 64 && max_context_len >= 32768u && max_context_len <= 65536u);
        DJ_HOST_ASSERT(dense_k->dim() == 2 && dense_k->size(1) == 64 && dense_k->size(0) >= max_context_len &&
                       dense_k->size(0) <= INT32_MAX && dense_k->scalar_type() == torch::kInt8);
        DJ_HOST_ASSERT(dense_sf->dim() == 2 && dense_sf->size(0) == dense_k->size(0) &&
                       dense_sf->size(1) == 2 && dense_sf->scalar_type() == torch::kInt16 &&
                       !dense_sf->is_alias_of(*dense_k));
        for (const auto* dst : {dense_k, dense_sf}) {
            check_dst(*dst);
            DJ_HOST_ASSERT(dst->device() == x.device() && dst->is_contiguous() &&
                           !dst->is_alias_of(cmp_kv_cache) && !dst->is_alias_of(index_k_cache) &&
                           !dst->is_alias_of(*state_cache));
            if (!dst->is_meta())
                DJ_HOST_ASSERT(reinterpret_cast<uintptr_t>(dst->data_ptr()) % 32 == 0 &&
                               at_npu::native::get_npu_format(*dst) == ACL_FORMAT_ND);
        }
    }
    const auto starts = Prefill && Ratio == 1 ? cu_seqlens->narrow(0, 0, cu_seqlens->numel() - 1) : *start_pos;
    const auto cmp = mega_compressor::prepare(
        Prefill ? source : source.view({t, 1, 5120}), wkv, wgate, state_cache, cmp_norm_weight, starts, positions,
        slots, cmp_cos_sin_cache, cmp_kv_cache, state_block_table, cu_seqlens, std::nullopt,
        Ratio == 1 ? cu_seqlens : cu_compressed_seqlens, Ratio, norm_eps, false, std::nullopt, std::nullopt,
        false, Ratio == 2, false, false);
    const auto result = paged_topk_impl(
        x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, cmp.output, wk, norm_weight,
        positions, cos_sin_cache, slots, index_k_cache, softmax_scale, eps, is_neox, context_lens,
        block_table, max_context_len, indices, topk, schedule_meta, false, true, candidate_blocks, candidate_block_size,
        &cmp, Ratio, prefer_lower_index, dense_k, dense_sf, nonpaged_mqa, linear, raw_positions);
    return {result.first, cmp.output};
}

template <bool Prefill, uint32_t Ratio>
static std::pair<torch::Tensor, torch::Tensor> full_index_fixed(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache, const torch::Tensor& slots,
    const torch::Tensor& index_k_cache, const torch::Tensor& wkv, const std::optional<torch::Tensor>& wgate,
    const std::optional<torch::Tensor>& state_cache, const torch::Tensor& cmp_norm_weight, const std::optional<torch::Tensor>& start_pos,
    const torch::Tensor& cmp_cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const std::optional<torch::Tensor>& state_block_table, const std::optional<torch::Tensor>& cu_seqlens, const std::optional<torch::Tensor>& cu_compressed_seqlens, float norm_eps,
    float softmax_scale, double eps, bool is_neox, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, uint32_t max_context_len, const torch::Tensor& indices,
    uint32_t topk, const std::optional<torch::Tensor>& schedule_meta,
    const std::optional<torch::Tensor>& kv_hidden, const std::optional<torch::Tensor>& candidate_blocks,
    uint32_t candidate_block_size, bool prefer_lower_index, const LinearCache& linear) {
    return full_index_fixed_impl<Prefill, Ratio>(
        x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin,
        rope_cos, wk, norm_weight, positions, cos_sin_cache, slots, index_k_cache,
        wkv, wgate, state_cache, cmp_norm_weight, start_pos, cmp_cos_sin_cache, cmp_kv_cache,
        state_block_table, cu_seqlens, cu_compressed_seqlens, norm_eps, softmax_scale, eps, is_neox,
        context_lens, block_table, max_context_len, indices, topk, schedule_meta, kv_hidden,
        candidate_blocks, candidate_block_size, prefer_lower_index, nullptr, nullptr, false, linear);
}

template <bool NonPagedMQA>
static std::pair<torch::Tensor, torch::Tensor> full_index_dense(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache, const torch::Tensor& slots,
    const torch::Tensor& index_k_cache, const torch::Tensor& wkv, const std::optional<torch::Tensor>& wgate,
    const std::optional<torch::Tensor>& state_cache, const torch::Tensor& cmp_norm_weight, const std::optional<torch::Tensor>& start_pos,
    const torch::Tensor& cmp_cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const std::optional<torch::Tensor>& state_block_table, const std::optional<torch::Tensor>& cu_seqlens, const std::optional<torch::Tensor>& cu_compressed_seqlens, float norm_eps,
    float softmax_scale, double eps, bool is_neox, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, uint32_t max_context_len, const torch::Tensor& indices,
    uint32_t topk, const std::optional<torch::Tensor>& schedule_meta,
    const std::optional<torch::Tensor>& kv_hidden, const std::optional<torch::Tensor>& candidate_blocks,
    uint32_t candidate_block_size, bool prefer_lower_index,
    const torch::Tensor& dense_k, const torch::Tensor& dense_sf, bool raw_positions) {
    return full_index_fixed_impl<true, 2>(
        x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin,
        rope_cos, wk, norm_weight, positions, cos_sin_cache, slots, index_k_cache,
        wkv, wgate, state_cache, cmp_norm_weight, start_pos, cmp_cos_sin_cache, cmp_kv_cache,
        state_block_table, cu_seqlens, cu_compressed_seqlens, norm_eps, softmax_scale, eps, is_neox,
        context_lens, block_table, max_context_len, indices, topk, schedule_meta, kv_hidden,
        candidate_blocks, candidate_block_size, prefer_lower_index, &dense_k, &dense_sf, NonPagedMQA, std::nullopt, raw_positions);
}

static void register_decode_c2(pybind11::module_& m) {
    namespace py = pybind11;
    m.attr("mega_full_index_rc3_decode") = true;
    m.attr("mega_full_index_shared_offsets") = true;
    m.attr("mega_full_index_shared_pages") = true;
    m.def("mega_full_index_decode_c2", &decode_c2, R"doc(
Fixed NextN C2 + index K/QW + paged MQA + sorted TopK on Ascend 950 (32 Cubes).
Returns (logical_topk_indices, pre_rope_kv). Updates state_cache, cmp_kv_cache
and index_k_cache in place. x is contiguous BF16 [T,5120]. The default
96-row path expects 16 groups of six rows each, including whole padding groups.
For other paged shapes use decode_width=4 or 6, 32<=T<=384 and T divisible by 4.
Live rows of each request must be consecutive with a unique state block, consecutive
positions and at most decode_width rows. Padded rows have valid_token_mask=False.
Use -1 slots on non-emitting or padded rows. Both caches use the same physical
slots. positions is compressed RoPE metadata, start_pos is raw token positions.
Main RoPE is interleaved 64. is_neox applies only to the index path.
)doc", py::kw_only(), py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"),
          py::arg("descale_qr"), py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"),
          py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("slots"), py::arg("index_k_cache"), py::arg("wkv"), py::arg("wgate"),
          py::arg("state_cache"), py::arg("cmp_norm_weight"), py::arg("start_pos"),
          py::arg("cmp_cos_sin_cache"), py::arg("cmp_kv_cache"), py::arg("state_block_table"),
          py::arg("valid_token_mask"), py::arg("norm_eps") = 1e-6f, py::arg("softmax_scale"),
          py::arg("eps"), py::arg("is_neox") = false, py::arg("context_lens"), py::arg("block_table"),
          py::arg("max_context_len"), py::arg("indices"), py::arg("topk") = 512,
          py::arg("schedule_meta") = py::none(), py::arg("_linear") = py::none(), py::arg("decode_width") = 6);
    m.attr("mega_full_index_decode_c1_candidates") = true;
    m.attr("mega_full_index_prefill_c1_candidates") = true;
    m.attr("mega_full_index_prefill_c1_yoco") = true;
    m.attr("mega_full_index_prefill_c2_tie_break") = true;
    const auto bind = [&](const char* name, auto fn) {
        m.def(name, fn, "Fixed paged five-way index. Returns logical TopK and pre-RoPE KV. "
                        "Prefill C2 only: prefer_lower_index=True resolves ties by logical index "
                        "like local dense MQA TopK. The default retains DeepSelect page order.",
              py::kw_only(), py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"),
          py::arg("descale_qr"), py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"),
          py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("slots"), py::arg("index_k_cache"), py::arg("wkv"), py::arg("wgate") = py::none(),
          py::arg("state_cache") = py::none(), py::arg("cmp_norm_weight"), py::arg("start_pos") = py::none(),
          py::arg("cmp_cos_sin_cache"), py::arg("cmp_kv_cache"), py::arg("state_block_table") = py::none(),
          py::arg("cu_seqlens") = py::none(), py::arg("cu_compressed_seqlens") = py::none(), py::arg("norm_eps") = 1e-6f, py::arg("softmax_scale"),
          py::arg("eps"), py::arg("is_neox") = false, py::arg("context_lens"), py::arg("block_table"),
          py::arg("max_context_len"), py::arg("indices"), py::arg("topk") = 512,
          py::arg("schedule_meta") = py::none(), py::arg("kv_hidden") = py::none(),
          py::arg("candidate_blocks") = py::none(), py::arg("candidate_block_size") = 0,
          py::arg("prefer_lower_index") = false, py::arg("_linear") = py::none());
    };
    bind("mega_full_index_decode_c1", &full_index_fixed<false, 1>);
    bind("mega_full_index_prefill_c1", &full_index_fixed<true, 1>);
    bind("mega_full_index_prefill_c2", &full_index_fixed<true, 2>);
    // Both producers materialize continuous K and scale. Only the MQA read path differs.
    auto bind_shared = [&](const char* name, auto fn, const char* doc) {
        m.def(name, fn, doc,
              py::kw_only(), py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"),
              py::arg("descale_qr"), py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"),
              py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
              py::arg("slots"), py::arg("index_k_cache"), py::arg("wkv"), py::arg("wgate") = py::none(),
              py::arg("state_cache") = py::none(), py::arg("cmp_norm_weight"), py::arg("start_pos") = py::none(),
              py::arg("cmp_cos_sin_cache"), py::arg("cmp_kv_cache"), py::arg("state_block_table") = py::none(),
              py::arg("cu_seqlens") = py::none(), py::arg("cu_compressed_seqlens") = py::none(), py::arg("norm_eps") = 1e-6f, py::arg("softmax_scale"),
              py::arg("eps"), py::arg("is_neox") = false, py::arg("context_lens"), py::arg("block_table"),
              py::arg("max_context_len"), py::arg("indices"), py::arg("topk") = 512,
              py::arg("schedule_meta") = py::none(), py::arg("kv_hidden") = py::none(),
              py::arg("candidate_blocks") = py::none(), py::arg("candidate_block_size") = 0,
              py::arg("prefer_lower_index") = true, py::arg("dense_k"), py::arg("dense_sf"),
              py::arg("raw_positions") = false);
    };
    bind_shared("mega_full_index_prefill_c2_dense", &full_index_dense<false>,
                "Paged MQA with shared K output. Provide disjoint dense_k and dense_sf output buffers.");
    bind_shared("mega_full_index_prefill_c2_nonpaged", &full_index_dense<true>,
                "Continuous MQA with shared K output. Use cumulative compressed offsets in indices. "
                "Provide disjoint dense_k and dense_sf output buffers for all requests.");
}

} // namespace deep_gemm::index_prolog
