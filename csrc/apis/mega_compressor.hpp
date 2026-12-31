#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include "../jit_kernels/mega_compressor.hpp"

namespace deep_gemm::mega_compressor {

using OptionalTensor = std::optional<torch::Tensor>;

struct Prepared {
    LaunchArgs params;
    torch::Tensor output, scratch;
    int cores;
    aclrtStream stream;
};

static Prepared prepare(
    const torch::Tensor& x, const torch::Tensor& wkv, const OptionalTensor& wgate,
    const OptionalTensor& state_cache, const torch::Tensor& norm_weight, const torch::Tensor& start_pos,
    const torch::Tensor& positions_c, const torch::Tensor& slot_mapping_store_ca,
    const torch::Tensor& cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const OptionalTensor& state_block_table, const OptionalTensor& cu_seqlens,
    const OptionalTensor& seqused, const OptionalTensor& cu_compressed_seqlens,
    uint32_t cmp_ratio, float norm_eps, bool is_neox_style, const OptionalTensor& w_index, const OptionalTensor& index_out,
    bool pooled_only, bool start_pos_is_cu_k, bool fixed_token_metadata, bool decode_pool_only,
    bool grouped_rows = false) {
    const auto device = x.device();
    const bool meta = x.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1, "mega_compressor requires an NPU");
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    const auto check = [&](const torch::Tensor& t, torch::ScalarType type, at::IntArrayRef shape, bool dense = true) {
        DJ_HOST_ASSERT(t.device() == device && t.scalar_type() == type && t.sizes() == shape);
        DJ_HOST_ASSERT(!dense || t.is_contiguous(), "expected contiguous ND input");
        if (!meta) {
            const auto format = at_npu::native::get_npu_format(t);
            DJ_HOST_ASSERT(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NHWC,
                           "mega_compressor requires unblocked tensors");
        }
    };
    constexpr int64_t dim = 512, max_index = std::numeric_limits<int32_t>::max();
    DJ_HOST_ASSERT(x.dim() == 2 || x.dim() == 3);
    DJ_HOST_ASSERT(cmp_ratio == 1 || cmp_ratio == 2);
    DJ_HOST_ASSERT(std::isfinite(norm_eps) && norm_eps > 0.f);
    const auto hidden = x.size(-1);
    DJ_HOST_ASSERT(hidden > 0 && hidden <= max_index && hidden % 128 == 0);
    const auto tokens = x.numel() / hidden;
    // In packed Prefill C2, start_pos can carry cu_seqlens_k[B+1] instead of starts[B].
    if (start_pos_is_cu_k) {
        DJ_HOST_ASSERT(cmp_ratio == 2 && x.dim() == 2 && cu_seqlens &&
                       start_pos.numel() >= 2 && !seqused);
    }
    const auto batch = fixed_token_metadata ? x.size(0) : start_pos.numel() - int64_t(start_pos_is_cu_k);
    DJ_HOST_ASSERT(batch < max_index && tokens <= max_index);
    if (x.dim() == 2) {
        DJ_HOST_ASSERT(cu_seqlens.has_value(), "TH input requires cu_seqlens");
        check(*cu_seqlens, torch::kInt, {batch + 1});
    } else {
        DJ_HOST_ASSERT(x.size(0) == batch && !cu_seqlens, "BSH input uses its fixed sequence length");
    }
    check(x, torch::kBFloat16, x.sizes());
    check(wkv, torch::kBFloat16, {dim, hidden});
    if (wgate) check(*wgate, torch::kBFloat16, {dim, hidden});
    check(norm_weight, torch::kBFloat16, {dim});
    if (fixed_token_metadata) {
        DJ_HOST_ASSERT(x.dim() == 3 && hidden == 5120 &&
                       (grouped_rows ? batch == tokens : (batch == 16 && tokens == 96)) &&
                       cmp_ratio == 2 && wgate && state_cache && state_block_table &&
                       state_block_table->numel() == tokens && !cu_compressed_seqlens && seqused);
        check(start_pos, torch::kInt, {tokens});
        check(*seqused, torch::kBool, {tokens});
    } else {
        check(start_pos, torch::kInt, {batch + int64_t(start_pos_is_cu_k)});
        if (seqused) check(*seqused, torch::kInt, {batch});
    }
    DJ_HOST_ASSERT(cmp_ratio == 1 || (state_cache && wgate), "C2 requires gate weights and ring state");
    DJ_HOST_ASSERT(state_cache.has_value() == state_block_table.has_value());

    LaunchArgs params{};
    auto& a = params.kv;
    const auto addr = [meta](const torch::Tensor& t) -> uintptr_t {
        return meta ? 0 : reinterpret_cast<uintptr_t>(t.data_ptr());
    };
    DJ_HOST_ASSERT(w_index.has_value() == index_out.has_value());
    if (w_index) {
        DJ_HOST_ASSERT(x.dim() == 2 && hidden == 5120 && tokens == 4096 && cmp_ratio == 2 &&
                       cu_compressed_seqlens && state_cache && wgate);
        check(*w_index, torch::kBFloat16, {32, hidden});
        // BF16 selects fused FIX conversion. FP32 retains the original output contract.
        DJ_HOST_ASSERT(index_out->scalar_type() == torch::kFloat || index_out->scalar_type() == torch::kBFloat16);
        check(*index_out, index_out->scalar_type(), {tokens, 32});
        if (!meta) {
            for (const auto* src : {&x, &wkv, &*wgate, &*state_cache, &norm_weight, &start_pos,
                                    &positions_c, &slot_mapping_store_ca, &cos_sin_cache, &cmp_kv_cache,
                                    &*state_block_table, &*cu_seqlens, &*cu_compressed_seqlens, &*w_index})
                DJ_HOST_ASSERT(!index_out->is_alias_of(*src));
            if (seqused) DJ_HOST_ASSERT(!index_out->is_alias_of(*seqused));
        }
        params.w_index = addr(*w_index);
        params.index_out = addr(*index_out);
    }
    if (state_cache) {
        const auto& st = *state_cache;
        DJ_HOST_ASSERT(wgate && (st.dim() == 3 || st.dim() == 4));
        const auto blocks = st.size(0), ring = st.size(1);
        DJ_HOST_ASSERT(blocks > 0 && blocks <= max_index && ring > 0 && ring <= max_index);
        if (st.dim() == 4) {
            check(st, torch::kFloat, {blocks, ring, 2, dim}, false);
            DJ_HOST_ASSERT(st.stride(2) == dim);
            a.state_gate_first = 1;
        } else {
            check(st, torch::kFloat, {blocks, ring, 2 * dim}, false);
        }
        DJ_HOST_ASSERT(st.stride(-1) == 1 && st.stride(1) == 2 * dim && st.stride(0) >= ring * 2 * dim);
        const auto entries = state_block_table->numel();
        DJ_HOST_ASSERT(entries == batch || (!cu_compressed_seqlens && entries == tokens));
        check(*state_block_table, torch::kInt, {entries});
        a.blocks_per_token = entries != batch;
        a.state_blocks = blocks;
        a.ring_size = ring;
        a.state_stride = st.stride(0);
        a.state = addr(st);
        a.blocks = addr(*state_block_table);
    }
    const auto out_rows = positions_c.numel();
    DJ_HOST_ASSERT(out_rows <= max_index);
    if (cu_compressed_seqlens) {
        check(*cu_compressed_seqlens, torch::kInt, {batch + 1});
    } else {
        DJ_HOST_ASSERT(out_rows == tokens, "decode positions and slots must have one entry per input row");
    }
    DJ_HOST_ASSERT(positions_c.scalar_type() == torch::kInt || positions_c.scalar_type() == torch::kLong);
    check(positions_c, positions_c.scalar_type(), {out_rows});
    check(slot_mapping_store_ca, torch::kInt, {out_rows});
    DJ_HOST_ASSERT(cos_sin_cache.dim() == 2);
    const auto trig_rows = cos_sin_cache.size(0), rotary_dim = cos_sin_cache.size(1);
    DJ_HOST_ASSERT(trig_rows > 0 && trig_rows <= max_index && (rotary_dim == 64 || rotary_dim == 128));
    check(cos_sin_cache, torch::kFloat, {trig_rows, rotary_dim});
    DJ_HOST_ASSERT(cmp_kv_cache.dim() == 4);
    const auto pages = cmp_kv_cache.size(0), page_size = cmp_kv_cache.size(1), width = cmp_kv_cache.size(3);
    DJ_HOST_ASSERT(pages >= 1 && pages <= max_index && page_size >= 1 && page_size <= max_index);
    DJ_HOST_ASSERT(width == 288 || width == 528, "expected DeepInfer FP4 or FP8 main KV cache");
    check(cmp_kv_cache, torch::kByte, {pages, page_size, 1, width}, false);
    DJ_HOST_ASSERT(cmp_kv_cache.stride(-1) == 1 && cmp_kv_cache.stride(1) == width
                   && cmp_kv_cache.stride(0) >= page_size * width);
    auto output = torch::empty({out_rows, dim}, x.options());
    if (batch == 0) {
        DJ_HOST_ASSERT(tokens == 0 && out_rows == 0);
        return {params, output, {}, 0, nullptr};
    }
    const auto scratch = torch::empty({tokens, 2 * dim}, x.options().dtype(torch::kFloat));
    a.x = addr(x);
    a.wkv = addr(wkv);
    a.wgate = wgate ? addr(*wgate) : 0;
    a.scratch = addr(scratch);
    // A null gamma requests pre-norm BF16 output, leaving the KV store to DeepInfer.
    if (pooled_only || start_pos_is_cu_k) {
        DJ_HOST_ASSERT(x.dim() == 2 && hidden == 5120 && tokens == 4096 && cmp_ratio == 2 &&
                       cu_compressed_seqlens && state_cache && wgate && batch > 0 && batch <= 16 &&
                       out_rows == 2048);
    }
    a.gamma = pooled_only ? 0 : addr(norm_weight);
    a.cu = cu_seqlens ? addr(*cu_seqlens) : 0;
    a.used = seqused ? addr(*seqused) : 0;
    a.starts = addr(start_pos);
    a.start_pos_is_cu_k = start_pos_is_cu_k;
    a.cu_out = cu_compressed_seqlens ? addr(*cu_compressed_seqlens) : 0;
    a.positions = addr(positions_c);
    a.pos64 = positions_c.scalar_type() == torch::kLong;
    a.slots = addr(slot_mapping_store_ca);
    a.trig = addr(cos_sin_cache);
    a.cache = addr(cmp_kv_cache);
    a.out = addr(output);
    a.tokens = tokens;
    a.batch = batch;
    a.out_rows = out_rows;
    a.trig_rows = trig_rows;
    a.pages = pages;
    a.page_size = page_size;
    a.page_stride = cmp_kv_cache.stride(0);
    a.eps = norm_eps;

    auto cores = runtime->get_num_sms();
    aclrtStream stream = nullptr;
    if (!runtime->get_dry_run()) {
        stream = get_current_npu_stream();
        uint32_t limit = 0;
        if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_CUBE_CORE, &limit) == ACL_SUCCESS && limit)
            cores = std::min(cores, static_cast<int>(limit));
        if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &limit) == ACL_SUCCESS && limit)
            cores = std::min(cores, static_cast<int>(limit / 2));
    }
    DJ_HOST_ASSERT(cores > 0, "mega_compressor requires a Cube core and two Vector cores");
    if (fixed_token_metadata) {
        DJ_HOST_ASSERT(runtime->get_npu_arch() == 3510 && cores == 32 && a.ring_size > 6 && rotary_dim == 64 && !is_neox_style &&
                       (width == 288 || width == 528));
        // Value 2 keeps per-token block indexing and selects raw position + validity arrays.
        // Grouped Decode uses one metadata entry per physical row. Only the
        // first live row of a state block schedules its compression window.
        a.blocks_per_token = grouped_rows ? 3 : 2;
    }
    if (decode_pool_only) {
        DJ_HOST_ASSERT(fixed_token_metadata && runtime->get_npu_arch() == 3510);
        a.gamma = 0;
    }
    return {params, output, scratch, cores, stream};
}

static torch::Tensor run(
    const torch::Tensor& x, const torch::Tensor& wkv, const OptionalTensor& wgate,
    const OptionalTensor& state_cache, const torch::Tensor& norm_weight, const torch::Tensor& start_pos,
    const torch::Tensor& positions_c, const torch::Tensor& slot_mapping_store_ca,
    const torch::Tensor& cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const OptionalTensor& state_block_table, const OptionalTensor& cu_seqlens,
    const OptionalTensor& seqused, const OptionalTensor& cu_compressed_seqlens,
    uint32_t cmp_ratio, float norm_eps, bool is_neox_style, const OptionalTensor& w_index, const OptionalTensor& index_out,
    bool pooled_only, bool start_pos_is_cu_k, bool fixed_token_metadata, bool decode_pool_only) {
    const auto prepared = prepare(x, wkv, wgate, state_cache, norm_weight, start_pos, positions_c,
        slot_mapping_store_ca, cos_sin_cache, cmp_kv_cache, state_block_table, cu_seqlens, seqused,
        cu_compressed_seqlens, cmp_ratio, norm_eps, is_neox_style, w_index, index_out, pooled_only,
        start_pos_is_cu_k, fixed_token_metadata, decode_pool_only);
    if (!prepared.cores) return prepared.output;
    const c10::OptionalDeviceGuard guard(x.is_meta() ? std::nullopt : std::optional(x.device()));
    // The output layout is available during meta compilation even when all addresses are null.
    const auto layout = cu_compressed_seqlens ? OutputLayout::Compressed :
                        cu_seqlens ? OutputLayout::Ragged : OutputLayout::Fixed;
    launch(prepared.params, x.size(-1), cmp_ratio, cmp_kv_cache.size(3), cos_sin_cache.size(1),
           is_neox_style, prepared.cores, prepared.stream,
           layout, index_out && index_out->scalar_type() == torch::kBFloat16);
    return prepared.output;
}

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("mega_compressor", &run,
          "Compress BF16 KV, return pre-RoPE RMSNorm rows and store quantized rotated rows in cmp_kv_cache.",
          py::arg("x"), py::arg("wkv"), py::arg("wgate"), py::arg("state_cache"), py::arg("norm_weight"),
          py::arg("start_pos"), py::arg("positions_c"), py::arg("slot_mapping_store_ca"),
          py::arg("cos_sin_cache"), py::arg("cmp_kv_cache"), py::kw_only(),
          py::arg("state_block_table") = py::none(), py::arg("cu_seqlens") = py::none(),
          py::arg("seqused") = py::none(), py::arg("cu_compressed_seqlens") = py::none(),
          py::arg("cmp_ratio") = 2, py::arg("norm_eps") = 1e-6, py::arg("is_neox_style") = false,
          py::arg("w_index") = py::none(), py::arg("index_out") = py::none(), py::arg("pooled_only") = false,
          py::arg("start_pos_is_cu_k") = false, py::arg("fixed_token_metadata") = false,
          py::arg("decode_pool_only") = false);
}

} // namespace deep_gemm::mega_compressor
