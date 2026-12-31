#pragma once

#include <deep_gemm/layout/mega_full_index_dense_c2.hpp>
#include "../apis/mega_compressor.hpp"
#include "../apis/indexer_prologue_qw.hpp"
#include "index_prolog_plan.hpp"

namespace deep_gemm::index_prolog {

using LinearCache = std::optional<std::array<torch::Tensor, 4>>;

static void launch_decode_c2(
    const mega_compressor::Prepared& compressor, const ipqw::Prepared& a,
    const torch::Tensor& wqb, const torch::Tensor& ww, const torch::Tensor& wk,
    const torch::Tensor& gamma, const torch::Tensor& trig, const torch::Tensor& cache,
    const torch::Tensor& lengths, const torch::Tensor& table, const torch::Tensor& requests,
    const torch::Tensor& tokens, Plan schedule, bool nz, bool neox, uint32_t page, uint32_t mode,
    float scale, double eps, uint32_t max_len, uint32_t fixed_ratio, uint32_t tokens_in,
    const std::optional<torch::Tensor>& candidates, uint32_t candidate_block_size, uint32_t block_topk,
    bool prefer_lower_index, const torch::Tensor* dense_k, const torch::Tensor* dense_sf, bool nonpaged_mqa,
    const LinearCache& linear, bool raw_positions) {
    const bool compact_query = fixed_ratio == 1 && compressor.params.kv.out_rows == 4096 && tokens_in < 4096;
    const bool prefill = tokens_in == 4096 || compact_query;
    if (dense_k)
        DJ_HOST_ASSERT(dense_sf && prefill && tokens_in == 4096 && fixed_ratio == 2 &&
                       page == 64 && mode == 2 && trig.size(1) == 64 &&
                       prefer_lower_index && !candidate_block_size && max_len <= 65536u);
    DJ_HOST_ASSERT(!nonpaged_mqa || dense_k);
    const bool grouped = !prefill && (tokens_in != 96 || compressor.params.kv.blocks_per_token == 3);
    const auto entry = grouped ? "mega_full_index_decode_grouped" :
                       nonpaged_mqa ? "mega_full_index_prefill_c2_nonpaged" :
                      dense_k ? "mega_full_index_prefill_c2_dense" :
                      !fixed_ratio ? "mega_full_index_decode_c2" :
                      compact_query ? "mega_full_index_prefill_c1_yoco" :
                      !prefill ? "mega_full_index_decode_c1" :
                      fixed_ratio == 1 ? "mega_full_index_prefill_c1" : "mega_full_index_prefill_c2";
    // When all logical blocks fit, the block output is independent of logits.
    // Keep the online selector for long rows and for any truncated block list.
    if (prefill && !compact_query && fixed_ratio == 1 && candidate_block_size && max_len <= 4096 &&
        max_len <= block_topk * candidate_block_size)
        mode = max_len <= 512 ? 4u : 1u;
    // Compile paired token selection only when every candidate block fits.
    // Existing compact and dual-output shapes keep the same JIT key.
    if (compact_query) {
        const bool all_blocks = candidate_block_size && max_len <= block_topk * candidate_block_size;
        mode = all_blocks && max_len > 8192 && max_len <= 16384 ? 2u : 0u;
    }
    // Compact C1 reuses the schedule flag for the 512-row Q wave, so other
    // query counts do not instantiate its extra four-head projection.
    const bool short_c1 = compact_query
        ? tokens_in > 512 && tokens_in <= 640
        : prefill && fixed_ratio == 1 && compressor.params.kv.batch == 16 &&
          page == 64 && mode == 1 && trig.size(1) == 64 && max_len <= 1024;
    // Keep whole-row YOCO on its own JIT image. The 32-core prefix replay
    // uses four shards for the last seven rows and two for twelve or thirteen.
    const bool split_tail = compact_query && page == 128 && mode == 0 &&
                            candidate_block_size == 8 && block_topk == 2048 &&
                            max_len > 16384 && max_len <= 131072 &&
                            (tokens_in == 135 || tokens_in == 268 || tokens_in == 269);
    const std::string image = grouped ? (fixed_ratio ? "mega_full_index_decode_c1_grouped"
                                                     : "mega_full_index_decode_c2_grouped")
                                      : linear ? std::string(entry) + "_nonpaged" : entry;
    const auto name = image.c_str();
    auto code = std::format(R"(
#include <deep_gemm/{}.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::index_prolog::{}<
        {}, {}, {}, {}, {}, {}, {}{}>);
}}
)", entry, name, nz, bool(compressor.params.kv.pos64), trig.size(1), neox, schedule.rows, page, mode,
    candidate_block_size ? std::format(", {}{}", prefill ? (short_c1 ? "true, " : "false, ") : "", candidate_block_size)
                         : ((short_c1 || prefer_lower_index) ? ", true" : ""));
    if (grouped) {
        code.insert(0, std::format("#define {} {}\n", entry, name));
        // Both constants participate in the JIT source key. Keep B16x6 isolated.
        DJ_HOST_ASSERT(!linear && !dense_k && (fixed_ratio == 0 || fixed_ratio == 1));
        code.insert(0, std::format("#define DG_MFI_DECODE_ROWS {}\n#define DG_MFI_GROUP_C2 {}\n",
                                   tokens_in, fixed_ratio == 0 ? 1 : 0));
    }
    if (linear)
        code.insert(0, std::format("#define DG_G6_LINEAR 1\n#define {} {}\n"
                                   "#include <deep_gemm/layout/mega_full_index_dense_c2.hpp>\n", entry, name));
    // RC3 positions are original-token RoPE offsets. Only the dense cache
    // uses compressed row numbers. Preserve the original standalone ABI.
    if (raw_positions) {
        DJ_HOST_ASSERT(dense_k && fixed_ratio == 2);
        code.insert(0, "#define DG_MFI_RAW_C2_POSITIONS 1\n");
    }
    if (split_tail)
        code.insert(0, "#define DG_V6_YOCO_SPLIT 1\n");
    // Short Decode C1 fits every block ID in the output. Use a separate
    // JIT image so the long-context scheduler retains its original code.
    if (!prefill && fixed_ratio == 1 && tokens_in == 96 && page == 128 && candidate_block_size == 8 &&
        max_len <= 4096 && max_len <= block_topk * candidate_block_size)
        code.insert(0, "#define DG_SHORT_DECODE_C1 1\n");
    // Match the compressor's reduction and VF compilation policy.
    deep_jit::Ascend::CompilerOptions flags{
        .extra_bisheng_flags = {"-fno-fast-math", "-mllvm", "-cce-loop-vfcall-specialization=false"}};
    // The online selector spills VF arguments when compiled alongside SIMT
    // compression. Override the default zero stack only for this instantiation.
    if (mode == 2 || candidate_block_size)
        flags.extra_bisheng_flags.insert(flags.extra_bisheng_flags.end(),
                                         {"-mllvm", "-cce-vf-stack-size=4096"});
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code, flags);
        return;
    }
    const auto kernel = jit->compile(name, code, flags);
    const auto addr = [](const torch::Tensor& t) -> uintptr_t {
        return t.defined() ? reinterpret_cast<uintptr_t>(t.data_ptr()) : 0;
    };
    const float hi = static_cast<float>(eps);
    const DecodeC2Args args{
        .kv = compressor.params.kv,
        .x = addr(a.x), .qr = addr(a.qr), .wqb = addr(wqb), .ww = addr(ww),
        .qr_sf = addr(a.qr_sf), .wqb_sf = addr(a.wqb_sf), .sin = addr(a.sin), .cos = addr(a.cos),
        .q = addr(a.q_result), .q_sf = addr(a.sf_result), .w = addr(a.w_result),
        .wk = addr(wk), .gamma = addr(gamma), .trig = addr(trig), .cache = addr(cache),
        .lengths = addr(lengths), .table = addr(table), .requests = addr(requests), .tokens = addr(tokens),
        .pages = uint64_t(cache.size(0)), .page_stride = uint64_t(cache.stride(0)),
        .w_stride = uint64_t(wk.stride(0)), .trig_stride = uint64_t(trig.stride(0)),
        .k_begin = schedule.k_begin, .table_stride = uint32_t(table.stride(0)), .max_len = max_len,
        .scale = scale, .eps_hi = hi, .eps_lo = static_cast<float>(eps - hi),
        .candidates = candidates ? addr(*candidates) : 0, .block_topk = block_topk, .query_rows = tokens_in};
    // Mixed SIMT/VF has a 224 KiB ceiling, including compiler-reserved storage.
    if (linear) {
        const auto& [keys, sf, starts, slots] = *linear;
        const LinearIndexArgs record{args, addr(keys), addr(sf), addr(starts), addr(slots), uint32_t(keys.size(0))};
        launch_replicated(kernel, {.stream = compressor.stream, .num_blocks = 32, .num_ubuf_bytes = 208 * 1024}, record);
        return;
    }
    if (dense_k) {
        const DenseC2Args dense{args, addr(*dense_k), addr(*dense_sf), uint32_t(dense_k->size(0))};
        launch_replicated(kernel, {.stream = compressor.stream, .num_blocks = 32, .num_ubuf_bytes = 208 * 1024}, dense);
        return;
    }
    launch_replicated(kernel, {.stream = compressor.stream, .num_blocks = 32, .num_ubuf_bytes = 208 * 1024}, args);
}

} // namespace deep_gemm::index_prolog
