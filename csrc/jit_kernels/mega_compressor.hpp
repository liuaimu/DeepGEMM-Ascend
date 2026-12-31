#pragma once

#include <deep_gemm/layout/mega_compressor.hpp>
#include "../jit/jit.hpp"

namespace deep_gemm::mega_compressor {

enum class OutputLayout { Compressed, Ragged, Fixed };

static void launch(const LaunchArgs& params, uint32_t hidden, uint32_t ratio, uint32_t record_bytes,
                   uint32_t rotary_dim, bool neox, int cores, aclrtStream stream, OutputLayout layout,
                   bool index_bf16) {
    const auto& args = params.kv;
    const bool prefill = layout == OutputLayout::Compressed;
    const bool b96_decode = layout == OutputLayout::Fixed && record_bytes == 288 && rotary_dim == 64 &&
                            !neox && hidden == 5120 && ratio == 2 && args.batch == 96 && args.tokens == 96 &&
                            cores == 32 && runtime->get_npu_arch() == 3510;
    // Separate source roots keep the two recursive include hashes independent.
    const char* name = ratio == 1 ? "mega_compressor" : b96_decode ? "mega_compressor_decode_b96" :
                       prefill ? "mega_compressor_prefill_c2" : "mega_compressor_decode_c2";
    const char* suffix = ratio == 1 ? "" : prefill ? "_prefill_c2" : "_decode_c2";
    const auto code = b96_decode ? std::format(R"(
#include <deep_gemm/mega_compressor_decode_b96.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_compressor::decode_b96_impl<{},{},{}>);
}}
)", record_bytes, rotary_dim, neox) : std::format(R"(
#include <deep_gemm/{}.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_compressor::mega_compressor_impl{}<{},{},{},{},{},{},{}>);
}}
)", name, suffix, hidden, cores, ratio, record_bytes, rotary_dim, neox, index_bf16);
    const deep_jit::Ascend::CompilerOptions flags{
        .extra_bisheng_flags = {"-fno-fast-math", "-mllvm", "-cce-loop-vfcall-specialization=false"}};
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code, flags);
        return;
    }
    auto kernel = jit->compile(name, code, flags);
    // The 4K prefill kernel places two 128x128 FP32 projection tiles after its argument record.
    const bool pooled_prefill = hidden == 5120 && args.tokens == 4096 && cores == 32 &&
        (args.batch == 1 || (args.batch >= 2 && args.batch <= 16 && args.cu && args.cu_out &&
                            ratio == 2 && args.state && args.wgate && args.out_rows == 2048));
    int ubuf_bytes = pooled_prefill ? kPrefillProjectionBytes : 256;
    if (pooled_prefill && ratio == 2 && args.cu_out && args.state && args.wgate && args.out_rows == 2048 &&
        ((args.gamma | args.out | args.scratch) & 7u) == 0 && ((args.cache | args.page_stride) & 3u) == 0 &&
        runtime->get_npu_arch() == 3510)
        ubuf_bytes += kPrefillOwnerBytes;
    if (pooled_prefill && (!args.gamma || (ratio == 2 && args.cu_out && args.out_rows == 2048)))
        ubuf_bytes = kPrefillProjectionBytes + 64 * 128 * sizeof(float) + kPrefillOwnerBytes;
    if (pooled_prefill && ratio == 2 && args.cu_out && args.gamma && args.out_rows == 2048 &&
        record_bytes == 288 && rotary_dim == 64 && !neox)
        ubuf_bytes += 6144 + 128 * sizeof(float);  // Metadata, RoPE rows and the inverse-scale lookup table.
    if ((ratio == 1 && hidden == 5120 && cores == 32) || args.blocks_per_token == 2)
        ubuf_bytes = 12288;
    if (b96_decode)
        launch_replicated(kernel, {.stream = stream, .num_blocks = cores, .num_ubuf_bytes = ubuf_bytes}, args);
    else
        launch_replicated(kernel, {.stream = stream, .num_blocks = cores, .num_ubuf_bytes = ubuf_bytes}, params);
}

} // namespace deep_gemm::mega_compressor
