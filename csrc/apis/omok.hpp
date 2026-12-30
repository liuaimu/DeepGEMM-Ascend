#pragma once
#include <filesystem>
#include <vector>
#include <c10/core/DeviceGuard.h>
#include <pybind11/stl.h>
#include <torch/types.h>
#include <deep_gemm/omok/io.hpp>
#include "../jit/jit.hpp"

namespace deep_gemm::omok {

using Tensor = torch::Tensor;

static void submit(const Tensor& descriptor, const std::vector<std::optional<Tensor>>& fields,
                   int batch, const std::string& flash_root, const std::string& revision) {
    const bool dry = runtime->get_dry_run();
    DJ_HOST_ASSERT(batch > 0 && batch <= 64);
    DJ_HOST_ASSERT(dry == descriptor.is_meta(), "Only compile_only may use dry-run mode");
    DJ_HOST_ASSERT(descriptor.device().type() == c10::DeviceType::PrivateUse1 || (dry && descriptor.is_meta()));
    const c10::OptionalDeviceGuard guard(descriptor.is_meta() ? std::nullopt : std::optional(descriptor.device()));
    DJ_HOST_ASSERT(descriptor.scalar_type() == torch::kInt64 && descriptor.is_contiguous());
    DJ_HOST_ASSERT(descriptor.numel() == 66 + 43 * 37 && fields.size() == 31);
    DJ_HOST_ASSERT(runtime->get_num_sms() == 32 && runtime->get_npu_arch() == 3510);
    DJ_HOST_ASSERT(revision.size() == 64 && revision.find_first_not_of("0123456789abcdef") == std::string::npos);
    const auto src = std::filesystem::path(flash_root) / "csrc";
    DJ_HOST_ASSERT(std::filesystem::is_regular_file(src / "ascend_kernels/prefill/sparse/kernel_body.h"));
    const deep_jit::Ascend::CompilerOptions opts{.extra_bisheng_flags = {
        "-DFLASH_MLA_IS_BUILD_ON_ASCEND", "-I" + src.string(), "-I" + (src / "3rdparty/kerutils/include").string(),
        "-fno-fast-math", "-mllvm", "-cce-loop-vfcall-specialization=false",
        "-mllvm", "-cce-vf-stack-size=1024"}};
    const auto code = std::format(R"(
// FlashMLA {}
#include <deep_gemm/omok/kernel.hpp>
static_assert(deep_gemm::omok::PlanWords == 66 && deep_gemm::omok::LayerWords == 37);
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::omok::dsv41_flash_omok<{}>);
}}
)", revision, batch);
    if (dry) {
        jit->compile_without_load("dsv41_flash_omok", code, opts);
        return;
    }
    auto ptr = [&](size_t i, at::ScalarType dtype) -> void* {
        if (!fields[i]) {
            DJ_HOST_ASSERT(i == 9 || (i >= 12 && i < 18) || i == 21 || i == 22);
            return nullptr;
        }
        const auto& t = *fields[i];
        DJ_HOST_ASSERT(t.device() == descriptor.device() && t.is_contiguous() && t.scalar_type() == dtype);
        DJ_HOST_ASSERT(t.numel() && t.data_ptr());
        return t.data_ptr();
    };
    DJ_HOST_ASSERT(fields[11] && fields[11]->dim()==2 && fields[11]->size(0)==batch*6);
    const Io io{
        static_cast<int32_t*>(ptr(0, torch::kInt32)), // input_ids
        static_cast<int32_t*>(ptr(1, torch::kInt32)), // positions
        static_cast<int32_t*>(ptr(2, torch::kInt32)), // first_token_positions
        static_cast<int32_t*>(ptr(3, torch::kInt32)), // seqlens_q
        static_cast<int32_t*>(ptr(4, torch::kInt32)), // slot_mapping_store_swa
        static_cast<int32_t*>(ptr(5, torch::kInt32)), // stop_token_ids
        static_cast<int32_t*>(ptr(6, torch::kInt32)), // mtp_info_write_slots
        static_cast<uint8_t*>(ptr(7, torch::kBool)), // valid_token_mask
        static_cast<uint8_t*>(ptr(8, torch::kBool)), // gate_force_random
        static_cast<int32_t*>(ptr(9, torch::kInt32)), // ngram_token_ids
        static_cast<int32_t*>(ptr(10, torch::kInt32)), // state_block_idx
        static_cast<int32_t*>(ptr(11, torch::kInt32)), // block_tables
        static_cast<int32_t*>(ptr(12, torch::kInt32)), // positions_c1
        static_cast<int32_t*>(ptr(13, torch::kInt32)), // positions_c2
        static_cast<int32_t*>(ptr(14, torch::kInt32)), // slot_mapping_store_ca1
        static_cast<int32_t*>(ptr(15, torch::kInt32)), // slot_mapping_store_ca2
        static_cast<int32_t*>(ptr(16, torch::kInt32)), // klen1
        static_cast<int32_t*>(ptr(17, torch::kInt32)), // klen2
        static_cast<int32_t*>(ptr(18, torch::kInt32)), // context_lens
        static_cast<int32_t*>(ptr(19, torch::kInt32)), // query_indices
        static_cast<int32_t*>(ptr(20, torch::kInt32)), // kv_swa_index_offset_len
        static_cast<int32_t*>(ptr(21, torch::kInt32)), // kv_ca_index_offset_len1
        static_cast<int32_t*>(ptr(22, torch::kInt32)), // kv_ca_index_offset_len2
        static_cast<int32_t*>(ptr(23, torch::kInt32)), // mtp_info_read_rows
        static_cast<int32_t*>(ptr(24, torch::kInt32)), // sampled_token_ids
        static_cast<int32_t*>(ptr(25, torch::kInt32)), // accepted_token_ids
        static_cast<int32_t*>(ptr(26, torch::kInt32)), // num_accepted_tokens
        static_cast<int32_t*>(ptr(27, torch::kInt32)), // predict_token_ids
        static_cast<float*>(ptr(28, torch::kFloat32)), // token_logprobs
        static_cast<float*>(ptr(29, torch::kFloat32)), // accepted_token_logprobs
        static_cast<float*>(ptr(30, torch::kFloat32)), // confidence_rates
        static_cast<uint32_t>(fields[11]->size(1)), fields[9] ? static_cast<uint32_t>(fields[9]->size(1)) : 0u};
    auto kernel = jit->compile("dsv41_flash_omok", code, opts);
    // Each stage addresses the same UB arena at offset zero. There is no
    // external dynamic UB array. A second reservation for standalone TopK
    // exceeds the launch limit together with MIX metadata and the VF stack.
    jit->launch(kernel, {.stream = get_current_npu_stream(), .num_blocks = 32}, descriptor.data_ptr(), io);
}

static void register_apis(pybind11::module_& m) {
    m.def("_dsv41_flash_omok", &submit);
}

} // namespace deep_gemm::omok
