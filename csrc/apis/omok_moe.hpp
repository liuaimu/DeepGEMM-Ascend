#pragma once

#include <deep_gemm/omok/moe/layout.hpp>
#include <torch/types.h>
#include <c10/core/DeviceGuard.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../jit/jit.hpp"
#include "../jit_kernels/paged_sparse_mqa_logits.hpp"

namespace deep_gemm::omok::moe {

static auto offsets(bool draft) {
    const auto& ws = draft ? Plan<true>::ws : Plan<false>::ws;
    return std::make_tuple(ws.input.topk_idx.offset, ws.input.topk_weights.offset, ws.num_aligned_bytes);
}

static void launch_ffn(const torch::Tensor& record, const torch::Tensor& x, const torch::Tensor& y,
                       const torch::Tensor& scratch, bool draft, uint32_t repeats) {
    const bool dry = runtime->get_dry_run();
    DJ_HOST_ASSERT(x.device().type() == c10::DeviceType::PrivateUse1 || (dry && x.is_meta()));
    const c10::OptionalDeviceGuard guard(x.is_meta() ? std::nullopt : std::optional(x.device()));
    DJ_HOST_ASSERT(x.dim() == 2 && x.size(1) == 5120 && x.size(0) > 0 && x.size(0) <= 4096);
    const uint32_t rows = x.size(0);
    DJ_HOST_ASSERT(draft ? Plan<true>::supports(rows) : Plan<false>::supports(rows));
    DJ_HOST_ASSERT(record.device() == x.device() && y.device() == x.device() && scratch.device() == x.device());
    DJ_HOST_ASSERT(x.scalar_type() == torch::kBFloat16 && y.scalar_type() == torch::kBFloat16 && x.sizes() == y.sizes());
    DJ_HOST_ASSERT(x.is_contiguous() && y.is_contiguous() && record.is_contiguous() && scratch.is_contiguous());
    DJ_HOST_ASSERT(record.scalar_type() == torch::kInt64 && record.numel() == Words);
    DJ_HOST_ASSERT(scratch.scalar_type() == torch::kFloat32 && scratch.numel() >= int64_t(rows) * 4 * 384);
    DJ_HOST_ASSERT(repeats > 0 && repeats <= 80);
    const auto code = std::format(R"(
#include <deep_gemm/omok/moe/standalone.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::omok::moe::ffn_kernel<{}>);
}}
)", draft);
    const deep_jit::Ascend::CompilerOptions opts{
        .extra_bisheng_flags = {"-fno-fast-math", "-mllvm", "-cce-loop-vfcall-specialization=false",
                                "-mllvm", "-cce-vf-stack-size=1024"}};
    if (dry) {
        jit->compile_without_load("omok_ffn", code, opts);
        return;
    }
    DJ_HOST_ASSERT(x.data_ptr() != y.data_ptr());
    const auto kernel = jit->compile("omok_ffn", code, opts);
    jit->launch(kernel, {.stream = get_current_npu_stream(), .num_blocks = kNumAICores},
                record.data_ptr(), x.data_ptr(), y.data_ptr(), scratch.data_ptr(), rows, repeats);
}

static void launch_hc_check(const torch::Tensor& records, const torch::Tensor& residual, const torch::Tensor& x,
                            const torch::Tensor& scratch, bool fused) {
    const bool dry = runtime->get_dry_run();
    DJ_HOST_ASSERT(x.device().type() == c10::DeviceType::PrivateUse1 || (dry && x.is_meta()));
    const c10::OptionalDeviceGuard guard(x.is_meta() ? std::nullopt : std::optional(x.device()));
    DJ_HOST_ASSERT(x.dim() == 2 && x.size(1) == 5120 && x.size(0) > 0 && x.size(0) <= 384);
    const uint32_t rows = x.size(0);
    DJ_HOST_ASSERT(records.device() == x.device() && residual.device() == x.device() && scratch.device() == x.device());
    DJ_HOST_ASSERT(x.scalar_type() == torch::kBFloat16 && residual.scalar_type() == torch::kBFloat16);
    DJ_HOST_ASSERT(x.is_contiguous() && residual.is_contiguous() && records.is_contiguous() && scratch.is_contiguous());
    DJ_HOST_ASSERT(records.scalar_type() == torch::kInt64 && records.numel() == 24);
    DJ_HOST_ASSERT(residual.numel() == x.numel() * 4);
    DJ_HOST_ASSERT(scratch.scalar_type() == torch::kUInt8 && scratch.numel() >= ((rows+63)/64)*64*256*4);
    const auto code = std::format(R"(
#include <deep_gemm/omok/hc_check.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::omok::hc::hc_check<{}>);
}}
)", fused);
    const deep_jit::Ascend::CompilerOptions opts{
        .optimize_level = "3", .extra_bisheng_flags = {"-mllvm", "-cce-loop-vfcall-specialization=false",
                                                    "-mllvm", "-cce-vf-stack-size=1024"}};
    if (dry) {
        jit->compile_without_load("omok_hc_check", code, opts);
        return;
    }
    const auto kernel = jit->compile("omok_hc_check", code, opts);
    jit->launch(kernel, {.stream = get_current_npu_stream(), .num_blocks = kNumAICores},
                records.data_ptr(), residual.data_ptr(), x.data_ptr(), scratch.data_ptr(), rows);
}

// Dense C2, C1 producer, FIRST, REUSE. Records and scratch are trusted internal bindings.
static void launch_paged_check(const torch::Tensor& records, const torch::Tensor& q, const torch::Tensor& sf,
                               const torch::Tensor& w, const torch::Tensor& meta, const torch::Tensor& table,
                               const torch::Tensor& valid, const torch::Tensor& out, const torch::Tensor& scratch) {
    const bool dry = runtime->get_dry_run();
    DJ_HOST_ASSERT(q.device().type() == c10::DeviceType::PrivateUse1 || (dry && q.is_meta()));
    const c10::OptionalDeviceGuard guard(q.is_meta() ? std::nullopt : std::optional(q.device()));
    DJ_HOST_ASSERT(table.dim() == 2 && table.size(0) > 0 && table.size(0) <= 384 && table.size(0) % 6 == 0);
    DJ_HOST_ASSERT(table.size(1) > 0 && table.size(1) <= 16384);
    const uint32_t rows = table.size(0), cols = table.size(1);
    auto check = [&](const torch::Tensor& t, at::ScalarType type, int64_t count) {
        DJ_HOST_ASSERT(t.device() == q.device() && t.is_contiguous() && t.scalar_type() == type && t.numel() == count);
    };
    check(records, torch::kInt64, 4 * 16);
    check(q, torch::kUInt8, 4 * rows * 2048);
    check(sf, torch::kInt16, 4 * rows * 64);
    check(w, torch::kBFloat16, 4 * rows * 32);
    check(meta, torch::kInt32, 3 * rows);
    check(table, torch::kInt32, rows * cols);
    check(valid, torch::kUInt8, rows);
    check(out, torch::kInt32, 4 * rows * 512);
    check(scratch, torch::kUInt8, rows * 32768);
    const auto code = R"(
#include <deep_gemm/omok/paged_check.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::omok::paged_mqa::paged_check<0>);
}
)";
    // Match the full OMOK's static UB layout and VF stack in both check paths.
    const deep_jit::Ascend::CompilerOptions opts{
        .extra_bisheng_flags = {"-mllvm", "-cce-loop-vfcall-specialization=false",
                                "-mllvm", "-cce-vf-stack-size=1024"}};
    if (dry) {
        jit->compile_without_load("omok_paged_check", code, opts);
        return;
    }
    const auto kernel = jit->compile("omok_paged_check", code, opts);
    jit->launch(kernel, {.stream = get_current_npu_stream(), .num_blocks = kNumAICores},
                records.data_ptr(), q.data_ptr(), sf.data_ptr(), w.data_ptr(), meta.data_ptr(),
                table.data_ptr(), valid.data_ptr(), out.data_ptr(), scratch.data_ptr(), rows, cols);
}

static void register_ffn(pybind11::module_& m) {
    m.def("_omok_paged_check", &launch_paged_check);
    m.def("_omok_paged_layout", [](uint32_t rows) {
        DJ_HOST_ASSERT(rows > 0 && rows <= 384 && rows % 6 == 0);
        const PagedSparseMQALayout layout(rows, 2048, 8, 128, kNumAICores, true);
        return std::make_tuple(layout.kv_splits_offset, layout.physical_blocks_offset, layout.compact_offset,
                               layout.row_info_offset, layout.size_bytes);
    });
    m.def("_omok_hc_check", &launch_hc_check);
    m.def("_omok_ffn_layout", &offsets);
    m.def("_omok_ffn", &launch_ffn);
}

} // namespace deep_gemm::omok::moe
