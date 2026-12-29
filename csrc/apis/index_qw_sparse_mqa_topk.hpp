#pragma once

#include "prefill_index_inputs.hpp"

namespace deep_gemm::attention_api {

static void launch_sparse_mqa_all_indices(uint32_t num_q_tokens, uint32_t sparse_block_kv,
                                          uint32_t topk, uint32_t stride, void* metadata, void* indices) {
    const auto code = std::format(R"(
#include <deep_gemm/prefill_index/sparse_mqa_logits.hpp>
using namespace deep_gemm;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&sparse_mqa_all_indices<{}>);
}}
)", sparse_block_kv);
    constexpr char name[] = "sparse_mqa_all_indices";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);
    const uint32_t cores = std::min<uint32_t>(num_q_tokens, runtime->get_num_sms() * jit->device.get_num_vec_cores_per_ai_core());
    jit->launch(kernel, {.num_blocks = static_cast<int>(cores), .num_ubuf_bytes = align(topk * 4u, 256u)},
                metadata, num_q_tokens, topk, stride, indices);
}

template <typename Projection>
static torch::Tensor project_sparse_topk(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const std::pair<torch::Tensor, torch::Tensor>& kv, const torch::Tensor& weights,
    const torch::Tensor& metadata, uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv,
    uint32_t topk, Projection project_and_select) {
    using namespace layout::sparse_mqa_logits;
    const auto& q_data = q.first;
    const uint32_t num_q_tokens = q_data.size(0);
    DJ_HOST_ASSERT(sparse_block_kv == 8 || sparse_block_kv == 16);
    DJ_HOST_ASSERT(num_max_sparse_blocks > 0 && num_max_sparse_blocks <= 4096);
    DJ_HOST_ASSERT(topk > 0 && topk <= 4096);
    check_sparse_mqa_q_and_weights(q_data, q.second, weights, num_q_tokens, 32);
    constexpr uint32_t data_bytes = kHeadDim / 2;
    const auto& [kv_data, kv_sf] = kv;
    DJ_HOST_ASSERT(kv_data.device() == q_data.device() and kv_data.scalar_type() == q_data.scalar_type() and
                   kv_data.dim() == 2 and kv_data.is_contiguous() and kv_data.size(1) == data_bytes);
    DJ_HOST_ASSERT(kv_data.size(0) > 0 and kv_data.size(0) <= std::numeric_limits<int32_t>::max());
    DJ_HOST_ASSERT(kv_sf.device() == q_data.device() and kv_sf.scalar_type() == torch::kShort and
                   kv_sf.dim() == 2 and kv_sf.is_contiguous() and kv_sf.size(0) == kv_data.size(0) and
                   kv_sf.size(1) == kHeadDim / MX_SF_DIVISOR);
    const uint32_t num_kv_tokens = kv_data.size(0);

    // NOTES: The caller must match prepare's Q/KV sizes, sparse capacity, block size and active core count.
    // Only the allocation size is checked here; reading back the header would synchronize the stream.
    const SparseMQALayout layout(
        num_q_tokens, num_max_sparse_blocks, std::min<uint32_t>(runtime->get_num_sms(), num_q_tokens), sparse_block_kv);
    DJ_HOST_ASSERT(metadata.device() == q_data.device() and metadata.scalar_type() == torch::kInt and
                   metadata.dim() == 1 and metadata.is_contiguous() and
                   metadata.numel() == static_cast<int64_t>(layout.size_bytes / sizeof(uint32_t)));

    const uint32_t width = num_max_sparse_blocks * sparse_block_kv;
    const uint32_t stride = align(topk, 8u);
    auto output = torch::empty_strided({num_q_tokens, topk}, {stride, 1}, q_data.options().dtype(torch::kInt));
    if (std::min(width, num_kv_tokens) <= topk) {
        launch_sparse_mqa_all_indices(num_q_tokens, sparse_block_kv, topk, stride, metadata.data_ptr(), output.data_ptr());
        return output;
    }
    uint32_t capacity = 65536;
    torch::Tensor workspace;
    if (width <= 1024)
        capacity = 1024;
    else if (width <= 4096)
        capacity = 4096;
    else if (sparse_block_kv == 8 && topk == 512 && width <= 8192)
        capacity = 8192;
    else {
        const auto cores = std::min(layout.num_ai_cores, ceil_div(layout.num_q_tokens, kBlockQ));
        workspace = torch::empty({kBlockQ * cores, align(width, 128u)}, q_data.options().dtype(torch::kBFloat16));
    }
    project_and_select(capacity, stride, output, workspace);
    return output;
}

} // namespace deep_gemm::attention_api

namespace deep_gemm::qw_sparse {

static torch::Tensor forward(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const std::pair<torch::Tensor, torch::Tensor>& kv, const torch::Tensor& metadata,
    uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv, uint32_t topk, float softmax_scale, bool sorted_index) {
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1, "index_qw_sparse_mqa_topk requires an NPU");
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    DJ_HOST_ASSERT(runtime->get_npu_arch() == 3510, "index_qw_sparse_mqa_topk requires dav-3510");
    DJ_HOST_ASSERT(sorted_index && std::isfinite(softmax_scale));
    for (const auto* v : {&qr, &wqb})
        DJ_HOST_ASSERT(v->scalar_type() == torch::kFloat8_e4m3fn || v->scalar_type() == torch::kByte);
    const auto a = ipqw::prepare(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                 std::nullopt, std::nullopt, std::nullopt, /*sparse_format=*/true);
    const auto launch = [&](uint32_t capacity, uint32_t stride, const torch::Tensor& output,
                            const torch::Tensor& workspace) {
        const auto code = std::format(R"(
#include <deep_gemm/prefill_index/index_qw_sparse_mqa_topk.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::qw_sparse::kernel<{}, {}>);
}}
)", sparse_block_kv, capacity);
        constexpr auto name = "index_qw_sparse_mqa_topk";
        if (runtime->get_dry_run()) {
            jit->compile_without_load(name, code);
            return;
        }
        const auto kernel = jit->compile(name, code);
        jit->launch(kernel, {.num_blocks = runtime->get_num_sms(), .num_ubuf_bytes = 248 * 1024},
                    a.x.data_ptr(), a.qr.data_ptr(), wqb.data_ptr(), ww.data_ptr(), a.qr_sf.data_ptr(),
                    a.wqb_sf.data_ptr(), a.sin.data_ptr(), a.cos.data_ptr(), a.q_result.data_ptr(),
                    a.sf_result.data_ptr(), a.w_result.data_ptr(), kv.first.data_ptr(), kv.second.data_ptr(),
                    metadata.data_ptr(), output.data_ptr(), workspace.defined() ? workspace.data_ptr() : nullptr,
                    uint32_t(qr.size(0)), uint32_t(kv.first.size(0)), stride, topk, softmax_scale);
    };
    return attention_api::project_sparse_topk(
        {a.q_result, a.sf_result}, kv, a.w_result, metadata, num_max_sparse_blocks, sparse_block_kv, topk, launch);
}

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("index_qw_sparse_mqa_topk", &forward, R"doc(
Project Q/W, rotate and quantize Q, then select non-paged sparse MXFP4 MQA positions on dav-3510.
Inputs follow indexer_prologue_qw and fp8_fp4_sparse_mqa_logits. Pass token-major (KV, SF)
and matching get_sparse_mqa_logits_metadata. Scores use scaled W rounded to BF16.
Returns only int32[T, topk] compact positions in ascending order, padded with INT_MAX.
)doc", py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"), py::arg("descale_qr"),
           py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"), py::arg("kv"),
           py::arg("metadata"), py::arg("num_max_sparse_blocks"), py::arg("sparse_block_kv"),
           py::arg("topk"), py::kw_only(), py::arg("softmax_scale"), py::arg("sorted_index") = true);
}

} // namespace deep_gemm::qw_sparse
