#pragma once

#include "attention.hpp"
#include "indexer_prologue_qw.hpp"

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
#include <deep_gemm/index_qw_sparse_mqa_topk.hpp>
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
    return attention_api::sparse_mqa_logits_forward<true>(
        {a.q_result, a.sf_result}, kv, a.w_result, metadata, num_max_sparse_blocks, sparse_block_kv, topk, launch);
}

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("index_qw_sparse_mqa_topk", &forward, R"doc(
Project Q/W, rotate and quantize Q, then select non-paged sparse MXFP4 MQA positions on dav-3510.
Inputs follow indexer_prologue_qw and fp8_fp4_sparse_mqa_logits_topk. Pass token-major (KV, SF)
and matching get_sparse_mqa_logits_metadata. Scores use scaled W rounded to BF16.
Returns only int32[T, topk] compact positions in ascending order, padded with INT_MAX.
)doc", py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"), py::arg("descale_qr"),
           py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"), py::arg("kv"),
           py::arg("metadata"), py::arg("num_max_sparse_blocks"), py::arg("sparse_block_kv"),
           py::arg("topk"), py::kw_only(), py::arg("softmax_scale"), py::arg("sorted_index") = true);
}

} // namespace deep_gemm::qw_sparse
