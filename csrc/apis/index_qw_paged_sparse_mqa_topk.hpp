#pragma once

#include "attention.hpp"
#include "indexer_prologue_qw.hpp"

namespace deep_gemm::qw_paged_sparse {

static torch::Tensor forward(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& kv_cache, const torch::Tensor& metadata, bool is_first,
    uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv, uint32_t topk, float softmax_scale, bool sorted_index) {
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1, "paged QW requires an NPU");
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    DJ_HOST_ASSERT(runtime->get_npu_arch() == 3510, "index_qw_paged_sparse_mqa_topk requires dav-3510");
    DJ_HOST_ASSERT(sorted_index && std::isfinite(softmax_scale));
    for (const auto* v : {&qr, &wqb})
        DJ_HOST_ASSERT(v->scalar_type() == torch::kFloat8_e4m3fn || v->scalar_type() == torch::kByte);
    const auto a = ipqw::prepare(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                 std::nullopt, std::nullopt, std::nullopt, /*sparse_format=*/true);
    const auto addr = [meta](const torch::Tensor& v) -> void* { return meta ? nullptr : v.data_ptr(); };
    const PagedSparseProjection projection{addr(a.x), addr(a.qr), addr(wqb), addr(ww), addr(a.qr_sf),
                                            addr(a.wqb_sf), addr(a.sin), addr(a.cos), softmax_scale};
    return attention_api::paged_sparse_mqa_logits_forward<true>(
        {a.q_result.unsqueeze(1), a.sf_result.unsqueeze(1)}, kv_cache, a.w_result, metadata, is_first,
        num_max_sparse_blocks, sparse_block_kv, topk, &projection);
}

static void register_apis(pybind11::module_& m) {
    // The public wrapper owns the metadata state transition, as for standalone paged sparse MQA.
    m.def("_index_qw_paged_sparse_mqa_topk", &forward);
}

} // namespace deep_gemm::qw_paged_sparse
