#pragma once

#include <optional>
#include <tuple>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include "../jit_kernels/indexer_prologue_qw.hpp"

namespace deep_gemm::ipqw {

struct Prepared {
    torch::Tensor x, qr, qr_sf, wqb_sf, sin, cos, q_result, sf_result, w_result;

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> finish(
        const std::optional<torch::Tensor>& q, const std::optional<torch::Tensor>& descale_q,
        const std::optional<torch::Tensor>& w) const {
        // Match the public out= semantics for strided destinations and input/output aliases.
        if (q) q->copy_(q_result);
        if (descale_q) descale_q->copy_(sf_result);
        if (w) w->copy_(w_result);
        return {q.value_or(q_result), descale_q.value_or(sf_result), w.value_or(w_result)};
    }
};

static Prepared prepare(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const std::optional<torch::Tensor>& q,
    const std::optional<torch::Tensor>& descale_q, const std::optional<torch::Tensor>& w,
    bool sparse_format = false, bool materialize = true) {
    constexpr int64_t hidden = 5120, rank = 1280, heads = 32, dim = 128, rope = 64;
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(qr.dim() == 2 && qr.size(1) == rank && qr.element_size() == 1);
    const int64_t t = qr.size(0);
    DJ_HOST_ASSERT(t >= 1 && t <= 262144, "T must be in [1, 262144]");
    for (const auto* v : {&x, &wqb, &ww, &descale_qr, &descale_wqb, &rope_sin, &rope_cos})
        DJ_HOST_ASSERT(v->device() == device, "all inputs must reside on the same device");
    DJ_HOST_ASSERT(x.dim() == 2 && x.size(0) >= t && x.size(1) == hidden && x.scalar_type() == torch::kBFloat16);
    DJ_HOST_ASSERT(wqb.sizes() == at::IntArrayRef({heads * dim, rank}) && wqb.element_size() == 1);
    DJ_HOST_ASSERT(ww.sizes() == at::IntArrayRef({heads, hidden}) && ww.scalar_type() == torch::kBFloat16);
    DJ_HOST_ASSERT(rope_sin.sizes() == at::IntArrayRef({t, rope}) && rope_cos.sizes() == rope_sin.sizes());
    DJ_HOST_ASSERT(rope_sin.scalar_type() == torch::kFloat && rope_cos.scalar_type() == torch::kFloat);
    DJ_HOST_ASSERT(descale_qr.numel() == t * (rank / 32) && descale_qr.element_size() == 1);
    DJ_HOST_ASSERT(descale_wqb.numel() == heads * dim * (rank / 32) && descale_wqb.element_size() == 1);
    if (!meta) {
        for (const auto* weight : {&wqb, &ww}) {
            DJ_HOST_ASSERT(at_npu::native::get_npu_format(*weight) == ACL_FORMAT_FRACTAL_NZ,
                           "convert wqb and ww to FRACTAL_NZ once when loading weights");
            DJ_HOST_ASSERT(weight->storage_offset() == 0 && weight->is_contiguous());
            // A narrowed view can have the logical shape of a weight but a different NZ row pitch.
            const auto storage = at_npu::native::get_npu_storage_sizes(*weight);
            const int64_t c0 = 32 / weight->element_size();
            DJ_HOST_ASSERT(storage == std::vector<int64_t>({weight->size(1) / c0, weight->size(0) / 16, 16, c0}),
                           "unexpected physical NZ weight shape");
        }
    }
    // Preserve the logical row order for strided ND views. Offset byte views of
    // MX scales can also need a fresh base address for the paired-scale DMA.
    const auto nd = [&](const torch::Tensor& v) {
        if (!meta) {
            const auto fmt = at_npu::native::get_npu_format(v);
            DJ_HOST_ASSERT(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW || fmt == ACL_FORMAT_NHWC,
                           "activation, scale and RoPE inputs must be ND");
        }
        auto result = v.contiguous();
        if (!meta && reinterpret_cast<uintptr_t>(result.data_ptr()) % 32)
            result = result.clone();
        return result;
    };
    const auto x_data = nd(x.narrow(0, 0, t)), qr_data = nd(qr);
    const auto qr_sf = nd(descale_qr), wqb_sf = nd(descale_wqb);
    const auto sin = nd(rope_sin), cos = nd(rope_cos);

    const auto output = [&](const std::optional<torch::Tensor>& dst, at::IntArrayRef shape, at::ScalarType type) {
        if (dst) {
            DJ_HOST_ASSERT(dst->device() == device && dst->sizes() == shape && dst->scalar_type() == type,
                           "preallocated output must have the documented device, shape and dtype");
        }
        return materialize ? torch::empty(shape, qr.options().dtype(type)) : torch::Tensor();
    };
    auto q_result = output(q, {t, heads, dim / 2}, sparse_format ? torch::kInt8 : torch::kByte);
    auto sf_result = sparse_format ? output(descale_q, {t, heads, dim / 64}, torch::kShort)
                                   : output(descale_q, {t, heads, dim / 64, 2}, torch::kByte);
    auto w_result = output(w, {t, heads}, sparse_format ? torch::kBFloat16 : torch::kFloat);
    return {x_data, qr_data, qr_sf, wqb_sf, sin, cos, q_result, sf_result, w_result};
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> indexer_prologue_qw(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, float softmax_scale, const std::optional<torch::Tensor>& q,
    const std::optional<torch::Tensor>& descale_q, const std::optional<torch::Tensor>& w) {
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1, "indexer_prologue_qw requires an NPU");
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    const auto a = prepare(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, q, descale_q, w);
    const auto addr = [meta](const torch::Tensor& v) -> void* { return meta ? nullptr : v.data_ptr(); };
    launch_indexer_prologue_qw(addr(a.x), addr(a.qr), addr(wqb), addr(ww), addr(a.qr_sf), addr(a.wqb_sf),
                               addr(a.sin), addr(a.cos), addr(a.q_result), addr(a.sf_result), addr(a.w_result),
                               qr.size(0), softmax_scale);
    return a.finish(q, descale_q, w);
}

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("indexer_prologue_qw", &indexer_prologue_qw, R"doc(
Project MXFP8 queries, rotate their last 64 channels and quantize to packed MXFP4.
The BF16 weight projection is scaled in FP32. Returns (q, descale_q, w).
Pass FRACTAL_NZ weights and one E8M0 scale per group of 32 input channels.
)doc", py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"), py::arg("descale_qr"),
           py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"), py::kw_only(),
           py::arg("softmax_scale"), py::arg("q") = py::none(), py::arg("descale_q") = py::none(),
           py::arg("w") = py::none());
}

} // namespace deep_gemm::ipqw
