#pragma once

#include "indexer_prologue_qw.hpp"
#include "index_prolog_k.hpp"
#include "../jit_kernels/index_prolog_plan.hpp"

namespace deep_gemm::index_prolog {

inline bool validate_inputs(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& latent, const torch::Tensor& wk,
    const torch::Tensor& norm_weight, const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& slots, const torch::Tensor& index_k_cache, float softmax_scale, double eps) {
    const auto device = qr.device();
    DJ_HOST_ASSERT(latent.device() == device && std::isfinite(softmax_scale));
    for (const auto* v : {&qr, &wqb})
        DJ_HOST_ASSERT(v->scalar_type() == torch::kFloat8_e4m3fn || v->scalar_type() == torch::kByte);
    const bool nz = index_k::validate(latent, wk, norm_weight, positions, cos_sin_cache, slots, index_k_cache, eps);
    // K stores can overlap reads on other blocks. A view of the cache cannot
    // also provide an input or receive another result.
    for (const auto* v : {&x, &qr, &wqb, &ww, &descale_qr, &descale_wqb, &rope_sin, &rope_cos,
                          &latent, &wk, &norm_weight, &positions, &cos_sin_cache, &slots})
        DJ_HOST_ASSERT(!index_k_cache.is_alias_of(*v), "index_k_cache must have distinct storage");
    return nz;
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> forward(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& latent, const torch::Tensor& wk,
    const torch::Tensor& norm_weight, const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& slots, const torch::Tensor& index_k_cache, float softmax_scale, double eps, bool is_neox,
    const std::optional<torch::Tensor>& q, const std::optional<torch::Tensor>& descale_q,
    const std::optional<torch::Tensor>& w) {
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1, "index_prolog requires an NPU");
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    const bool nz = validate_inputs(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                    latent, wk, norm_weight, positions, cos_sin_cache, slots,
                                    index_k_cache, softmax_scale, eps);
    for (const auto* dst : {&q, &descale_q, &w})
        DJ_HOST_ASSERT(!*dst || !index_k_cache.is_alias_of(**dst), "output aliases index_k_cache");
    const auto a = ipqw::prepare(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, q, descale_q, w);
    const uint32_t t = qr.size(0), s = latent.size(0), h = latent.size(1);
    const int blocks = runtime->get_num_sms();
    const auto schedule = plan(t, s, h, blocks, runtime->get_npu_arch());
    const auto code = std::format(R"(
#include <deep_gemm/index_prolog.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::index_prolog::kernel<{}, {}, {}, {}, {}, {}>);
}}
)", h, nz, positions.scalar_type() == torch::kLong, cos_sin_cache.size(1), is_neox, schedule.rows);
    constexpr auto name = "index_prolog";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
    } else {
        const auto kernel = jit->compile(name, code);
        torch::Tensor projected;
        if (s && !schedule.rows)
            projected = torch::empty({s, 128}, latent.options());
        const float hi = static_cast<float>(eps);
        jit->launch(kernel, {.num_blocks = blocks},
                    a.x.data_ptr(), a.qr.data_ptr(), wqb.data_ptr(), ww.data_ptr(), a.qr_sf.data_ptr(),
                    a.wqb_sf.data_ptr(), a.sin.data_ptr(), a.cos.data_ptr(), a.q_result.data_ptr(),
                    a.sf_result.data_ptr(), a.w_result.data_ptr(), latent.data_ptr(), wk.data_ptr(),
                    norm_weight.data_ptr(), positions.data_ptr(), cos_sin_cache.data_ptr(), slots.data_ptr(),
                    index_k_cache.data_ptr(), projected.defined() ? projected.data_ptr() : nullptr,
                    t, s, schedule.k_begin, softmax_scale, uint32_t(index_k_cache.size(1)),
                    uint64_t(index_k_cache.size(0)), uint64_t(index_k_cache.stride(0)),
                    uint64_t(latent.stride(0)), uint64_t(wk.stride(0)), uint64_t(cos_sin_cache.stride(0)),
                    hi, static_cast<float>(eps - hi));
    }
    return std::tuple_cat(a.finish(q, descale_q, w), std::make_tuple(index_k_cache));
}

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("index_prolog", &forward, R"doc(
Project Q/W and update the paged index-K cache in a single mixed kernel.
Accepts the inputs of indexer_prologue_qw followed by those of index_prolog_k.
The number of compressed keys may differ from the number of queries.
Returns (q, descale_q, w, index_k_cache). Use separate storage for the cache.
)doc", py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"), py::arg("descale_qr"),
          py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"), py::arg("latent"),
          py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("slots"), py::arg("index_k_cache"), py::kw_only(), py::arg("softmax_scale"),
          py::arg("eps"), py::arg("is_neox") = false, py::arg("q") = py::none(),
          py::arg("descale_q") = py::none(), py::arg("w") = py::none());
}

} // namespace deep_gemm::index_prolog
