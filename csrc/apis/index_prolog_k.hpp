#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <optional>
#include <vector>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include "../jit/jit.hpp"

namespace deep_gemm::index_k {

static bool validate(
    const torch::Tensor& latent, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin, const torch::Tensor& slots,
    const torch::Tensor& cache, double eps) {
    const auto device = latent.device();
    const bool meta = latent.is_meta() && runtime->get_dry_run();
    for (const auto* t : {&wk, &norm_weight, &positions, &cos_sin, &slots, &cache})
        DJ_HOST_ASSERT(t->device() == device);
    DJ_HOST_ASSERT(latent.dim() == 2 && latent.scalar_type() == torch::kBFloat16 && latent.stride(1) == 1);
    const int64_t t = latent.size(0), h = latent.size(1);
    DJ_HOST_ASSERT(t <= INT32_MAX && h > 0 && h <= INT32_MAX && h % 16 == 0);
    DJ_HOST_ASSERT(wk.sizes() == at::IntArrayRef({128, h}) && wk.scalar_type() == torch::kBFloat16);
    DJ_HOST_ASSERT(norm_weight.sizes() == at::IntArrayRef({128}) && norm_weight.is_contiguous());
    DJ_HOST_ASSERT(norm_weight.scalar_type() == torch::kBFloat16);
    DJ_HOST_ASSERT(positions.sizes() == at::IntArrayRef({t}) && positions.is_contiguous());
    DJ_HOST_ASSERT(positions.scalar_type() == torch::kInt || positions.scalar_type() == torch::kLong);
    DJ_HOST_ASSERT(cos_sin.dim() == 2 && cos_sin.scalar_type() == torch::kFloat && cos_sin.stride(1) == 1);
    const int64_t dr = cos_sin.size(1);
    DJ_HOST_ASSERT(dr == 64 || dr == 128);
    DJ_HOST_ASSERT(slots.sizes() == at::IntArrayRef({t}) && slots.is_contiguous() && slots.scalar_type() == torch::kInt);
    DJ_HOST_ASSERT(cache.dim() == 4 && cache.size(2) == 1 && cache.size(3) == 68 && cache.scalar_type() == torch::kByte);
    const int64_t pages = cache.size(0), b = cache.size(1);
    DJ_HOST_ASSERT(b > 0 && b <= INT32_MAX && (pages > 0 || t == 0));
    DJ_HOST_ASSERT(cache.stride(3) == 1 && (b == 1 || cache.stride(1) == 68));
    DJ_HOST_ASSERT(pages <= 1 || cache.stride(0) >= b * 68);
    DJ_HOST_ASSERT(std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0);
    bool nz = false;
    if (!meta) {
        for (const auto* v : {&latent, &norm_weight, &positions, &cos_sin, &slots, &cache}) {
            const auto fmt = at_npu::native::get_npu_format(*v);
            DJ_HOST_ASSERT(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW || fmt == ACL_FORMAT_NHWC);
        }
        const auto fmt = at_npu::native::get_npu_format(wk);
        nz = fmt == ACL_FORMAT_FRACTAL_NZ;
        if (nz) {
            DJ_HOST_ASSERT(wk.storage_offset() == 0 && wk.is_contiguous());
            DJ_HOST_ASSERT(at_npu::native::get_npu_storage_sizes(wk) == std::vector<int64_t>({h / 16, 8, 16, 16}));
        } else {
            DJ_HOST_ASSERT((fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW || fmt == ACL_FORMAT_NHWC) && wk.stride(1) == 1);
        }
    }
    return nz;
}

static torch::Tensor index_prolog_k(
    const torch::Tensor& latent, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin, const torch::Tensor& slots,
    const torch::Tensor& cache, double eps, bool is_neox) {
    const auto device = latent.device();
    const bool meta = latent.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1);
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    const bool nz = validate(latent, wk, norm_weight, positions, cos_sin, slots, cache, eps);
    const int64_t t = latent.size(0), h = latent.size(1), dr = cos_sin.size(1);
    const int64_t pages = cache.size(0), b = cache.size(1);
    if (t == 0)
        return cache;
    // Two-row Decode tiles spread small batches across Cubes. Larger tiles amortize
    // the projection setup while keeping both Vector subcores busy.
    const int rows = h == 512 && t <= 8192 ? (t <= 256 ? 2 : 32) : 0;
    const auto code = std::format(R"(
#include <deep_gemm/index_prolog_k.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::index_k::kernel<{}, {}, {}, {}, {}, {}>);
}}
)", h, nz, positions.scalar_type() == torch::kLong, dr, is_neox, rows);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("index_prolog_k", code);
        return cache;
    }
    const auto kernel = jit->compile("index_prolog_k", code);
    torch::Tensor projected;
    if (!rows)
        projected = torch::empty({t, 128}, latent.options());
    const int tile_rows = rows ? rows : 16;
    const int cores = static_cast<int>(std::min<int64_t>(runtime->get_num_sms(), (t + tile_rows - 1) / tile_rows));
    const float eps_hi = static_cast<float>(eps);
    jit->launch(kernel, {.num_blocks = cores}, latent.data_ptr(), wk.data_ptr(), norm_weight.data_ptr(),
                positions.data_ptr(), cos_sin.data_ptr(), slots.data_ptr(), cache.data_ptr(), rows ? nullptr : projected.data_ptr(),
                uint32_t(t), uint32_t(b), uint64_t(pages), uint64_t(cache.stride(0)), uint64_t(latent.stride(0)),
                uint64_t(wk.stride(0)), uint64_t(cos_sin.stride(0)), eps_hi, static_cast<float>(eps - eps_hi));
    return cache;
}

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("index_prolog_k", &index_prolog_k, R"doc(
Project BF16 latent[T,H] using wk[128,H] (ND or FRACTAL_NZ), normalize, rotate
the last 64 or 128 channels using positions and FP32 [cos | sin] table rows and quantize to MXFP4.
Update and return the DeepInfer uint8 cache[pages,B,1,68] in place. Each page
contains B packed 64-byte keys followed by B four-byte UE8M0 scale vectors.
Positions for written slots must index rows of cos_sin_cache.
Negative and out-of-range slots are skipped. The last token wins at repeated slots.
)doc", py::arg("latent"), py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("slots"), py::arg("index_k_cache"), py::kw_only(), py::arg("eps"), py::arg("is_neox") = false);
}

} // namespace deep_gemm::index_k