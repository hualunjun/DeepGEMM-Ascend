#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include "../jit_kernels/mega_compressor.hpp"

namespace deep_gemm::mega_compressor {

using OptionalTensor = std::optional<torch::Tensor>;

static torch::Tensor run(
    const torch::Tensor& x, const torch::Tensor& wkv, const OptionalTensor& wgate,
    const OptionalTensor& state_cache, const torch::Tensor& norm_weight, const torch::Tensor& start_pos,
    const torch::Tensor& positions_c, const torch::Tensor& slot_mapping_store_ca,
    const torch::Tensor& cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const OptionalTensor& state_block_table, const OptionalTensor& cu_seqlens,
    const OptionalTensor& seqused, const OptionalTensor& cu_compressed_seqlens,
    uint32_t cmp_ratio, float norm_eps, bool is_neox_style) {
    const auto device = x.device();
    const bool meta = x.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1, "mega_compressor requires an NPU");
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    const auto check = [&](const torch::Tensor& t, torch::ScalarType type, at::IntArrayRef shape, bool dense = true) {
        DJ_HOST_ASSERT(t.device() == device && t.scalar_type() == type && t.sizes() == shape);
        DJ_HOST_ASSERT(!dense || t.is_contiguous(), "expected contiguous ND input");
        if (!meta) {
            const auto format = at_npu::native::get_npu_format(t);
            DJ_HOST_ASSERT(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NHWC,
                           "mega_compressor requires unblocked tensors");
        }
    };
    constexpr int64_t dim = 512, max_index = std::numeric_limits<int32_t>::max();
    DJ_HOST_ASSERT(x.dim() == 2 || x.dim() == 3);
    DJ_HOST_ASSERT(cmp_ratio == 1 || cmp_ratio == 2);
    DJ_HOST_ASSERT(std::isfinite(norm_eps) && norm_eps > 0.f);
    const auto hidden = x.size(-1);
    DJ_HOST_ASSERT(hidden > 0 && hidden <= max_index && hidden % 128 == 0);
    const auto tokens = x.numel() / hidden;
    const auto batch = start_pos.numel();
    DJ_HOST_ASSERT(batch < max_index && tokens <= max_index);
    if (x.dim() == 2) {
        DJ_HOST_ASSERT(cu_seqlens.has_value(), "TH input requires cu_seqlens");
        check(*cu_seqlens, torch::kInt, {batch + 1});
    } else {
        DJ_HOST_ASSERT(x.size(0) == batch && !cu_seqlens, "BSH input uses its fixed sequence length");
    }
    check(x, torch::kBFloat16, x.sizes());
    check(wkv, torch::kBFloat16, {dim, hidden});
    if (wgate) check(*wgate, torch::kBFloat16, {dim, hidden});
    check(norm_weight, torch::kBFloat16, {dim});
    check(start_pos, torch::kInt, {batch});
    if (seqused) check(*seqused, torch::kInt, {batch});
    DJ_HOST_ASSERT(cmp_ratio == 1 || (state_cache && wgate), "C2 requires gate weights and ring state");
    DJ_HOST_ASSERT(state_cache.has_value() == state_block_table.has_value());

    Args a{};
    const auto addr = [meta](const torch::Tensor& t) -> uintptr_t {
        return meta ? 0 : reinterpret_cast<uintptr_t>(t.data_ptr());
    };
    if (state_cache) {
        const auto& st = *state_cache;
        DJ_HOST_ASSERT(wgate && (st.dim() == 3 || st.dim() == 4));
        const auto blocks = st.size(0), ring = st.size(1);
        DJ_HOST_ASSERT(blocks > 0 && blocks <= max_index && ring > 0 && ring <= max_index);
        if (st.dim() == 4) {
            check(st, torch::kFloat, {blocks, ring, 2, dim}, false);
            DJ_HOST_ASSERT(st.stride(2) == dim);
            a.state_gate_first = 1;
        } else {
            check(st, torch::kFloat, {blocks, ring, 2 * dim}, false);
        }
        DJ_HOST_ASSERT(st.stride(-1) == 1 && st.stride(1) == 2 * dim && st.stride(0) >= ring * 2 * dim);
        const auto entries = state_block_table->numel();
        DJ_HOST_ASSERT(entries == batch || (!cu_compressed_seqlens && entries == tokens));
        check(*state_block_table, torch::kInt, {entries});
        a.blocks_per_token = entries != batch;
        a.state_blocks = blocks;
        a.ring_size = ring;
        a.state_stride = st.stride(0);
        a.state = addr(st);
        a.blocks = addr(*state_block_table);
    }
    const auto out_rows = positions_c.numel();
    DJ_HOST_ASSERT(out_rows <= max_index);
    if (cu_compressed_seqlens) {
        check(*cu_compressed_seqlens, torch::kInt, {batch + 1});
    } else {
        DJ_HOST_ASSERT(out_rows == tokens, "decode positions and slots must have one entry per input row");
    }
    DJ_HOST_ASSERT(positions_c.scalar_type() == torch::kInt || positions_c.scalar_type() == torch::kLong);
    check(positions_c, positions_c.scalar_type(), {out_rows});
    check(slot_mapping_store_ca, torch::kInt, {out_rows});
    DJ_HOST_ASSERT(cos_sin_cache.dim() == 2);
    const auto trig_rows = cos_sin_cache.size(0), rotary_dim = cos_sin_cache.size(1);
    DJ_HOST_ASSERT(trig_rows > 0 && trig_rows <= max_index && (rotary_dim == 64 || rotary_dim == 128));
    check(cos_sin_cache, torch::kFloat, {trig_rows, rotary_dim});
    DJ_HOST_ASSERT(cmp_kv_cache.dim() == 4);
    const auto pages = cmp_kv_cache.size(0), page_size = cmp_kv_cache.size(1), width = cmp_kv_cache.size(3);
    DJ_HOST_ASSERT(pages >= 1 && pages <= max_index && page_size >= 1 && page_size <= max_index);
    DJ_HOST_ASSERT(width == 288 || width == 528, "expected DeepInfer FP4 or FP8 main KV cache");
    check(cmp_kv_cache, torch::kByte, {pages, page_size, 1, width}, false);
    DJ_HOST_ASSERT(cmp_kv_cache.stride(-1) == 1 && cmp_kv_cache.stride(1) == width
                   && cmp_kv_cache.stride(0) >= page_size * width);
    auto output = torch::empty({out_rows, dim}, x.options());
    if (batch == 0) {
        DJ_HOST_ASSERT(tokens == 0 && out_rows == 0);
        return output;
    }
    const auto scratch = torch::empty({tokens, 2 * dim}, x.options().dtype(torch::kFloat));
    a.x = addr(x);
    a.wkv = addr(wkv);
    a.wgate = wgate ? addr(*wgate) : 0;
    a.scratch = addr(scratch);
    a.gamma = addr(norm_weight);
    a.cu = cu_seqlens ? addr(*cu_seqlens) : 0;
    a.used = seqused ? addr(*seqused) : 0;
    a.starts = addr(start_pos);
    a.cu_out = cu_compressed_seqlens ? addr(*cu_compressed_seqlens) : 0;
    a.positions = addr(positions_c);
    a.pos64 = positions_c.scalar_type() == torch::kLong;
    a.slots = addr(slot_mapping_store_ca);
    a.trig = addr(cos_sin_cache);
    a.cache = addr(cmp_kv_cache);
    a.out = addr(output);
    a.tokens = tokens;
    a.batch = batch;
    a.out_rows = out_rows;
    a.trig_rows = trig_rows;
    a.pages = pages;
    a.page_size = page_size;
    a.page_stride = cmp_kv_cache.stride(0);
    a.eps = norm_eps;

    auto cores = runtime->get_num_sms();
    aclrtStream stream = nullptr;
    if (!runtime->get_dry_run()) {
        stream = get_current_npu_stream();
        uint32_t limit = 0;
        if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_CUBE_CORE, &limit) == ACL_SUCCESS && limit)
            cores = std::min(cores, static_cast<int>(limit));
        if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &limit) == ACL_SUCCESS && limit)
            cores = std::min(cores, static_cast<int>(limit / 2));
    }
    DJ_HOST_ASSERT(cores > 0, "mega_compressor requires a Cube core and two Vector cores");
    launch(a, hidden, cmp_ratio, width, rotary_dim, is_neox_style, cores, stream);
    return output;
}

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("mega_compressor", &run,
          "Compress BF16 KV, return pre-RoPE RMSNorm rows and store quantized rotated rows in cmp_kv_cache.",
          py::arg("x"), py::arg("wkv"), py::arg("wgate"), py::arg("state_cache"), py::arg("norm_weight"),
          py::arg("start_pos"), py::arg("positions_c"), py::arg("slot_mapping_store_ca"),
          py::arg("cos_sin_cache"), py::arg("cmp_kv_cache"), py::kw_only(),
          py::arg("state_block_table") = py::none(), py::arg("cu_seqlens") = py::none(),
          py::arg("seqused") = py::none(), py::arg("cu_compressed_seqlens") = py::none(),
          py::arg("cmp_ratio") = 2, py::arg("norm_eps") = 1e-6, py::arg("is_neox_style") = false);
}

} // namespace deep_gemm::mega_compressor
