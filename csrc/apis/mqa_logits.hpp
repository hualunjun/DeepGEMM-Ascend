#pragma once

#include <c10/core/DeviceGuard.h>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_jit/utils/exception.hpp>

#include "../jit_kernels/mqa_logits.hpp"
#include "../utils/dtype.hpp"
#include "../utils/math.hpp"

namespace deep_gemm::mqa_logits_api {

static uint32_t get_logits_stride(uint32_t num_logits) {
    constexpr uint32_t kStrideAlignBytes = 512;
    const uint32_t align_elems = kStrideAlignBytes / c10::elementSize(torch::kBFloat16);
    return ceil_div(num_logits, align_elems) * align_elems;
}

static torch::Tensor fp8_fp4_mqa_logits(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const std::pair<torch::Tensor, torch::Tensor>& kv,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seq_len_k_start,
    const torch::Tensor& cu_seq_len_k_end,
    uint32_t max_seqlen_k
) {
    const auto& q_data = q.first;
    const auto& sf_q = q.second;
    const auto& kv_data = kv.first;
    const auto& sf_kv = kv.second;

    DJ_HOST_ASSERT(q_data.dim() == 3);
    DJ_HOST_ASSERT(kv_data.dim() == 2);
    DJ_HOST_ASSERT(weights.dim() == 2);
    DJ_HOST_ASSERT(cu_seq_len_k_start.is_contiguous() and cu_seq_len_k_end.is_contiguous());
    DJ_HOST_ASSERT(cu_seq_len_k_start.scalar_type() == torch::kInt and cu_seq_len_k_end.scalar_type() == torch::kInt);
    DJ_HOST_ASSERT(weights.scalar_type() == torch::kBFloat16, "Ascend MQA logits expects bf16 weights");

    const auto num_q_tokens = static_cast<uint32_t>(q_data.size(0));
    const auto num_heads = static_cast<uint32_t>(q_data.size(1));
    const uint32_t head_dim = q_data.scalar_type() == kPackedFP4 ? static_cast<uint32_t>(q_data.size(2)) * 2u : static_cast<uint32_t>(q_data.size(2));
    const auto num_kv_tokens = static_cast<uint32_t>(kv_data.size(0));
    const bool is_fp4 = q_data.scalar_type() == kPackedFP4;
    const uint32_t head_dim_storage = is_fp4 ? head_dim / 2u : head_dim;
    DJ_HOST_ASSERT(num_heads >= 4 and num_heads <= 64 and num_heads % 4 == 0);
    DJ_HOST_ASSERT(head_dim == 64 or head_dim == 128,
                   "Initial Ascend MQA logits kernel supports head_dim=64/128 only");
    DJ_HOST_ASSERT(max_seqlen_k > 0);
    const MQALogitsDesc desc = {
        .is_fp4 = is_fp4,
        .num_q_tokens = num_q_tokens,
        .num_kv_tokens = num_kv_tokens,
        .num_heads = num_heads,
        .head_dim = head_dim,
    };
    const MQALogitsConfig config = {
        .split_kv = 512u,
        .mad_m = 64u / num_heads * num_heads,
        .num_cd_stages = 2u,
        .num_q_stages = 2u,
        .num_kv_stages = 4u,
        .launch_options = {.num_blocks = runtime->get_num_sms()},
    };
    DJ_HOST_ASSERT(weights.size(0) == num_q_tokens and weights.size(1) == num_heads and weights.stride(1) == 1);
    DJ_HOST_ASSERT(cu_seq_len_k_start.numel() == num_q_tokens and cu_seq_len_k_end.numel() == num_q_tokens);
    DJ_HOST_ASSERT(q_data.is_contiguous() and kv_data.is_contiguous());
    DJ_HOST_ASSERT(kv_data.size(1) == head_dim_storage);

    DJ_HOST_ASSERT((q_data.scalar_type() == torch::kFloat8_e4m3fn and kv_data.scalar_type() == torch::kFloat8_e4m3fn) or
                   (q_data.scalar_type() == kPackedFP4 and kv_data.scalar_type() == kPackedFP4));
    DJ_HOST_ASSERT(sf_q.has_value(), "MQA logits requires Q scale factors");

    // TODO (important): refactor SF
    auto sf_q_view = sf_q.value();
    if (sf_q_view.dim() == 3) {
        DJ_HOST_ASSERT(sf_q_view.size(0) == num_q_tokens and sf_q_view.size(1) == num_heads);
        sf_q_view = sf_q_view.reshape({static_cast<int64_t>(num_q_tokens) * num_heads, sf_q_view.size(2)});
    }
    DJ_HOST_ASSERT(sf_q_view.scalar_type() == torch::kShort and sf_kv.scalar_type() == torch::kShort);
    DJ_HOST_ASSERT(sf_q_view.dim() == 2 and sf_q_view.size(0) == num_q_tokens * num_heads and
                   sf_q_view.size(1) == head_dim / 64);
    DJ_HOST_ASSERT(sf_kv.dim() == 2 and sf_kv.size(0) == num_kv_tokens and sf_kv.size(1) == head_dim / 64);
    auto sf_q_packed = sf_q_view;
    auto sf_kv_packed = sf_kv;
    if (sf_q_packed.stride(0) != 1 or sf_q_packed.stride(1) != static_cast<int64_t>(num_q_tokens) * num_heads)
        sf_q_packed = sf_q_packed.t().contiguous().t();
    if (sf_kv_packed.stride(0) != 1 or sf_kv_packed.stride(1) != static_cast<int64_t>(num_kv_tokens))
        sf_kv_packed = sf_kv_packed.t().contiguous().t();

    const uint32_t logits_stride = get_logits_stride(max_seqlen_k);
    auto logits = torch::empty_strided({num_q_tokens, max_seqlen_k}, {logits_stride, 1}, q_data.options().dtype(torch::kBFloat16));

    deep_gemm::launch_mqa_logits(desc, config, static_cast<uint32_t>(weights.stride(0)), logits_stride,
                                 q_data.data_ptr(), kv_data.data_ptr(), sf_q_packed.data_ptr(), sf_kv_packed.data_ptr(),
                                 weights.data_ptr(), logits.data_ptr(), cu_seq_len_k_start.data_ptr(),
                                 cu_seq_len_k_end.data_ptr());
    return logits;
}

static void register_mqa_logits(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("fp8_fp4_mqa_logits", fp8_fp4_mqa_logits,
          py::arg("q"), py::arg("kv"), py::arg("weights"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"),
          py::arg("max_seqlen_k"));
}

} // namespace deep_gemm::mqa_logits_api
