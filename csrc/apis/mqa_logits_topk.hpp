#pragma once

#include <c10/core/DeviceGuard.h>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_jit/utils/exception.hpp>

#include "../jit_kernels/mqa_logits_topk.hpp"
#include "../utils/dtype.hpp"
#include "../utils/math.hpp"

namespace deep_gemm::attention_api {

static uint32_t check_candidate_output(const std::optional<torch::Tensor>& blocks,
                                       const torch::Tensor& q, uint32_t heads, uint32_t dim,
                                       uint32_t max_length, uint32_t topk, uint32_t block_size,
                                       bool allow_fp8 = false) {
    if (!blocks.has_value()) {
        DJ_HOST_ASSERT(block_size == 0, "candidate_block_size requires candidate_blocks");
        return 0;
    }
    DJ_HOST_ASSERT(q.scalar_type() == kPackedFP4 || (allow_fp8 && q.scalar_type() == torch::kFloat8_e4m3fn),
                   "candidate MQA requires packed FP4 or, for dense inputs, FP8 E4M3FN");
    DJ_HOST_ASSERT(heads == 32 && dim == 128 && topk == 512,
                   "candidate MQA requires 32 heads, head_dim=128 and topk=512");
    DJ_HOST_ASSERT((block_size == 8 || block_size == 16) && max_length <= 32768u * block_size,
                   "candidate MQA supports block size 8/16 and up to 32768 blocks per row");
    const auto& out = *blocks;
    DJ_HOST_ASSERT(out.dim() == 2 && out.size(0) == q.size(0) && out.size(1) > 0 &&
                   out.size(1) <= 4096 && out.size(1) % 8 == 0 && out.is_contiguous() &&
                   out.scalar_type() == torch::kInt && out.device() == q.device(),
                   "candidate_blocks must be contiguous int32 [Q, Kblocks] on Q's device, Kblocks multiple of 8");
    return static_cast<uint32_t>(out.size(1));
}

static torch::Tensor fp8_fp4_mqa_logits_topk(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const std::pair<torch::Tensor, torch::Tensor>& kv,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seq_len_k_start,
    const torch::Tensor& cu_seq_len_k_end,
    uint32_t max_seqlen_k, uint32_t topk,
    const std::optional<torch::Tensor>& candidate_blocks, uint32_t candidate_block_size, bool return_global_indices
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
    const auto num_kv_tokens = static_cast<uint32_t>(kv_data.size(0));
    const bool is_fp4 = q_data.scalar_type() == kPackedFP4;
    const auto head_dim_storage = static_cast<uint32_t>(q_data.size(2));
    const uint32_t head_dim = is_fp4 ? head_dim_storage * 2u : head_dim_storage;
    DJ_HOST_ASSERT(num_heads >= 4 and num_heads <= 64 and num_heads % 4 == 0);
    DJ_HOST_ASSERT(head_dim == 64 or head_dim == 128,
                   "Initial Ascend MQA logits kernel supports head_dim=64/128 only");
    DJ_HOST_ASSERT(max_seqlen_k > 0);
    const c10::OptionalDeviceGuard device_guard(runtime->get_dry_run() ? std::nullopt : std::make_optional(q_data.device()));
    DJ_HOST_ASSERT(topk > 0 and topk <= 4096, "MQA TopK expects 1 <= topk <= 4096");
    DJ_HOST_ASSERT(kv_data.device() == q_data.device() and weights.device() == q_data.device()
                   and cu_seq_len_k_start.device() == q_data.device() and cu_seq_len_k_end.device() == q_data.device()
                   and sf_q.has_value() and sf_q->device() == q_data.device() and sf_kv.device() == q_data.device());
    const auto block_topk = check_candidate_output(candidate_blocks, q_data, num_heads, head_dim,
                                                   max_seqlen_k, topk, candidate_block_size, /*allow_fp8=*/true);
    if (return_global_indices) {
        DJ_HOST_ASSERT(is_fp4 && num_heads == 32 && head_dim == 128 && topk == 512 &&
                       max_seqlen_k <= 131072 && kv_data.size(0) <= INT32_MAX,
                       "Global MQA indices require MXFP4 H32 D128 K512 and per-request KV length <= 131072");
    }
    const MQALogitsTopKDesc desc = {
        .is_fp4 = is_fp4,
        .num_q_tokens = num_q_tokens,
        .num_kv_tokens = num_kv_tokens,
        .num_heads = num_heads,
        .head_dim = head_dim,
    };
    const auto [compact, mad_m] = dense_mqa_topk_tile(num_heads, num_q_tokens, max_seqlen_k, topk,
                                                      runtime->get_num_sms());
    const MQALogitsTopKConfig config = {
        .split_kv = 512u,
        .mad_m = mad_m,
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
    // DeepInfer supplies contiguous [Q*H, 2] and [packed_K, 2] SF pairs.
    // Use DN-to-NZ directly for these inputs, retaining the MN-major fallback.
    const bool row_major = (return_global_indices || block_topk != 0) &&
                           sf_q_view.is_contiguous() && sf_kv.is_contiguous();
    if (!row_major && (sf_q_packed.stride(0) != 1 || sf_q_packed.stride(1) != static_cast<int64_t>(num_q_tokens) * num_heads))
        sf_q_packed = sf_q_packed.t().contiguous().t();
    if (!row_major && (sf_kv_packed.stride(0) != 1 || sf_kv_packed.stride(1) != static_cast<int64_t>(num_kv_tokens)))
        sf_kv_packed = sf_kv_packed.t().contiguous().t();

    const auto output_stride = align(topk, 8u);
    auto tokens = torch::empty_strided({num_q_tokens, topk}, {output_stride, 1},
                                       q_data.options().dtype(torch::kInt));
    if (num_q_tokens == 0)
        return tokens;

    if (block_topk || return_global_indices) {
        launch_mqa_candidate_topk(config.launch_options, is_fp4, num_q_tokens, num_kv_tokens, 0, candidate_block_size, block_topk,
                                  weights.stride(0), 0, 0, q_data.data_ptr(), kv_data.data_ptr(),
                                  sf_q_packed.data_ptr(), sf_kv_packed.data_ptr(), weights.data_ptr(),
                                  cu_seq_len_k_start.data_ptr(), cu_seq_len_k_end.data_ptr(), nullptr,
                                  tokens.data_ptr(), block_topk ? candidate_blocks->data_ptr() : nullptr,
                                  max_seqlen_k, row_major, return_global_indices);
        return tokens;
    }
    launch_mqa_logits_topk(desc, config, static_cast<uint32_t>(weights.stride(0)), output_stride,
                           q_data.data_ptr(), kv_data.data_ptr(), sf_q_packed.data_ptr(), sf_kv_packed.data_ptr(),
                           weights.data_ptr(), tokens.data_ptr(), cu_seq_len_k_start.data_ptr(),
                           cu_seq_len_k_end.data_ptr(), topk, compact);
    return tokens;
}

static void register_mqa_logits_topk(pybind11::module_& m) {
    namespace py = pybind11;
    m.attr("mqa_topk_supports_candidates") = true;
    m.attr("mqa_topk_supports_dense_fp8_candidates") = true;
    m.attr("mqa_topk_supports_global_indices") = true;
    m.def("fp8_fp4_mqa_logits_topk", fp8_fp4_mqa_logits_topk, R"doc(
Q and KV must both be packed MXFP4 E2M1 (two values per int8) or both MXFP8 E4M3FN.
Both support dense candidate output. Global token indices require MXFP4.
Select sequence-local token positions padded with INT_MAX by default. Optional candidate_blocks is a separate int32
output for ascending block IDs, padded with -1. Each block uses its maximum BF16
score and the last nonempty block always wins. Blocks start at the query's KV start.
For local outputs, ties favor earlier token and block positions within the row.
For MXFP4 H32 D128 K512, return_global_indices=True adds each row's start to
valid token IDs and pads with -1. Ties follow DeepSelect. Block IDs stay local.
The caller must provide 0 <= start <= end <= packed_K and end-start <= max_seqlen_k.
Dense candidate selection accepts a per-row bound of 131088 even for larger packed K.
Global output requires max_seqlen_k <= 131072.
)doc",
          py::arg("q"), py::arg("kv"), py::arg("weights"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"),
          py::arg("max_seqlen_k"), py::arg("topk"),
          py::arg("candidate_blocks") = py::none(), py::arg("candidate_block_size") = 0,
          py::arg("return_global_indices") = false);
}

} // namespace deep_gemm::attention_api
