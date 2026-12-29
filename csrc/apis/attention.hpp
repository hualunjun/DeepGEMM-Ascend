#pragma once

#include <c10/core/DeviceGuard.h>
#include <limits>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_jit/utils/exception.hpp>

#include "../jit_kernels/mqa_logits.hpp"
#include "../jit_kernels/paged_sparse_mqa_logits.hpp"
#include "../jit_kernels/sparse_mqa_logits.hpp"
#include "../utils/dtype.hpp"
#include "../utils/layout.hpp"
#include "../utils/math.hpp"

namespace deep_gemm::attention_api {

namespace py = pybind11;

static uint32_t get_logits_stride(uint32_t num_logits) {
    constexpr uint32_t kStrideAlignBytes = 512;
    const uint32_t align_elems = kStrideAlignBytes / c10::elementSize(torch::kBFloat16);
    return ceil_div(num_logits, align_elems) * align_elems;
}

static void validate_sparse_indices(const torch::Tensor& sparse_kv_block_indices,
                                    at::ScalarType qk_dtype, uint32_t sparse_block_kv) {
    DJ_HOST_ASSERT(runtime->get_dry_run() or sparse_kv_block_indices.device().type() == c10::DeviceType::PrivateUse1);
    DJ_HOST_ASSERT(sparse_kv_block_indices.dim() == 2 and sparse_kv_block_indices.scalar_type() == torch::kInt and sparse_kv_block_indices.is_contiguous());
    DJ_HOST_ASSERT(sparse_kv_block_indices.size(0) > 0 and sparse_kv_block_indices.size(0) <= std::numeric_limits<int32_t>::max());
    DJ_HOST_ASSERT(sparse_kv_block_indices.size(1) > 0 and sparse_kv_block_indices.size(1) <= 4096);
    DJ_HOST_ASSERT(qk_dtype == torch::kFloat8_e4m3fn or qk_dtype == kPackedFP4);
    DJ_HOST_ASSERT(sparse_block_kv == 8 or sparse_block_kv == 16);
}

static void check_sparse_mqa_q_and_weights(const torch::Tensor& q, const std::optional<torch::Tensor>& q_sf,
                                           const torch::Tensor& weights, int64_t num_q_tokens, int64_t num_heads) {
    DJ_HOST_ASSERT(runtime->get_dry_run() or q.device().type() == c10::DeviceType::PrivateUse1);
    DJ_HOST_ASSERT(q.is_contiguous());
    DJ_HOST_ASSERT(q.scalar_type() == kPackedFP4 or q.scalar_type() == torch::kFloat8_e4m3fn);
    DJ_HOST_ASSERT(q.size(-1) == layout::sparse_mqa::kHeadDim / (q.scalar_type() == kPackedFP4 ? 2 : 1));
    DJ_HOST_ASSERT(weights.device() == q.device() and weights.scalar_type() == torch::kBFloat16 and
                   weights.dim() == 2 and weights.size(0) == num_q_tokens and weights.size(1) == num_heads and
                   weights.stride(1) == 1 and weights.stride(0) <= std::numeric_limits<uint32_t>::max());
    DJ_HOST_ASSERT(q_sf.has_value());
    const auto& sf_q = q_sf.value();
    const int64_t num_qh_rows = num_q_tokens * num_heads;
    DJ_HOST_ASSERT(sf_q.scalar_type() == torch::kShort and sf_q.device() == q.device());
    DJ_HOST_ASSERT(sf_q.numel() == num_qh_rows * 2 and sf_q.size(-1) == 2);
    DJ_HOST_ASSERT(sf_q.is_contiguous(), "sparse Q scales must be contiguous");
}

// Only the context-derived prefix is used; its block IDs must be strictly increasing and in range.
// Block i starts at i * sparse_block_kv + ks % sparse_block_kv. Padding may repeat.
// These device-data contracts are caller-owned and are not checked at runtime.
static torch::Tensor get_sparse_mqa_logits_metadata(
    const torch::Tensor& cu_seq_len_k_start, const torch::Tensor& cu_seq_len_k_end,
    uint32_t num_kv_tokens, const torch::Tensor& sparse_kv_block_indices,
    at::ScalarType qk_dtype, uint32_t sparse_block_kv, bool relative_blocks) {
    using namespace layout::sparse_mqa_logits;
    validate_sparse_indices(sparse_kv_block_indices, qk_dtype, sparse_block_kv);
    const auto [num_q_tokens, num_max_sparse_blocks] = get_shape<2>(sparse_kv_block_indices);
    for (const auto& bounds : {cu_seq_len_k_start, cu_seq_len_k_end}) {
        DJ_HOST_ASSERT(bounds.dim() == 1 and bounds.numel() == num_q_tokens and bounds.is_contiguous());
        DJ_HOST_ASSERT(bounds.scalar_type() == torch::kInt and bounds.device() == sparse_kv_block_indices.device());
    }
    DJ_HOST_ASSERT(num_kv_tokens > 0 and num_kv_tokens <= std::numeric_limits<int32_t>::max());
    const SparseMQALayout layout(
        num_q_tokens, num_max_sparse_blocks, std::min<uint32_t>(runtime->get_num_sms(), num_q_tokens), sparse_block_kv);
    auto metadata = torch::empty({static_cast<int64_t>(layout.size_bytes / sizeof(uint32_t))}, sparse_kv_block_indices.options());
    const c10::OptionalDeviceGuard device_guard(runtime->get_dry_run() ? std::nullopt : std::make_optional(sparse_kv_block_indices.device()));
    launch_sparse_mqa_logits_metadata(
        layout, num_kv_tokens,
        sparse_kv_block_indices.data_ptr(), cu_seq_len_k_start.data_ptr(), cu_seq_len_k_end.data_ptr(),
        metadata.data_ptr(), relative_blocks);
    return metadata;
}

// Only the context-derived prefix is used; its logical block IDs must be strictly increasing and in range.
// Queries of a request must be consecutive and agree on the page mapping; referenced pages must exist.
// These device-data contracts are caller-owned and are not checked at runtime. Padding may repeat.
static torch::Tensor get_paged_sparse_mqa_logits_metadata(
    const torch::Tensor& context_lens, const torch::Tensor& block_table, const torch::Tensor& indices,
    uint32_t page_kv, const torch::Tensor& sparse_kv_block_indices,
    at::ScalarType qk_dtype, uint32_t sparse_block_kv) {
    using namespace layout::paged_sparse_mqa_logits;
    validate_sparse_indices(sparse_kv_block_indices, qk_dtype, sparse_block_kv);
    const auto [num_q_tokens, num_max_sparse_blocks] = get_shape<2>(sparse_kv_block_indices);
    const bool is_fp4 = qk_dtype == kPackedFP4;
    DJ_HOST_ASSERT(page_kv == 64 or page_kv == 128);
    DJ_HOST_ASSERT(num_max_sparse_blocks % (page_kv / sparse_block_kv) == 0);
    const uint32_t num_ai_cores = runtime->get_num_sms();
    DJ_HOST_ASSERT(context_lens.dim() == 1 and context_lens.numel() == num_q_tokens and
                   context_lens.scalar_type() == torch::kInt and context_lens.is_contiguous());
    DJ_HOST_ASSERT(indices.dim() == 1 and indices.numel() == num_q_tokens and
                   indices.scalar_type() == torch::kInt and indices.is_contiguous());
    DJ_HOST_ASSERT(block_table.dim() == 2 and block_table.size(0) == num_q_tokens and block_table.size(1) > 0);
    DJ_HOST_ASSERT(block_table.scalar_type() == torch::kInt and block_table.stride(1) == 1);
    DJ_HOST_ASSERT(block_table.stride(0) <= std::numeric_limits<uint32_t>::max());
    DJ_HOST_ASSERT(context_lens.device() == sparse_kv_block_indices.device() and
                   block_table.device() == sparse_kv_block_indices.device() and indices.device() == sparse_kv_block_indices.device());
    const c10::OptionalDeviceGuard device_guard(runtime->get_dry_run() ? std::nullopt : std::make_optional(sparse_kv_block_indices.device()));
    const PagedSparseMQALayout layout(num_q_tokens, num_max_sparse_blocks, sparse_block_kv, page_kv, num_ai_cores, is_fp4);
    const auto options = sparse_kv_block_indices.options().dtype(torch::kByte);
    auto metadata = torch::empty({static_cast<int64_t>(layout.size_bytes)}, options);
    const uint64_t range_costs_offset = align(num_q_tokens * sizeof(QBlockStats), kMetadataAlignmentBytes);
    auto scratch = torch::empty({static_cast<int64_t>(range_costs_offset + align(2 * num_ai_cores * sizeof(uint64_t), kMetadataAlignmentBytes))}, options);
    // Scratch is allocated and consumed on the current stream; only metadata survives prepare.
    launch_paged_sparse_mqa_metadata(layout, sparse_kv_block_indices.data_ptr(), context_lens.data_ptr(),
        indices.data_ptr(), block_table.data_ptr(), runtime->get_dry_run() ? nullptr : metadata.data_ptr<uint8_t>(), scratch.data_ptr(),
        runtime->get_dry_run() ? nullptr : scratch.data_ptr<uint8_t>() + range_costs_offset, block_table.stride(0));
    return metadata;
}


// NOTES: FIRST caches KV in metadata; REUSE reads this snapshot, not the current raw KV.
// Regenerate metadata after changing KV contents, even if the sparse indices are unchanged.
template <bool kSelect>
static torch::Tensor paged_sparse_mqa_logits_forward(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const torch::Tensor& raw_kv, const torch::Tensor& weights,
    const torch::Tensor& metadata, bool is_first, uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv, uint32_t topk,
    const PagedSparseProjection* projection = nullptr) {
    using namespace layout::paged_sparse_mqa_logits;
    const auto& q_data = q.first;
    DJ_HOST_ASSERT(q_data.dim() == 4 and q_data.size(1) == 1);
    const uint32_t num_q_tokens = q_data.size(0);
    const uint32_t num_heads = q_data.size(2);
    DJ_HOST_ASSERT(num_q_tokens > 0);
    const bool is_fp4 = q_data.scalar_type() == kPackedFP4;
    const uint32_t qk_data_bytes = is_fp4 ? kHeadDim / 2 : kHeadDim;
    const uint32_t token_bytes = qk_data_bytes + kSparseSFBytes;
    DJ_HOST_ASSERT(num_heads > 0 and num_heads <= kNumMaxHeads and num_heads % 4 == 0);
    DJ_HOST_ASSERT(sparse_block_kv == 8 or sparse_block_kv == 16);
    if constexpr (kSelect)
        DJ_HOST_ASSERT(topk > 0 and topk <= 4096, "paged sparse MQA TopK expects 1 <= topk <= 4096");

    check_sparse_mqa_q_and_weights(q_data, q.second, weights, num_q_tokens, num_heads);
    const auto& sf_q = q.second.value();

    // MQA pages store [page DATA | page SF], matching use_ascend_kv_layout=False.
    // The 4D shape describes page capacity, not interleaved token strides.
    DJ_HOST_ASSERT(raw_kv.device() == q_data.device() and raw_kv.dim() == 4 and
                   raw_kv.scalar_type() == torch::kByte);
    const uint32_t page_kv = raw_kv.size(1);
    DJ_HOST_ASSERT(page_kv == 64 or page_kv == 128);
    DJ_HOST_ASSERT(num_max_sparse_blocks % (page_kv / sparse_block_kv) == 0);
    DJ_HOST_ASSERT(raw_kv.size(0) > 0 and raw_kv.size(2) == 1 and
                   raw_kv.size(3) == token_bytes);
    DJ_HOST_ASSERT(raw_kv.stride(3) == 1 and raw_kv.stride(1) == token_bytes and
                   raw_kv.stride(0) >= static_cast<int64_t>(page_kv) * token_bytes and
                   raw_kv.stride(0) % kSparseSFBytes == 0);
    DJ_HOST_ASSERT(raw_kv.size(0) <= std::numeric_limits<uint32_t>::max() / page_kv);

    const PagedSparseMQALayout layout(
        num_q_tokens, num_max_sparse_blocks, sparse_block_kv, page_kv,
        static_cast<uint32_t>(runtime->get_num_sms()), is_fp4);
    DJ_HOST_ASSERT(metadata.device() == q_data.device() and metadata.scalar_type() == torch::kByte and
                   metadata.dim() == 1 and metadata.is_contiguous() and
                   metadata.numel() == static_cast<int64_t>(layout.size_bytes),
                   "metadata does not match the current paged sparse MQA configuration");
    const c10::OptionalDeviceGuard device_guard(runtime->get_dry_run() ? std::nullopt : std::make_optional(q_data.device()));
    const uint32_t num_logits = num_max_sparse_blocks * sparse_block_kv;
    const uint32_t output_width = kSelect ? topk : num_logits;
    const uint32_t output_stride = kSelect ? align(topk, 8u) : get_logits_stride(num_logits);
    auto output = torch::empty_strided({num_q_tokens, output_width}, {output_stride, 1},
                                       q_data.options().dtype(kSelect ? torch::kInt : torch::kBFloat16));
    uint32_t work_stride = 0;
    torch::Tensor workspace;
    if constexpr (kSelect) {
        if (num_logits > topk) {
            work_stride = align(num_logits, 16u);
            // Only rows split across cores exchange their disjoint score segments here.
            workspace = torch::empty({num_q_tokens, work_stride}, q_data.options().dtype(torch::kBFloat16));
        }
    }
    // FIRST/REUSE is host-owned; the storage itself carries no device-visible phase.
    const auto launch = [&](bool first) {
        launch_paged_sparse_mqa_logits(layout, first, num_heads, weights.stride(0), output_stride,
            raw_kv.stride(0), q_data.data_ptr(), sf_q.data_ptr(), raw_kv.data_ptr(), weights.data_ptr(),
            output.data_ptr(), runtime->get_dry_run() ? nullptr : metadata.data_ptr<uint8_t>(),
            topk, work_stride, workspace.defined() ? workspace.data_ptr() : nullptr, projection);
    };
    launch(is_first);
    if (runtime->get_dry_run())
        launch(!is_first);
    return output;
}

static torch::Tensor fp8_fp4_paged_sparse_mqa_logits(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const torch::Tensor& raw_kv, const torch::Tensor& weights,
    const torch::Tensor& metadata, bool is_first, uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv) {
    return paged_sparse_mqa_logits_forward<false>(q, raw_kv, weights, metadata, is_first, num_max_sparse_blocks,
                                                  sparse_block_kv, 0);
}

static torch::Tensor fp8_fp4_paged_sparse_mqa_logits_topk(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const torch::Tensor& raw_kv, const torch::Tensor& weights,
    const torch::Tensor& metadata, bool is_first, uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv,
    uint32_t topk, bool sorted_index) {
    DJ_HOST_ASSERT(sorted_index, "paged sparse MQA TopK currently requires sorted_index=True");
    return paged_sparse_mqa_logits_forward<true>(q, raw_kv, weights, metadata, is_first, num_max_sparse_blocks,
                                                 sparse_block_kv, topk);
}

// KV is token-major (DATA, SF), without packed tail padding.
// Block i starts at i * sparse_block_kv + ks % sparse_block_kv for each query.
template <bool kSelect, typename Projection = std::nullptr_t>
static torch::Tensor sparse_mqa_logits_forward(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const std::pair<torch::Tensor, torch::Tensor>& kv, const torch::Tensor& weights,
    const torch::Tensor& metadata,
    uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv, uint32_t topk,
    Projection project_and_select = nullptr) {
    using namespace layout::sparse_mqa_logits;
    const auto& q_data = q.first;
    DJ_HOST_ASSERT(q_data.dim() == 3);
    const bool is_fp4 = q_data.scalar_type() == kPackedFP4;
    const uint32_t data_bytes = is_fp4 ? kHeadDim / 2 : kHeadDim;
    const int64_t num_q_tokens = q_data.size(0);
    DJ_HOST_ASSERT(num_q_tokens > 0 and num_q_tokens <= std::numeric_limits<int32_t>::max());
    const auto num_heads = q_data.size(1);
    DJ_HOST_ASSERT(num_heads >= 4 and num_heads <= 32 and num_heads % 4 == 0);
    DJ_HOST_ASSERT(num_max_sparse_blocks > 0 and num_max_sparse_blocks <= 4096);
    if constexpr (kSelect)
        DJ_HOST_ASSERT(topk > 0 and topk <= 4096, "sparse MQA TopK expects 1 <= topk <= 4096");
    check_sparse_mqa_q_and_weights(q_data, q.second, weights, num_q_tokens, num_heads);
    const auto& sf_q = q.second.value();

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

    const c10::OptionalDeviceGuard device_guard(runtime->get_dry_run() ? std::nullopt : std::make_optional(q_data.device()));
    const uint32_t width = num_max_sparse_blocks * sparse_block_kv;
    const uint32_t cols = kSelect ? topk : width;
    const uint32_t stride = kSelect ? align(topk, 8u) : get_logits_stride(cols);
    const uint32_t num_ai_cores = kSelect ? std::min(layout.num_ai_cores, ceil_div(layout.num_q_tokens, kBlockQ))
                                          : layout.num_ai_cores;
    auto output = torch::empty_strided({num_q_tokens, cols}, {stride, 1},
                                       q_data.options().dtype(kSelect ? torch::kInt : torch::kBFloat16));
    uint32_t row_capacity = 0;
    torch::Tensor workspace;
    if constexpr (kSelect) {
        if (std::min(width, num_kv_tokens) <= topk) {
            launch_sparse_mqa_all_indices<std::is_same_v<Projection, std::nullptr_t>>(
                num_q_tokens, sparse_block_kv, topk, stride, metadata.data_ptr(), output.data_ptr());
            return output;
        }
        // The standalone kernel writes compact rows with pitch K. Preserve the
        // padded layout for unaligned K and the fused QW projection schedule.
        if constexpr (std::is_same_v<Projection, std::nullptr_t>) {
            if (stride == topk) {
                const bool ub_rows = sparse_topk::use_ub_rows(
                    num_q_tokens, width, num_heads, topk, is_fp4, layout.num_ai_cores, num_kv_tokens);
                if (!ub_rows) {
                    // Split-KV uses the metadata core count, not the number of four-row groups.
                    const auto elements = sparse_topk::partial_elements(layout.num_ai_cores, topk);
                    workspace = torch::empty({static_cast<int64_t>(elements)}, q_data.options().dtype(torch::kShort));
                }
                launch_streaming_sparse_mqa_topk(
                    num_q_tokens, num_heads, weights.stride(0), q_data.data_ptr(), kv_data.data_ptr(),
                    kv_sf.data_ptr(), sf_q.data_ptr(), weights.data_ptr(), metadata.data_ptr(), num_kv_tokens,
                    sparse_block_kv, is_fp4, topk, output.data_ptr(), ub_rows ? nullptr : workspace.data_ptr(), ub_rows);
                return output;
            }
        }
        if (width <= 1024)
            row_capacity = 1024;
        else if (width <= 4096)
            row_capacity = 4096;
        else if (is_fp4 && num_heads == 32 && sparse_block_kv == 8 && topk == 512 && width <= 8192)
            row_capacity = 8192;
        else {
            row_capacity = 65536;
            // Each core finishes one independent Q block before reusing its scratch rows.
            workspace = torch::empty({kBlockQ * num_ai_cores, align(width, 128u)}, q_data.options().dtype(torch::kBFloat16));
        }
        // A fused projection shares the same validation, all-fit shortcut and scratch plan.
        if constexpr (!std::is_same_v<Projection, std::nullptr_t>) {
            project_and_select(row_capacity, stride, output, workspace);
            return output;
        }
    }
    launch_sparse_mqa_logits(
        num_q_tokens, num_heads, weights.stride(0), stride,
        q_data.data_ptr(), kv_data.data_ptr(), kv_sf.data_ptr(), sf_q.data_ptr(),
        weights.data_ptr(), output.data_ptr(), metadata.data_ptr(), num_kv_tokens,
        sparse_block_kv, is_fp4, num_ai_cores, row_capacity, topk, workspace.defined() ? workspace.data_ptr() : nullptr);
    return output;
}

static torch::Tensor fp8_fp4_sparse_mqa_logits(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const std::pair<torch::Tensor, torch::Tensor>& kv, const torch::Tensor& weights,
    const torch::Tensor& metadata, uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv) {
    return sparse_mqa_logits_forward<false>(q, kv, weights, metadata, num_max_sparse_blocks, sparse_block_kv, 0);
}

static torch::Tensor sparse_mqa_logits_topk(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const std::pair<torch::Tensor, torch::Tensor>& kv, const torch::Tensor& weights,
    const torch::Tensor& metadata, uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv,
    uint32_t topk, bool sorted_index) {
    DJ_HOST_ASSERT(sorted_index, "sparse MQA TopK currently requires sorted_index=True");
    return sparse_mqa_logits_forward<true>(q, kv, weights, metadata, num_max_sparse_blocks, sparse_block_kv, topk);
}

static uint32_t check_candidate_output(const std::optional<torch::Tensor>& blocks,
                                       const torch::Tensor& q, uint32_t heads, uint32_t dim,
                                       uint32_t max_length, uint32_t topk, uint32_t block_size) {
    if (!blocks.has_value()) {
        DJ_HOST_ASSERT(block_size == 0, "candidate_block_size requires candidate_blocks");
        return 0;
    }
    DJ_HOST_ASSERT(q.scalar_type() == kPackedFP4 && heads == 32 && dim == 128 && topk == 512,
                   "candidate MQA requires FP4, 32 heads, head_dim=128 and topk=512");
    DJ_HOST_ASSERT((block_size == 8 || block_size == 16) && max_length <= 32768u * block_size,
                   "candidate MQA supports block size 8/16 and up to 32768 blocks per row");
    const auto& out = *blocks;
    DJ_HOST_ASSERT(out.dim() == 2 && out.size(0) == q.size(0) && out.size(1) > 0 &&
                   out.size(1) <= 4096 && out.size(1) % 8 == 0 && out.is_contiguous() &&
                   out.scalar_type() == torch::kInt && out.device() == q.device(),
                   "candidate_blocks must be contiguous int32 [Q, Kblocks] on Q's device, Kblocks multiple of 8");
    return static_cast<uint32_t>(out.size(1));
}

template <bool kSelect>
static torch::Tensor mqa_logits_forward(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const std::pair<torch::Tensor, torch::Tensor>& kv,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seq_len_k_start,
    const torch::Tensor& cu_seq_len_k_end,
    uint32_t max_seqlen_k, uint32_t topk,
    const std::optional<torch::Tensor>& candidate_blocks = std::nullopt, uint32_t candidate_block_size = 0,
    bool return_global_indices = false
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
    const c10::OptionalDeviceGuard device_guard(runtime->get_dry_run() ? std::nullopt : std::make_optional(q_data.device()));
    if constexpr (kSelect) {
        DJ_HOST_ASSERT(topk > 0 and topk <= 4096, "MQA TopK expects 1 <= topk <= 4096");
        DJ_HOST_ASSERT(kv_data.device() == q_data.device() and weights.device() == q_data.device()
                       and cu_seq_len_k_start.device() == q_data.device() and cu_seq_len_k_end.device() == q_data.device()
                       and sf_q.has_value() and sf_q->device() == q_data.device() and sf_kv.device() == q_data.device());
    }
    const auto block_topk = check_candidate_output(candidate_blocks, q_data, num_heads, head_dim,
                                                   max_seqlen_k, topk, candidate_block_size);
    if (return_global_indices) {
        DJ_HOST_ASSERT(kSelect && is_fp4 && num_heads == 32 && head_dim == 128 && topk == 512 &&
                       max_seqlen_k <= 131072 && kv_data.size(0) <= INT32_MAX,
                       "Global MQA indices require MXFP4 H32 D128 K512 and per-request KV length <= 131072");
    }
    const MQALogitsDesc desc = {
        .is_fp4 = is_fp4,
        .num_q_tokens = num_q_tokens,
        .num_kv_tokens = num_kv_tokens,
        .num_heads = num_heads,
        .head_dim = head_dim,
    };
    const auto [compact, mad_m] = dense_mqa_tile(num_heads, num_q_tokens, max_seqlen_k, topk,
                                                 runtime->get_num_sms());
    const MQALogitsConfig config = {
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
    // DeepInfer supplies contiguous [Q*H, 2] and [packed_K, 2] SF pairs.
    // Use DN-to-NZ directly for these inputs, retaining the MN-major fallback.
    const bool row_major = (return_global_indices || block_topk != 0) &&
                           sf_q_view.is_contiguous() && sf_kv.is_contiguous();
    if (!row_major && (sf_q_packed.stride(0) != 1 || sf_q_packed.stride(1) != static_cast<int64_t>(num_q_tokens) * num_heads))
        sf_q_packed = sf_q_packed.t().contiguous().t();
    if (!row_major && (sf_kv_packed.stride(0) != 1 || sf_kv_packed.stride(1) != static_cast<int64_t>(num_kv_tokens)))
        sf_kv_packed = sf_kv_packed.t().contiguous().t();

    const uint32_t cols = kSelect ? topk : max_seqlen_k;
    const uint32_t logits_stride = kSelect ? align(topk, 8u) : get_logits_stride(cols);
    auto logits = torch::empty_strided({num_q_tokens, cols}, {logits_stride, 1},
                                       q_data.options().dtype(kSelect ? torch::kInt : torch::kBFloat16));
    if (num_q_tokens == 0)
        return logits;

    if (block_topk || return_global_indices) {
        launch_mqa_candidate_topk(config, num_q_tokens, num_kv_tokens, 0, candidate_block_size, block_topk,
                                  weights.stride(0), 0, 0, q_data.data_ptr(), kv_data.data_ptr(),
                                  sf_q_packed.data_ptr(), sf_kv_packed.data_ptr(), weights.data_ptr(),
                                  cu_seq_len_k_start.data_ptr(), cu_seq_len_k_end.data_ptr(), nullptr,
                                  logits.data_ptr(), block_topk ? candidate_blocks->data_ptr() : nullptr,
                                  max_seqlen_k, row_major, return_global_indices);
        return logits;
    }
    deep_gemm::launch_mqa_logits(desc, config, static_cast<uint32_t>(weights.stride(0)), logits_stride,
                                 q_data.data_ptr(), kv_data.data_ptr(), sf_q_packed.data_ptr(), sf_kv_packed.data_ptr(),
                                 weights.data_ptr(), logits.data_ptr(), cu_seq_len_k_start.data_ptr(),
                                 cu_seq_len_k_end.data_ptr(), topk, compact);
    return logits;
}

static torch::Tensor fp8_fp4_mqa_logits(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const std::pair<torch::Tensor, torch::Tensor>& kv,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seq_len_k_start,
    const torch::Tensor& cu_seq_len_k_end,
    uint32_t max_seqlen_k
) {
    return mqa_logits_forward<false>(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k, 0);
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
    return mqa_logits_forward<true>(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k,
                                    topk, candidate_blocks, candidate_block_size, return_global_indices);
}

static torch::Tensor get_paged_mqa_logits_metadata(
    const torch::Tensor& context_lens,
    uint32_t num_heads,
    const torch::Tensor& indices
) {
    DJ_HOST_ASSERT(context_lens.dim() == 2 and context_lens.size(1) == 1 and context_lens.is_contiguous() and
                   context_lens.scalar_type() == torch::kInt);
    const uint32_t num_q_tokens = static_cast<uint32_t>(context_lens.size(0));
    DJ_HOST_ASSERT(indices.dim() == 1 and indices.size(0) == num_q_tokens and
                   indices.scalar_type() == torch::kInt and indices.is_contiguous());

    DJ_HOST_ASSERT(num_heads >= 4 and num_heads <= 64 and num_heads % 4 == 0);
    // TODO: Revisit the fixed 512-token metadata split; it currently supports both N256 and N512 kernels.
    constexpr uint32_t SPLIT_KV = 512;
    const uint32_t num_cores = runtime->get_num_sms();
    auto metadata = torch::empty({num_cores + 1, 2}, context_lens.options());
    launch_paged_mqa_logits_metadata(num_q_tokens, SPLIT_KV, num_cores,
                                    context_lens.data_ptr(), indices.data_ptr(), metadata.data_ptr());
    return metadata;
}

template <bool kSelect>
static torch::Tensor paged_mqa_logits_forward(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    const torch::Tensor& schedule_meta,
    uint32_t max_context_len,
    const torch::Tensor& indices,
    bool use_ascend_kv_layout, uint32_t topk,
    const std::optional<torch::Tensor>& candidate_blocks = std::nullopt, uint32_t candidate_block_size = 0,
    const std::optional<torch::Tensor>& candidate_lens = std::nullopt
) {
    const auto& q_data = q.first;
    const auto& sf_q = q.second;

    DJ_HOST_ASSERT(q_data.dim() == 4 and fused_kv_cache.dim() == 4 and weights.dim() == 2);
    DJ_HOST_ASSERT(context_lens.dim() == 2 and context_lens.is_contiguous());
    DJ_HOST_ASSERT(block_table.dim() == 2 and block_table.stride(1) == 1);
    DJ_HOST_ASSERT(context_lens.scalar_type() == torch::kInt and block_table.scalar_type() == torch::kInt);
    DJ_HOST_ASSERT(schedule_meta.dim() == 2 and schedule_meta.is_contiguous() and
                   schedule_meta.scalar_type() == torch::kInt);
    DJ_HOST_ASSERT(weights.scalar_type() == torch::kBFloat16, "Ascend MQA logits expects bf16 weights");
    if constexpr (kSelect) {
        DJ_HOST_ASSERT(topk > 0 and topk <= 4096, "paged MQA TopK expects 1 <= topk <= 4096");
        DJ_HOST_ASSERT(max_context_len <= std::numeric_limits<int32_t>::max());
        DJ_HOST_ASSERT(runtime->get_dry_run() or q_data.device().type() == c10::DeviceType::PrivateUse1);
        DJ_HOST_ASSERT(sf_q.has_value() and sf_q->device() == q_data.device() and
                       fused_kv_cache.device() == q_data.device() and weights.device() == q_data.device() and
                       context_lens.device() == q_data.device() and block_table.device() == q_data.device() and
                       schedule_meta.device() == q_data.device() and indices.device() == q_data.device());
    }
    const c10::OptionalDeviceGuard device_guard(kSelect && !runtime->get_dry_run()
                                               ? std::make_optional(q_data.device()) : std::nullopt);

    const uint32_t num_q_tokens = q_data.size(0);
    const uint32_t num_heads = q_data.size(2);
    const bool is_fp4 = q_data.scalar_type() == kPackedFP4;
    const uint32_t head_dim_storage = static_cast<uint32_t>(q_data.size(3));
    const uint32_t head_dim = is_fp4 ? head_dim_storage * 2u : head_dim_storage;
    const uint32_t page_size = fused_kv_cache.size(1);
    DJ_HOST_ASSERT(head_dim == 64 or head_dim == 128, "Ascend MQA logits kernel supports head_dim=64/128 only");
    DJ_HOST_ASSERT(page_size == 64 or page_size == 128, "Ascend paged MQA logits supports page_size=64/128");
    const uint32_t sf_pairs = head_dim / 64u;
    const uint32_t sf_bytes = sf_pairs * sizeof(int16_t);
    // NOTES: Shape is [num_pages, page_size, 1, head_dim_storage + sf_bytes].
    // Each physical page is [KV data | SF]; only stride(0) spans pages.
    DJ_HOST_ASSERT(fused_kv_cache.size(2) == 1 and fused_kv_cache.size(3) == head_dim_storage + sf_bytes and
                   fused_kv_cache.scalar_type() == torch::kByte);
    DJ_HOST_ASSERT(fused_kv_cache.stride(1) == head_dim_storage + sf_bytes and fused_kv_cache.stride(3) == 1 and
                   fused_kv_cache.stride(0) % sf_bytes == 0);
    const auto block_topk = check_candidate_output(candidate_blocks, q_data, num_heads, head_dim,
                                                   max_context_len, topk, candidate_block_size);
    DJ_HOST_ASSERT(!block_topk || !use_ascend_kv_layout, "candidate MQA requires the logical page layout");
    if (candidate_lens) {
        const auto& out = *candidate_lens;
        DJ_HOST_ASSERT(block_topk && out.scalar_type() == torch::kInt && out.device() == q_data.device() &&
                       out.dim() == 1 && out.size(0) == num_q_tokens && out.is_contiguous(),
                       "candidate_lens requires candidate_blocks and contiguous int32[Q]");
        for (const auto* input : {&q_data, &sf_q.value(), &fused_kv_cache, &weights, &context_lens,
                                  &block_table, &schedule_meta, &indices, &candidate_blocks.value()})
            DJ_HOST_ASSERT(!out.is_alias_of(*input), "candidate_lens must have distinct storage");
    }
    const PagedMQALogitsDesc desc = {
        .is_fp4 = is_fp4,
        .num_q_tokens = num_q_tokens,
        .num_heads = num_heads,
        .head_dim = head_dim,
        .page_size = page_size,
    };
    auto config = select_paged_mqa_logits_config(desc);
    if constexpr (kSelect)
        config.mad_m = num_heads;

    DJ_HOST_ASSERT(q_data.size(1) == 1);
    DJ_HOST_ASSERT(q_data.scalar_type() == torch::kFloat8_e4m3fn or q_data.scalar_type() == kPackedFP4);
    DJ_HOST_ASSERT(q_data.is_contiguous());
    DJ_HOST_ASSERT(sf_q.has_value() and sf_q.value().scalar_type() == torch::kShort);
    DJ_HOST_ASSERT(indices.dim() == 1 and indices.size(0) == num_q_tokens and
                   indices.scalar_type() == torch::kInt and indices.is_contiguous());
    DJ_HOST_ASSERT(weights.size(0) == num_q_tokens and weights.size(1) == num_heads and weights.stride(1) == 1);
    DJ_HOST_ASSERT(context_lens.size(0) == num_q_tokens and context_lens.size(1) == 1);
    DJ_HOST_ASSERT(block_table.size(0) == num_q_tokens);

    auto sf_q_view = sf_q.value();
    if (sf_q_view.dim() == 4)
        sf_q_view = sf_q_view.reshape({static_cast<int64_t>(num_q_tokens) * num_heads,
                                       sf_q_view.size(3)});
    DJ_HOST_ASSERT(sf_q_view.dim() == 2 and sf_q_view.size(0) == num_q_tokens * num_heads and
                   sf_q_view.size(1) == sf_pairs);
    if (sf_q_view.stride(0) != 1 or
        sf_q_view.stride(1) != static_cast<int64_t>(num_q_tokens) * num_heads)
        sf_q_view = sf_q_view.t().contiguous().t();

    const uint32_t num_cores = runtime->get_num_sms();
    DJ_HOST_ASSERT(schedule_meta.size(0) == static_cast<int64_t>(num_cores) + 1 and schedule_meta.size(1) == 2);
    const uint32_t width = kSelect ? topk : max_context_len;
    const uint32_t logits_stride = kSelect ? align(topk, 8u) : get_logits_stride(width);
    auto logits = torch::empty_strided({num_q_tokens, width}, {logits_stride, 1},
                                       q_data.options().dtype(kSelect ? torch::kInt : torch::kBFloat16));
    if constexpr (kSelect)
        if (num_q_tokens == 0)
            return logits;
    if (block_topk) {
        launch_mqa_candidate_topk(config, num_q_tokens, max_context_len, page_size, candidate_block_size, block_topk,
                                  weights.stride(0), block_table.stride(0), fused_kv_cache.stride(0), q_data.data_ptr(),
                                  fused_kv_cache.data_ptr(), sf_q_view.data_ptr(), nullptr, weights.data_ptr(),
                                  context_lens.data_ptr(), block_table.data_ptr(), indices.data_ptr(),
                                  logits.data_ptr(), candidate_blocks->data_ptr(), 0, false, false,
                                  candidate_lens ? candidate_lens->data_ptr() : nullptr);
        return logits;
    }
    if constexpr (kSelect) {
        // Stream reduced scores only for the single-output FP4 decode layout.
        // Preserve the all-selected shortcut and the general TopK fallback.
        if (is_fp4 && num_heads == 32 && head_dim == 128 && page_size == 64 &&
            !use_ascend_kv_layout && topk == 512 && max_context_len > topk &&
            block_table.size(1) * page_size >= max_context_len) {
            const bool split_long = num_q_tokens < 2 * num_cores && max_context_len > 16384;
            const bool whole_rows = num_q_tokens >= num_cores && !split_long;
            config.mad_m = whole_rows && num_q_tokens <= 2 * num_cores ? num_heads : 2 * num_heads;
            // Split owners publish BF16 keys and the two halves of logical int32 positions.
            torch::Tensor partials;
            if (!whole_rows)
                partials = torch::empty({num_q_tokens, num_cores, 3, topk}, q_data.options().dtype(torch::kShort));
            deep_gemm::launch_streaming_paged_mqa_logits_topk(
                desc, config, weights.stride(0), logits_stride, block_table.stride(0), fused_kv_cache.stride(0),
                q_data.data_ptr(), sf_q_view.data_ptr(), fused_kv_cache.data_ptr(), weights.data_ptr(),
                logits.data_ptr(), context_lens.data_ptr(), block_table.data_ptr(), indices.data_ptr(),
                schedule_meta.data_ptr(), whole_rows, partials.defined() ? partials.data_ptr() : nullptr);
            return logits;
        }
    }
    deep_gemm::launch_paged_mqa_logits(desc, config, use_ascend_kv_layout,
                                       static_cast<uint32_t>(weights.stride(0)), logits_stride,
                                       static_cast<uint32_t>(block_table.stride(0)),
                                       static_cast<uint64_t>(fused_kv_cache.stride(0)), q_data.data_ptr(),
                                       sf_q_view.data_ptr(), fused_kv_cache.data_ptr(), weights.data_ptr(),
                                       logits.data_ptr(), context_lens.data_ptr(), block_table.data_ptr(),
                                       indices.data_ptr(), schedule_meta.data_ptr(), topk, max_context_len);
    return logits;
}

static torch::Tensor fp8_fp4_paged_mqa_logits(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q, const torch::Tensor& kv_cache,
    const torch::Tensor& weights, const torch::Tensor& context_lens, const torch::Tensor& block_table,
    const torch::Tensor& schedule_meta, uint32_t max_context_len, const torch::Tensor& indices,
    bool use_ascend_kv_layout
) {
    return paged_mqa_logits_forward<false>(q, kv_cache, weights, context_lens, block_table, schedule_meta,
                                           max_context_len, indices, use_ascend_kv_layout, 0);
}

static torch::Tensor fp8_fp4_paged_mqa_logits_topk(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q, const torch::Tensor& kv_cache,
    const torch::Tensor& weights, const torch::Tensor& context_lens, const torch::Tensor& block_table,
    const torch::Tensor& schedule_meta, uint32_t max_context_len, const torch::Tensor& indices,
    uint32_t topk, bool use_ascend_kv_layout, bool sorted_index,
    const std::optional<torch::Tensor>& candidate_blocks, uint32_t candidate_block_size,
    const std::optional<torch::Tensor>& candidate_lens
) {
    DJ_HOST_ASSERT(sorted_index, "paged MQA TopK currently requires sorted_index=True");
    return paged_mqa_logits_forward<true>(q, kv_cache, weights, context_lens, block_table, schedule_meta,
                                          max_context_len, indices, use_ascend_kv_layout, topk,
                                          candidate_blocks, candidate_block_size, candidate_lens);
}

static void register_apis(pybind11::module_& m) {
    m.attr("sparse_mqa_supports_relative_blocks") = true;
    m.def("get_sparse_mqa_logits_metadata", get_sparse_mqa_logits_metadata, R"doc(
Prepare metadata for token-major sparse MQA logits.

For each query, let B = sparse_block_kv, capacity = sparse_kv_block_indices.size(1),
ks = cu_seq_len_k_start[q], and end = min(cu_seq_len_k_end[q], num_kv_tokens).
The bounds must be nonnegative. The first min(capacity, ceil(max(0, end - ks) / B))
indices must be unique and strictly increasing. Each block ID i must satisfy
ks <= i * B + ks % B < end by default. With relative_blocks=True the required
range is ks <= i * B + ks < end. The remaining entries are unused padding and may repeat.

The caller must guarantee these data constraints; no device-value validation is
performed. Violations can produce incorrect results or out-of-bounds accesses.
The metadata must be consumed with the same Q/KV sizes, sparse capacity, block size
and active core count used to prepare it.
)doc",
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("num_kv_tokens"),
          py::arg("sparse_kv_block_indices"), py::arg("qk_dtype"), py::arg("sparse_block_kv"),
          py::arg("relative_blocks") = false);
    // Internal paged bindings: deep_gemm Python wrappers own configuration and FIRST/REUSE state.
    m.def("_get_paged_sparse_mqa_logits_metadata", get_paged_sparse_mqa_logits_metadata,
          py::arg("context_lens"), py::arg("block_table"), py::arg("indices"), py::arg("page_kv"),
          py::arg("sparse_kv_block_indices"), py::arg("qk_dtype"), py::arg("sparse_block_kv"));
    m.def("_fp8_fp4_paged_sparse_mqa_logits", fp8_fp4_paged_sparse_mqa_logits,
          py::arg("q"), py::arg("kv_cache"), py::arg("weights"), py::arg("metadata"), py::arg("is_first"),
          py::arg("num_max_sparse_blocks"), py::arg("sparse_block_kv"));
    m.def("_fp8_fp4_paged_sparse_mqa_logits_topk", fp8_fp4_paged_sparse_mqa_logits_topk,
          py::arg("q"), py::arg("kv_cache"), py::arg("weights"), py::arg("metadata"), py::arg("is_first"),
          py::arg("num_max_sparse_blocks"), py::arg("sparse_block_kv"), py::arg("topk"), py::arg("sorted_index") = true);
    m.def("fp8_fp4_sparse_mqa_logits", fp8_fp4_sparse_mqa_logits,
          py::arg("q"), py::arg("kv"), py::arg("weights"), py::arg("metadata"), py::arg("num_max_sparse_blocks"),
          py::arg("sparse_block_kv"));
    m.def("sparse_mqa_logits_topk", sparse_mqa_logits_topk, R"doc(
Select the top-k BF16 logits for each token-major sparse MQA query.

Returns int32 column indices in the compact sparse logits row, ordered by index.
Valid tokens must have non-NaN logits. At the cutoff, smaller column indices
take precedence among equal BF16 scores. If a row has fewer than
topk valid tokens, the remaining positions contain 2147483647. Reuse metadata
prepared by get_sparse_mqa_logits_metadata with the matching configuration.
)doc",
          py::arg("q"), py::arg("kv"), py::arg("weights"), py::arg("metadata"), py::arg("num_max_sparse_blocks"),
          py::arg("sparse_block_kv"), py::arg("topk"), py::arg("sorted_index") = true);
    // Older DeepInfer builds import the dtype-prefixed name directly from _C.
    m.attr("fp8_fp4_sparse_mqa_logits_topk") = m.attr("sparse_mqa_logits_topk");
    m.def("fp8_fp4_mqa_logits", fp8_fp4_mqa_logits,
          py::arg("q"), py::arg("kv"), py::arg("weights"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"),
          py::arg("max_seqlen_k"));
    m.attr("mqa_topk_supports_candidates") = true;
    m.attr("paged_mqa_topk_supports_candidate_lens") = true;
    m.attr("mqa_topk_supports_global_indices") = true;
    m.def("fp8_fp4_mqa_logits_topk", fp8_fp4_mqa_logits_topk, R"doc(
Select sequence-local token positions padded with INT_MAX by default. Optional candidate_blocks is a separate int32
output for ascending block IDs, padded with -1. Each block uses its maximum BF16
score and the last nonempty block always wins. Blocks start at the query's KV start.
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
    m.def("get_paged_mqa_logits_metadata", get_paged_mqa_logits_metadata,
          py::arg("context_lens"), py::arg("num_heads"), py::arg("indices"));
    m.def("fp8_fp4_paged_mqa_logits", fp8_fp4_paged_mqa_logits,
          py::arg("q"), py::arg("kv_cache"), py::arg("weights"),
          py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"),
          py::arg("max_context_len"), py::arg("indices"),
          py::arg("use_ascend_kv_layout") = false);
    m.def("fp8_fp4_paged_mqa_logits_topk", fp8_fp4_paged_mqa_logits_topk, R"doc(
Return the logical KV token positions of the largest BF16 paged MQA logits.

Inputs and schedule metadata follow fp8_fp4_paged_mqa_logits. Each context length
must be in [0, max_context_len] and its logical pages must map to valid cache pages.
The int32 result has shape [Q, topk] with indices in ascending order. For candidate output, ties follow DeepSelect page order.
For token-only output, ties favor earlier logical positions. Positions beyond the valid count contain
2147483647. Supports 1 <= topk <= 4096, non-NaN scores and sorted_index=True.
Optional candidate_blocks follows the same block selection rules as dense MQA.
With candidate_blocks, candidate_lens may receive the compact token counts (int32[Q]).
)doc",    py::arg("q"), py::arg("kv_cache"), py::arg("weights"),
          py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"),
          py::arg("max_context_len"), py::arg("indices"), py::arg("topk"),
          py::arg("use_ascend_kv_layout") = false, py::arg("sorted_index") = true,
          py::arg("candidate_blocks") = py::none(), py::arg("candidate_block_size") = 0,
          py::arg("candidate_lens") = py::none());
}

} // namespace deep_gemm::attention_api
