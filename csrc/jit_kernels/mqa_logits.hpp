#pragma once

#include <deep_jit/utils/exception.hpp>

#include "gemm_config.hpp"
#include "../jit/jit.hpp"
#include "../utils/math.hpp"

namespace deep_gemm {

struct MQALogitsDesc {
    bool is_fp4;
    uint32_t num_q_tokens;
    uint32_t num_kv_tokens;
    uint32_t num_heads;
    uint32_t head_dim;
};

struct MQALogitsConfig {
    uint32_t split_kv;
    uint32_t mad_m;
    uint32_t num_cd_stages;
    uint32_t num_q_stages;
    uint32_t num_kv_stages;
    deep_jit::ascend::LaunchOptions launch_options;
};

// The source layer consumes token positions and publishes sequence-local block IDs.
// Both outputs are produced by the same AIC/AIV launch.
static void launch_mqa_candidate_topk(
    const MQALogitsConfig& config, bool is_fp4, uint32_t rows, uint32_t num_kv_tokens,
    uint32_t page_size, uint32_t block_size, uint32_t block_topk,
    uint32_t weight_stride, uint32_t table_stride, uint64_t page_stride,
    void* q, void* kv, void* sf_q, void* sf_kv, void* weights,
    void* ranges, void* ends_or_table, void* indices, void* tokens, void* blocks,
    uint32_t row_bound = 0, bool row_major = false, bool global_indices = false
) {
    // Packed requests share a KV allocation, but the selection buffers hold
    // only one sequence per row. Output offsets do not affect that capacity.
    uint32_t kv_capacity = 0;
    if (!page_size) {
        const uint32_t limit = (global_indices || (row_bound && row_bound < num_kv_tokens))
            ? row_bound : num_kv_tokens;
        if (!global_indices && num_kv_tokens <= 16384 && num_kv_tokens <= block_size * block_topk)
            kv_capacity = 16384;
        else if (limit <= 65536)
            kv_capacity = 65536;
        else if (limit <= 131072)
            kv_capacity = 131072;
        else if (limit <= 131088)
            kv_capacity = 131088;
        // Larger local rows retain the generic path. Paged calls never enter here.
    }
    const auto code = std::format(R"(
#include <deep_gemm/mqa_logits.hpp>
using namespace deep_gemm;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&mqa_candidate_topk_impl<{}, {}, {}, {}, {}, {}, {}>);
}}
)", config.launch_options.num_blocks.value(), page_size, block_size, kv_capacity,
        global_indices ? "true" : "false", row_major ? "true" : "false", is_fp4 ? "true" : "false");
    constexpr auto name = "mqa_candidate_topk";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);
    jit->launch(kernel, config.launch_options, rows, num_kv_tokens, block_topk,
                weight_stride, table_stride, page_stride,
                q, kv, sf_q, sf_kv, weights, ranges, ends_or_table, indices, tokens, blocks);
}

// The dense standalone and Index_prolog kernels must select the same row capacity.
static std::pair<bool, uint32_t> dense_mqa_tile(uint32_t heads, uint32_t rows, uint32_t max_length,
                                                uint32_t topk, uint32_t blocks) {
    const bool long_row = heads == 32 && max_length > 8192 && (max_length <= 32768 || topk == 512);
    const bool compact = topk && ((heads >= 32 && max_length <= 8192) || long_row) && rows >= 4u * blocks;
    return {compact, topk && (!compact || long_row) ? heads : 64u / heads * heads};
}

static void launch_mqa_logits(
    const MQALogitsDesc& desc, const MQALogitsConfig& config,
    const uint32_t& weights_stride, const uint32_t& logits_stride,
    void* q, void* kv,
    void* sf_q, void* sf_kv,
    void* weights, void* logits,
    void* cu_seq_len_k_start, void* cu_seq_len_k_end, uint32_t topk, bool compact
) {
    const auto code = std::format(R"(
#include <deep_gemm/mqa_logits.hpp>

using namespace deep_gemm;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&mqa_logits_impl<
        {},
        {}, {},
        {}, {}, {},
        {}, {},
        {}, {}, {}>);
}}
)",
        desc.is_fp4 ? "true" : "false",
        desc.num_heads,
        desc.head_dim,
        config.split_kv,
        config.mad_m,
        config.num_cd_stages,
        config.num_q_stages,
        config.num_kv_stages,
        config.launch_options.num_blocks.value(), topk ? "true" : "false", compact ? "true" : "false");
    const auto name = topk ? "mqa_logits_topk" : "mqa_logits";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);

    // The stride counts storage elements, including pairs of packed FP4 values.
    const auto launch = [&]<typename QK>(uint32_t stride) {
        jit->launch(kernel, config.launch_options,
                    desc.num_q_tokens, desc.num_kv_tokens,
                    gm_ptr<QK>{stride, reinterpret_cast<uintptr_t>(q)},
                    gm_ptr<QK>{stride, reinterpret_cast<uintptr_t>(kv)},
                    sf_q, sf_kv,
                    gm_ptr<uint8_t>{static_cast<uint64_t>(weights_stride), reinterpret_cast<uintptr_t>(weights)},
                    gm_ptr<uint8_t>{static_cast<uint64_t>(logits_stride), reinterpret_cast<uintptr_t>(logits)},
                    cu_seq_len_k_start, cu_seq_len_k_end, topk);
    };
    if (desc.is_fp4)
        launch.operator()<c10::Float4_e2m1fn_x2>(desc.head_dim / 2u);
    else
        launch.operator()<c10::Float8_e4m3fn>(desc.head_dim);
}

struct PagedMQALogitsDesc {
    bool is_fp4;
    uint32_t num_q_tokens;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t page_size;
};

using PagedMQALogitsConfig = MQALogitsConfig;

static PagedMQALogitsConfig select_paged_mqa_logits_config(const PagedMQALogitsDesc& desc) {
    DJ_HOST_ASSERT(desc.num_heads >= 4 and desc.num_heads <= 64 and desc.num_heads % 4 == 0);
    const bool use_fp8_m128n256 = !desc.is_fp4 and desc.num_heads == 32 and desc.head_dim == 128;
    const uint32_t mad_m = 64u / desc.num_heads * desc.num_heads;
    return {
        .split_kv = use_fp8_m128n256 ? 256u : 512u,
        .mad_m = use_fp8_m128n256 ? 128u : mad_m,
        .num_cd_stages = 2u,
        .num_q_stages = 2u,
        .num_kv_stages = 4u,
        .launch_options = {.num_blocks = runtime->get_num_sms()},
    };
}

static void launch_paged_mqa_logits_metadata(
    const uint32_t& num_q_tokens,
    const uint32_t& split_kv,
    const uint32_t& num_cores,
    void* context_lens, void* indices,
    void* metadata
) {
    const auto code = std::format(R"(
#include <deep_gemm/paged_mqa_logits_metadata.hpp>

using namespace deep_gemm;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&paged_mqa_logits_metadata_simt_impl<
        {}, {}>);
}}
)",
        split_kv,
        num_cores);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("paged_mqa_logits_metadata", code);
        return;
    }
    const auto kernel = jit->compile("paged_mqa_logits_metadata", code);

    constexpr uint32_t kMaxDynamicUBufSize = 248 * 1024;
    constexpr uint32_t kNumWarpSums = 8;
    const uint64_t request_arrays_bytes = 2ull * num_q_tokens * sizeof(uint32_t);
    const uint64_t metadata_offset_bytes = align(request_arrays_bytes + kNumWarpSums * sizeof(uint32_t), 32u);
    const uint64_t metadata_bytes = (num_cores + 1) * 2 * sizeof(uint32_t);
    const uint64_t ubuf_size = align(metadata_offset_bytes + metadata_bytes, 32u);
    DJ_HOST_ASSERT(ubuf_size <= kMaxDynamicUBufSize, "Paged MQA metadata exceeds UB capacity");
    jit->launch(kernel, {.num_blocks = 1, .num_ubuf_bytes = static_cast<int>(ubuf_size)},
                num_q_tokens, context_lens, indices, metadata);
}

static uint32_t paged_select_mode(uint32_t heads, uint32_t topk, uint32_t max_context_len) {
    uint32_t select_mode = 0;
    if (topk) {
        if (max_context_len <= topk)
            select_mode = 4;  // All valid positions are selected.
        else if (max_context_len <= 8192)
            select_mode = 1;  // Full row fits in UB.
        else if (heads == 32 && topk == 512)
            select_mode = 2;  // Streaming 512-way selection.
        else
            select_mode = 3;  // General streaming selection.
    }
    return select_mode;
}

static void launch_paged_mqa_logits(
    const PagedMQALogitsDesc& desc, const PagedMQALogitsConfig& config,
    const bool& use_ascend_kv_layout,
    const uint32_t& weights_stride, const uint32_t& logits_stride,
    const uint32_t& block_table_row_stride, const uint64_t& kv_page_stride_bytes,
    void* q, void* sf_q,
    void* fused_kv,
    void* weights, void* logits,
    void* context_lens, void* block_table,
    void* indices, void* metadata, uint32_t topk, uint32_t max_context_len
) {
    const auto select_mode = paged_select_mode(desc.num_heads, topk, max_context_len);
    const auto code = std::format(R"(
#include <deep_gemm/mqa_logits.hpp>

using namespace deep_gemm;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&paged_mqa_logits_impl<
        {}, {}, {}, {},
        {}, {}, {},
        {}, {},
        {}, {}, {}>);
}}
)",
        desc.is_fp4 ? "true" : "false",
        desc.num_heads,
        desc.head_dim,
        desc.page_size,
        config.split_kv,
        config.mad_m,
        config.num_cd_stages,
        config.num_q_stages,
        config.num_kv_stages,
        use_ascend_kv_layout ? "true" : "false", topk ? "true" : "false", select_mode);
    const auto name = topk ? "paged_mqa_logits_topk" : "paged_mqa_logits";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);

    const uint32_t qk_stride = desc.is_fp4 ? desc.head_dim / 2u : desc.head_dim;
    jit->launch(kernel, config.launch_options,
                desc.num_q_tokens,
                block_table_row_stride,
                kv_page_stride_bytes,
                gm_ptr<uint8_t>{qk_stride, reinterpret_cast<uintptr_t>(q)},
                sf_q,
                gm_ptr<uint8_t>{qk_stride, reinterpret_cast<uintptr_t>(fused_kv)},
                gm_ptr<uint8_t>{weights_stride, reinterpret_cast<uintptr_t>(weights)},
                gm_ptr<uint8_t>{logits_stride, reinterpret_cast<uintptr_t>(logits)},
                context_lens, block_table, indices, metadata, topk, max_context_len);
}

static void launch_streaming_paged_mqa_logits_topk(
    const PagedMQALogitsDesc& desc, const PagedMQALogitsConfig& config,
    const uint32_t& weights_stride, const uint32_t& logits_stride,
    const uint32_t& block_table_row_stride, const uint64_t& kv_page_stride_bytes,
    void* q, void* sf_q,
    void* fused_kv,
    void* weights, void* logits,
    void* context_lens, void* block_table,
    void* indices, void* metadata,
    bool whole_rows, void* partials
) {
    // Long split-KV requests can reuse a KV tile across three queries per AIV.
    // The device scheduler still cuts each block at the request boundary.
    const uint32_t cores = config.launch_options.num_blocks.value();
    const bool group_six = !whole_rows && desc.num_q_tokens >= cores && desc.num_q_tokens < 2 * cores;
    const auto code = std::format(R"(
#include <deep_gemm/paged_topk/kernel.hpp>

using namespace deep_gemm::paged_topk_kernel;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&paged_mqa_logits_topk_impl<
        {}, {}, {}, {},
        {}, {}, {},
        {}, {},
        {}, {}, {}, {}>);
}}
)",
        desc.is_fp4 ? "true" : "false",
        desc.num_heads,
        desc.head_dim,
        desc.page_size,
        config.split_kv,
        config.mad_m,
        config.num_cd_stages,
        config.num_q_stages,
        config.num_kv_stages,
        "false",
        group_six ? 4608u : 5120u, whole_rows ? "true" : "false", group_six ? "true" : "false");
    const auto name = "streaming_paged_mqa_logits_topk";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);

    const uint32_t qk_stride = desc.is_fp4 ? desc.head_dim / 2u : desc.head_dim;
    jit->launch(kernel, config.launch_options,
                desc.num_q_tokens,
                block_table_row_stride,
                kv_page_stride_bytes,
                gm_ptr<uint8_t>{qk_stride, reinterpret_cast<uintptr_t>(q)},
                sf_q,
                gm_ptr<uint8_t>{qk_stride, reinterpret_cast<uintptr_t>(fused_kv)},
                gm_ptr<uint8_t>{weights_stride, reinterpret_cast<uintptr_t>(weights)},
                gm_ptr<uint8_t>{logits_stride, reinterpret_cast<uintptr_t>(logits)},
                context_lens, block_table, indices, metadata, partials);
}

} // namespace deep_gemm
