#pragma once

#include <deep_jit/utils/exception.hpp>

#include "gemm_config.hpp"
#include "../jit/jit.hpp"
#include "../utils/math.hpp"

namespace deep_gemm {

struct MQALogitsTopKDesc {
    bool is_fp4;
    uint32_t num_q_tokens;
    uint32_t num_kv_tokens;
    uint32_t num_heads;
    uint32_t head_dim;
};

struct MQALogitsTopKConfig {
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
    const deep_jit::ascend::LaunchOptions& options, bool is_fp4, uint32_t rows, uint32_t num_kv_tokens,
    uint32_t page_size, uint32_t block_size, uint32_t block_topk,
    uint32_t weight_stride, uint32_t table_stride, uint64_t page_stride,
    void* q, void* kv, void* sf_q, void* sf_kv, void* weights,
    void* ranges, void* ends_or_table, void* indices, void* tokens, void* blocks,
    uint32_t row_bound = 0, bool row_major = false, bool global_indices = false,
    void* candidate_lens = nullptr
) {
    // Packed requests share a KV allocation, but the selection buffers hold
    // only one sequence per row. Output offsets do not affect that capacity.
    uint32_t kv_capacity = 0;
    if (!page_size) {
        const uint32_t limit = (row_bound && row_bound < num_kv_tokens)
            ? row_bound : num_kv_tokens;
        if (num_kv_tokens <= 16384 && num_kv_tokens <= block_size * block_topk)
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
#include <deep_gemm/mqa_logits_topk.hpp>
using namespace deep_gemm;
static void __instantiate() {{
    // v2: optional compact lengths output
    auto p = reinterpret_cast<void*>(&mqa_fused::mqa_candidate_topk_impl<{}, {}, {}, {}, false, {}, {}, {}>);
}}
)", options.num_blocks.value(), page_size, block_size, kv_capacity,
        row_major ? "true" : "false", is_fp4 ? "true" : "false", global_indices ? "true" : "false");
    constexpr auto name = "mqa_candidate_topk";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);
    jit->launch(kernel, options, rows, num_kv_tokens, block_topk,
                weight_stride, table_stride, page_stride,
                q, kv, sf_q, sf_kv, weights, ranges, ends_or_table, indices, tokens, blocks, candidate_lens);
}

// The dense standalone and Index_prolog kernels must select the same row capacity.
static std::pair<bool, uint32_t> dense_mqa_topk_tile(uint32_t heads, uint32_t rows, uint32_t max_length,
                                                     uint32_t topk, uint32_t blocks) {
    const bool long_row = heads == 32 && max_length > 8192 && (max_length <= 32768 || topk == 512);
    const bool compact = ((heads >= 32 && max_length <= 8192) || long_row) && rows >= 4u * blocks;
    return {compact, (!compact || long_row) ? heads : 64u / heads * heads};
}

static void launch_mqa_logits_topk(
    const MQALogitsTopKDesc& desc, const MQALogitsTopKConfig& config,
    const uint32_t& weights_stride, const uint32_t& output_stride,
    void* q, void* kv,
    void* sf_q, void* sf_kv,
    void* weights, void* tokens,
    void* cu_seq_len_k_start, void* cu_seq_len_k_end, uint32_t topk, bool compact, bool output_global = false
) {
    const auto code = std::format(R"(
#include <deep_gemm/mqa_logits_topk.hpp>

using namespace deep_gemm;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&mqa_fused::mqa_logits_topk_impl<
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
        config.launch_options.num_blocks.value(), compact ? "true" : "false", output_global ? "true" : "false");
    constexpr auto name = "mqa_logits_topk";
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
                    gm_ptr<c10::BFloat16>{static_cast<uint64_t>(weights_stride), reinterpret_cast<uintptr_t>(weights)},
                    gm_ptr<int32_t>{static_cast<uint64_t>(output_stride), reinterpret_cast<uintptr_t>(tokens)},
                    cu_seq_len_k_start, cu_seq_len_k_end, topk);
    };
    if (desc.is_fp4)
        launch.operator()<c10::Float4_e2m1fn_x2>(desc.head_dim / 2u);
    else
        launch.operator()<c10::Float8_e4m3fn>(desc.head_dim);
}

} // namespace deep_gemm
