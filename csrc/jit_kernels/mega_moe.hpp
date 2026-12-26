#pragma once

#include <torch/types.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace& workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor& y;
    int32_t* cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    void* rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
    std::optional<uint32_t> ep_max_tokens;
};

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const auto num_local_experts = config.num_experts / config.num_ranks;
    const bool fp4_routed_fp8_shared = config.shared_w8a8 and config.linear2_fp4;
    const bool deepseek_ep8 = config.num_ranks == 8 and config.num_experts == 384 and config.num_topk == 6 and
        config.hidden == 5120 and config.intermediate_hidden == 2304 and
        config.num_shared_experts == 1 and config.linear1_fp4 and fp4_routed_fp8_shared and
        args.rms_weight == nullptr and args.y.scalar_type() == torch::kBFloat16;
    constexpr uint32_t kDirectMaxTokens = 1864;
    bool is_low_latency = false;
    // All peers must agree on the communication protocol, even for uneven local M.
    if (args.ep_max_tokens.has_value()) {
        DJ_HOST_ASSERT(deepseek_ep8 and not args.low_latency.has_value());
        DJ_HOST_ASSERT(args.num_tokens <= *args.ep_max_tokens and *args.ep_max_tokens <= config.num_max_tokens_per_rank);
        is_low_latency = *args.ep_max_tokens <= kDirectMaxTokens;
    } else if (args.low_latency.has_value()) {
        is_low_latency = args.low_latency.value();
        if (is_low_latency)
            DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    } else {
        // Derive a cross-rank-consistent default from registered capacity.
        const auto num_expected_m_blocks = num_local_experts *
            ceil_div(uint64_t{config.num_max_tokens_per_rank} * config.num_topk,
                     uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M);
        is_low_latency = num_local_experts <= mega_moe::layout::kNumCompletionMBlocks and
                         num_expected_m_blocks <= mega_moe::layout::kNumCompletionMBlocks;
    }
    const uint64_t routed_assignments = uint64_t{args.num_tokens} * config.num_topk;
    const uint64_t rows_per_local_expert_wave = uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M;
    // The EP-wide selector pins even short local shards to the same two specializations.
    const auto dispatch_tokens = args.ep_max_tokens.value_or(args.num_tokens);
    const bool direct_routed_fp4 = deepseek_ep8 and (is_low_latency or args.ep_max_tokens.has_value())
        ? is_low_latency and dispatch_tokens <= kDirectMaxTokens
        : config.linear2_fp4 and config.num_shared_experts > 0 and routed_assignments <= rows_per_local_expert_wave / 2;
    // Four 32 KiB source stages improve routed-only FP4 latency for light expert loads.
    const uint64_t max_rows_for_short_k = config.linear2_fp4 ? 96 : 80;
    const bool short_routed_k = is_low_latency and config.num_shared_experts == 0 and
        config.linear1_fp4 and routed_assignments <= num_local_experts * max_rows_for_short_k;
    // Keep the existing opt-out scoped to exactly 4096 rows.
    const bool native_pull = deepseek_ep8 and not is_low_latency and dispatch_tokens > kDirectMaxTokens and
        (dispatch_tokens != 4096 or deep_jit::get_env<int>("DG_PREFILL_NATIVE_4K", 1) == 1);
    const bool overlap_shared_dispatch = not native_pull and not is_low_latency and fp4_routed_fp8_shared and
        config.num_shared_experts == 1 and not direct_routed_fp4 and routed_assignments <= 2 * rows_per_local_expert_wave;
    const int lookahead = native_pull and dispatch_tokens == 8192 ?
        deep_jit::get_env<int>("DG_PREFILL_LOOKAHEAD_8K", 4) : 4;
    DJ_HOST_ASSERT(lookahead == 2 or lookahead == 4 or lookahead == 6);
    const auto code = std::format(R"(
#define DG_NATIVE_L1_LOOKAHEAD {}
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        lookahead, config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, config.linear1_fp4, config.linear2_fp4, config.shared_w8a8, direct_routed_fp4, overlap_shared_dispatch, short_routed_k, native_pull);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps);
}

} // namespace deep_gemm
