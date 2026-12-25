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

static void launch_mqa_logits(
    const MQALogitsDesc& desc, const MQALogitsConfig& config,
    const uint32_t& weights_stride, const uint32_t& logits_stride,
    void* q, void* kv,
    void* sf_q, void* sf_kv,
    void* weights, void* logits,
    void* cu_seq_len_k_start, void* cu_seq_len_k_end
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
        {}>);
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
        config.launch_options.num_blocks.value());
    constexpr auto name = "mqa_logits";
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
                    gm_ptr<c10::BFloat16>{static_cast<uint64_t>(logits_stride), reinterpret_cast<uintptr_t>(logits)},
                    cu_seq_len_k_start, cu_seq_len_k_end);
    };
    if (desc.is_fp4)
        launch.operator()<c10::Float4_e2m1fn_x2>(desc.head_dim / 2u);
    else
        launch.operator()<c10::Float8_e4m3fn>(desc.head_dim);
}

} // namespace deep_gemm
