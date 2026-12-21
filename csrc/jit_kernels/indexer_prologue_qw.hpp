#pragma once

#include "../jit/jit.hpp"

namespace deep_gemm::ipqw {

static void launch_indexer_prologue_qw(void* x, void* qr, void* wqb, void* ww,
                                       void* qr_sf, void* wqb_sf, void* sin, void* cos,
                                       void* q, void* q_sf, void* w, uint32_t tokens, float scale) {
    constexpr auto name = "indexer_prologue_qw";
    constexpr auto code = R"(
#include <deep_gemm/indexer_prologue_qw.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::ipqw::indexer_prologue_qw_impl<64>);
}
)";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);
    jit->launch(kernel, {.num_blocks = runtime->get_num_sms()},
                x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q, q_sf, w, tokens, scale);
}

} // namespace deep_gemm::ipqw

