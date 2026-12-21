#pragma once

#include <deep_gemm/layout/mega_compressor.hpp>
#include "../jit/jit.hpp"

namespace deep_gemm::mega_compressor {

static void launch(const Args& args, uint32_t hidden, uint32_t ratio, uint32_t record_bytes,
                   uint32_t rotary_dim, bool neox, int cores, aclrtStream stream) {
    const bool b96_decode = record_bytes == 288 && rotary_dim == 64 && !neox && hidden == 5120 && ratio == 2 &&
                            args.batch == 96 && args.tokens == 96 && !args.cu && !args.cu_out &&
                            cores == 32 && runtime->get_npu_arch() == 3510;
    const auto code = b96_decode ? std::format(R"(
#include <deep_gemm/mega_compressor_decode_b96.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_compressor::decode_b96_impl<{},{},{}>);
}}
)", record_bytes, rotary_dim, neox) : std::format(R"(
#include <deep_gemm/mega_compressor.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_compressor::mega_compressor_impl<{},{},{},{},{},{}>);
}}
)", hidden, cores, ratio, record_bytes, rotary_dim, neox);
    const deep_jit::Ascend::CompilerOptions flags{
        .extra_bisheng_flags = {"-fno-fast-math", "-mllvm", "-cce-loop-vfcall-specialization=false"}};
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_compressor", code, flags);
        return;
    }
    auto kernel = jit->compile("mega_compressor", code, flags);
    // The 4K prefill kernel places two 128x128 FP32 projection tiles after its argument record.
    const bool pooled_prefill = hidden == 5120 && args.tokens == 4096 && args.batch == 1 && cores == 32;
    int ubuf_bytes = pooled_prefill ? kPrefillProjectionBytes : 256;
    if (pooled_prefill && ratio == 2 && args.cu_out && args.state && args.wgate && args.out_rows == 2048 &&
        ((args.gamma | args.out | args.scratch) & 7u) == 0 && ((args.cache | args.page_stride) & 3u) == 0 &&
        runtime->get_npu_arch() == 3510)
        ubuf_bytes += kPrefillOwnerBytes;
    launch_replicated(kernel, {.stream = stream, .num_blocks = cores, .num_ubuf_bytes = ubuf_bytes}, args);
}

} // namespace deep_gemm::mega_compressor
