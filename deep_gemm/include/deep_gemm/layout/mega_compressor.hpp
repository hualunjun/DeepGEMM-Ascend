#pragma once

#include <cstdint>

namespace deep_gemm::mega_compressor {

// Dynamic UB reserved by the host and addressed by the exact 4K prefill path.
inline constexpr uint32_t kPrefillProjectionBytes = 131328;
inline constexpr uint32_t kPrefillOwnerBytes = 16 * 128 * sizeof(uint16_t);

// Identical POD ABI for the PyTorch extension, Cube and Vector cores.
struct Args {
    uintptr_t x, wkv, wgate, scratch, gamma, state;
    uintptr_t blocks, cu, used, starts, cu_out, positions, slots, trig, cache, out;
    uint32_t tokens, batch, out_rows, state_blocks, ring_size, pages, page_size, trig_rows;
    uint64_t page_stride;   // Bytes between physical cmpKV pages.
    uint64_t state_stride;  // FP32 elements between ring-cache blocks.
    float eps;
    uint32_t state_gate_first, pos64, blocks_per_token;
};

} // namespace deep_gemm::mega_compressor
