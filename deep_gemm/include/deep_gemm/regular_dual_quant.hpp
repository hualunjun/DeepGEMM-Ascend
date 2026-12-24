#pragma once

#include <deep_gemm/w4_quantize.hpp>

namespace deep_gemm::mega_moe {

// Gate has already populated the route buffers. Read each BF16 row once.
__global__ __vector__ void regular_dual_quant(__gm__ bfloat16_t* x, uintptr_t routed, uintptr_t routed_sf,
                                              uintptr_t shared, uintptr_t shared_sf, uint32_t rows, uint32_t cores) {
    constexpr uint32_t width = 5120, pairs = width / 64;
    constexpr ub_ptr<bfloat16_t> input(1, width);
    constexpr ub_ptr<uint8_t> fp4(1, width / 2, input.offset(2));
    constexpr ub_ptr<uint8_t> fp8(1, width, fp4.offset(2));
    constexpr ub_ptr<uint16_t> sf4(1, pairs, fp8.offset(2));
    constexpr ub_ptr<uint16_t> sf8(1, pairs, sf4.offset(2));
    static_assert(sf8.offset(2) + 1024 <= UBSizeBytes);
    asc_init();
    uint32_t iteration = 0;
    for (uint32_t row = block_idx; row < rows; row += cores, ++iteration) {
        const auto slot = iteration % 2;
        const auto event = static_cast<event_t>(4 + slot);
        if (iteration >= 2) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event);
        copy_gm_to_ub(input[slot], x + row * width, 1, width * 2, width * 2, width * 2);
        asc_sync_notify(PIPE_MTE2, PIPE_V, event);
        asc_sync_wait(PIPE_MTE2, PIPE_V, event);
        w4_prepare::quantize_rows<width, true>(input[slot].ptr(), fp4[slot].ptr(), sf4[slot].ptr());
        w4_prepare::quantize_rows<width, false>(input[slot].ptr(), fp8[slot].ptr(), sf8[slot].ptr());
        asc_sync_notify(PIPE_V, PIPE_MTE3, event);
        asc_sync_wait(PIPE_V, PIPE_MTE3, event);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(routed) + row * (width / 2), fp4[slot].ptr(), 1, width / 2, width / 2);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(shared) + row * width, fp8[slot].ptr(), 1, width, width);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint16_t*>(routed_sf) + row * pairs, sf4[slot].ptr(), 1, pairs, pairs * 2);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint16_t*>(shared_sf) + row * pairs, sf8[slot].ptr(), 1, pairs, pairs * 2);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event);
    }
    if (iteration) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    if (iteration > 1) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
}

} // namespace deep_gemm::mega_moe
