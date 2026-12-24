#pragma once

#include <deep_gemm/w4_quantize.hpp>

namespace deep_gemm::mega_moe {

// At most two lanes copy the routes. The remaining lanes split the two MX formats.
__global__ __vector__ void regular_prepare(__gm__ bfloat16_t* x, __gm__ uint8_t* ids, __gm__ uint8_t* weights,
                                            __gm__ uint8_t* dst_ids, __gm__ uint8_t* dst_weights,
                                            uintptr_t routed, uintptr_t routed_sf, uintptr_t shared, uintptr_t shared_sf,
                                            uint32_t rows, uint32_t cores) {
    using namespace w4_prepare;
    constexpr uint32_t kHidden = 5120, kTopK = 6;
    asc_init();
    constexpr uint32_t kRows = 512;
    const uint32_t route_cores = rows > kRows && cores >= 4 ? 2u : 1u;
    if (block_idx < route_cores) {
        // Reuse the same UB only after both previous stores have completed.
        for (uint32_t first = block_idx * kRows; first < rows; first += route_cores * kRows) {
            if (first >= route_cores * kRows)
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            const uint32_t count = min(kRows, rows - first);
            constexpr uint32_t kIndexBytes = kTopK * sizeof(int64_t), kWeightBytes = kTopK * sizeof(float);
            constexpr ub_ptr<uint8_t> idx(1, kRows * kIndexBytes), prob(1, kRows * kWeightBytes, idx.offset(1));
            copy_gm_to_ub(idx, ids + first * kIndexBytes, 1, count * kIndexBytes, count * kIndexBytes, idx.shape_n);
            copy_gm_to_ub(prob, weights + first * kWeightBytes, 1, count * kWeightBytes, count * kWeightBytes, prob.shape_n);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            copy_ub_to_gm(dst_ids + first * kIndexBytes, idx.ptr(), 1, count * kIndexBytes, idx.shape_n);
            copy_ub_to_gm(dst_weights + first * kWeightBytes, prob.ptr(), 1, count * kWeightBytes, prob.shape_n);
            if (first + route_cores * kRows < rows)
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        }
        return;
    }
    const gm_ptr<bfloat16_t> source(kHidden, reinterpret_cast<uintptr_t>(x));
    const uint32_t lane = block_idx - route_cores, lanes = cores - route_cores;
    const auto half_lanes = lanes / 2;
    if (lane < half_lanes)
        quantize_regular<true>(source, routed, routed_sf, rows, lane, half_lanes);
    else
        quantize_regular<false>(source, shared, shared_sf, rows, lane - half_lanes, lanes - half_lanes);
}

} // namespace deep_gemm::mega_moe
