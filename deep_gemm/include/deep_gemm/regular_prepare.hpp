#pragma once

#include <deep_gemm/m2_prepare.hpp>

namespace deep_gemm::mega_moe {

// Split a row only when there are enough AIVs for all its strips.
template <bool kFP4, uint32_t kHidden>
__aicore__ inline void quantize_regular(gm_ptr<bfloat16_t> x, uintptr_t data, uintptr_t scales,
                                       uint32_t rows, uint32_t lane, uint32_t lanes) {
    using namespace m2_prepare;
    static_assert(kHidden == 1536 or kHidden == 5120);
    if constexpr (kHidden == 5120) {
        if (rows * 20 <= lanes)
            PrepareInputs<false>::quantize_input<5120, 256, kFP4>(x, data, scales, rows, lane, lanes);
        else if (rows * 4 <= lanes)
            PrepareInputs<false>::quantize_input<5120, 1280, kFP4>(x, data, scales, rows, lane, lanes);
        else if (rows * 2 <= lanes)
            PrepareInputs<false>::quantize_input<5120, 2560, kFP4>(x, data, scales, rows, lane, lanes);
        else
            PrepareInputs<true>::quantize_input<5120, 5120, kFP4>(x, data, scales, rows, lane, lanes);
    } else if (rows * 6 <= lanes)
        PrepareInputs<false>::quantize_input<1536, 256, kFP4>(x, data, scales, rows, lane, lanes);
    else if (rows * 2 <= lanes)
        PrepareInputs<false>::quantize_input<1536, 768, kFP4>(x, data, scales, rows, lane, lanes);
    else
        PrepareInputs<true>::quantize_input<1536, 1536, kFP4>(x, data, scales, rows, lane, lanes);
}

// Process four full rows per DMA event, then drain the slots before
// assigning up to three tail rows to separate lanes.
template <bool kFP4, bool kDual = false>
__aicore__ inline void quantize_prefill(gm_ptr<bfloat16_t> x, uintptr_t data, uintptr_t sf,
                                       uint32_t rows, uint32_t lane, uint32_t lanes,
                                       uintptr_t shared = 0, uintptr_t shared_sf = 0) {
    using Stage = m2_prepare::PrepareInputs<true>;
    constexpr uint32_t kWidth = 5120, kRows = 4;
    const uint32_t groups = rows / kRows;
    Stage::quantize_input<kWidth * kRows, kWidth * kRows, kFP4, kDual>(x, data, sf, groups, lane, lanes, shared, shared_sf);
    if (rows % kRows) {
        const uint64_t first = groups * kRows;
        Stage::quantize_input<kWidth, kWidth, kFP4, kDual>(x.index(first, 0), data + first * (kWidth / (kFP4 ? 2 : 1)),
            sf + first * (kWidth / 32), rows % kRows, lane, lanes, shared + first * kWidth, shared_sf + first * (kWidth / 32));
    }
}

// The first lanes copy contiguous routing rows. The rest produce disjoint MX
// formats in parallel. W4A8 needs only the FP8 view for both sets of experts.
template <bool kDual, uint32_t kHidden, uint32_t kTopK>
__global__ __vector__ void regular_prepare(__gm__ bfloat16_t* x, __gm__ uint8_t* ids, __gm__ uint8_t* weights,
                                            __gm__ uint8_t* dst_ids, __gm__ uint8_t* dst_weights,
                                            uintptr_t routed, uintptr_t routed_sf, uintptr_t shared, uintptr_t shared_sf,
                                            uint32_t rows, uint32_t cores) {
    asc_init();
    constexpr uint32_t kRows = 128;
    const uint32_t route_cores = ceil_div(rows, kRows);
    if (block_idx < route_cores) {
        const uint32_t first = block_idx * kRows;
        const uint32_t count = min(kRows, rows - first);
        constexpr uint32_t kIndexBytes = kTopK * sizeof(int64_t), kWeightBytes = kTopK * sizeof(float);
        constexpr ub_ptr<uint8_t> idx(1, kRows * kIndexBytes), prob(1, kRows * kWeightBytes, idx.offset(1));
        copy_gm_to_ub(idx, ids + first * kIndexBytes, 1, count * kIndexBytes, count * kIndexBytes, idx.shape_n);
        copy_gm_to_ub(prob, weights + first * kWeightBytes, 1, count * kWeightBytes, count * kWeightBytes, prob.shape_n);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ub_to_gm(dst_ids + first * kIndexBytes, idx.ptr(), 1, count * kIndexBytes, idx.shape_n);
        copy_ub_to_gm(dst_weights + first * kWeightBytes, prob.ptr(), 1, count * kWeightBytes, prob.shape_n);
        return;
    }
    const gm_ptr<bfloat16_t> source(kHidden, reinterpret_cast<uintptr_t>(x));
    const uint32_t lane = block_idx - route_cores, lanes = cores - route_cores;
    if constexpr (kDual) {
        const auto half_lanes = lanes / 2;
        if (lane < half_lanes)
            quantize_regular<true, kHidden>(source, routed, routed_sf, rows, lane, half_lanes);
        else
            quantize_regular<false, kHidden>(source, shared, shared_sf, rows, lane - half_lanes, lanes - half_lanes);
    } else {
        quantize_regular<false, kHidden>(source, routed, routed_sf, rows, lane, lanes);
    }
}

} // namespace deep_gemm::mega_moe
