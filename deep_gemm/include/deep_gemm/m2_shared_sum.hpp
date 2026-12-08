#pragma once

#include <deep_gemm/simd/mega_moe.hpp>

namespace deep_gemm::mega_moe {

template <typename gate_t>
__simd_callee__ inline void load_shared_gate(vector_float& weight, __ubuf__ gate_t* gate) {
    if constexpr (std::is_same_v<gate_t, float>) {
        asc_loadalign_brc(weight, gate);
    } else {
        vector_bfloat16_t packed;
        asc_loadalign_brc(packed, gate);
        asc_bfloat162float(weight, packed, asc_create_mask_b16(PAT_ALL), ASC_POSITION_EVEN);
    }
}

__simd_callee__ inline void add_weighted_shared(__ubuf__ bfloat16_t* routed, __ubuf__ bfloat16_t* shared,
                                               vector_float weight, vector_bool mask) {
    vector_float value, contribution;
    load_as_float(value, routed);
    load_as_float(contribution, shared);
    asc_mul(contribution, contribution, weight, mask);
    asc_add(value, value, contribution, mask);
    vector_bfloat16_t packed;
    asc_float2bfloat16_rn(packed, value, mask, ASC_POSITION_EVEN);
    asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(routed), reinterpret_cast<vector_float&>(packed), mask);
}

template <typename gate_t, uint32_t kFixedCols>
__simd_vf__ inline void vf_m2_shared_sum(__ubuf__ bfloat16_t* routed, __ubuf__ bfloat16_t* shared,
                                         __ubuf__ gate_t* gate, uint32_t cols) {
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float weight;
    load_shared_gate(weight, gate);
    for (uint32_t i = 0; i < (kFixedCols ? kFixedCols : cols); i += sizeof(vector_float) / sizeof(float))
        add_weighted_shared(routed + i, shared + i, weight, mask);
}

template <typename gate_t, uint32_t kFixedCols>
__aicore__ __forceinline__ void m2_shared_sum_tiles(__gm__ bfloat16_t* routed, __gm__ bfloat16_t* shared,
                                                 __gm__ gate_t* gates, uint64_t gate_stride, uint32_t rows,
                                                 uint32_t num_cores, uint32_t tiles_per_row) {
    constexpr uint32_t kWidth = 3072;
    constexpr uint32_t kBufferCols = kFixedCols ? kFixedCols : kWidth;
    const uint32_t cols = kFixedCols ? kFixedCols : kWidth / tiles_per_row;
    const ub_ptr<bfloat16_t> routed_ub(1, kBufferCols), shared_ub(1, kBufferCols, routed_ub.offset(1));
    const ub_ptr<gate_t> gate_ub(1, 1, shared_ub.offset(1));
    for (uint32_t tile = block_idx; tile < rows * tiles_per_row; tile += num_cores) {
        const uint32_t offset = tile * cols;
        copy_gm_to_ub(routed_ub, routed + offset, cols * sizeof(bfloat16_t));
        copy_gm_to_ub(shared_ub, shared + offset, cols * sizeof(bfloat16_t));
        copy_gm_to_ub(gate_ub, gates + (tile / tiles_per_row) * gate_stride, sizeof(gate_t));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vf_m2_shared_sum<gate_t, kFixedCols>(routed_ub.ptr(), shared_ub.ptr(), gate_ub.ptr(), cols);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ub_to_gm(routed + offset, routed_ub, 1, cols, cols * sizeof(bfloat16_t));
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

template <typename gate_t>
__global__ __vector__ void m2_shared_sum(__gm__ bfloat16_t* routed, __gm__ bfloat16_t* shared,
                                        __gm__ gate_t* gates, uint64_t gate_stride, uint32_t rows, uint32_t num_cores) {
    asc_init();
    if (rows <= 8) {
        m2_shared_sum_tiles<gate_t, 256>(routed, shared, gates, gate_stride, rows, num_cores, 12);
        return;
    }
    // Choose a divisor of 3072 so each active core handles a contiguous strip.
    const uint32_t max_tiles = num_cores / rows;
    const uint32_t tiles_per_row = max_tiles >= 12 ? 12 : max_tiles >= 6 ? 6 :
                                   max_tiles >= 4 ? 4 : max_tiles >= 3 ? 3 : max_tiles >= 2 ? 2 : 1;
    m2_shared_sum_tiles<gate_t, 0>(routed, shared, gates, gate_stride, rows, num_cores, tiles_per_row);
}

} // namespace deep_gemm::mega_moe
