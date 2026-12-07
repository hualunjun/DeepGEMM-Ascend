#pragma once

#include <deep_gemm/simd/mega_moe.hpp>

namespace deep_gemm::mega_moe {

template <typename gate_t, uint32_t kCols>
__simd_vf__ inline void vf_m2_shared_sum(__ubuf__ bfloat16_t* routed, __ubuf__ bfloat16_t* shared,
                                         __ubuf__ gate_t* gate) {
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float weight;
    if constexpr (std::is_same_v<gate_t, float>) {
        asc_loadalign_brc(weight, gate);
    } else {
        vector_bfloat16_t packed;
        asc_loadalign_brc(packed, gate);
        asc_bfloat162float(weight, packed, asc_create_mask_b16(PAT_ALL), ASC_POSITION_EVEN);
    }
    for (uint32_t i = 0; i < kCols; i += sizeof(vector_float) / sizeof(float)) {
        vector_float value, contribution;
        load_as_float(value, routed + i);
        load_as_float(contribution, shared + i);
        asc_mul(contribution, contribution, weight, mask);
        asc_add(value, value, contribution, mask);
        vector_bfloat16_t packed;
        asc_float2bfloat16_rn(packed, value, mask, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(routed + i), reinterpret_cast<vector_float&>(packed), mask);
    }
}

template <typename gate_t>
__global__ __vector__ void m2_shared_sum(__gm__ bfloat16_t* routed, __gm__ bfloat16_t* shared,
                                        __gm__ gate_t* gates, uint64_t gate_stride, uint32_t rows, uint32_t num_cores) {
    asc_init();
    constexpr uint32_t kCols = 256, kTilesPerRow = 3072 / kCols;
    const ub_ptr<bfloat16_t> routed_ub(1, kCols), shared_ub(1, kCols, routed_ub.offset(1));
    const ub_ptr<gate_t> gate_ub(1, 1, shared_ub.offset(1));
    for (uint32_t tile = block_idx; tile < rows * kTilesPerRow; tile += num_cores) {
        const uint32_t offset = tile * kCols;
        copy_gm_to_ub(routed_ub, routed + offset, kCols * sizeof(bfloat16_t));
        copy_gm_to_ub(shared_ub, shared + offset, kCols * sizeof(bfloat16_t));
        copy_gm_to_ub(gate_ub, gates + (tile / kTilesPerRow) * gate_stride, sizeof(gate_t));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vf_m2_shared_sum<gate_t, kCols>(routed_ub.ptr(), shared_ub.ptr(), gate_ub.ptr());
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ub_to_gm(routed + offset, routed_ub, 1, kCols, kCols * sizeof(bfloat16_t));
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

} // namespace deep_gemm::mega_moe
