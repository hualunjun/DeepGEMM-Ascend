#pragma once

#include <deep_gemm/m2_shared_sum.hpp>

namespace deep_gemm::mega_moe {

template <typename gate_t>
__simd_vf__ inline void vf_weight_projection_strip(__ubuf__ bfloat16_t* routed, __ubuf__ bfloat16_t* shared,
                                                  __ubuf__ gate_t* gates, uint32_t rows, uint32_t gate_pitch) {
    static_assert(sizeof(vector_float) / sizeof(float) == 64);
    for (uint32_t row = 0; row < rows; ++row) {
        vector_float weight;
        load_shared_gate(weight, gates + row * gate_pitch);
        // Both vector loads stay inside this 96-column row. Write 32 lanes, then the remaining 64.
        add_weighted_shared(routed + row * 96, shared + row * 96, weight, asc_create_mask_b32(PAT_VL32));
        add_weighted_shared(routed + row * 96 + 32, shared + row * 96 + 32, weight, asc_create_mask_b32(PAT_ALL));
    }
}

template <typename gate_t, uint32_t kMaxRows>
__global__ __mix__(1, 2) void m2_project_output(__gm__ bfloat16_t* routed, __gm__ bfloat16_t* weight,
                                              __gm__ bfloat16_t* shared, __gm__ gate_t* gates,
                                              __gm__ bfloat16_t* output, uint64_t gate_stride, uint32_t rows) {
    asc_init();
    static_assert(kMaxRows == 64 || kMaxRows == 128);
    constexpr uint32_t kCols = 96, kHidden = 1536, kOutput = 3072;
    constexpr uint32_t kBlockK = 512, kMadK = 128, kStages = 2;
    static_assert(kNumAICores * kCols == kOutput);

    const uint32_t col = block_idx * kCols;
    constexpr ub_ptr<bfloat16_t> result(kMaxRows, kCols);
    if ASCEND_IS_AIC {
        constexpr l1_ptr<bfloat16_t, Major::K> l1a(kMaxRows, kBlockK);
        constexpr l1_ptr<bfloat16_t, Major::K> l1b(kCols, kBlockK, l1a.offset(kStages));
        constexpr l0a_ptr<bfloat16_t> l0a(kMaxRows, kMadK);
        constexpr l0b_ptr<bfloat16_t> l0b(kCols, kMadK);
        constexpr l0c_ptr<float> l0c(kMaxRows, kCols);
        static_assert(l1b.offset(kStages) <= L1SizeBytes && l0a.offset(kStages) <= L0ASizeBytes &&
                      l0b.offset(kStages) <= L0BSizeBytes);
        const gm_ptr<bfloat16_t> a(kHidden, reinterpret_cast<uintptr_t>(routed));
        const gm_ptr<bfloat16_t> b(kHidden, reinterpret_cast<uintptr_t>(weight));
        const auto accum = l0c.as_mad_aligned(rows, kCols);

        for (uint32_t block = 0; block < kHidden / kBlockK; ++block) {
            const auto l1_stage = static_cast<event_t>(block % kStages);
            if (block >= kStages)
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, l1_stage);
            copy_gm_to_l1(l1a[l1_stage], a.index(0, block * kBlockK), rows, kBlockK, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            copy_gm_to_l1(l1b[l1_stage], b.index(col, block * kBlockK), kCols, kBlockK, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, l1_stage);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, l1_stage);

            for (uint32_t k = 0; k < kBlockK; k += kMadK) {
                const uint32_t step = (block * kBlockK + k) / kMadK;
                const auto l0_stage = static_cast<event_t>(step % kStages);
                const auto a_tile = l0a[l0_stage].as_mad_aligned(rows, kMadK);
                const auto b_tile = l0b[l0_stage].as_mad_aligned(kCols, kMadK);
                if (step >= kStages)
                    asc_sync_wait(PIPE_M, PIPE_MTE1, l0_stage);
                copy_l1_to_l0a(a_tile, l1a[l1_stage], 0, k);
                copy_l1_to_l0b(b_tile, l1b[l1_stage], 0, k);
                asc_sync_notify(PIPE_MTE1, PIPE_M, l0_stage);
                asc_sync_wait(PIPE_MTE1, PIPE_M, l0_stage);
                mad(accum, a_tile, b_tile, rows, kCols, kMadK,
                    step + 1 == kHidden / kMadK ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                    step == 0);
                if (step + kStages < kHidden / kMadK)
                    asc_sync_notify(PIPE_M, PIPE_MTE1, l0_stage);
            }
            if (block + kStages < kHidden / kBlockK)
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, l1_stage);
        }
        // FIX first rounds the projection to BF16, matching the unfused linear operator.
        copy_l0c_to_ub(result, accum, rows, kCols, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
        set_intra_block(PIPE_FIX, 0, 0);
    } else if (asc_get_sub_block_id() == 0) {
        constexpr uint32_t kGatePitch = kDataBlockBytes / sizeof(gate_t);
        constexpr ub_ptr<bfloat16_t> shared_tile(kMaxRows, kCols, result.offset(1));
        constexpr ub_ptr<gate_t> gate_tile(kMaxRows, kGatePitch, shared_tile.offset(1));
        static_assert(gate_tile.offset(1) <= UBSizeBytes);
        copy_gm_to_ub(shared_tile, shared + col, rows, kCols * sizeof(bfloat16_t),
                      kOutput * sizeof(bfloat16_t), kCols * sizeof(bfloat16_t));
        copy_gm_to_ub(gate_tile, gates, gate_stride ? rows : 1u, sizeof(gate_t),
                      gate_stride * sizeof(gate_t), kDataBlockBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
        wait_intra_block(PIPE_V, 0, 0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
        vf_weight_projection_strip(result.ptr(), shared_tile.ptr(), gate_tile.ptr(), rows, gate_stride ? kGatePitch : 0u);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ub_to_gm(output + col, result, rows, kCols, kOutput * sizeof(bfloat16_t));
    }
}

} // namespace deep_gemm::mega_moe
