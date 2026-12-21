#pragma once

#include <deep_gemm/mega_compressor_prefill.hpp>

namespace deep_gemm::mega_compressor {

// One 48x64 FP32 tile per Cube. Adjacent tiles share X and start with
// opposite operands so only half the row group requests X first.
__aicore__ __forceinline__ void project_b16(const Args& a) {
    constexpr uint32_t Hidden = 5120, kM = 48, kN = 64, kK = 1024, kMadK = 256;
    constexpr uint32_t kStages = 2;
    static_assert(Hidden % kK == 0 && kK % kMadK == 0);
    constexpr l1_ptr<bfloat16_t> l1a(kM, kK);
    constexpr l1_ptr<bfloat16_t> l1b(kN, kK, l1a.offset(kStages));
    constexpr l0a_ptr<bfloat16_t> l0a(kM, kMadK);
    constexpr l0b_ptr<bfloat16_t> l0b(kN, kMadK);
    constexpr l0c_ptr<float> l0c(kM, kN);
    static_assert(l1b.offset(kStages) <= L1SizeBytes && l0c.offset(1) <= L0CSizeBytes);
    static_assert(l0a.offset(kStages) <= L0ASizeBytes && l0b.offset(kStages) <= L0BSizeBytes);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> x_ready{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> w_ready{kStages};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    notify<PIPE_MTE1, PIPE_MTE2, kStages>(l1_free);
    notify<PIPE_M, PIPE_MTE1, kStages>(l0_free);

    const gm_ptr<bfloat16_t> x(Hidden, a.x);
    const gm_ptr<float> dst(1024, a.scratch);
    const uint32_t block = asc_get_block_idx();
    const uint32_t row = (block / 16) * kM;
    const uint32_t col = (block % 16) * kN;
    const bool weight_first = (block & 1) != 0;
    const gm_ptr<bfloat16_t> w(Hidden, col < 512 ? a.wkv : a.wgate);
    const auto wt = w.index(col % 512, 0);
    const auto acc = l0c.as_mad_aligned(kM, kN);
    for (uint32_t k = 0; k < Hidden; k += kK) {
        const uint32_t l1 = k / kK % kStages;
        wait(l1_free, l1);
        if (weight_first) {
            copy_gm_to_l1(l1b[l1], wt.index(0, k), kN, kK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            notify(w_ready, l1);
            copy_gm_to_l1(l1a[l1], x.index(row, k), kM, kK);
            notify(x_ready, l1);
        } else {
            copy_gm_to_l1(l1a[l1], x.index(row, k), kM, kK);
            notify(x_ready, l1);
            copy_gm_to_l1(l1b[l1], wt.index(0, k), kN, kK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            notify(w_ready, l1);
        }
        // Start the first L0 transfer as soon as that operand is ready.
        // All later slices can reuse both operands without extra waits.
        #pragma unroll
        for (uint32_t inner = 0; inner < kK; inner += kMadK) {
            const uint32_t stage = (k + inner) / kMadK % kStages;
            const auto at = l0a[stage].as_mad_aligned(kM, kMadK);
            wait(l0_free, stage);
            if (inner == 0 && weight_first) {
                wait(w_ready, l1);
                copy_l1_to_l0b(l0b[stage], l1b[l1], 0, inner);
                wait(x_ready, l1);
                copy_l1_to_l0a(at, l1a[l1], 0, inner);
            } else {
                if (inner == 0) wait(x_ready, l1);
                copy_l1_to_l0a(at, l1a[l1], 0, inner);
                if (inner == 0) wait(w_ready, l1);
                copy_l1_to_l0b(l0b[stage], l1b[l1], 0, inner);
            }
            notify(l0_ready, stage);
            wait(l0_ready, stage);
            const auto flag = k + inner + kMadK == Hidden
                ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
            mad(acc, at, l0b[stage], kM, kN, kMadK, flag, k + inner == 0);
            notify(l0_free, stage);
        }
        notify(l1_free, l1);
    }
    copy_l0c_to_gm(dst.index(row, col).ptr(), acc, kM, kN, dst.stride_outer);
    wait<PIPE_MTE1, PIPE_MTE2, kStages>(l1_free);
    wait<PIPE_M, PIPE_MTE1, kStages>(l0_free);
}

} // namespace deep_gemm::mega_compressor
