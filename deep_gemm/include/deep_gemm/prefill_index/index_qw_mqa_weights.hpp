#pragma once

#include <deep_gemm/prefill_index/indexer_prologue_qw.hpp>
#include <kernel_operator.h>

namespace deep_gemm::qw_sparse {

__simd_vf__ inline void scale_and_cast_w(__ubuf__ bfloat16_t* dst, __ubuf__ float* src, float scale, uint32_t rows) {
    namespace reg = AscendC::Reg;
    static constexpr reg::CastTrait trait = {reg::RegLayout::ZERO, reg::SatMode::NO_SAT,
                                      reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    uint32_t count = ipqw::kHeads;
    reg::MaskReg mask = reg::UpdateMask<float>(count);
    // LoadAlign reads a full register. Even the last row fits in its 32 KiB score slot.
    static_assert((ipqw::kEpilogueRows + 1) * ipqw::kHeads * sizeof(float) <= 32 * 1024);
    for (uint32_t i = 0; i < rows; ++i) {
        reg::RegTensor<float> value;
        reg::RegTensor<bfloat16_t> packed;
        reg::LoadAlign<float, reg::LoadDist::DIST_NORM>(value, src + i * ipqw::kHeads);
        reg::Muls(value, value, scale, mask);
        reg::Cast<bfloat16_t, float, trait>(packed, value, mask);
        reg::StoreAlign<bfloat16_t, reg::StoreDist::DIST_PACK_B32>(dst + i * ipqw::kHeads, packed, mask);
    }
}

template <uint32_t Offset>
struct StoreSparseWeightsAt {
    using Type = bfloat16_t;
    __aicore__ static inline void store(__ubuf__ float* scores, __gm__ bfloat16_t* w, float scale, uint32_t rows) {
        constexpr ub_ptr<bfloat16_t> tile(ipqw::kEpilogueRows, ipqw::kHeads, Offset);
        static_assert(tile.offset(1) <= 248 * 1024);
        static_assert(Offset != ipqw::kSinOffset || tile.offset(1) <= ipqw::kCosOffset);
        asc_vf_call<scale_and_cast_w>(tile.ptr(), scores, scale, rows);
        set_flags<PIPE_V, PIPE_MTE3, 1>();
        wait_flags<PIPE_V, PIPE_MTE3, 1>();
        copy_ub_to_gm(w, tile, rows, ipqw::kHeads, ipqw::kHeads * sizeof(bfloat16_t));
        set_flags<PIPE_MTE3, PIPE_S, 1>();
        wait_flags<PIPE_MTE3, PIPE_S, 1>();
    }
};

} // namespace deep_gemm::qw_sparse
