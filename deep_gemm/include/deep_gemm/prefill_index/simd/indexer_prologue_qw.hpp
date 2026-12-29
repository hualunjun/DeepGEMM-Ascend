#pragma once

#include <deep_gemm/ascend.hpp>
#include <kernel_operator.h>

namespace deep_gemm::ipqw {

// FIX alternates two 64-KiB score buffers for a 64-row, two-head projection.
inline constexpr uint32_t kEpilogueRows = 64;
inline constexpr uint32_t kRopeChannels = 64;
inline constexpr uint32_t kPackedHead = 64;
inline constexpr uint32_t kHeads = 32;
inline constexpr uint32_t kGroupCount = 4;
inline constexpr uint32_t kSinOffset = 128 * 1024;
inline constexpr uint32_t kCosOffset = kSinOffset + kEpilogueRows * kRopeChannels * sizeof(float);
inline constexpr uint32_t kPackedOffset = kCosOffset + kEpilogueRows * kRopeChannels * sizeof(float);
inline constexpr uint32_t kScaleOffset = kPackedOffset + kEpilogueRows * kPackedHead;
// Single-head scale rows use a 32-byte UB pitch for the strided GM copy.
inline constexpr uint32_t kScalePitch = 32;
static_assert(kScaleOffset + kEpilogueRows * kScalePitch <= 248 * 1024);

// All E2M1 midpoints and the 1.5 * 2^e scale boundary are exactly
// representable in BF16 with an even low bit. Round-to-odd preserves both
// exact equalities and the side of a boundary for any finite FP32 lane.
__simd_callee__ inline void quantize_head(vector_float plain_channels, vector_float rotary_channels,
                                         vector_uint16_t group_index, __ubuf__ uint8_t* packed,
                                         __ubuf__ uint32_t* scale_output) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto low_64 = asc_create_mask_b16(PAT_VL64);
    vector_uint16_t low, high, sticky, mask, magnitude;
    asc_deintlv(low, high, reinterpret_cast<vector_uint16_t&>(plain_channels),
                reinterpret_cast<vector_uint16_t&>(rotary_channels));
    asc_min_scalar(sticky, low, uint16_t{1}, all);
    asc_duplicate_scalar(mask, uint16_t{0x7fff});
    asc_and(magnitude, high, mask, all);
    asc_or(magnitude, magnitude, sticky, all);

    vector_uint16_t even, odd, pairs, amax, scale, unit;
    asc_deintlv(even, odd, magnitude, magnitude);
    asc_max(pairs, even, odd, all);
    // Sixteen adjacent pair maxima occupy one 32-byte block and cover a group of 32.
    asc_reduce_max_datablock(amax, pairs, all);
    const auto four = asc_create_mask_b16(PAT_VL4);
    vector_bool is_zero;
    asc_eq_scalar(is_zero, amax, uint16_t{0}, four);
    // Adding 0x3f carries into the BF16 exponent only above a 1.5 significand.
    asc_add_scalar(scale, amax, uint16_t{0x3f}, four);
    asc_shiftright_scalar(scale, scale, 7, four);
    auto& biased_exponent = reinterpret_cast<vector_int16_t&>(scale);
    asc_add_scalar(biased_exponent, biased_exponent, int16_t{-2}, four);
    asc_max_scalar(biased_exponent, biased_exponent, int16_t{1}, four);
    asc_duplicate_scalar(unit, uint16_t{127});
    asc_select(scale, unit, scale, is_zero);
    vector_uint8_t scale_bytes;
    asc_pack_to_low(scale_bytes, scale);
    asc_storealign_1st(scale_output, reinterpret_cast<vector_uint32_t&>(scale_bytes));

    vector_int16_t delta, normalized;
    asc_add_scalar(delta, biased_exponent, int16_t{-127}, four);
    asc_shiftleft_scalar(delta, delta, 7, four);
    vector_uint16_t per_lane_delta;
    asc_gather(per_lane_delta, reinterpret_cast<vector_uint16_t&>(delta), group_index);
    // A subnormal has no implicit leading one. For its 7-bit significand m,
    // use (2*m - 128) for m >= 64 and (4*m - 256) below 64. This retains
    // the 0.25 and 0.75 midpoint comparisons at the smallest group scales.
    vector_bool subnormal;
    vector_int16_t sub_key, lower, magnitude_key;
    asc_lt_scalar(subnormal, magnitude, uint16_t{128}, all);
    asc_shiftleft_scalar(sub_key, reinterpret_cast<vector_int16_t&>(magnitude), 1, all);
    asc_add_scalar(sub_key, sub_key, int16_t{-128}, all);
    asc_min_scalar(lower, sub_key, int16_t{0}, all);
    asc_add(sub_key, sub_key, lower, all);
    asc_select(magnitude_key, sub_key, reinterpret_cast<vector_int16_t&>(magnitude), subnormal);
    asc_sub(normalized, magnitude_key, reinterpret_cast<vector_int16_t&>(per_lane_delta), all);
    asc_max_scalar(normalized, normalized, int16_t{0}, all);
    vector_fp4x2_e2m1_t fp4;
    asc_bfloat162e2m1x2_rn(fp4, reinterpret_cast<vector_bfloat16_t&>(normalized),
                         all, ASC_DISPERSE_FIRST_QUARTER);

    // An exact negative zero has no sign in the reference. A negative nonzero
    // retains its sign even if its magnitude rounds to zero.
    vector_uint16_t sign, eight, zero;
    vector_bool is_nonzero;
    asc_gt_scalar(is_nonzero, magnitude, uint16_t{0}, all);
    asc_shiftright_scalar(sign, high, 12, all);
    asc_duplicate_scalar(eight, uint16_t{8});
    asc_and(sign, sign, eight, all);
    asc_duplicate_scalar(zero, uint16_t{0});
    asc_select(sign, sign, zero, is_nonzero);
    vector_uint16_t nibbles;
    // Preserve the converter's full packed result while inserting the sign bits.
    asc_or(nibbles, reinterpret_cast<vector_uint16_t&>(fp4), sign, all);
    asc_deintlv(even, odd, nibbles, nibbles);
    asc_shiftleft_scalar(odd, odd, 4, low_64);
    asc_or(even, even, odd, low_64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(packed), even, low_64);
}

struct NDInputs {
    __gm__ float* cache;
    __gm__ int32_t* positions;
    uint32_t cache_rows, qr_pitch, wqb_pitch;
};

template <bool kND>
__aicore__ inline void load_rope(__gm__ float* sn, __gm__ float* cs, NDInputs nd, uint64_t first, uint32_t rows) {
    constexpr ub_ptr<float> sine(kEpilogueRows, kRopeChannels, kSinOffset);
    constexpr ub_ptr<float> cosine(kEpilogueRows, kRopeChannels, kCosOffset);
    if constexpr (kND) {
        // The expanded sine tile is unused. Stage position IDs there for scalar indexing.
        auto* ids = reinterpret_cast<__ubuf__ int32_t*>(kSinOffset);
        copy_gm_to_ub(ids, nd.positions + first, 1, rows, rows * sizeof(int32_t));
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t id = ids[r];
            const uint64_t safe = id < nd.cache_rows ? id : 0;
            copy_gm_to_ub(cosine.ptr() + r * 64, nd.cache + safe * 64, 1, 64, 64 * sizeof(float));
        }
    } else {
        copy_gm_to_ub(sine.ptr(), sn + first * 64, rows, 64, 64 * sizeof(float));
        copy_gm_to_ub(cosine.ptr(), cs + first * 64, rows, 64, 64 * sizeof(float));
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

template <uint32_t HeadsPerGroup = 1, bool kCompact = false>
__simd_vf__ inline void vf_finish_q(__ubuf__ float* scores, __ubuf__ float* sin_table,
                                    __ubuf__ float* cos_table, __ubuf__ uint8_t* packed,
                                    __ubuf__ uint8_t* scale_bytes, uint32_t rows, uint32_t score_stride = 128) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane;
    vector_uint32_t one, partner, even_sign;
    asc_arange(lane, int32_t{0});
    asc_duplicate_scalar(one, 1u);
    asc_xor(partner, reinterpret_cast<vector_uint32_t&>(lane), one, all);
    asc_shiftleft_scalar(even_sign, partner, 31, all);

    vector_int16_t fp4_lanes;
    vector_uint16_t groups;
    asc_arange(fp4_lanes, int16_t{0});
    asc_shiftright_scalar(groups, reinterpret_cast<vector_uint16_t&>(fp4_lanes), 5,
                          asc_create_mask_b16(PAT_ALL));
    for (uint32_t r = 0; r < rows; ++r) {
        vector_float first, tail, sine, cosine, rotated;
        vector_uint32_t paired;
        asc_loadalign(first, scores + r * score_stride);
        asc_loadalign(tail, scores + r * score_stride + 64);
        if constexpr (kCompact) {
            vector_float angles;
            asc_loadalign(angles, cos_table + r * 64);
            asc_intlv(cosine, sine, angles, angles);
        } else {
            asc_loadalign(sine, sin_table + r * 64);
            asc_loadalign(cosine, cos_table + r * 64);
        }
        asc_gather(paired, reinterpret_cast<vector_uint32_t&>(tail), partner);
        asc_xor(paired, paired, even_sign, all);
        asc_mul(rotated, tail, cosine, all);
        asc_mula(rotated, reinterpret_cast<vector_float&>(paired), sine, all);

        auto* head_scales = scale_bytes + r * aligned(HeadsPerGroup * 4u, 32u);
        quantize_head(first, rotated, groups, packed + r * kPackedHead * HeadsPerGroup,
                      reinterpret_cast<__ubuf__ uint32_t*>(head_scales));
    }
}

__simd_vf__ inline void vf_finish_w(__ubuf__ float* scores, float scale, uint32_t rows) {
    const auto half = asc_create_mask_b32(PAT_VL32);
    for (uint32_t r = 0; r < rows; ++r) {
        vector_float values;
        asc_loadalign(values, scores + r * kHeads);
        asc_mul_scalar(values, values, scale, half);
        asc_storealign(scores + r * kHeads, values, half);
    }
}

template <bool kCompact>
__aicore__ inline void finish_q(__ubuf__ float* scores, __gm__ uint8_t* q, __gm__ uint8_t* sf, uint32_t rows) {
    constexpr ub_ptr<float> sin_tile(kEpilogueRows, kRopeChannels, kSinOffset);
    constexpr ub_ptr<float> cos_tile(kEpilogueRows, kRopeChannels, kCosOffset);
    constexpr ub_ptr<uint8_t> packed(kEpilogueRows, kPackedHead, kPackedOffset);
    constexpr ub_ptr<uint8_t> scales(kEpilogueRows, kScalePitch, kScaleOffset);
    vf_finish_q<1, kCompact>(scores, sin_tile.ptr(), cos_tile.ptr(), packed.ptr(), scales.ptr(), rows);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ub_to_gm(q, packed, rows, kPackedHead, kHeads * kPackedHead);
    copy_ub_to_gm(sf, scales, rows, kGroupCount, kHeads * kGroupCount);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline void finish_w(__ubuf__ float* scores, __gm__ float* w, float scale, uint32_t rows) {
    vf_finish_w(scores, scale, rows);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const ub_ptr<float> tile(rows, kHeads, reinterpret_cast<uintptr_t>(scores));
    copy_ub_to_gm(w, tile, rows, kHeads, kHeads * sizeof(float));
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__simd_vf__ inline void scale_and_cast_w(__ubuf__ bfloat16_t* dst, __ubuf__ float* src, float scale, uint32_t rows) {
    namespace reg = AscendC::Reg;
    static constexpr reg::CastTrait trait = {reg::RegLayout::ZERO, reg::SatMode::NO_SAT,
                                      reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    uint32_t count = kHeads;
    reg::MaskReg mask = reg::UpdateMask<float>(count);
    // LoadAlign reads a full register. Even the last row fits in its 32 KiB score slot.
    static_assert((kEpilogueRows + 1) * kHeads * sizeof(float) <= 32 * 1024);
    for (uint32_t i = 0; i < rows; ++i) {
        reg::RegTensor<float> value;
        reg::RegTensor<bfloat16_t> packed;
        reg::LoadAlign<float, reg::LoadDist::DIST_NORM>(value, src + i * kHeads);
        reg::Muls(value, value, scale, mask);
        reg::Cast<bfloat16_t, float, trait>(packed, value, mask);
        reg::StoreAlign<bfloat16_t, reg::StoreDist::DIST_PACK_B32>(dst + i * kHeads, packed, mask);
    }
}

struct StoreBFloatWeights {
    using Type = bfloat16_t;
    __aicore__ static inline void store(__ubuf__ float* scores, __gm__ bfloat16_t* w, float scale, uint32_t rows) {
        // Q has retired its sine table before W runs on this AIV.
        constexpr ub_ptr<bfloat16_t> tile(kEpilogueRows, kHeads, kSinOffset);
        static_assert(tile.offset(1) <= kCosOffset);
        asc_vf_call<scale_and_cast_w>(tile.ptr(), scores, scale, rows);
        set_flags<PIPE_V, PIPE_MTE3, 1>();
        wait_flags<PIPE_V, PIPE_MTE3, 1>();
        copy_ub_to_gm(w, tile, rows, kHeads, kHeads * sizeof(bfloat16_t));
        set_flags<PIPE_MTE3, PIPE_S, 1>();
        wait_flags<PIPE_MTE3, PIPE_S, 1>();
    }
};

} // namespace deep_gemm::ipqw
