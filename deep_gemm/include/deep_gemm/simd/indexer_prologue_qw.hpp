#pragma once

#include <deep_gemm/ascend.hpp>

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

template <uint32_t HeadsPerGroup = 1>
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
        asc_loadalign(sine, sin_table + r * 64);
        asc_loadalign(cosine, cos_table + r * 64);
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

__aicore__ inline void finish_q(__ubuf__ float* scores, __gm__ float* sin_table, __gm__ float* cos_table,
                               __gm__ uint8_t* q, __gm__ uint8_t* sf, uint32_t rows) {
    constexpr ub_ptr<float> sin_tile(kEpilogueRows, kRopeChannels, kSinOffset);
    constexpr ub_ptr<float> cos_tile(kEpilogueRows, kRopeChannels, kCosOffset);
    constexpr ub_ptr<uint8_t> packed(kEpilogueRows, kPackedHead, kPackedOffset);
    constexpr ub_ptr<uint8_t> scales(kEpilogueRows, kScalePitch, kScaleOffset);
    copy_gm_to_ub(sin_tile.ptr(), sin_table, rows, kRopeChannels, kRopeChannels * sizeof(float));
    copy_gm_to_ub(cos_tile.ptr(), cos_table, rows, kRopeChannels, kRopeChannels * sizeof(float));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vf_finish_q(scores, sin_tile.ptr(), cos_tile.ptr(), packed.ptr(), scales.ptr(), rows);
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

} // namespace deep_gemm::ipqw
