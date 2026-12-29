#pragma once

#include <deep_gemm/prefill_index/simd/indexer_prologue_qw.hpp>

namespace deep_gemm::index_prolog {

__simd_callee__ inline void prepare_q_head(__ubuf__ float* scores, vector_float sine, vector_float cosine,
                                           vector_uint32_t partner, vector_uint32_t even_sign,
                                           vector_uint16_t& high, vector_uint16_t& magnitude) {
    const auto lanes = asc_create_mask_b32(PAT_ALL);
    vector_float plain_channels, tail, rotary_channels;
    vector_uint32_t paired;
    asc_loadalign(plain_channels, scores);
    asc_loadalign(tail, scores + 64);
    asc_gather(paired, reinterpret_cast<vector_uint32_t&>(tail), partner);
    asc_xor(paired, paired, even_sign, lanes);
    asc_mul(rotary_channels, tail, cosine, lanes);
    asc_mula(rotary_channels, reinterpret_cast<vector_float&>(paired), sine, lanes);

    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t low, sticky, mask;
    asc_deintlv(low, high, reinterpret_cast<vector_uint16_t&>(plain_channels),
                reinterpret_cast<vector_uint16_t&>(rotary_channels));
    asc_min_scalar(sticky, low, uint16_t{1}, all);
    asc_or(high, high, sticky, all);
    asc_duplicate_scalar(mask, uint16_t{0x7fff});
    asc_and(magnitude, high, mask, all);
}

// Preserve the reference subnormal correction and exact FP4 sign and midpoint rules.
__simd_callee__ inline void encode_q_head(vector_uint16_t high, vector_uint16_t magnitude, vector_int16_t delta,
                                         vector_uint16_t group_index, __ubuf__ uint8_t* packed) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto low_64 = asc_create_mask_b16(PAT_VL64);
    vector_uint16_t even, odd;
    vector_int16_t normalized;
    vector_uint16_t per_lane_delta;
    asc_gather(per_lane_delta, reinterpret_cast<vector_uint16_t&>(delta), group_index);
    // Correct only subnormals. The first addition gives 2*m - 128 below 128.
    // Doubling its negative part gives 4*m - 256 below 64.
    auto& m = reinterpret_cast<vector_int16_t&>(magnitude);
    vector_int16_t lower, t, magnitude_key;
    asc_add_scalar(lower, m, int16_t{-128}, all);
    asc_min_scalar(lower, lower, int16_t{0}, all);
    asc_add(t, m, lower, all);
    asc_min_scalar(lower, t, int16_t{0}, all);
    asc_add(magnitude_key, t, lower, all);
    asc_sub(normalized, magnitude_key, reinterpret_cast<vector_int16_t&>(per_lane_delta), all);
    asc_max_scalar(normalized, normalized, int16_t{0}, all);
    vector_fp4x2_e2m1_t fp4;
    asc_bfloat162e2m1x2_rn(fp4, reinterpret_cast<vector_bfloat16_t&>(normalized),
                         all, ASC_DISPERSE_FIRST_QUARTER);

    // The sticky bit makes every negative nonzero strictly greater than negative zero.
    vector_uint16_t sign;
    vector_bool negative;
    asc_gt_scalar(negative, high, uint16_t{0x8000}, all);
    asc_duplicate_scalar(sign, uint16_t{8}, negative);
    vector_uint16_t nibbles;
    // Preserve the converter's full packed result while inserting the sign bits.
    asc_or(nibbles, reinterpret_cast<vector_uint16_t&>(fp4), sign, all);
    asc_deintlv(even, odd, nibbles, nibbles);
    asc_shiftleft_scalar(odd, odd, 4, low_64);
    asc_or(even, even, odd, low_64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(packed), even, low_64);
}

// The second scale word belongs to the adjacent head or the next row.
template <uint32_t WordStride = 1>
__simd_callee__ inline void paired_q_scales(vector_uint16_t mag_a, vector_uint16_t mag_b, vector_uint32_t one,
                                           __ubuf__ uint32_t* output, vector_int16_t& delta) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t even, odd, pairs, amax, scale, unit;
    asc_deintlv(even, odd, mag_a, mag_b);
    asc_max(pairs, even, odd, all);
    // Sixteen adjacent pair maxima occupy one 32-byte block and cover a group of 32.
    asc_reduce_max_datablock(amax, pairs, all);
    const auto eight = asc_create_mask_b16(PAT_VL8);
    vector_bool is_zero;
    asc_eq_scalar(is_zero, amax, uint16_t{0}, eight);
    // Adding 0x3f carries into the BF16 exponent only above a 1.5 significand.
    asc_add_scalar(scale, amax, uint16_t{0x3f}, eight);
    asc_shiftright_scalar(scale, scale, 7, eight);
    auto& biased_exponent = reinterpret_cast<vector_int16_t&>(scale);
    asc_add_scalar(biased_exponent, biased_exponent, int16_t{-2}, eight);
    asc_max_scalar(biased_exponent, biased_exponent, int16_t{1}, eight);
    asc_duplicate_scalar(unit, uint16_t{127});
    asc_select(scale, unit, scale, is_zero);
    vector_uint8_t scale_bytes;
    asc_pack_to_low(scale_bytes, scale);
    auto& words = reinterpret_cast<vector_uint32_t&>(scale_bytes);
    vector_uint32_t second;
    asc_storealign_1st(output, words);
    asc_gather(second, words, one);
    asc_storealign_1st(output + WordStride, second);

    asc_add_scalar(delta, biased_exponent, int16_t{-127}, eight);
    asc_shiftleft_scalar(delta, delta, 7, eight);
}

// Fuse the two adjacent heads delivered by one FIX and reuse the RoPE registers.
__simd_vf__ inline void vf_finish_q_pair(__ubuf__ float* scores, __ubuf__ float* sin_table,
                                        __ubuf__ float* cos_table, __ubuf__ uint8_t* packed,
                                        __ubuf__ uint8_t* scale_bytes) {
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
    vector_uint16_t groups_b;
    asc_add_scalar(groups_b, groups, uint16_t{4}, asc_create_mask_b16(PAT_ALL));
    for (uint32_t r = 0; r < 64; ++r) {
        vector_float sine, cosine;
        asc_loadalign(sine, sin_table + r * 64);
        asc_loadalign(cosine, cos_table + r * 64);
        vector_uint16_t high_a, high_b, mag_a, mag_b;
        prepare_q_head(scores + r * 256, sine, cosine, partner, even_sign, high_a, mag_a);
        prepare_q_head(scores + r * 256 + 128, sine, cosine, partner, even_sign, high_b, mag_b);
        vector_int16_t delta;
        paired_q_scales(mag_a, mag_b, one, reinterpret_cast<__ubuf__ uint32_t*>(scale_bytes + r * 32), delta);
        encode_q_head(high_a, mag_a, delta, groups, packed + r * 512);
        encode_q_head(high_b, mag_b, delta, groups_b, packed + r * 512 + 64);
    }
}

// A single-head FIX supplies 64 rows. Pair adjacent rows for the eight-group scale reduction.
__simd_vf__ inline void vf_finish_q_rows(__ubuf__ float* scores, __ubuf__ float* sin_table,
                                        __ubuf__ float* cos_table, __ubuf__ uint8_t* packed,
                                        __ubuf__ uint8_t* scale_bytes) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane;
    vector_uint32_t one, partner, even_sign;
    asc_arange(lane, int32_t{0});
    asc_duplicate_scalar(one, 1u);
    asc_xor(partner, reinterpret_cast<vector_uint32_t&>(lane), one, all);
    asc_shiftleft_scalar(even_sign, partner, 31, all);
    vector_int16_t fp4_lanes;
    vector_uint16_t groups, groups_b;
    asc_arange(fp4_lanes, int16_t{0});
    asc_shiftright_scalar(groups, reinterpret_cast<vector_uint16_t&>(fp4_lanes), 5,
                          asc_create_mask_b16(PAT_ALL));
    asc_add_scalar(groups_b, groups, uint16_t{4}, asc_create_mask_b16(PAT_ALL));
    for (uint32_t r = 0; r < 32; ++r) {
        vector_float sine, cosine;
        vector_uint16_t high_a, high_b, mag_a, mag_b;
        asc_loadalign(sine, sin_table + r * 128);
        asc_loadalign(cosine, cos_table + r * 128);
        prepare_q_head(scores + r * 256, sine, cosine, partner, even_sign, high_a, mag_a);
        asc_loadalign(sine, sin_table + r * 128 + 64);
        asc_loadalign(cosine, cos_table + r * 128 + 64);
        prepare_q_head(scores + r * 256 + 128, sine, cosine, partner, even_sign, high_b, mag_b);
        vector_int16_t delta;
        paired_q_scales<8>(mag_a, mag_b, one, reinterpret_cast<__ubuf__ uint32_t*>(scale_bytes + r * 64), delta);
        encode_q_head(high_a, mag_a, delta, groups, packed + r * 1024);
        encode_q_head(high_b, mag_b, delta, groups_b, packed + r * 1024 + 512);
    }
}

} // namespace deep_gemm::index_prolog
