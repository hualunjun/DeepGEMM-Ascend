#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/experimental/v41f_qkv_lora.hpp>

namespace deep_gemm::index_k {

// Rebuild 128 interleaved BF16 lanes with one rounding at each DeepInfer stage.
__simd_callee__ inline vector_bfloat16_t pair_bf16(vector_float even, vector_float odd) {
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t lo, hi;
    asc_float2bfloat16_rn_sat(lo, even, mask);
    asc_float2bfloat16_rn_sat_v2(hi, odd, mask);
    asc_or(reinterpret_cast<vector_uint16_t&>(lo), reinterpret_cast<vector_uint16_t&>(lo),
           reinterpret_cast<vector_uint16_t&>(hi), mask);
    return lo;
}

template <uint32_t Dr, bool NeoX>
__simd_callee__ inline void rotate(vector_float& even, vector_float& odd, __ubuf__ float* table) {
    const auto all = asc_create_mask_b32(PAT_ALL), low = asc_create_mask_b32(PAT_VL32);
    vector_float cos, sin, first, second, a, b;
    if constexpr (Dr == 128) {
        asc_loadalign(cos, table);
        asc_loadalign(sin, table + 64);
    } else {
        vector_float cs;
        vector_int32_t seq;
        vector_uint32_t index, bits;
        asc_loadalign(cs, table);
        asc_arange(seq, int32_t{0});
        asc_duplicate_scalar(bits, 31u);
        asc_and(index, reinterpret_cast<vector_uint32_t&>(seq), bits, all);
        asc_gather(cos, cs, index);
        asc_add_scalar(index, index, 32u, all);
        asc_gather(sin, cs, index);
    }
    if constexpr (NeoX && Dr == 64) {
        vector_float prefix, tail, partner;
        vector_int32_t seq;
        vector_uint32_t mask, index;
        asc_intlv(prefix, tail, even, odd);
        asc_arange(seq, int32_t{0});
        asc_duplicate_scalar(mask, 32u);
        asc_xor(index, reinterpret_cast<vector_uint32_t&>(seq), mask, all);
        asc_gather(partner, tail, index);
        vector_float neg_sin, signed_sin;
        asc_mul_scalar(neg_sin, sin, -1.0f, all);
        asc_select(signed_sin, neg_sin, sin, low);
        asc_mul(a, partner, signed_sin, all);
        asc_mula(a, tail, cos, all);
        asc_mul(b, tail, cos, all);
        asc_mula(b, partner, signed_sin, all);
        asc_select(tail, a, b, low);
        asc_deintlv(even, odd, prefix, tail);
    } else {
        if constexpr (NeoX)
            asc_intlv(first, second, even, odd);
        else {
            first = even;
            second = odd;
        }
        vector_float neg_sin;
        asc_mul_scalar(neg_sin, sin, -1.0f, all);
        asc_mul(a, second, neg_sin, all);
        asc_mula(a, first, cos, all);
        asc_mul(b, second, cos, all);
        asc_mula(b, first, sin, all);
        if constexpr (NeoX)
            asc_deintlv(even, odd, a, b);
        else if constexpr (Dr == 64) {
            asc_select(even, even, a, low);
            asc_select(odd, odd, b, low);
        } else {
            even = a;
            odd = b;
        }
    }
}

// Match DeepInfer's group-32 UE8M0 scale and native BF16 -> E2M1 RNE conversion.
__simd_callee__ inline void quantize(vector_bfloat16_t key, __ubuf__ uint8_t* data, __ubuf__ uint32_t* sf) {
    const auto all = asc_create_mask_b32(PAT_ALL), all16 = asc_create_mask_b16(PAT_ALL);
    vector_float even, odd, pairs, peaks, a, b;
    asc_bfloat162float(even, key, all16);
    asc_bfloat162float_v2(odd, key, all16);
    asc_abs(a, even, all);
    asc_abs(b, odd, all);
    asc_max(pairs, a, b, all);
    asc_reduce_max_datablock(peaks, pairs, all);
    asc_deintlv(a, b, peaks, peaks);
    asc_max(peaks, a, b, all);
    asc_max_scalar(peaks, peaks, 6.0f * 0x1p-126f, all);
    asc_mul_scalar(peaks, peaks, 1.0f / 6.0f, all);
    vector_uint32_t exp, inv, bias, index;
    asc_add_scalar(exp, reinterpret_cast<vector_uint32_t&>(peaks), uint32_t(-1), all);
    asc_shiftright_scalar(exp, exp, 23, all);
    asc_add_scalar(exp, exp, 1u, all);
    vector_uint16_t sf16;
    vector_uint8_t sf8;
    asc_pack_to_low(sf16, exp);
    asc_pack_to_low(sf8, sf16);
    asc_storealign_1st(sf, reinterpret_cast<vector_uint32_t&>(sf8));
    asc_duplicate_scalar(bias, 254u);
    asc_sub(inv, bias, exp, all);
    asc_shiftleft_scalar(inv, inv, 23, all);
    vector_int32_t lane;
    asc_arange(lane, int32_t{0});
    asc_shiftright_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), 4, all);
    vector_float scale;
    asc_gather(scale, reinterpret_cast<vector_float&>(inv), index);
    vector_bfloat16_t scaled;
    asc_mul(scaled, key, pair_bf16(scale, scale), all16);
    vector_fp4x2_e2m1_t code;
    asc_bfloat162e2m1x2_rn(code, scaled, all16, ASC_DISPERSE_FIRST_QUARTER);
    // DeepInfer stores the low packed FP4 byte of each 32-bit lane with PK4_B32.
    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(data),
                                reinterpret_cast<vector_uint32_t&>(code), all);
}

template <uint32_t Dr, bool NeoX>
__simd_callee__ inline void finish_one(__ubuf__ bfloat16_t* input, __ubuf__ bfloat16_t* weight, __ubuf__ float* table,
                               __ubuf__ uint8_t* data, __ubuf__ uint32_t* sf, float eps_hi, float eps_lo) {
    const auto all = asc_create_mask_b32(PAT_ALL), all16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t x, w;
    vector_float even, odd, w_even, w_odd, a, b, sum;
    asc_loadalign(x, input);
    asc_loadalign(w, weight);
    asc_bfloat162float(even, x, all16);
    asc_bfloat162float_v2(odd, x, all16);
    asc_mul(a, even, even, all);
    asc_mul(b, odd, odd, all);
    asc_add(a, a, b, all);
    asc_reduce_sum(sum, a, all);
    asc_duplicate(sum, sum, all);
    const auto rstd = experimental::rstd_from_sum<128>(sum, eps_hi, eps_lo);
    asc_bfloat162float(w_even, w, all16);
    asc_bfloat162float_v2(w_odd, w, all16);
    asc_mul(even, even, rstd, all);
    asc_mul(odd, odd, rstd, all);
    asc_mul(even, even, w_even, all);
    asc_mul(odd, odd, w_odd, all);
    const auto normalized = pair_bf16(even, odd);
    asc_bfloat162float(even, normalized, all16);
    asc_bfloat162float_v2(odd, normalized, all16);
    rotate<Dr, NeoX>(even, odd, table);
    quantize(pair_bf16(even, odd), data, sf);
}

template <uint32_t Dr, bool NeoX>
__simd_vf__ inline void finish_rows(__ubuf__ bfloat16_t* input, __ubuf__ bfloat16_t* weight, __ubuf__ float* table,
                                    __ubuf__ uint8_t* data, __ubuf__ uint32_t* sf, float eps_hi, float eps_lo,
                                    uint16_t rows) {
    for (uint16_t i = 0; i < rows; ++i)
        finish_one<Dr, NeoX>(input + i * 128, weight, table + i * Dr, data + i * 64, sf + i * 8, eps_hi, eps_lo);
}

// Decode has at most four 64-lane vectors of later slot IDs. Compare exactly,
// without building a hash table or handing scalar writes over to the Vector pipe.
__simd_vf__ inline void match_suffix(__ubuf__ int32_t* local, __ubuf__ int32_t* suffix, __ubuf__ uint32_t* matches,
                                     uint16_t rows, uint32_t count) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t ones, zeros;
    asc_duplicate_scalar(ones, 1u);
    asc_duplicate_scalar(zeros, 0u);
    for (uint16_t i = 0; i < rows; ++i) {
        vector_int32_t target;
        asc_loadalign_brc(target, local + i);
        vector_uint32_t found = zeros;
        uint32_t left = count;
        for (uint16_t j = 0; j < (count + 63) / 64; ++j) {
            vector_int32_t slots;
            vector_bool equal;
            asc_loadalign(slots, suffix + j * 64);
            asc_eq(equal, slots, target, asc_update_mask_b32(left));
            asc_select(found, ones, found, equal);
        }
        asc_reduce_max(found, found, all);
        asc_storealign_1st(matches + i, found);
    }
}

// For each hash in the suffix, mark its bucket. Equal scatter addresses all store one.
// The caller checks the original slots on hash hits when the cache exceeds the hash range.
__simd_vf__ inline void mark_suffix(__ubuf__ uint32_t* seen, __ubuf__ int32_t* suffix, uint32_t count,
                                    uint32_t max_slot) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t ones, hash_mask;
    asc_duplicate_scalar(ones, 1u);
    asc_duplicate_scalar(hash_mask, 8191u);
    uint32_t left = count;
    for (uint16_t j = 0; j < (count + 63) / 64; ++j) {
        vector_uint32_t value, bucket;
        vector_bool valid;
        asc_loadalign(value, reinterpret_cast<__ubuf__ uint32_t*>(suffix) + j * 64);
        const auto live = asc_update_mask_b32(left);
        asc_lt_scalar(valid, value, max_slot, live);
        asc_and(bucket, value, hash_mask, all);
        asc_scatter(seen, ones, bucket, valid);
    }
}

} // namespace deep_gemm::index_k