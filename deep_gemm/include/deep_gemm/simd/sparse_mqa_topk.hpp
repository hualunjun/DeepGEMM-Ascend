#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/sparse_mqa_topk.hpp>

namespace deep_gemm::sparse_topk {
using namespace __cce_simd;

// All VF state lives in UB. No V -> scalar wait on the AICore between splits.
// Zero is below the encoded key for -inf (0x007f), so DMA and row padding
// never competes with real scores, including negative scores.
struct alignas(32) State {
    uint32_t size, bytes;
    uint16_t threshold;
};

template <uint32_t Capacity, bool Wide = false>
struct Pool;

template <uint32_t Capacity>
struct alignas(32) Pool<Capacity, false> {
    uint16_t keys[Capacity];
    uint16_t columns[Capacity];
    State state;
};

// Paged rows can exceed 65536 tokens. Store the upper half separately
// to reuse the same 128-lane predicates and stable 16-bit gathers.
template <uint32_t Capacity>
struct alignas(32) Pool<Capacity, true> {
    uint16_t keys[Capacity];
    uint16_t columns[Capacity];
    uint16_t upper[Capacity];
    State state;
};

template <uint32_t Capacity>
struct Workspace {
    Pool<Capacity> rows[2];
    // Small K borrows the two unused pool tails for the final block map.
    uint16_t scratch[Capacity == kSmallPool ? kSmallK : kMaxK];
};

__simd_callee__ inline void encode(vector_uint16_t& key, vector_uint16_t raw) {
    auto all = asc_create_mask_b16(PAT_ALL);
    vector_bool negative;
    asc_lt_scalar(negative, reinterpret_cast<vector_int16_t&>(raw), int16_t(0), all);
    vector_uint16_t flip, sign, ones;
    asc_duplicate_scalar(sign, uint16_t(0x8000), all);
    asc_duplicate_scalar(ones, uint16_t(0xffff), all);
    asc_select(flip, ones, sign, negative);
    asc_xor(key, raw, flip, all);
}

// Given a one-based ascending rank, choose a byte with two cumulative
// 128-lane histograms. On return rank is relative to the chosen byte and
// through is the cumulative count including that bucket (before rebasing).
template <bool High>
__simd_callee__ inline void digit(__ubuf__ uint16_t* keys, uint32_t n, vector_uint16_t& rank,
                                  vector_uint16_t& byte, vector_uint16_t& through) {
    auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t lo, hi, zero;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    lo = hi = zero;
    vector_uint8_t prefix, unused;
    if constexpr (!High)
        asc_deintlv(prefix, unused, reinterpret_cast<vector_uint8_t&>(byte), reinterpret_cast<vector_uint8_t&>(byte));
    auto src = reinterpret_cast<__ubuf__ uint8_t*>(keys);
    uint32_t tail = n;
    for (uint32_t i = 0; i < n; i += 256) {
        vector_uint8_t l, h;
        asc_loadalign_deintlv_postupdate(l, h, src, 512);
        auto active = asc_update_mask_b8(tail);
        if constexpr (High) {
            asc_cumulative_histogram_bin0(lo, h, active);
            asc_cumulative_histogram_bin1(hi, h, active);
        } else {
            vector_bool matches;
            asc_eq(matches, h, prefix, active);
            asc_cumulative_histogram_bin0(lo, l, matches);
            asc_cumulative_histogram_bin1(hi, l, matches);
        }
    }
    vector_uint16_t lanes, other, missing, result;
    asc_arange(reinterpret_cast<vector_int16_t&>(lanes), int16_t(0));
    asc_add_scalar(other, lanes, uint16_t(128), all);
    asc_duplicate_scalar(missing, uint16_t(256), all);
    vector_bool left, right;
    asc_ge(left, lo, rank, all);
    asc_ge(right, hi, rank, all);
    asc_select(lanes, lanes, missing, left);
    asc_select(other, other, missing, right);
    asc_min(lanes, lanes, other, all);
    asc_reduce_min(result, lanes, all);
    asc_duplicate(byte, result, all);
    vector_uint16_t lane, mask, bank, before;
    asc_duplicate_scalar(mask, uint16_t(127), all);
    asc_and(lane, byte, mask, all);
    asc_lt_scalar(left, byte, uint16_t(128), all);
    asc_select(bank, lo, hi, left);
    asc_gather(through, bank, lane);
    if constexpr (High) {
        asc_add_scalar(lane, byte, uint16_t(0xffff), all);
        asc_and(lane, lane, mask, all);
        asc_le_scalar(left, byte, uint16_t(128), all);
        asc_select(bank, lo, hi, left);
        asc_gather(before, bank, lane);
        asc_eq_scalar(left, byte, uint16_t(0), all);
        asc_select(before, zero, before, left);
        asc_sub(rank, rank, before, all);
    }
}

// Stable compaction of the winners. The pool is in increasing compact-column
// order, so processing equal keys in arrival order also resolves cross-core ties.
template <bool TrackPool>
__simd_callee__ inline void select_positions(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* scratch,
                                             uint32_t n, uint32_t k, __ubuf__ State* state) {
    auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero, one, pivot, quota, seen;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_duplicate_scalar(one, uint16_t(1), all);
    pivot = quota = seen = zero;
    if (n > k) {
        vector_uint16_t rank, digit_value, through;
        asc_duplicate_scalar(rank, static_cast<uint16_t>(n - k + 1), all);
        digit<true>(keys, n, rank, digit_value, through);
        asc_shiftleft_scalar(pivot, digit_value, int16_t(8), all);
        digit<false>(keys, n, rank, digit_value, through);
        asc_or(pivot, pivot, digit_value, all);
        asc_sub(quota, through, rank, all);
        asc_add(quota, quota, one, all);
    }
    if constexpr (TrackPool)
        asc_storealign_1st(&state->threshold, pivot);
    vector_store_unalign cursor;
    auto out = scratch;
    asc_squeeze_and_storeunalign_init();
    uint32_t left = n;
    for (uint32_t i = 0; i < n; i += 128) {
        auto active = asc_update_mask_b16(left);
        vector_uint16_t key, ordinal, prefix, packed;
        vector_bool greater, equal, allowed, valid, selected;
        asc_loadalign(key, keys + i);
        asc_gt(greater, key, pivot, active);
        asc_gt(valid, key, zero, active);
        asc_eq(equal, key, pivot, valid);
        prefix = zero;
        asc_unsqueeze(prefix, equal);
        vadd(prefix, prefix, one, equal, MODE_MERGING);
        asc_add(prefix, prefix, seen, all);
        asc_ge(allowed, quota, prefix, equal);
        asc_or(selected, greater, allowed, active);
        asc_arange(reinterpret_cast<vector_int16_t&>(ordinal), static_cast<int16_t>(i));
        asc_squeeze_and_storeunalign(out, packed, cursor, ordinal, selected);
        asc_duplicate_highest(seen, prefix, all);
    }
    asc_squeeze_and_storeunalign_finalize(out, cursor);
    if constexpr (TrackPool) {
        asc_storealign_squeeze_status(&state->bytes);
        asc_mem_bar(VST_LD);
    }
    asc_mem_bar(VST_VLD);
}

struct alignas(32) RowWorkspace {
    uint16_t keys[kNumQueriesPerMMA][kRowCapacity];
    uint16_t positions[kSmallK];
    int32_t indices[kNumQueriesPerMMA][kSmallK];
};
static_assert(kRowCapacity % 256 == 0 && kSmallK % 128 == 0);

// Emit a group with one contiguous MTE3 transfer. Only the live prefix of
// each row is read, even if a later split has no blocks for this query.
__simd_vf__ inline void select_row(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* positions,
                                   __ubuf__ int32_t* dst, uint32_t count) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto wide = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    if (count > kSmallK)
        select_positions<false>(keys, positions, count, kSmallK, nullptr);
    uint32_t remaining = count;
    #pragma unroll
    for (uint32_t i = 0; i < kSmallK; i += 128) {
        vector_uint16_t low, high, first, second;
        high = zero;
        if (count > kSmallK) {
            asc_loadalign(low, positions + i);
        } else {
            // Empty and short rows need no histogram. Pad with INT32_MAX.
            vector_uint16_t pad_lo, pad_hi;
            asc_duplicate_scalar(pad_lo, uint16_t(0xffff), all);
            asc_duplicate_scalar(pad_hi, uint16_t(0x7fff), all);
            asc_arange(reinterpret_cast<vector_int16_t&>(low), static_cast<int16_t>(i));
            auto live = asc_update_mask_b16(remaining);
            asc_select(low, low, pad_lo, live);
            asc_select(high, zero, pad_hi, live);
        }
        asc_intlv(first, second, low, high);
        asc_storealign(dst + i, reinterpret_cast<vector_int32_t&>(first), wide);
        asc_storealign(dst + i + 64, reinterpret_cast<vector_int32_t&>(second), wide);
    }
}

template <uint32_t Capacity, bool Wide>
__simd_callee__ inline void rebuild(__ubuf__ Pool<Capacity, Wide>& pool, __ubuf__ uint16_t* scratch,
                                    uint32_t n, uint32_t k) {
    select_positions<true>(pool.keys, scratch, n, k, &pool.state);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    const uint32_t kept = n ? pool.state.bytes / 2 : 0;
    uint32_t store = (k + 15) & ~15u;
    uint32_t valid = kept;
    for (uint32_t i = 0; i < k; i += 128) {
        auto lanes = asc_update_mask_b16(valid);
        auto write = asc_update_mask_b16(store);
        vector_uint16_t index, key, column;
        asc_loadalign(index, scratch + i);
        asc_gather(key, pool.keys, index, lanes);
        asc_gather(column, pool.columns, index, lanes);
        asc_select(key, key, zero, lanes);
        asc_select(column, column, zero, lanes);
        // Stable selected positions are >= their destination. The two gathers
        // consume a chunk before its compacted output overwrites that chunk.
        if constexpr (Wide) {
            vector_uint16_t upper;
            asc_gather(upper, pool.upper, index, lanes);
            asc_select(upper, upper, zero, lanes);
            asc_storealign(pool.upper + i, upper, write);
        }
        asc_storealign(pool.keys + i, key, write);
        asc_storealign(pool.columns + i, column, write);
    }
    pool.state.size = (k + 15) & ~15u;
    asc_mem_bar(VST_VLD);
}

template <uint32_t Count = 2, uint32_t Capacity, bool Wide>
__simd_vf__ inline void reset(__ubuf__ Pool<Capacity, Wide>* pools) {
    for (uint32_t i = 0; i < Count; ++i) {
        pools[i].state.size = 0;
        pools[i].state.bytes = 0;
        pools[i].state.threshold = 0;
    }
}

template <uint32_t Capacity, bool Filter, uint32_t Split = kSplitKV, bool Wide = false>
__simd_vf__ inline void update(__ubuf__ Pool<Capacity, Wide>& pool, __ubuf__ uint16_t* scratch,
                               __ubuf__ uint16_t* scores, uint32_t range, uint32_t k, uint32_t valid_tokens = 0) {
    const uint32_t count = Wide ? valid_tokens : range >> 16;
    // Consume the previous squeeze count on the next VF. There is a whole
    // score reduction between the store of the count and this scalar load.
    uint32_t size = pool.state.size + pool.state.bytes / sizeof(uint16_t);
    if (size + count > Capacity || (size >= k + Split && pool.state.threshold == 0)) {
        rebuild(pool, scratch, size, k);
        size = padded_k(k);
    }
    pool.state.size = size;
    auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t threshold;
    if constexpr (Filter)
        asc_loadalign_brc(threshold, &pool.state.threshold);
    else
        asc_duplicate_scalar(threshold, uint16_t(0), all);
    // Retain the masks in registers. All unaligned squeezes use the same
    // predicates, eliminating the split-local index reload and gather.
    constexpr uint32_t chunks = Split / 128;
    vector_bool pass[chunks];
    auto keys = pool.keys + size;
    auto columns = pool.columns + size;
    uint32_t left = count;
    vector_store_unalign cursor;
    asc_squeeze_and_storeunalign_init();
    #pragma unroll
    for (uint32_t j = 0; j < chunks; ++j) {
        auto valid = asc_update_mask_b16(left);
        vector_uint16_t raw, key, packed;
        asc_loadalign(raw, scores + j * 128);
        encode(key, raw);
        asc_gt(pass[j], key, threshold, valid);
        asc_squeeze_and_storeunalign(keys, packed, cursor, key, pass[j]);
    }
    asc_squeeze_and_storeunalign_finalize(keys, cursor);
    vector_store_unalign index_cursor;
    asc_squeeze_and_storeunalign_init();
    #pragma unroll
    for (uint32_t j = 0; j < chunks; ++j) {
        vector_uint16_t column, packed;
        asc_arange(reinterpret_cast<vector_int16_t&>(column), static_cast<int16_t>(range + j * 128));
        asc_squeeze_and_storeunalign(columns, packed, index_cursor, column, pass[j]);
    }
    asc_squeeze_and_storeunalign_finalize(columns, index_cursor);
    if constexpr (Wide) {
        // A paged split starts at a multiple of Split and cannot cross 64K.
        static_assert(65536 % Split == 0);
        auto upper = pool.upper + size;
        vector_uint16_t high;
        asc_duplicate_scalar(high, static_cast<uint16_t>(range >> 16), all);
        vector_store_unalign high_cursor;
        asc_squeeze_and_storeunalign_init();
        #pragma unroll
        for (uint32_t j = 0; j < chunks; ++j) {
            vector_uint16_t packed;
            asc_squeeze_and_storeunalign(upper, packed, high_cursor, high, pass[j]);
        }
        asc_squeeze_and_storeunalign_finalize(upper, high_cursor);
    }
    asc_storealign_squeeze_status(&pool.state.bytes);
    asc_mem_bar(VST_LD);
    asc_mem_bar(VST_VLD);
}

template <uint32_t Capacity, bool Wide>
__simd_vf__ inline void finish(__ubuf__ Pool<Capacity, Wide>& pool, __ubuf__ uint16_t* scratch,
                               uint32_t k, uint32_t merge_size = 0) {
    rebuild(pool, scratch, merge_size ? merge_size : pool.state.size + pool.state.bytes / sizeof(uint16_t), k);
}

} // namespace deep_gemm::sparse_topk
