#pragma once

#include <deep_gemm/mqa_page_order.hpp>

namespace deep_gemm {
namespace mqa_topk {
using namespace __cce_simd;

constexpr uint32_t kCapacity = 8192;
constexpr uint32_t kMaxK = 4096;
constexpr uint32_t kLanes = 128;

// A smaller unsigned key represents a larger BF16 score. The mapping handles
// both signs, including distinct +0 and -0, the same way as DeepSelect BF16.
__simd_vf__ inline void append_tile(__ubuf__ bfloat16_t* src, __ubuf__ uint16_t* keys,
                                    __ubuf__ uint16_t* lows, __ubuf__ uint16_t* highs,
                                    uint32_t row_offset, uint32_t count) {
    auto* raw = reinterpret_cast<__ubuf__ uint16_t*>(src);
    vector_load_unalign load_state;
    vector_store_unalign key_state, low_state, high_state;
    asc_loadunalign_pre(load_state, raw);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t flip, zero;
    asc_duplicate_scalar(flip, uint16_t(0x7fff), all);
    asc_duplicate_scalar(zero, uint16_t(0), all);
    #pragma unroll 1
    for (uint32_t off = 0; off < count; off += kLanes) {
        vector_uint16_t bits, transform, key, lo, hi;
        vector_bool negative;
        asc_loadunalign_postupdate(bits, load_state, raw, kLanes);
        asc_lt_scalar(negative, reinterpret_cast<vector_int16_t&>(bits), int16_t(0), all);
        asc_select(transform, zero, flip, negative);
        asc_xor(key, bits, transform, all);
        vector_int32_t first, second;
        asc_arange(first, int32_t(row_offset + off));
        asc_arange(second, int32_t(row_offset + off + kLanes / 2));
        asc_deintlv(lo, hi, reinterpret_cast<vector_uint16_t&>(first),
                    reinterpret_cast<vector_uint16_t&>(second));
        const uint32_t n = count - off < kLanes ? count - off : kLanes;
        asc_storeunalign_postupdate(keys, key_state, key, n);
        asc_storeunalign_postupdate(lows, low_state, lo, n);
        asc_storeunalign_postupdate(highs, high_state, hi, n);
    }
    asc_storeunalign_post(keys, key_state, 0);
    asc_storeunalign_post(lows, low_state, 0);
    asc_storeunalign_post(highs, high_state, 0);
    asc_mem_bar(VST_VLD);
}

// Find the first cumulative bin reaching rank (1-based), and the number of
// entries in preceding bins. Counts fit in uint16_t because a bank holds 8192.
__simd_callee__ inline void find_digit(vector_uint16_t& digit, vector_uint16_t& preceding,
                                      vector_uint16_t lo, vector_uint16_t hi,
                                      vector_uint16_t rank) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_bool hit_lo, hit_hi, choose_lo, first;
    vector_int16_t lower_lane, upper_lane;
    vector_uint16_t missing, lower, upper, lane, half, zero, lane_mask;
    asc_arange(lower_lane, int16_t(0));
    asc_arange(upper_lane, int16_t(128));
    asc_ge(hit_lo, lo, rank, all);
    asc_ge(hit_hi, hi, rank, all);
    asc_duplicate_scalar(missing, uint16_t(0xffff), all);
    asc_select(lower, reinterpret_cast<vector_uint16_t&>(lower_lane), missing, hit_lo);
    asc_select(upper, reinterpret_cast<vector_uint16_t&>(upper_lane), missing, hit_hi);
    asc_min(lane, lower, upper, all);
    asc_reduce_min(digit, lane, all);
    asc_duplicate(digit, digit, all);
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_duplicate_scalar(lane_mask, uint16_t(127), all);
    asc_add_scalar(lane, digit, uint16_t(0xffff), all);
    asc_and(lane, lane, lane_mask, all);
    asc_le_scalar(choose_lo, digit, uint16_t(128), all);
    asc_select(half, lo, hi, choose_lo);
    asc_gather(preceding, half, lane);
    asc_eq_scalar(first, digit, uint16_t(0), all);
    asc_select(preceding, zero, preceding, first);
}

template <bool High, bool Parallel = false>
__simd_callee__ inline void histogram(__ubuf__ uint16_t* keys, uint32_t count,
                                     vector_uint8_t prefix, vector_uint16_t& lo,
                                     vector_uint16_t& hi) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    asc_duplicate_scalar(lo, uint16_t(0), all);
    asc_duplicate_scalar(hi, uint16_t(0), all);
    auto* p = reinterpret_cast<__ubuf__ uint8_t*>(keys);
    uint32_t remaining = count;
    if constexpr (Parallel) {
        // Four independent histogram chains hide the accumulation latency on
        // complete 1024-key chunks. Only the last partial chunk needs a mask.
        vector_uint16_t lower[4], upper[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            lower[i] = lo;
            upper[i] = hi;
        }
        const auto full = asc_create_mask_b8(PAT_ALL);
        #pragma unroll 1
        for (uint32_t chunk = 0; chunk < count / 1024; ++chunk) {
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                vector_uint8_t low_byte, high_byte;
                asc_loadalign_deintlv_postupdate(low_byte, high_byte, p, 512);
                vector_bool match = full;
                if constexpr (!High)
                    asc_eq(match, high_byte, prefix, full);
                asc_cumulative_histogram_bin0(lower[i], High ? high_byte : low_byte, match);
                asc_cumulative_histogram_bin1(upper[i], High ? high_byte : low_byte, match);
            }
        }
        lo = lower[0];
        hi = upper[0];
        #pragma unroll
        for (uint32_t i = 1; i < 4; ++i) {
            asc_add(lo, lo, lower[i], all);
            asc_add(hi, hi, upper[i], all);
        }
        count %= 1024;
        remaining = count;
    }
    #pragma unroll 1
    for (uint32_t off = 0; off < count; off += 256) {
        vector_uint8_t low_byte, high_byte;
        asc_loadalign_deintlv_postupdate(low_byte, high_byte, p, 512);
        auto active = asc_update_mask_b8(remaining);
        if constexpr (High) {
            asc_cumulative_histogram_bin0(lo, high_byte, active);
            asc_cumulative_histogram_bin1(hi, high_byte, active);
        } else {
            vector_bool match;
            asc_eq(match, high_byte, prefix, active);
            asc_cumulative_histogram_bin0(lo, low_byte, match);
            asc_cumulative_histogram_bin1(hi, low_byte, match);
        }
    }
}

// Keep scores at or above the pivot in physical order. A flat row can
// survive in full, so the caller reserves count positions beyond the output.
__simd_callee__ inline uint32_t filter_positions(__ubuf__ uint16_t* src, __ubuf__ uint16_t* pool,
                                                 uint32_t count, vector_uint16_t pivot,
                                                 __ubuf__ uint32_t* status) {
    vector_store_unalign state;
    vector_uint16_t index;
    asc_arange(reinterpret_cast<vector_int16_t&>(index), int16_t(0));
    asc_squeeze_and_storeunalign_init();
    uint32_t remaining = count;
    #pragma unroll 4
    for (uint32_t off = 0; off < count; off += kLanes) {
        vector_uint16_t key, packed;
        vector_bool keep;
        asc_loadalign(key, src + off);
        asc_le(keep, key, pivot, asc_update_mask_b16(remaining));
        asc_squeeze_and_storeunalign(pool, packed, state, index, keep);
        asc_add_scalar(index, index, uint16_t(kLanes), asc_create_mask_b16(PAT_ALL));
    }
    asc_squeeze_and_storeunalign_finalize(pool, state);
    asc_storealign_squeeze_status(status);
    asc_mem_bar(VST_VLD);
    asc_mem_bar(VST_LD);
    return status[0] / sizeof(uint16_t);
}

template <bool Permuted = false, bool Blocks = false, bool Filtered = false>
__simd_callee__ inline void select_positions(__ubuf__ uint16_t* src, __ubuf__ uint16_t* positions,
                                             uint32_t count, uint32_t k, __ubuf__ PageOrder* order = nullptr,
                                             __ubuf__ uint16_t* lows = nullptr, __ubuf__ uint16_t* highs = nullptr) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t lo, hi, rank, upper, lower, preceding, equal_quota, pivot, one, zero;
    vector_uint8_t prefix, unused;
    asc_duplicate_scalar(rank, uint16_t(k), all);
    asc_duplicate_scalar(one, uint16_t(1), all);
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_duplicate_scalar(prefix, uint8_t(0), asc_create_mask_b8(PAT_ALL));
    histogram<true, Filtered>(src, count, prefix, lo, hi);
    find_digit(upper, preceding, lo, hi, rank);
    asc_sub(rank, rank, preceding, all);
    asc_deintlv(prefix, unused, reinterpret_cast<vector_uint8_t&>(upper),
                reinterpret_cast<vector_uint8_t&>(upper));
    histogram<false, Filtered>(src, count, prefix, lo, hi);
    find_digit(lower, preceding, lo, hi, rank);
    asc_sub(equal_quota, rank, preceding, all);
    asc_shiftleft_scalar(pivot, upper, int16_t(8), all);
    asc_or(pivot, pivot, lower, all);

    if constexpr (Filtered) {
        static_assert(Blocks);  // Filtered rows have room for count extra positions.
        lows = positions + k;
        count = filter_positions(src, lows, count, pivot, reinterpret_cast<__ubuf__ uint32_t*>(positions));
    }
    vector_uint16_t last_page;
    if constexpr (Permuted) {
        tie_histogram<Blocks, Filtered>(src, count, order, lows, highs, pivot, lo, hi);
        find_digit(last_page, preceding, lo, hi, equal_quota);
        if constexpr (!Blocks)
            asc_storealign_1st(&order->cutoff, last_page);
        asc_sub(equal_quota, equal_quota, preceding, all);
    }

    vector_store_unalign state;
    auto* out = positions;
    vector_uint16_t position, equal_seen = zero;
    asc_arange(reinterpret_cast<vector_int16_t&>(position), int16_t(0));
    asc_squeeze_and_storeunalign_init();
    uint32_t remaining = count;
    #pragma unroll 1
    for (uint32_t off = 0; off < count; off += kLanes) {
        auto active = asc_update_mask_b16(remaining);
        vector_uint16_t key, scan = zero, packed;
        vector_bool better, equal, take_equal, selected;
        if constexpr (Filtered) {
            asc_loadalign(position, lows + off);
            asc_gather(key, src, position, active);
        } else {
            asc_loadalign(key, src + off);
        }
        asc_lt(better, key, pivot, active);
        asc_eq(equal, key, pivot, active);
        if constexpr (Permuted) {
            // All ties on earlier pages win. Within the cutoff page the
            // physical order is already stable, even after online compaction.
            vector_uint16_t page;
            vector_bool earlier, boundary;
            page_priority<Blocks, Filtered>(page, order, lows, highs, off, count, active);
            asc_lt(earlier, page, last_page, equal);
            asc_or(better, better, earlier, active);
            asc_eq(boundary, page, last_page, equal);
            equal = boundary;
        }
        asc_unsqueeze(scan, equal);
        vadd(scan, scan, one, equal, MODE_MERGING);
        asc_add(scan, scan, equal_seen, all);
        asc_ge(take_equal, equal_quota, scan, equal);
        asc_or(selected, better, take_equal, active);
        asc_squeeze_and_storeunalign(out, packed, state, position, selected);
        asc_duplicate_highest(equal_seen, scan, all);
        asc_add_scalar(position, position, uint16_t(kLanes), all);
    }
    asc_squeeze_and_storeunalign_finalize(out, state);
    asc_mem_bar(VST_VLD);

}

__simd_vf__ inline void reduce_bank(__ubuf__ uint16_t* src, __ubuf__ uint16_t* dst,
                                    __ubuf__ uint16_t* positions, uint32_t count, uint32_t k) {
    select_positions(src, positions, count, k);
    uint32_t remaining = k;
    #pragma unroll 1
    for (uint32_t off = 0; off < k; off += kLanes) {
        auto active = asc_update_mask_b16(remaining);
        vector_uint16_t pos, key, idx_low, idx_high;
        asc_loadalign(pos, positions + off);
        asc_gather(key, src, pos, active);
        asc_gather(idx_low, src + kCapacity, pos, active);
        asc_gather(idx_high, src + 2 * kCapacity, pos, active);
        asc_storealign(dst + off, key, active);
        asc_storealign(dst + kCapacity + off, idx_low, active);
        asc_storealign(dst + 2 * kCapacity + off, idx_high, active);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void pack_result(__ubuf__ uint16_t* bank, __ubuf__ int32_t* out,
                                    uint32_t count, uint32_t k) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t low_pad, high_pad;
    asc_duplicate_scalar(low_pad, uint16_t(0xffff), all);
    asc_duplicate_scalar(high_pad, uint16_t(0x7fff), all);
    uint32_t valid = count;
    #pragma unroll 1
    for (uint32_t off = 0; off < k; off += kLanes) {
        auto mask = asc_update_mask_b16(valid);
        vector_uint16_t lo, hi, first, second;
        asc_loadalign(lo, bank + kCapacity + off);
        asc_loadalign(hi, bank + 2 * kCapacity + off);
        asc_select(lo, lo, low_pad, mask);
        asc_select(hi, hi, high_pad, mask);
        asc_intlv(first, second, lo, hi);
        const auto wide = asc_create_mask_b32(PAT_ALL);
        asc_storealign(out + off, reinterpret_cast<vector_int32_t&>(first), wide);
        asc_storealign(out + off + kLanes/2, reinterpret_cast<vector_int32_t&>(second), wide);
    }
    asc_mem_bar(VST_VLD);
}

template <bool Aligned, bool InputKeys = false>
__simd_vf__ inline void stage_row_vf(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint32_t count) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t flip, zero;
    asc_duplicate_scalar(flip, uint16_t(0x7fff), all);
    asc_duplicate_scalar(zero, uint16_t(0), all);
    vector_load_unalign load_state;
    vector_store_unalign store_state;
    if constexpr (!Aligned)
        asc_loadunalign_pre(load_state, src);
    uint32_t remaining = count;
    #pragma unroll 1
    for (uint32_t off = 0; off < count; off += kLanes) {
        vector_uint16_t bits, transform, key;
        vector_bool negative;
        if constexpr (Aligned)
            asc_loadalign(bits, src + off);
        else
            asc_loadunalign_postupdate(bits, load_state, src, kLanes);
        if constexpr (InputKeys) {
            key = bits;
        } else {
            asc_lt_scalar(negative, reinterpret_cast<vector_int16_t&>(bits), int16_t(0), all);
            asc_select(transform, zero, flip, negative);
            asc_xor(key, bits, transform, all);
        }
        if constexpr (Aligned) {
            asc_storealign(dst + off, key, asc_update_mask_b16(remaining));
        } else {
            const uint32_t n = count - off < kLanes ? count - off : kLanes;
            asc_storeunalign_postupdate(dst, store_state, key, n);
        }
    }
    if constexpr (!Aligned)
        asc_storeunalign_post(dst, store_state, 0);
    asc_mem_bar(VST_VLD);
}

template <bool InputKeys = false>
__aicore__ inline void stage_row(__ubuf__ uint16_t* row_keys, __ubuf__ bfloat16_t* line,
                                 uint32_t offset, uint32_t count, uint32_t relative_base) {
    if (count == 0)
        return;
    auto* src = reinterpret_cast<__ubuf__ uint16_t*>(line) + offset;
    auto* dst = row_keys + relative_base;
    // Both line and row_keys are 32-byte aligned. An unaligned lower sequence
    // bound may leave either end of the compacted row off that alignment.
    if (((offset | relative_base) & 15u) == 0)
        stage_row_vf<true, InputKeys>(dst, src, count);
    else
        stage_row_vf<false, InputKeys>(dst, src, count);
}

// Every visible block fits. Generate int32 indices and -1 pads directly.
__simd_vf__ inline void pack_all_blocks(__ubuf__ int32_t* dst, uint32_t valid, uint32_t k) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t pad;
    asc_duplicate_scalar(pad, int32_t(-1), all);
    uint32_t remaining = k;
    #pragma unroll 4
    for (uint32_t off = 0; off < k; off += 64) {
        vector_int32_t id, value;
        asc_arange(id, int32_t(off));
        asc_select(value, id, pad, asc_update_mask_b32(valid));
        asc_storealign(dst + off, value, asc_update_mask_b32(remaining));
    }
}

template <bool Select, bool NegativePad = false, bool Permuted = false, bool Filtered = false>
__simd_vf__ inline void pack_row(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* positions,
                                 __ubuf__ int32_t* dst, uint32_t count, uint32_t k, __ubuf__ PageOrder* order = nullptr) {
    if constexpr (Select)
        select_positions<Permuted, true, Filtered>(keys, positions, count, k, order);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    uint32_t valid = count;
    uint32_t remaining = k;
    #pragma unroll 1
    for (uint32_t off = 0; off < k; off += kLanes) {
        vector_uint16_t pos, high, first, second;
        if constexpr (Select) {
            asc_loadalign(pos, positions + off);
            high = zero;
        } else {
            asc_arange(reinterpret_cast<vector_int16_t&>(pos), int16_t(off));
            const auto live = asc_update_mask_b16(valid);
            vector_uint16_t low_pad, high_pad;
            asc_duplicate_scalar(low_pad, uint16_t(0xffff), all);
            asc_duplicate_scalar(high_pad, uint16_t(NegativePad ? 0xffff : 0x7fff), all);
            asc_select(pos, pos, low_pad, live);
            asc_select(high, zero, high_pad, live);
        }
        asc_intlv(first, second, pos, high);
        asc_storealign(dst + off, reinterpret_cast<vector_int32_t&>(first),
                       asc_update_mask_b32(remaining));
        if (off + kLanes/2 < k)
            asc_storealign(dst + off + kLanes/2, reinterpret_cast<vector_int32_t&>(second),
                           asc_update_mask_b32(remaining));
    }
}

template <bool NegativePad = false, bool MatchPages = false, bool Filtered = false>
__aicore__ inline void prepare_row(__ubuf__ uint16_t* row_keys, __ubuf__ uint16_t* positions,
                                   __ubuf__ int32_t* packed, uint32_t count, uint32_t k,
                                   __ubuf__ PageOrder* order = nullptr) {
    const uint32_t warmup = k <= 512 ? 2u : (k <= 1024 ? 3u : 4u);
    if ((MatchPages || Filtered) && count > warmup * 2048) {
        if constexpr (Filtered) {
            ascendc_assert(count <= 16384 && k == 512, "Cached MQA requires Top512 and at most eight pages");
            if constexpr (MatchPages)
                build_cached_order(order, row_keys, count);
        } else {
            build_page_order(order, row_keys, count, warmup);
        }
        pack_row<true, NegativePad, MatchPages, Filtered>(row_keys, positions, packed, count, k, order);
    } else if (count > k) {
        pack_row<true>(row_keys, positions, packed, count, k);
    } else {
        pack_row<false, NegativePad>(row_keys, positions, packed, count, k);
    }
}

// Convert the already-selected token IDs in UB, immediately before their
// existing DMA store. Selection, candidate blocks and tie order are untouched.
__simd_vf__ inline void globalize(__ubuf__ int32_t* packed, uint32_t k, uint32_t start) {
    asc_mem_bar(VST_VLD);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t pad;
    asc_duplicate_scalar(pad, int32_t(-1), all);
    uint32_t remaining = k;
    for (uint32_t off = 0; off < k; off += 64) {
        vector_int32_t local, result;
        vector_bool invalid;
        asc_loadalign(local, packed + off);
        asc_eq_scalar(invalid, local, int32_t(0x7fffffff), all);
        // Unsigned addition makes the padding lane's intermediate wrap defined.
        asc_add_scalar(reinterpret_cast<vector_uint32_t&>(result),
                       reinterpret_cast<vector_uint32_t&>(local), start, all);
        asc_select(result, pad, result, invalid);
        asc_storealign(packed + off, result, asc_update_mask_b32(remaining));
    }
    asc_mem_bar(VST_VLD);
}

template <bool NegativePad = false, bool MatchPages = false, bool OutputGlobal = false>
__aicore__ inline void finish_row(__ubuf__ uint16_t* row_keys, __ubuf__ uint16_t* positions,
                                  __ubuf__ int32_t* packed, __gm__ int32_t* dst,
                                  uint32_t count, uint32_t k, __ubuf__ PageOrder* order = nullptr,
                                  uint32_t start = 0) {
    prepare_row<NegativePad, MatchPages>(row_keys, positions, packed, count, k, order);
    if constexpr (OutputGlobal)
        globalize(packed, k, start);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
    const uint32_t bytes = k * sizeof(int32_t);
    asc_copy_ub2gm_align(dst, packed, 1, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
}
} // namespace mqa_topk

struct MQATopKState {
    static constexpr uint32_t kBankWords = 3 * mqa_topk::kCapacity;
    static constexpr uint32_t kBytes = 2 * kBankWords * sizeof(uint16_t) + mqa_topk::kMaxK * sizeof(int32_t);
    __ubuf__ uint16_t* storage;
    uint32_t k, count, bank;

    __aicore__ inline void init(uintptr_t ub_base, uint32_t topk) {
        storage = reinterpret_cast<__ubuf__ uint16_t*>(ub_base);
        k = topk;
        count = 0;
        bank = 0;
    }

    __aicore__ inline void reduce() {
        mqa_topk::reduce_bank(storage + bank * kBankWords, storage + (bank ^ 1u) * kBankWords,
                              storage + 2 * kBankWords, count, k);
        bank ^= 1u;
        count = k;
    }

    __aicore__ inline void append(__ubuf__ bfloat16_t* line, uint32_t offset,
                                  uint32_t length, uint32_t row_relative_start) {
        while (length) {
            if (count == mqa_topk::kCapacity)
                reduce();
            const uint32_t n = min(length, mqa_topk::kCapacity - count);
            auto* p = storage + bank * kBankWords + count;
            mqa_topk::append_tile(line + offset, p, p + mqa_topk::kCapacity,
                                  p + 2 * mqa_topk::kCapacity, row_relative_start, n);
            count += n;
            length -= n;
            offset += n;
            row_relative_start += n;
        }
    }

    template <bool OutputGlobal = false>
    __aicore__ inline void finish(__gm__ int32_t* dst, uint32_t start = 0) {
        if (count > k)
            reduce();
        auto* out = reinterpret_cast<__ubuf__ int32_t*>(storage + 2 * kBankWords);
        mqa_topk::pack_result(storage + bank * kBankWords, out, count, k);
        if constexpr (OutputGlobal)
            mqa_topk::globalize(out, k, start);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
        const uint32_t bytes = k * sizeof(int32_t);
        asc_copy_ub2gm_align(dst, out, 1, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
    }
};
} // namespace deep_gemm
