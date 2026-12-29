#pragma once

#include <deep_gemm/prefill_index/mqa_topk_select.hpp>

namespace deep_gemm::mqa_online {
using namespace __cce_simd;

constexpr uint32_t k = 512;
constexpr uint32_t kCapacity = 1536;
constexpr uint32_t kLanes = 128;

template <uint32_t Capacity>
struct alignas(32) Bank {
    static constexpr uint32_t capacity = Capacity;
    uint16_t keys[Capacity];
    uint16_t indices[Capacity];
    uint16_t threshold[8];
    uint32_t count;
};

using Row = Bank<kCapacity>;

struct alignas(32) Scratch {
    uint16_t positions[k], keys[k], indices[k];
    uint32_t squeezed_bytes[8];
    int32_t packed[k];
};

// Keep short rows in the original two-byte index layout. Longer rows carry
// the upper 16 bits through every compaction alongside the lower half.
struct alignas(32) WideRow : Row {
    uint16_t upper_indices[kCapacity];
};

struct alignas(32) WideScratch : Scratch {
    uint16_t upper_indices[k];
};

// A packed narrow row can hold one complete DeepSelect page. Wide rows
// and the original APIs keep their existing UB budgets.
template <bool Wide, bool Packed = false>
using RowFor = std::conditional_t<Wide, WideRow, Bank<Packed ? 2048u : kCapacity>>;

template <bool Wide>
using ScratchFor = std::conditional_t<Wide, WideScratch, Scratch>;

static_assert(sizeof(Row) == 6176);
static_assert(sizeof(WideRow) == sizeof(Row) + kCapacity * sizeof(uint16_t));

__simd_callee__ inline void make_key(vector_uint16_t& key, vector_uint16_t bits,
                                    vector_uint16_t flip, vector_uint16_t zero) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_bool negative;
    vector_uint16_t transform;
    asc_lt_scalar(negative, reinterpret_cast<vector_int16_t&>(bits), int16_t(0), all);
    asc_select(transform, zero, flip, negative);
    asc_xor(key, bits, transform, all);
}

template <bool Wide, class RowT>
__simd_vf__ inline void reset(__ubuf__ RowT* row) {
    vector_uint16_t threshold;
    asc_duplicate_scalar(threshold, uint16_t(0xffff), asc_create_mask_b16(PAT_ALL));
    asc_storealign_1st(row->threshold, threshold);
    row->count = 0;
    asc_mem_bar(VST_VLD);
}

// select_positions returns exactly k positions, including the quota of scores
// equal to the boundary. Their worst key is the safe cutoff for later tiles.
template <bool Wide, bool MatchPages = false, class RowT>
__simd_callee__ inline void compact(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp, uint32_t count,
                                      __ubuf__ mqa_topk::PageOrder* order = nullptr) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    if constexpr (MatchPages) {
        __ubuf__ uint16_t* highs = nullptr;
        if constexpr (Wide)
            highs = row->upper_indices;
        mqa_topk::select_positions<true>(row->keys, tmp->positions, count, k, order, row->indices, highs);
    } else {
        mqa_topk::select_positions(row->keys, tmp->positions, count, k);
    }
    vector_uint16_t worst;
    asc_duplicate_scalar(worst, uint16_t(0), all);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        vector_uint16_t pos, keys, indices;
        asc_loadalign(pos, tmp->positions + off);
        asc_gather(keys, row->keys, pos, all);
        asc_gather(indices, row->indices, pos, all);
        asc_storealign(tmp->keys + off, keys, all);
        asc_storealign(tmp->indices + off, indices, all);
        if constexpr (Wide) {
            vector_uint16_t upper;
            asc_gather(upper, row->upper_indices, pos, all);
            asc_storealign(tmp->upper_indices + off, upper, all);
        }
        asc_max(worst, worst, keys, all);
    }
    asc_reduce_max(worst, worst, all);
    asc_storealign_1st(row->threshold, worst);
    asc_mem_bar(VST_VLD);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        vector_uint16_t keys, indices;
        asc_loadalign(keys, tmp->keys + off);
        asc_loadalign(indices, tmp->indices + off);
        asc_storealign(row->keys + off, keys, all);
        asc_storealign(row->indices + off, indices, all);
        if constexpr (Wide) {
            vector_uint16_t upper;
            asc_loadalign(upper, tmp->upper_indices + off);
            asc_storealign(row->upper_indices + off, upper, all);
        }
    }
    asc_mem_bar(VST_VLD);
}

// line is a 32-byte-aligned score tile. Only [offset, offset+count) is valid.
// The caller sends each tile once and count never exceeds 512.
template <bool Wide, bool MatchPages = false, bool InputKeys = false, class RowT>
__simd_vf__ inline void consume(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp,
                               __ubuf__ bfloat16_t* line, uint32_t offset,
                               uint32_t count, uint32_t relative_base,
                               __ubuf__ mqa_topk::PageOrder* order = nullptr) {
    if (!count)
        return;
    if constexpr (MatchPages && InputKeys && !Wide) {
        // The initial bank has no threshold yet. Full tiles can be stored
        // directly without a squeeze, scalar count readback, or gather.
        if (count == k && relative_base % k == 0 && relative_base + k <= RowT::capacity) {
            const auto live = asc_create_mask_b16(PAT_ALL);
            #pragma unroll
            for (uint32_t off = 0; off < k; off += kLanes) {
                vector_uint16_t key, index;
                asc_loadalign(key, reinterpret_cast<__ubuf__ uint16_t*>(line) + off);
                asc_arange(reinterpret_cast<vector_int16_t&>(index), int16_t(relative_base + off));
                asc_storealign(row->keys + relative_base + off, key, live);
                asc_storealign(row->indices + relative_base + off, index, live);
            }
            row->count = relative_base + k;
            asc_mem_bar(VST_VLD);
            return;
        }
    }
    uint32_t kept = row->count;
    if (kept + count > RowT::capacity) {
        if constexpr (MatchPages && RowT::capacity == 2048) {
            // Before crossing page 0, physical order already breaks every tie.
            // Preserve its priority for pruning subsequent all-equal tiles.
            if (relative_base <= 2048) {
                compact<Wide>(row, tmp, kept);
                order->cutoff = order->priority[0];
            } else {
                compact<Wide, true>(row, tmp, kept, order);
            }
        } else {
            compact<Wide, MatchPages>(row, tmp, kept, order);
        }
        kept = k;
    }

    auto* raw = reinterpret_cast<__ubuf__ uint16_t*>(line);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t threshold, flip, zero, position;
    asc_loadalign_brc(threshold, row->threshold);
    asc_duplicate_scalar(flip, uint16_t(0x7fff), all);
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_arange(reinterpret_cast<vector_int16_t&>(position), int16_t(offset));
    auto* src = raw + offset;
    vector_load_unalign input_state;
    asc_loadunalign_pre(input_state, src);
    vector_store_unalign position_state;
    auto* positions_out = tmp->positions;
    asc_squeeze_and_storeunalign_init();
    uint32_t remaining = count;
    #pragma unroll 1
    for (uint32_t off = 0; off < count; off += kLanes) {
        vector_uint16_t bits, key, packed;
        vector_bool keep;
        auto active = asc_update_mask_b16(remaining);
        asc_loadunalign_postupdate(bits, input_state, src, kLanes);
        if constexpr (InputKeys)
            key = bits;
        else
            make_key(key, bits, flip, zero);
        // A later physical tile may have higher priority at the same score.
        if constexpr (MatchPages)
            asc_le(keep, key, threshold, active);
        else
            asc_lt(keep, key, threshold, active);
        asc_squeeze_and_storeunalign(positions_out, packed, position_state, position, keep);
        asc_add_scalar(position, position, uint16_t(kLanes), all);
    }
    asc_squeeze_and_storeunalign_finalize(positions_out, position_state);
    asc_storealign_squeeze_status(tmp->squeezed_bytes);
    asc_mem_bar(VST_VLD);
    asc_mem_bar(VST_LD);
    const uint32_t found = tmp->squeezed_bytes[0] / sizeof(uint16_t);
    if constexpr (MatchPages && InputKeys) {
        // A full surviving tile is rare except on flat rows. If the entire
        // tile loses ties and even its best key is at the cutoff, skip it.
        // Keep split pages on the general path.
        if (found == k && relative_base >= RowT::capacity && relative_base % 2048 <= 2048 - k &&
            (relative_base >= order->tail || relative_base + k <= order->tail)) {
            const uint32_t page = relative_base >= order->tail ? order->pages - 1 : relative_base >> 11;
            if (order->priority[page] >= order->cutoff) {
                vector_uint16_t a, b, c, d, best;
                asc_loadalign(a, raw);
                asc_loadalign(b, raw + kLanes);
                asc_loadalign(c, raw + 2 * kLanes);
                asc_loadalign(d, raw + 3 * kLanes);
                asc_min(a, a, b, all);
                asc_min(c, c, d, all);
                asc_min(best, a, c, all);
                asc_reduce_min(best, best, all);
                asc_storealign_1st(tmp->keys, best);
                asc_mem_bar(VST_LD);
                if (tmp->keys[0] == row->threshold[0]) {
                    row->count = kept;
                    return;
                }
            }
        }
    }
    if (found) {
        vector_store_unalign key_state, index_state;
        auto* key_out = row->keys + kept;
        auto* index_out = row->indices + kept;
        vector_store_unalign upper_state;
        __ubuf__ uint16_t* upper_out = nullptr;
        vector_uint16_t base_high, next_high;
        if constexpr (Wide) {
            upper_out = row->upper_indices + kept;
            asc_duplicate_scalar(base_high, uint16_t(relative_base >> 16), all);
            asc_add_scalar(next_high, base_high, uint16_t(1), all);
        }
        remaining = found;
        #pragma unroll 1
        for (uint32_t off = 0; off < found; off += kLanes) {
            auto active = asc_update_mask_b16(remaining);
            vector_uint16_t pos, bits, key, index;
            asc_loadalign(pos, tmp->positions + off);
            asc_gather(bits, raw, pos, active);
            if constexpr (InputKeys)
                key = bits;
            else
                make_key(key, bits, flip, zero);
            asc_add_scalar(index, pos, uint16_t(relative_base - offset), all);
            const uint32_t n = found - off < kLanes ? found - off : kLanes;
            asc_storeunalign_postupdate(key_out, key_state, key, n);
            asc_storeunalign_postupdate(index_out, index_state, index, n);
            if constexpr (Wide) {
                // index = low16(relative_base + (pos - offset)). The increment
                // is at most 511, so at most one carry can occur in this tile.
                vector_bool carry;
                vector_uint16_t upper;
                asc_lt_scalar(carry, index, uint16_t(relative_base), active);
                asc_select(upper, next_high, base_high, carry);
                asc_storeunalign_postupdate(upper_out, upper_state, upper, n);
            }
        }
        asc_storeunalign_post(key_out, key_state, 0);
        asc_storeunalign_post(index_out, index_state, 0);
        if constexpr (Wide)
            asc_storeunalign_post(upper_out, upper_state, 0);
        asc_mem_bar(VST_VLD);
    }
    row->count = kept + found;
}

template <bool Wide, bool MatchPages = false, bool Global = false, class RowT>
__simd_vf__ inline void pack(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp,
                            __ubuf__ mqa_topk::PageOrder* order = nullptr, uint32_t start = 0) {
    uint32_t valid = row->count;
    if (valid > k) {
        compact<Wide, MatchPages>(row, tmp, valid, order);
        valid = k;
    }
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto wide = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero, low_fill, high_fill;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    // For absolute indices, pre-bias padding so the same 32-bit addition
    // yields UINT32_MAX (-1) even when the row begins above 64K.
    const uint32_t pad = Global ? 0xffffffffu - start : 0x7fffffffu;
    asc_duplicate_scalar(low_fill, uint16_t(pad), all);
    asc_duplicate_scalar(high_fill, uint16_t(pad >> 16), all);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        const auto active = asc_update_mask_b16(valid);
        vector_uint16_t low, high, first, second;
        asc_loadalign(low, row->indices + off);
        asc_select(low, low, low_fill, active);
        if constexpr (Wide) {
            asc_loadalign(high, row->upper_indices + off);
            asc_select(high, high, high_fill, active);
        } else {
            asc_select(high, zero, high_fill, active);
        }
        asc_intlv(first, second, low, high);
        if constexpr (Global) {
            auto& a = reinterpret_cast<vector_uint32_t&>(first);
            auto& b = reinterpret_cast<vector_uint32_t&>(second);
            asc_add_scalar(a, a, start, wide);
            asc_add_scalar(b, b, start, wide);
        }
        asc_storealign(tmp->packed + off, reinterpret_cast<vector_int32_t&>(first), wide);
        asc_storealign(tmp->packed + off + kLanes / 2, reinterpret_cast<vector_int32_t&>(second), wide);
    }
}

template <bool Wide, bool MatchPages = false, bool Global = false, class RowT>
__aicore__ inline void finish(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp, __gm__ int32_t* dst,
                               __ubuf__ mqa_topk::PageOrder* order = nullptr, uint32_t start = 0) {
    pack<Wide, MatchPages, Global>(row, tmp, order, start);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
    constexpr uint32_t bytes = k * sizeof(int32_t);
    asc_copy_ub2gm_align(dst, tmp->packed, 1, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
}
} // namespace deep_gemm::mqa_online
