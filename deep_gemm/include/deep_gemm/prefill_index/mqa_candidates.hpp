#pragma once

#include <deep_gemm/prefill_index/mqa_topk_select.hpp>

namespace deep_gemm::mqa_candidates {
using namespace __cce_simd;

constexpr uint32_t kTile = 512;
constexpr uint32_t kMaxBlocks = 32768;

// The token and block selectors share the same BF16 ordering. The smaller key
// wins. Reduce adjacent pairs, preserving the order of blocks within a row.
__simd_callee__ inline void pair_min(vector_uint16_t& result, vector_uint16_t a, vector_uint16_t b) {
    vector_uint16_t even, odd;
    asc_deintlv(even, odd, a, b);
    asc_min(result, even, odd, asc_create_mask_b16(PAT_ALL));
}

template <uint32_t Block>
__simd_vf__ inline void reduce_tile(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* out,
                                    uint32_t count, bool last) {
    static_assert(Block == 8 || Block == 16);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t a, b, c, d, ab, cd, fours, eights, maxima;
    asc_loadalign(a, keys);
    asc_loadalign(b, keys + 128);
    asc_loadalign(c, keys + 256);
    asc_loadalign(d, keys + 384);
    pair_min(ab, a, b);
    pair_min(cd, c, d);
    pair_min(fours, ab, cd);
    pair_min(eights, fours, fours);
    if constexpr (Block == 16)
        pair_min(maxima, eights, eights);
    else
        maxima = eights;

    // Clamp +inf to the key of BF16_MAX and reserve zero for the mandatory
    // final block. Its score is overwritten even when the last tile is ragged.
    vector_uint16_t finite, zero, lane;
    asc_duplicate_scalar(finite, uint16_t(0x80), all);
    asc_max(maxima, maxima, finite, all);
    if (last) {
        vector_bool tail;
        asc_arange(reinterpret_cast<vector_int16_t&>(lane), int16_t(0));
        asc_eq_scalar(tail, lane, uint16_t((count - 1) / Block), all);
        asc_duplicate_scalar(zero, uint16_t(0), all);
        asc_select(maxima, zero, maxima, tail);
    }
    uint32_t n = (count + Block - 1) / Block;
    asc_storealign(out, maxima, asc_update_mask_b16(n));
    asc_mem_bar(VST_VLD);
}

template <uint32_t Block, uint32_t Capacity = kMaxBlocks>
struct alignas(32) Row {
    static_assert(Capacity <= kMaxBlocks && Capacity % 256 == 0);
    uint16_t keys[Capacity];
    uint16_t tile[kTile];
    mqa_topk::PageOrder order;  // Reused for blocks after token selection finishes.
};

// A split can straddle a sequence-local block when ks is unaligned.
// Stage at most one 512-token tile per live row, never a whole logits matrix.
template <uint32_t Block, uint32_t Capacity>
__aicore__ inline void append(__ubuf__ Row<Block, Capacity>* row, __ubuf__ bfloat16_t* line,
                              uint32_t offset, uint32_t length, uint32_t base, uint32_t total) {
    ascendc_assert(total <= Block * Capacity, "candidate row exceeds declared maximum");
    // The reduction already emitted BF16 order keys for both selectors.
    // Consume a complete tile in place. Only split blocks need staging.
    if (!offset && !(base % kTile) && (length == kTile || base + length == total)) {
        reduce_tile<Block>(reinterpret_cast<__ubuf__ uint16_t*>(line), row->keys + base / Block,
                           length, base + length == total);
        return;
    }
    while (length) {
        const uint32_t used = base % kTile;
        const uint32_t n = min(kTile - used, length);
        mqa_topk::stage_row<true>(row->tile, line, offset, n, used);
        if (used + n == kTile || base + n == total)
            reduce_tile<Block>(row->tile, row->keys + (base - used) / Block, used + n, base + n == total);
        offset += n;
        base += n;
        length -= n;
    }
}
} // namespace deep_gemm::mqa_candidates
