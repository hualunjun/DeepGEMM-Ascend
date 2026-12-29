#pragma once

#include <deep_gemm/ascend.hpp>

namespace deep_gemm::mqa_topk {
using namespace __cce_simd;

// DeepSelect BF16 visits 2048-element pages in a row-dependent order. Only
// the ties at rank K need that ordering. A physical scan can therefore keep
// the original Cube schedule and return sorted indices without a final sort.
struct alignas(32) PageOrder {
    // At most 32768 candidate blocks, each containing at most 16 tokens.
    uint16_t priority[256];
    uint32_t tail;
    uint32_t pages;
    uint16_t cutoff;  // Worst retained token page after the last compaction.
};

__simd_callee__ inline uint32_t score_bits(uint16_t key) {
    // Inverse of make_key. The first two BF16 values seed the permutation.
    return (key & 0x8000u) ? key : (key ^ 0x7fffu);
}

// The cached dense path holds at most eight pages and always warms up
// two. For size = pages - 2 in [1, 6], 65521 is congruent to 1 modulo size.
// Replace the runtime divisions in the affine walk with constant divisors.
template <uint32_t Size>
__simd_callee__ inline void cached_priorities(__ubuf__ PageOrder* order, uint32_t seed) {
    static_assert(1 <= Size && Size <= 6 && 65521u % Size == 1u % Size);
    constexpr uint32_t step = Size - (65537u % Size);
    // Add a multiple of Size that covers every possible low half.
    constexpr uint32_t bias = (65535u / Size + 1u) * Size;
    const uint32_t x = bias + 2 * (seed >> 16) - (seed & 65535u);
    // Fixed-point remainder. With R = 2^20, d = ceil(R / Size),
    // x*(d*Size - R) < R, so floor(((x*d) mod R)*Size / R) == x % Size.
    // Only the low 20 product bits are needed, even if uint32_t wraps.
    constexpr uint32_t radix = 1u << 20;
    constexpr uint32_t inv = (radix + Size - 1) / Size;
    static_assert((bias + 2 * 65535u) * (Size - 1) < radix);
    uint32_t page = (((x * inv) & (radix - 1)) * Size) >> 20;
    #pragma unroll
    for (uint32_t i = 0; i < Size; ++i) {
        order->priority[page] = uint16_t(i + (i != 0));
        page += step;
        if (page >= Size)
            page -= Size;
    }
    order->priority[Size] = Size + 1;
    order->priority[Size + 1] = 1;
}

__simd_vf__ inline void build_cached_order(__ubuf__ PageOrder* order, __ubuf__ uint16_t* keys,
                                           uint32_t count) {
    asc_mem_bar(VST_LD);
    const uint32_t pages = (count + 2047) >> 11;
    const uint32_t seed = (score_bits(keys[0]) | (score_bits(keys[1]) << 16)) ^ count;
    switch (pages) {
        case 3: cached_priorities<1>(order, seed); break;
        case 4: cached_priorities<2>(order, seed); break;
        case 5: cached_priorities<3>(order, seed); break;
        case 6: cached_priorities<4>(order, seed); break;
        case 7: cached_priorities<5>(order, seed); break;
        case 8: cached_priorities<6>(order, seed); break;
    }
    order->tail = (count - 2048 + 127) & ~127u;
    order->pages = pages;
}

// Build the inverse permutation once, before the first online compaction.
// In the block selector the seed instead comes from the reduced block scores.
__simd_vf__ inline void build_page_order(__ubuf__ PageOrder* order, __ubuf__ uint16_t* keys,
                                         uint32_t count, uint32_t warmup) {
    asc_mem_bar(VST_LD);
    const uint32_t pages = (count + 2047) >> 11;
    const uint32_t size = pages - 2;
    const uint32_t seed = (score_bits(keys[0]) | (score_bits(keys[1]) << 16)) ^ count;
    const uint32_t a = (seed & 65535u) % size;
    const uint32_t b = (seed >> 16) % size;
    // DeepSelect reflects (i * 65537 + a) around b, then multiplies
    // by 65521 and adds b, all modulo size. Step through that affine
    // permutation with an addition and conditional subtraction per page.
    uint32_t page = ((size + b - a) * 65521u + b) % size;
    const uint32_t step = size - ((65537u * 65521u) % size);
    #pragma unroll 1
    for (uint32_t i = 0; i < size; ++i) {
        order->priority[page] = uint16_t(i + (i >= warmup - 1));
        page += step;
        if (page >= size)
            page -= size;
    }
    // The last two physical regions meet at a 128-aligned offset.
    order->priority[size] = uint16_t(pages - 1);
    order->priority[size + 1] = uint16_t(warmup - 1);
    order->tail = (count - 2048 + 127) & ~127u;
    order->pages = pages;
}

template <bool Blocks, bool Filtered>
__simd_callee__ inline void page_priority(vector_uint16_t& result, __ubuf__ PageOrder* order,
                                         __ubuf__ uint16_t* lows, __ubuf__ uint16_t* highs,
                                         uint32_t off, uint32_t count, vector_bool active) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    if constexpr (Blocks && !Filtered) {
        // The last page starts at a 128-aligned offset, so no vector straddles it.
        const uint32_t id = off + 2048 >= count ? (count - 1) >> 11 : off >> 11;
        asc_loadalign_brc(result, order->priority + id);
    } else if (!highs) {
        vector_uint16_t index, page, last;
        vector_bool tail;
        asc_loadalign(index, lows + off);
        asc_shiftright_scalar(page, index, int16_t(11), all);
        asc_ge_scalar(tail, index, uint16_t(order->tail), active);
        asc_duplicate_scalar(last, uint16_t(order->pages - 1), all);
        asc_select(page, last, page, tail);
        asc_gather(result, order->priority, page, active);
    } else {
        vector_uint16_t low, high, page, last, within;
        vector_bool partial, at_tail;
        asc_loadalign(low, lows + off);
        asc_loadalign(high, highs + off);
        asc_shiftright_scalar(page, low, int16_t(11), all);
        asc_shiftleft_scalar(high, high, int16_t(5), all);
        asc_or(page, page, high, all);
        const uint32_t prev = order->pages - 2;
        asc_eq_scalar(partial, page, uint16_t(prev), active);
        asc_duplicate_scalar(within, uint16_t(2047), all);
        asc_and(within, low, within, all);
        asc_ge_scalar(at_tail, within, uint16_t(order->tail - (prev << 11)), partial);
        asc_duplicate_scalar(last, uint16_t(prev + 1), all);
        asc_select(page, last, page, at_tail);
        asc_gather(result, order->priority, page, active);
    }
}

// Count ties by logical page. Bin 255 also absorbs non-ties: it is the
// final possible page, so its extra entries cannot change the selected
// page or the population of the preceding bins.
template <bool Blocks, bool Filtered>
__simd_callee__ inline void tie_histogram(__ubuf__ uint16_t* src, uint32_t count,
                                         __ubuf__ PageOrder* order, __ubuf__ uint16_t* lows,
                                         __ubuf__ uint16_t* highs, vector_uint16_t pivot,
                                         vector_uint16_t& lo, vector_uint16_t& hi) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t skip;
    asc_duplicate_scalar(skip, uint16_t(255), all);
    asc_duplicate_scalar(lo, uint16_t(0), all);
    asc_duplicate_scalar(hi, uint16_t(0), all);
    uint32_t remaining = count;
    #pragma unroll 1
    for (uint32_t off = 0; off < count; off += 128) {
        const auto active = asc_update_mask_b16(remaining);
        vector_uint16_t key, page;
        vector_bool equal;
        if constexpr (Filtered) {
            vector_uint16_t index;
            asc_loadalign(index, lows + off);
            asc_gather(key, src, index, active);
        } else {
            asc_loadalign(key, src + off);
        }
        asc_eq(equal, key, pivot, active);
        page_priority<Blocks, Filtered>(page, order, lows, highs, off, count, active);
        asc_select(page, page, skip, equal);
        vector_uint8_t ranks, unused;
        asc_deintlv(ranks, unused, reinterpret_cast<vector_uint8_t&>(page),
                    reinterpret_cast<vector_uint8_t&>(page));
        uint32_t n = count - off < 128 ? count - off : 128;
        const auto live = asc_update_mask_b8(n);
        asc_cumulative_histogram_bin0(lo, ranks, live);
        asc_cumulative_histogram_bin1(hi, ranks, live);
    }
}
} // namespace deep_gemm::mqa_topk
