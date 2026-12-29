#pragma once

#include <deep_gemm/layout/sparse_mqa_logits.hpp>

namespace deep_gemm::sparse_topk {

using namespace layout::sparse_mqa_logits;
inline constexpr uint32_t kUBBytes = 220 * 1024;
inline constexpr uint32_t kMergeCapacity = 16384;
inline constexpr uint32_t kMaxK = 4096;
inline constexpr uint32_t kMaxBlocks = 4096;
inline constexpr uint32_t kHalfMap = kMaxBlocks / 2;
inline constexpr uint32_t kSmallK = 512;
inline constexpr uint32_t kSmallPool = 2816;
// A whole group has one owner, so this specialization is SIMD-only.
inline constexpr uint32_t kRowUBBytes = 248 * 1024;
inline constexpr uint32_t kRowCapacity = 8192;

// A wave assigns at most one four-query group to each core. Avoid an
// underfilled last wave when splitting KV would expose more parallelism.
// The tensor extent is a conservative hint about block reuse, not a bound
// on valid columns. Always size the UB from the declared sparse capacity.
__aicore__ constexpr bool use_ub_rows(uint32_t rows, uint32_t width, uint32_t heads,
                                     uint32_t k, bool fp4, uint32_t cores, uint32_t kv_tokens) {
    if (!fp4 || heads != 32 || k != kSmallK || width > kRowCapacity || !rows || !cores)
        return false;
    const uint32_t groups = 1 + (rows - 1) / kBlockQ;
    const uint32_t last = 1 + (groups - 1) % cores;
    if (width <= 1536 || (width <= 2048 && (groups >= cores || 4 * last >= cores)))
        return true;
    // Wide backing storage often means disjoint requests in one group.
    // Their block union is expensive on a single core, even at the same Q.
    if (kv_tokens > 4 * width)
        return false;
    return (width <= 4096 && 2 * last >= cores) || 4 * last >= 3 * cores;
}

static_assert(kSmallPool - kSmallK >= kHalfMap);

// The stream on a core intersects at most two partial query groups, one at
// each end. A core entirely inside one group always uses its left slot.
__aicore__ constexpr uint32_t slot(uint32_t core, bool left, uint32_t row) {
    return (2 * core + (left ? 0 : 1)) * kBlockQ + row;
}

__aicore__ constexpr uint32_t padded_k(uint32_t k) { return (k + 15) & ~15u; }

__aicore__ constexpr uint32_t pool_capacity(uint32_t k) {
    // Reserve one entire split beyond the rebuild watermark. The storage
    // tier is a JIT constant; arbitrary K (including K % 16 != 0) is runtime.
    return k <= kSmallK ? kSmallPool : k <= 1024 ? 2048 : k <= 2048 ? 3328 : 5120;
}

__aicore__ constexpr bool same_boundary(const __gm__ ScheduleBoundary& a, const __gm__ ScheduleBoundary& b) {
    return a.query_begin == b.query_begin && a.kv_split_begin == b.kv_split_begin;
}

// Only the first interior cut of a group creates a merge job. Duplicate
// boundaries are legal (a core can receive no splits).
__aicore__ constexpr bool first_cut(const __gm__ ScheduleBoundary& prev, const __gm__ ScheduleBoundary& cur) {
    return cur.kv_split_begin != 0 && (prev.query_begin != cur.query_begin || !prev.kv_split_begin);
}

__aicore__ constexpr uint64_t partial_elements(uint32_t cores, uint32_t k) {
    return static_cast<uint64_t>(cores) * 2 * kBlockQ * 2 * padded_k(k);
}

} // namespace deep_gemm::sparse_topk
