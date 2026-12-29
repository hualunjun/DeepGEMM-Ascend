#pragma once

#include <deep_gemm/sparse_mqa_logits_topk/simd/sparse_mqa_topk.hpp>
#include <deep_gemm/utils/simt.hpp>
#include <deep_gemm/sparse_mqa_logits_topk/scheduler/sparse_mqa_logits.hpp>

namespace deep_gemm::sparse_topk {

template <bool CompactOnly>
struct Outputs {
    __gm__ uint16_t* values;
    __gm__ int32_t* indices;
    __gm__ uint16_t* partials;
    uint32_t k;
};

// Build the inverse of the existing block squeeze, once for the winners.
// Each set bit names one physical block. output_ranges counts COMPACT tokens,
// physical_starts already includes ks % B. No dense logits or extra index input.
template <uint32_t B>
__simt_vf__ __aicore__ __launch_bounds__(256) inline void publish(
    __ubuf__ volatile uint16_t* keys, __ubuf__ volatile uint16_t* columns,
    __ubuf__ volatile uint16_t* lo, __ubuf__ volatile uint16_t* hi, __gm__ QBlockSplitKVOutputInfo* splits,
    __gm__ uint32_t* physical_starts, uint32_t num_blocks, uint32_t row,
    __gm__ uint16_t* values, __gm__ int32_t* indices, uint32_t k
) {
    constexpr uint32_t blocks_per_split = kSplitKV / B;
    for (uint32_t i = threadIdx.x; i < num_blocks; i += 256) {
        const auto* split = splits + i / blocks_per_split;
        const auto& mask = split->masks[row];
        const uint32_t lane = i % blocks_per_split;
        const uint32_t word = lane < 32 ? mask.lo : mask.hi;
        const uint32_t bit = 1u << (lane % 32);
        if (word & bit) {
            const uint32_t base = (split->output_ranges[row] & 0xffffu) / B;
            const uint32_t rank = __popc(word & (bit - 1)) + (lane < 32 ? 0 : __popc(mask.lo));
            const uint32_t block = base + rank;
            (block < kHalfMap ? lo : hi)[block % kHalfMap] = static_cast<uint16_t>(i);
        }
    }
    asc_threadfence_block();
    asc_syncthreads();
    for (uint32_t i = threadIdx.x; i < k; i += 256) {
        const uint32_t key = keys[i];
        const uint32_t col = columns[i];
        const auto map = col / B < kHalfMap ? lo : hi;
        indices[i] = key ? static_cast<int32_t>(physical_starts[map[(col / B) % kHalfMap]] + col % B) : -1;
        values[i] = key ? static_cast<uint16_t>(key ^ (key & 0x8000u ? 0x8000u : 0xffffu)) : 0xff80u;
    }
}

// The index-only API returns compact columns directly. It needs neither
// the physical block map nor a read of the original sparse metadata here.
__simt_vf__ __aicore__ __launch_bounds__(256) inline void publish_compact(
    __ubuf__ volatile uint16_t* keys, __ubuf__ volatile uint16_t* columns,
    __gm__ int32_t* indices, uint32_t k
) {
    for (uint32_t i = threadIdx.x; i < k; i += 256)
        indices[i] = keys[i] ? static_cast<int32_t>(columns[i]) : 0x7fffffff;
}

template <uint32_t B, uint32_t Capacity, bool CompactOnly>
__aicore__ inline void write_row(__ubuf__ Pool<Capacity>& pool, __ubuf__ uint16_t* scratch,
    __gm__ QBlockSplitKVOutputInfo* splits, __gm__ uint32_t* starts, uint32_t num_blocks,
    uint32_t group, uint32_t row, const Outputs<CompactOnly>& out) {
    const uint64_t offset = static_cast<uint64_t>(group + row) * out.k;
    if constexpr (CompactOnly) {
        asc_vf_call<publish_compact>(cce::dim3(256), pool.keys, pool.columns, out.indices + offset, out.k);
        return;
    }
    // Once local selection finishes, both pool tails are free. Borrow them
    // for the two halves of the block map on the small-K specialization.
    auto lo = Capacity == kSmallPool ? pool.keys + kSmallK : scratch;
    auto hi = Capacity == kSmallPool ? pool.columns + kSmallK : scratch + kHalfMap;
    asc_vf_call<publish<B>>(cce::dim3(256), pool.keys, pool.columns, lo, hi, splits, starts,
                            num_blocks, row, out.values + offset, out.indices + offset, out.k);
}

template <uint32_t B, uint32_t Capacity, bool CompactOnly>
__aicore__ inline void finish_task(__ubuf__ Workspace<Capacity>& ub, const SparseMQALogitsTask& task,
    uint32_t first, uint32_t rows, uint32_t blocks, __gm__ QBlockSplitKVOutputInfo* splits,
    __gm__ uint32_t* starts, const Outputs<CompactOnly>& out) {
    const bool left = task.kv_split_begin != 0;
    const bool shared = left || task.kv_split_end < ceil_div(blocks, kSplitKV / B);
    const uint32_t stride = padded_k(out.k);
    for (uint32_t i = 0; i < rows; ++i) {
        auto& pool = ub.rows[i];
        finish(pool, ub.scratch, out.k);
        if (!shared) {
            write_row<B>(pool, ub.scratch, splits, starts, blocks, task.query_begin, first + i, out);
            continue;
        }
        auto dst = out.partials + slot(get_block_idx(), left, first + i) * 2 * stride;
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
        copy_ub_to_gm(dst, pool.keys, 1, stride, stride * 2);
        copy_ub_to_gm(dst + stride, pool.columns, 1, stride, stride * 2);
    }
    if (shared && rows) {
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
    }
}

// At the end of the mixed pipeline there are no outstanding score consumers.
// Reuse score/gather space for a 16K merge run and keep the carry inside UB.
template <uint32_t B, bool CompactOnly>
__aicore__ inline void merge_boundaries(const Outputs<CompactOnly>& out, __gm__ ScheduleBoundary* schedule,
    __gm__ QBlockHeader* headers, __gm__ QBlockSplitKVOutputInfo* splits,
    __gm__ uint32_t* starts, uint32_t capacity) {
    const uint32_t cores = get_block_num();
    if (cores <= 1)
        return;
    // Every vector subblock participates, including empty schedule intervals.
    asc_sync_inter_arrive(PIPE_MTE3, 6);
    asc_sync_inter_wait(PIPE_MTE2, 6);
    const uint32_t stride = padded_k(out.k);
    constexpr ub_ptr<uint16_t> storage(1, kMergeCapacity * 2 + 16 + kMaxK, 0);
    auto& pool = *storage.template ptr<Pool<kMergeCapacity>>();
    auto scratch = storage.ptr() + 2 * kMergeCapacity + 16;
    const uint32_t worker = 2 * get_block_idx() + get_subblockid();
    for (uint32_t job = worker; job < (cores - 1) * kBlockQ; job += 2 * cores) {
        const uint32_t b = job / kBlockQ + 1, row = job % kBlockQ;
        const auto& cut = schedule[b];
        if (!first_cut(schedule[b - 1], cut))
            continue;
        const uint32_t group = cut.query_begin;
        if (row >= headers[group].num_q_block_queries)
            continue;
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
        uint32_t n = 0;
        for (uint32_t part = b - 1; part < cores; ++part) {
            const auto& begin = schedule[part];
            if (part >= b && begin.query_begin != group)
                break;
            if (same_boundary(begin, schedule[part + 1]))
                continue;
            if (n + stride > kMergeCapacity) {
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
                finish(pool, scratch, out.k, n);
                n = stride;
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
            }
            auto src = out.partials + slot(part, part != b - 1, row) * 2 * stride;
            copy_gm_to_ub(pool.keys + n, src, 1, stride, stride * 2);
            copy_gm_to_ub(pool.columns + n, src + stride, 1, stride, stride * 2);
            n += stride;
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
        finish(pool, scratch, out.k, n);
        write_row<B>(pool, scratch, splits + static_cast<uint64_t>(group) * ceil_div(capacity, kSplitKV / B),
                     starts + static_cast<uint64_t>(group) * capacity, headers[group].num_merged_kv_blocks,
                     group, row, out);
    }
}

} // namespace deep_gemm::sparse_topk
