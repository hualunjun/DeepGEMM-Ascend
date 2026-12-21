#pragma once

#include <deep_gemm/paged_topk/selection.hpp>

namespace deep_gemm::paged_topk_kernel::paged_topk {
using namespace __cce_simd;
using selection::kMaxK;
using selection::kMergeCapacity;
using selection::padded_k;
using selection::Pool;

// With the full row in UB its array offsets are the token indices. This
// path never generates, squeezes or gathers per-token index vectors.
inline constexpr uint32_t kResident = selection::kRowCapacity;
inline constexpr uint32_t kCompactPool = selection::kSmallPool;
inline constexpr uint32_t kCompactLimit = 1u << 16;
using CompactRow = Pool<kCompactPool>;
static_assert(kCompactPool >= 2 * selection::kSmallK);
template <uint32_t Capacity, uint32_t Rows>
struct Workspace {
    union {
        Pool<Capacity, true> rows[Rows];
        // [logical prefix/suffix][query]. A linear scan only uses the prefix.
        CompactRow compact[2][2];
        uint16_t keys[2][kResident];
    };
    uint16_t scratch[kMaxK];
    int32_t packed[kMaxK];
};

template <uint32_t Split>
__simd_vf__ inline void append(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src) {
    auto all = asc_create_mask_b16(PAT_ALL);
    #pragma unroll
    for (uint32_t i = 0; i < Split; i += 128) {
        vector_uint16_t raw, key;
        asc_loadalign(raw, src + i);
        selection::encode(key, raw);
        asc_storealign(dst + i, key, all);
    }
}

struct Output {
    __gm__ int32_t* indices;
    __gm__ uint16_t* partials;
    uint32_t k;

    __aicore__ __gm__ uint16_t* part(uint32_t row, uint32_t core) const {
        return partials + (static_cast<uint64_t>(row) * get_block_num() + core) * 3 * padded_k(k);
    }
};

// A wrapped scan visits the suffix first. Keep the two thresholds independent,
// then concatenate the winners in column order to resolve ties and emit sorted indices.
__simd_vf__ inline void merge_segments(__ubuf__ CompactRow& prefix, __ubuf__ CompactRow& suffix,
                                      __ubuf__ uint16_t* scratch) {
    constexpr uint32_t k = selection::kSmallK;
    const auto all = asc_create_mask_b16(PAT_ALL);
    #pragma unroll
    for (uint32_t i = 0; i < k; i += 128) {
        vector_uint16_t keys, columns;
        asc_loadalign(keys, suffix.keys + i);
        asc_loadalign(columns, suffix.columns + i);
        asc_storealign(prefix.keys + k + i, keys, all);
        asc_storealign(prefix.columns + k + i, columns, all);
    }
    asc_mem_bar(VST_VLD);
    selection::rebuild(prefix, scratch, 2 * k, k);
}

template <bool Wide = true>
__simd_vf__ inline void pack(__ubuf__ int32_t* dst, __ubuf__ uint16_t* keys,
                             __ubuf__ uint16_t* columns, __ubuf__ uint16_t* upper, uint32_t k) {
    auto all = asc_create_mask_b16(PAT_ALL);
    auto wide = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t pad_lo, pad_hi;
    asc_duplicate_scalar(pad_lo, uint16_t(0xffff), all);
    asc_duplicate_scalar(pad_hi, uint16_t(0x7fff), all);
    for (uint32_t i = 0; i < k; i += 128) {
        vector_uint16_t key, lo, hi, first, second;
        vector_bool valid;
        asc_loadalign(key, keys + i);
        asc_gt_scalar(valid, key, uint16_t(0), all);
        asc_loadalign(lo, columns + i);
        if constexpr (Wide)
            asc_loadalign(hi, upper + i);
        else
            asc_duplicate_scalar(hi, uint16_t(0), all);
        asc_select(lo, lo, pad_lo, valid);
        asc_select(hi, hi, pad_hi, valid);
        asc_intlv(first, second, lo, hi);
        asc_storealign(dst + i, reinterpret_cast<vector_int32_t&>(first), wide);
        asc_storealign(dst + i + 64, reinterpret_cast<vector_int32_t&>(second), wide);
    }
}

__simd_vf__ inline void pad(__ubuf__ int32_t* dst, uint32_t k) {
    vector_int32_t value;
    auto all = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(value, int32_t(0x7fffffff), all);
    for (uint32_t i = 0; i < k; i += 64)
        asc_storealign(dst + i, value, all);
}

template <pipe_t From, pipe_t To>
__aicore__ inline void fence() {
    asc_sync_notify(From, To, EVENT_ID7);
    asc_sync_wait(From, To, EVENT_ID7);
}

__aicore__ inline void store(const Output& out, uint32_t row, __ubuf__ int32_t* packed) {
    fence<PIPE_V, PIPE_MTE3>();
    copy_ub_to_gm(out.indices + static_cast<uint64_t>(row) * out.k, packed, 1, out.k, out.k * sizeof(int32_t));
    fence<PIPE_MTE3, PIPE_V>();
}

template <bool WholeRows, uint32_t Capacity, uint32_t Rows>
__aicore__ inline void finish_row(const Output& out, uint32_t row, __ubuf__ Workspace<Capacity, Rows>& ub,
                                   uint32_t local) {
    auto& pool = ub.rows[local];
    selection::finish(pool, ub.scratch, out.k);
    if constexpr (WholeRows) {
        pack(ub.packed, pool.keys, pool.columns, pool.upper, out.k);
        store(out, row, ub.packed);
    } else {
        auto dst = out.part(row, get_block_idx());
        const uint32_t stride = padded_k(out.k);
        fence<PIPE_V, PIPE_MTE3>();
        asc_copy_ub2gm_align(dst, pool.keys, 3, stride * 2, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             stride * 2, Capacity * 2);
        fence<PIPE_MTE3, PIPE_V>();
    }
}

// Once FIX has returned all credits the score buffers are free. Only the
// split-KV schedule needs a global rendezvous. Empty requests have no splits
// and are padded here by a unique writer in either schedule.
template <bool WholeRows, typename Scheduler>
__aicore__ inline void finalize(const Output& out, const Scheduler& scheduler, __gm__ uint32_t* metadata) {
    const uint32_t cores = get_block_num();
    if constexpr (!WholeRows) {
        asc_sync_inter_arrive(PIPE_MTE3, 6);
        asc_sync_inter_wait(PIPE_MTE2, 6);
    }
    using MergePool = Pool<kMergeCapacity, true>;
    static_assert(sizeof(MergePool) + 3 * kMaxK * sizeof(uint16_t) <= selection::kRowUBBytes);
    constexpr ub_ptr<uint16_t> storage(1, sizeof(MergePool) / 2 + 3 * kMaxK, 0);
    auto& pool = *storage.template ptr<MergePool>();
    auto scratch = storage.ptr() + sizeof(MergePool) / 2;
    auto packed = reinterpret_cast<__ubuf__ int32_t*>(scratch + kMaxK);
    const uint32_t worker = 2 * get_block_idx() + get_subblockid();
    const uint32_t stride = padded_k(out.k);
    for (uint32_t row = worker; row < scheduler.num_q_tokens; row += 2 * cores) {
        const uint32_t length = scheduler.context_lens[row];
        if (!length) {
            pad(packed, out.k);
            store(out, row, packed);
            continue;
        }
        if constexpr (!WholeRows) {
            uint32_t request = row;
            while (request && scheduler.indices[request - 1] == scheduler.indices[row])
                --request;
            uint32_t n = 0;
            fence<PIPE_V, PIPE_MTE2>();
            // Schedule boundaries are lexicographically ordered by (request,
            // logical KV offset). Empty intervals and fully masked tails
            // have no partial. Preserve core order to break ties by token.
            for (uint32_t core = 0; core < cores; ++core) {
                auto a = metadata + core * 2;
                if (a[0] > request)
                    break;
                if ((a[0] == a[2] && a[1] == a[3]) ||
                    a[2] < request || (a[2] == request && !a[3]) ||
                    (a[0] == request && a[1] >= length))
                    continue;
                if (n + stride > kMergeCapacity) {
                    fence<PIPE_MTE2, PIPE_V>();
                    selection::finish(pool, scratch, out.k, n);
                    n = stride;
                    fence<PIPE_V, PIPE_MTE2>();
                }
                auto src = out.part(row, core);
                asc_copy_gm2ub_align(pool.keys + n, src, 3, stride * 2, 0, 0, false,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, stride * 2, kMergeCapacity * 2);
                n += stride;
            }
            fence<PIPE_MTE2, PIPE_V>();
            selection::finish(pool, scratch, out.k, n);
            pack(packed, pool.keys, pool.columns, pool.upper, out.k);
            store(out, row, packed);
        }
    }
}

} // namespace deep_gemm::paged_topk_kernel::paged_topk
