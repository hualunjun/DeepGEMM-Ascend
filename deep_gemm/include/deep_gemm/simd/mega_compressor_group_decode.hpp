#pragma once

#include <deep_gemm/mega_compressor_prefill.hpp>

namespace deep_gemm::mega_compressor {

// short_decode uses the eight FP32 words immediately after Args for its warp
// partials. The request metadata occupies the remainder of the 256-byte UB.
struct DecodeGroupPlan {
    uint32_t begin, length, used, start, state_block, group, groups_per_request;
};
constexpr uint32_t kDecodeGroupPlanOffset = sizeof(Args) + kWarpsPerVector * sizeof(float);
static_assert(kDecodeGroupPlanOffset + sizeof(DecodeGroupPlan) <= 256);

// A single-token AIV owns up to two requests. Keep both plans above the
// eight warp partials, within the existing 256-byte decode allocation.
struct SingleTokenPlan {
    uint64_t state_offset;
    uint32_t start, write_slot;
};
constexpr uint32_t kNoSlot = 0xffffffffu;
static_assert(kDecodeGroupPlanOffset % alignof(SingleTokenPlan) == 0);
static_assert(kDecodeGroupPlanOffset + 2 * sizeof(SingleTokenPlan) <= 256);

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void single_token_vf(
    __ubuf__ const Args* a, __ubuf__ const SingleTokenPlan* plans, uint32_t vector, uint32_t vectors) {
    const auto scratch = reinterpret_cast<__gm__ const float*>(a->scratch);
    const uint32_t kv_offset = a->state_gate_first ? kHeadDim : 0;
    for (uint32_t i = 0; i < 2; ++i) {
        const auto p = plans + i;
        if (p->start == kNoSlot)
            continue;
        const uint32_t request = vector + i * vectors;
        const bool used = p->write_slot != kNoSlot;
        const auto ring = reinterpret_cast<__gm__ float*>(a->state) + p->state_offset;
        short_decode<8, 2, RecordBytes, RotaryDim, Neox>(
            a, request, 1u, uint32_t(used), p->start, scratch, ring, kv_offset);
        // All warps must finish reading history before a ring of size one
        // can be updated. This also protects warp partials for the next row.
        if (used || request + vectors < a->batch)
            asc_syncthreads();
        if (used) {
            const auto src = scratch + uint64_t(request) * (2 * kHeadDim);
            const auto dst = ring + uint64_t(p->write_slot) * (2 * kHeadDim);
            #pragma unroll
            for (uint32_t c = threadIdx.x; c < kHeadDim; c += kEpilogueThreads) {
                dst[kv_offset + c] = src[c];
                dst[kHeadDim - kv_offset + c] = src[kHeadDim + c];
            }
        }
    }
}

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__aicore__ inline void run_single_token(const Args& a, uint32_t sub, uint32_t vectors) {
    const uint32_t vector = 2 * asc_get_block_idx() + sub;
    const auto plans = reinterpret_cast<__ubuf__ SingleTokenPlan*>(kDecodeGroupPlanOffset);
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t request = vector + i * vectors;
        auto p = plans + i;
        p->start = kNoSlot;
        if (request >= a.batch)
            continue;
        const int32_t start = reinterpret_cast<__gm__ const int32_t*>(a.starts)[request];
        const uint32_t used = a.used ? uint32_t(reinterpret_cast<__gm__ const int32_t*>(a.used)[request]) : 1u;
        if (start < 0 || used > 1)
            continue;
        // For one token per request both block table layouts use the same index.
        const uint32_t block = used ? uint32_t(reinterpret_cast<__gm__ const int32_t*>(a.blocks)[request]) : 0;
        if (used && block >= a.state_blocks)
            continue;
        p->state_offset = uint64_t(block) * a.state_stride;
        p->start = uint32_t(start);
        p->write_slot = used ? uint32_t(start) % a.ring_size : kNoSlot;
    }
    copy_prefill_args_to_ub(a);
    // Only immutable request metadata can be accessed before projection publication.
    wait_intra_block(PIPE_MTE2, sub, 0);
    constexpr PipeEvent<PIPE_MTE2, PIPE_V> projected{0};
    notify(projected);
    wait(projected);
    asc_vf_call<single_token_vf<RecordBytes, RotaryDim, Neox>>(
        cce::dim3(kEpilogueThreads), reinterpret_cast<__ubuf__ const Args*>(0),
        reinterpret_cast<__ubuf__ const SingleTokenPlan*>(kDecodeGroupPlanOffset), vector, vectors);
    asc_sync_pipe(PIPE_ALL);
}

__aicore__ inline uint32_t decode_groups_per_request(const Args& a, uint32_t vectors) {
    if (!a.batch || a.batch >= vectors || a.cu || a.cu_out || a.tokens % a.batch) return 0;
    const uint32_t length = a.tokens / a.batch;
    if (length < 3 || length > 8) return 0;
    const uint32_t groups = (length + 1) / 2;
    return a.batch <= vectors / groups ? groups : 0;
}

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void decode_group_vf(
    __ubuf__ const Args* a, __ubuf__ const DecodeGroupPlan* p) {
    const uint32_t thread = threadIdx.x;
    const uint32_t first = 1 - p->start % 2;
    const uint32_t groups = (p->start % 2 + p->used) / 2;
    const uint32_t completed = groups ? first + 2 * (groups - 1) + 1 : 0;
    const auto scratch = reinterpret_cast<__gm__ const float*>(a->scratch);
    const auto ring = reinterpret_cast<__gm__ float*>(a->state) + uint64_t(p->state_block) * a->state_stride;
    const uint32_t kv_offset = a->state_gate_first ? kHeadDim : 0;

    if (p->group < groups) {
        const uint32_t t = first + 2 * p->group;
        // A one-token window reads history. A two-token window gets its
        // predecessor from scratch and clears its non-emitting output row.
        const uint32_t span = t == 0 ? 1 : 2;
        const uint32_t offset = t + 1 - span;
        short_decode<8, 2, RecordBytes, RotaryDim, Neox>(
            a, p->begin + offset, span, span, p->start + offset, scratch, ring, kv_offset);
    }
    const auto out = reinterpret_cast<__gm__ bfloat16_t*>(a->out);
    for (uint32_t t = completed + p->group; t < p->length; t += p->groups_per_request) {
        const auto row = out + uint64_t(p->begin + t) * kHeadDim;
        #pragma unroll
        for (uint32_t c = thread; c < kHeadDim; c += kEpilogueThreads) row[c] = __float2bfloat16_rn(0.f);
    }
    if (p->group == 0 && p->used) {
        // Only group zero can read the old ring. Complete that read on every
        // warp before publishing the retained original FP32 projections.
        asc_syncthreads();
        const uint32_t retain = min(p->used, a->ring_size);
        for (uint32_t t = p->used - retain; t < p->used; ++t) {
            const auto src = scratch + uint64_t(p->begin + t) * (2 * kHeadDim);
            const auto dst = ring + (uint64_t(p->start + t) % a->ring_size) * (2 * kHeadDim);
            #pragma unroll
            for (uint32_t c = thread; c < kHeadDim; c += kEpilogueThreads) {
                dst[kv_offset + c] = src[c];
                dst[kHeadDim - kv_offset + c] = src[kHeadDim + c];
            }
        }
    }
}

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__aicore__ inline void run_decode_groups(const Args& a, uint32_t groups, uint32_t sub) {
    const uint32_t vector = 2 * asc_get_block_idx() + sub;
    const uint32_t request = vector / groups;
    auto plan = reinterpret_cast<__ubuf__ DecodeGroupPlan*>(kDecodeGroupPlanOffset);
    bool live = request < a.batch;
    if (live) {
        const uint32_t length = a.tokens / a.batch, begin = request * length;
        const int32_t start = reinterpret_cast<__gm__ const int32_t*>(a.starts)[request];
        const uint32_t used = a.used ? uint32_t(reinterpret_cast<__gm__ const int32_t*>(a.used)[request]) : length;
        const auto table = reinterpret_cast<__gm__ const int32_t*>(a.blocks);
        const uint32_t block = used && used <= length ? uint32_t(table[a.blocks_per_token ? begin : request]) : 0;
        live = start >= 0 && used <= length && (!used || block < a.state_blocks);
        if (live) {
            plan->begin = begin;
            plan->length = length;
            plan->used = used;
            plan->start = uint32_t(start);
            plan->state_block = block;
            plan->group = vector % groups;
            plan->groups_per_request = groups;
            copy_prefill_args_to_ub(a);
        }
    }
    // All paired Vector cores consume the original signal, even idle ones.
    // Only argument and scheduler metadata may be touched before this acquire.
    wait_intra_block(PIPE_MTE2, sub, 0);
    if (live) {
        constexpr PipeEvent<PIPE_MTE2, PIPE_V> projected{0};
        notify(projected);
        wait(projected);
        asc_vf_call<decode_group_vf<RecordBytes, RotaryDim, Neox>>(
            cce::dim3(kEpilogueThreads), reinterpret_cast<__ubuf__ const Args*>(0),
            reinterpret_cast<__ubuf__ const DecodeGroupPlan*>(kDecodeGroupPlanOffset));
        asc_sync_pipe(PIPE_ALL);
    }
}

} // namespace deep_gemm::mega_compressor
