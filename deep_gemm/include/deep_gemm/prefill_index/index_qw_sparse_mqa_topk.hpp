#pragma once

#include <deep_gemm/prefill_index/index_qw_mqa_weights.hpp>
#include <deep_gemm/prefill_index/sparse_mqa_logits.hpp>

namespace deep_gemm::qw_sparse {

// Q has retired its sine table before W runs on this AIV.
using StoreSparseWeights = StoreSparseWeightsAt<ipqw::kSinOffset>;

template <uint32_t kSparseBlockKV, uint32_t kRowCapacity>
__global__ __mix__(1, 2) void kernel(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
    __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf, __gm__ float* sin, __gm__ float* cos,
    __gm__ uint8_t* q, __gm__ int16_t* sf_q, __gm__ bfloat16_t* w,
    __gm__ uint8_t* kv, __gm__ int16_t* kv_sf, __gm__ uint32_t* metadata,
    __gm__ int32_t* output, __gm__ bfloat16_t* workspace, uint32_t tokens, uint32_t kv_tokens,
    uint32_t stride, uint32_t topk, float scale) {
    AscendC::InitSocState();
    ipqw::run<64, false, StoreSparseWeights>(x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q,
                                             reinterpret_cast<__gm__ uint8_t*>(sf_q), w, tokens, scale);

    // The two schedules assign different owners to the same row. Retire FIX releases
    // before sparse gather reuses their flags, then publish every head to every core.
    AscendC::PipeBarrier<PIPE_ALL>();
    constexpr uint8_t ready = 6;
    if DG_IS_AIV {
        AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(0);
        AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(0);
        set_intra_block(PIPE_MTE2, get_subblockid(), ready);
    } else {
        wait_intra_block(PIPE_MTE2, 0, ready);
        wait_intra_block(PIPE_MTE2, 1, ready);
    }
    // The TopK scheduler assigns whole four-query blocks. No global barrier follows.
    if (get_block_idx() * kBlockQ >= tokens)
        return;
    run_sparse_mqa_logits<true, ipqw::kHeads, kSparseBlockKV, kRowCapacity>(
        {ipqw::kPackedHead, reinterpret_cast<uintptr_t>(q)}, {ipqw::kPackedHead, reinterpret_cast<uintptr_t>(kv)},
        kv_sf, sf_q, {ipqw::kHeads, reinterpret_cast<uintptr_t>(w)}, {stride, reinterpret_cast<uintptr_t>(output)},
        metadata, kv_tokens, tokens, topk, workspace);
}

} // namespace deep_gemm::qw_sparse
