#pragma once

#include <deep_gemm/index_qw_sparse_mqa_topk.hpp>
#include <deep_gemm/paged_sparse_mqa_logits.hpp>

namespace deep_gemm::qw_paged_sparse {

template <bool kFirst, uint32_t kSparseBlockKV, uint64_t kPageStride, uint32_t kPageKV, uint32_t kLocalTokens>
__global__ __mix__(1, 2) void kernel(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
    __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf, __gm__ float* sin, __gm__ float* cos, float scale,
    __gm__ uint8_t* q, __gm__ int16_t* sf_q, __gm__ bfloat16_t* weights,
    __gm__ uint8_t* raw_kv, __gm__ uint8_t* compact, __gm__ int32_t* output,
    __gm__ uint32_t* physical_kv_token_starts, __gm__ uint16_t* mapping, __gm__ uint32_t* kv_splits,
    uint32_t tokens, uint32_t topk, uint32_t stride, uint32_t work_stride,
    __gm__ bfloat16_t* workspace, __gm__ uint32_t* row_info) {
    AscendC::InitSocState();
    // FIRST uses SIMT to gather scales. Leave the same shared-memory reserve as
    // the paged kernel by packing eight Q heads per band on large token grids.
    constexpr uint32_t store_heads = 8;
    static_assert(ipqw::kPackedOffset + ipqw::kEpilogueRows * store_heads * (64 + 4) <= kSparseUBBytes);
    ipqw::run<64, false, qw_sparse::StoreSparseWeights, store_heads>(
        x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q, reinterpret_cast<__gm__ uint8_t*>(sf_q), weights, tokens, scale);

    // Retire QW's FIX events before the paged schedule reuses those flags and UB.
    // It uses intra-block 0..8 for scores/KV/finish and inter-block 0 for split rows.
    AscendC::PipeBarrier<PIPE_ALL>();
    constexpr uint8_t ready = 9;
    if DG_IS_AIV {
        AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(1);
        AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(1);
        set_intra_block(PIPE_MTE2, get_subblockid(), ready);
    } else {
        wait_intra_block(PIPE_MTE2, 0, ready);
        wait_intra_block(PIPE_MTE2, 1, ready);
    }

    // Every core owns two descriptor ranges and must join the split-row exchange,
    // including blocks that did not own any Q or W tiles.
    run_paged_sparse_mqa_logits<kFirst, true, ipqw::kHeads, kSparseBlockKV, kPageStride, kPageKV,
                                 true, false, kLocalTokens>(
        ipqw::kHeads, stride, q, sf_q, raw_kv, compact, weights, reinterpret_cast<__gm__ bfloat16_t*>(output),
        physical_kv_token_starts, mapping, kv_splits, tokens, topk, work_stride, workspace, row_info);
}

} // namespace deep_gemm::qw_paged_sparse
