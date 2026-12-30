#pragma once

#include <deep_gemm/index_prolog_mqa.hpp>
#include <deep_gemm/mqa_logits_topk.hpp>

namespace deep_gemm::index_prolog {

template <uint32_t H, bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows,
          bool ProjectQ, bool RowMajorKV, uint32_t CandidateBlock, uint32_t Cores,
          bool Compact, uint32_t MadM>
__global__ __mix__(1, 2) void dense_kernel(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
    __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf, __gm__ float* sin, __gm__ float* cos,
    __gm__ uint8_t* q, __gm__ uint8_t* q_sf, __gm__ bfloat16_t* w,
    __gm__ bfloat16_t* latent, __gm__ bfloat16_t* wk, __gm__ bfloat16_t* gamma,
    __gm__ std::conditional_t<Pos64, int64_t, int32_t>* positions, __gm__ float* cos_sin,
    __gm__ int32_t* slots, __gm__ uint8_t* cache, __gm__ bfloat16_t* projected,
    uint32_t t, uint32_t s, uint32_t k_begin, float scale,
    uint64_t pages, uint64_t page_stride, uint64_t x_stride, uint64_t w_stride, uint64_t trig_stride,
    float eps_hi, float eps_lo,
    uint32_t page_size, __gm__ uint8_t* kv, __gm__ int16_t* kv_sf, uint32_t n,
    __gm__ uint32_t* starts, __gm__ uint32_t* ends, uint32_t topk, uint32_t stride,
    __gm__ int32_t* tokens, __gm__ int32_t* candidates, uint32_t block_topk) {
    prepare_mqa<H, NZ, Pos64, Dr, NeoX, Rows, ProjectQ>(
        x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q, q_sf, w, latent, wk, gamma, positions, cos_sin, slots,
        cache, projected, t, s, k_begin, scale, pages, page_stride, x_stride, w_stride, trig_stride,
        eps_hi, eps_lo, page_size);
    auto* sf = reinterpret_cast<__gm__ int16_t*>(q_sf);
    if constexpr (!ProjectQ) {
        static_assert(CandidateBlock == 0);
        if DG_IS_AIV {
            auto* packed = reinterpret_cast<__ubuf__ int32_t*>(0);
            for (uint32_t i = 2 * block_idx + get_subblockid(); i < t; i += 2 * Cores) {
                const uint32_t start = starts[i], end = min(ends[i], n);
                const uint32_t count = end > start ? min(end - start, topk) : 0;
                mqa_topk::finish_row(nullptr, nullptr, packed, tokens + uint64_t(i) * stride, count, topk);
            }
        }
    } else if constexpr (CandidateBlock) {
        mqa_fused::run_mqa_candidate_topk<Cores, 0, CandidateBlock, true, RowMajorKV>(
            t, n, block_topk, 32, 0, 0, reinterpret_cast<__gm__ float4_e2m1x2_t*>(q),
            reinterpret_cast<__gm__ float4_e2m1x2_t*>(kv), sf, kv_sf, w, starts, ends, nullptr, tokens, candidates);
    } else {
        // The general online path groups 16 queries, leaving three quarters of the
        // cores idle for a four-row wave. Give each core four independent rows.
        if constexpr (Compact && MadM == 32) {
            if (t == 4u * Cores && topk == mqa_online::k) {
                const auto scheduler = [&](uint32_t core) __aicore__ {
                    return MQALogitsTopKScheduler<4, 512, Cores, true>(core, t, n, starts, ends, 32);
                };
                mqa_fused::mqa_logits_topk_core_impl<true, 32, 128, 512, 32, 2, 2, 4, 0, false, decltype(scheduler),
                                     true, true, true, 4, true, false, 0, true, RowMajorKV>(
                    {64, reinterpret_cast<uintptr_t>(q)}, {64, reinterpret_cast<uintptr_t>(kv)}, sf, kv_sf,
                    {32, reinterpret_cast<uintptr_t>(w)}, {stride, reinterpret_cast<uintptr_t>(tokens)},
                    scheduler, topk);
                return;
            }
        }
        mqa_fused::run_dense_mqa_logits_topk<true, 32, 128, 512, MadM, 2, 2, 4, Cores, Compact, true, RowMajorKV>(
            t, n, {64, reinterpret_cast<uintptr_t>(q)}, {64, reinterpret_cast<uintptr_t>(kv)}, sf, kv_sf,
            {32, reinterpret_cast<uintptr_t>(w)}, {stride, reinterpret_cast<uintptr_t>(tokens)}, starts, ends, topk);
    }
}

} // namespace deep_gemm::index_prolog
