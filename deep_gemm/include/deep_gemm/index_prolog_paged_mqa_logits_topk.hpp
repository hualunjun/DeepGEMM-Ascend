#pragma once

#include <deep_gemm/index_prolog_mqa.hpp>
#include <deep_gemm/mqa_logits_topk.hpp>

namespace deep_gemm::index_prolog {

template <uint32_t H, bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows,
          uint32_t Page, uint32_t Mode, uint32_t CandidateBlock, uint32_t Cores>
__global__ __mix__(1, 2) void paged_kernel(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
    __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf, __gm__ float* sin, __gm__ float* cos,
    __gm__ uint8_t* q, __gm__ uint8_t* q_sf, __gm__ bfloat16_t* w,
    __gm__ bfloat16_t* latent, __gm__ bfloat16_t* wk, __gm__ bfloat16_t* gamma,
    __gm__ std::conditional_t<Pos64, int64_t, int32_t>* positions, __gm__ float* cos_sin,
    __gm__ int32_t* slots, __gm__ uint8_t* cache, __gm__ bfloat16_t* projected,
    uint32_t t, uint32_t s, uint32_t k_begin, float scale,
    uint64_t pages, uint64_t page_stride, uint64_t x_stride, uint64_t w_stride, uint64_t trig_stride,
    float eps_hi, float eps_lo,
    __gm__ uint32_t* lengths, __gm__ uint32_t* table, uint32_t table_stride,
    __gm__ uint32_t* requests, uint32_t max_len, uint32_t topk, uint32_t stride, __gm__ int32_t* tokens,
    __gm__ int32_t* candidates, uint32_t block_topk) {
    static_assert(Mode != 4 || CandidateBlock == 0);
    prepare_mqa<H, NZ, Pos64, Dr, NeoX, Rows, Mode != 4>(
        x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q, q_sf, w, latent, wk, gamma, positions, cos_sin, slots,
        cache, projected, t, s, k_begin, scale, pages, page_stride, x_stride, w_stride, trig_stride,
        eps_hi, eps_lo, Page);
    auto* sf = reinterpret_cast<__gm__ int16_t*>(q_sf);
    if constexpr (CandidateBlock) {
        mqa_fused::run_mqa_candidate_topk<Cores, Page, CandidateBlock, true>(
            t, max_len, block_topk, 32, table_stride, page_stride, q, cache, sf, nullptr,
            w, lengths, table, requests, tokens, candidates);
    } else {
        // Whole-row scheduler does not read split-KV metadata.
        mqa_fused::run_paged_mqa_logits_topk<true, 32, 128, Page, 512, 32, 2, 2, 4, false, Mode, true>(
            t, table_stride, page_stride, {64, reinterpret_cast<uintptr_t>(q)}, sf,
            {64, reinterpret_cast<uintptr_t>(cache)}, {32, reinterpret_cast<uintptr_t>(w)},
            {stride, reinterpret_cast<uintptr_t>(tokens)}, lengths, table, requests, nullptr, topk, max_len);
    }
}

} // namespace deep_gemm::index_prolog
