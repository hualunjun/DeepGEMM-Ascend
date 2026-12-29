#pragma once

#include <deep_gemm/prefill_index/index_qw_mqa_weights.hpp>
#include <deep_gemm/prefill_index/index_prolog.hpp>

namespace deep_gemm::index_prolog {

template <uint32_t H, bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows,
          bool ProjectQ>
__aicore__ inline void prepare_mqa(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
    __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf, __gm__ float* sin, __gm__ float* cos,
    __gm__ uint8_t* q, __gm__ uint8_t* q_sf, __gm__ bfloat16_t* w,
    __gm__ bfloat16_t* latent, __gm__ bfloat16_t* wk, __gm__ bfloat16_t* gamma,
    __gm__ std::conditional_t<Pos64, int64_t, int32_t>* positions, __gm__ float* cos_sin,
    __gm__ int32_t* slots, __gm__ uint8_t* cache, __gm__ bfloat16_t* projected,
    uint32_t t, uint32_t s, uint32_t k_begin, float scale,
    uint64_t pages, uint64_t page_stride, uint64_t x_stride, uint64_t w_stride, uint64_t trig_stride,
    float eps_hi, float eps_lo, uint32_t page_size) {
    AscendC::InitSocState();
    if constexpr (!ProjectQ) {
        // Lengths determine all selected positions. Only K is observable.
        if (s)
            index_k::run<H, NZ, Pos64, Dr, NeoX, Rows, true>(
                latent, wk, gamma, positions, cos_sin, slots, cache, projected, s, page_size, pages, page_stride,
                x_stride, w_stride, trig_stride, eps_hi, eps_lo, block_idx, get_block_num());
        AscendC::PipeBarrier<PIPE_ALL>();
    } else {
        using Store = qw_sparse::StoreSparseWeightsAt<241 * 1024>;
        run_prolog<H, NZ, Pos64, Dr, NeoX, Rows, Store>(
            x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q, q_sf, w, latent, wk, gamma, positions, cos_sin, slots,
            cache, projected, t, s, k_begin, scale, page_size, pages, page_stride, x_stride, w_stride, trig_stride,
            eps_hi, eps_lo);
        // Includes idle and K-only blocks. Arbitrary rows can read keys and
        // Q heads produced by another block, so local flags alone do not suffice.
        if DG_IS_AIV {
            static constexpr AscendC::SyncAllConfig ready = {PIPE_ALL, PIPE_MTE2};
            AscendC::SyncAll<true, ready>();
            set_intra_block(PIPE_MTE2, get_subblockid(), 10);
        } else {
            AscendC::PipeBarrier<PIPE_ALL>();
            wait_intra_block(PIPE_MTE2, 0, 10);
            wait_intra_block(PIPE_MTE2, 1, 10);
        }
    }
}

} // namespace deep_gemm::index_prolog
