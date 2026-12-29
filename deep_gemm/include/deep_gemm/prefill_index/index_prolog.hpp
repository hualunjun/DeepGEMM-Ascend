#pragma once

#include <deep_gemm/prefill_index/indexer_prologue_qw.hpp>
#include <deep_gemm/prefill_index/index_prolog_k.hpp>
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include <deep_gemm/prefill_index/index_prolog_qpair.hpp>
#include <deep_gemm/prefill_index/index_prolog_wstream.hpp>
#endif

namespace deep_gemm::index_prolog {

template <uint32_t H, bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, typename WeightStore = ipqw::StoreFloatWeights>
__aicore__ inline void run_prolog(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
    __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf, __gm__ float* sin, __gm__ float* cos,
    __gm__ uint8_t* q, __gm__ uint8_t* q_sf, __gm__ typename WeightStore::Type* w,
    __gm__ bfloat16_t* latent, __gm__ bfloat16_t* wk, __gm__ bfloat16_t* gamma,
    __gm__ std::conditional_t<Pos64, int64_t, int32_t>* positions, __gm__ float* cos_sin,
    __gm__ int32_t* slots, __gm__ uint8_t* cache, __gm__ bfloat16_t* projected,
    uint32_t t, uint32_t s, uint32_t k_begin, float scale, uint32_t page_size,
    uint64_t pages, uint64_t page_stride, uint64_t x_stride, uint64_t w_stride, uint64_t trig_stride,
    float eps_hi, float eps_lo) {
    const uint32_t rank = block_idx, blocks = get_block_num();
    const auto run_k = [&](uint32_t first) __aicore__ {
        index_k::run<H, NZ, Pos64, Dr, NeoX, Rows, true>(
            latent, wk, gamma, positions, cos_sin, slots, cache, projected, s, page_size, pages, page_stride,
            x_stride, w_stride, trig_stride, eps_hi, eps_lo, rank - first, blocks - first);
    };

    constexpr bool prefill = Rows == 64 || Rows == 128;
    if constexpr (prefill) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if DG_IS_AIC {
            project_kwq_stream<NZ, Rows>(latent, wk, x, ww, qr, wqb, qr_sf, wqb_sf,
                                         s, rank, x_stride, w_stride);
            return;
        }
        if constexpr (H == 512 && Rows == 128 && Dr == 64) {
            if DG_IS_AIV {
                const bool early = page_size > 0 && pages <= 6144u / page_size;
                if (early)
                    finish_k_q0<Pos64, NeoX>(gamma, positions, cos_sin, slots, cache, s, page_size, pages,
                                             page_stride, trig_stride, eps_hi, eps_lo, sin, cos);
                else
                    run_k(0);
                finish_prefill_pairs<Rows, WeightStore>(sin, cos, q, q_sf, w, scale, early);
                return;
            }
        }
#endif
        run_k(0);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if DG_IS_AIV {
            finish_prefill_pairs<Rows, WeightStore>(sin, cos, q, q_sf, w, scale);
            return;
        }
#endif
        // Local drain only. Cube reuses L0C for W while the AIVs consume
        // K in upper UB. Each AIV retires K stores before loading Q tables.
        asc_sync_pipe(PIPE_ALL);
        if DG_IS_AIC {
            asc_set_mmad_direction_m();
        }
    } else if constexpr (Rows > 0 && Rows <= 8) {
        if (k_begin && rank >= k_begin) {
            run_k(k_begin);
            return;
        }
    }

    // Decode keeps the physical grid stride. All W tiles fit in the first
    // wave, so no Q/W work belongs to a block in the dedicated K range.
    ipqw::run<64, prefill, WeightStore>(x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q, q_sf, w, t, scale);
    if constexpr (!prefill) {
        // Q/W has consumed all releases. The general K path synchronizes
        // the whole Cube grid, including blocks that had no Q/W tiles.
        if (!k_begin && s)
            run_k(0);
    }
}

template <uint32_t H, bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows>
__global__ __mix__(1, 2) void kernel(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
    __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf, __gm__ float* sin, __gm__ float* cos,
    __gm__ uint8_t* q, __gm__ uint8_t* q_sf, __gm__ float* w,
    __gm__ bfloat16_t* latent, __gm__ bfloat16_t* wk, __gm__ bfloat16_t* gamma,
    __gm__ std::conditional_t<Pos64, int64_t, int32_t>* positions, __gm__ float* cos_sin,
    __gm__ int32_t* slots, __gm__ uint8_t* cache, __gm__ bfloat16_t* projected,
    uint32_t t, uint32_t s, uint32_t k_begin, float scale, uint32_t page_size,
    uint64_t pages, uint64_t page_stride, uint64_t x_stride, uint64_t w_stride, uint64_t trig_stride,
    float eps_hi, float eps_lo) {
    asc_init();
    run_prolog<H, NZ, Pos64, Dr, NeoX, Rows>(
        x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q, q_sf, w, latent, wk, gamma, positions, cos_sin, slots,
        cache, projected, t, s, k_begin, scale, page_size, pages, page_stride, x_stride, w_stride, trig_stride,
        eps_hi, eps_lo);
}

} // namespace deep_gemm::index_prolog
