#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_compressor.hpp>
#include <deep_gemm/scheduler.hpp>
#include <deep_gemm/simd/mega_compressor.hpp>

namespace deep_gemm::mega_compressor {

__aicore__ inline void copy_prefill_args_to_ub(const Args& args) {
    using Word [[gnu::may_alias]] = uint64_t;
    static_assert(sizeof(Args) % sizeof(Word) == 0 && alignof(Args) >= alignof(Word));
    const auto src = reinterpret_cast<const Word*>(&args);
    const auto dst = reinterpret_cast<__ubuf__ Word*>(0);
    #pragma unroll
    for (uint32_t i = 0; i < sizeof(Args) / sizeof(Word); ++i)
        dst[i] = src[i];
    asc_sync_pipe(PIPE_ALL);
}

// Each Cube produces a 256-token by 128-channel tile for both KV and gate.
// A 2048-token wave uses all 32 Cubes. Both projections reuse the same L0A.
// FIX splits each FP32 result along M between the Cube's two Vector cores.
constexpr uint32_t kPrefillWaveRows = 2048;
constexpr uint32_t kProjectionRows = 256;
constexpr uint32_t kProjectionCols = 128;
constexpr uintptr_t kPrefillTileOffset = (sizeof(Args) + 63u) / 64u * 64u;

__aicore__ inline void project_prefill_tiles(const Args& a, uint32_t first) {
    constexpr uint32_t hidden = 5120, panel_k = 128, mad_k = 64, stages = 4;
    constexpr uint32_t panels = hidden / panel_k;
    constexpr l1_ptr<bfloat16_t> l1a(kProjectionRows, panel_k);
    constexpr l1_ptr<bfloat16_t> l1b(kProjectionCols, panel_k, l1a.offset(stages));
    constexpr l0a_ptr<bfloat16_t> l0a(kProjectionRows, mad_k);
    constexpr l0b_ptr<bfloat16_t> l0b(kProjectionCols, mad_k);
    constexpr l0c_ptr<float> l0c(kProjectionRows, kProjectionCols);
    constexpr ub_ptr<float> output(kProjectionRows / 2, kProjectionCols, kPrefillTileOffset);
    static_assert(l1b.offset(2 * stages) <= L1SizeBytes && l0a.offset(2) <= L0ASizeBytes);
    static_assert(l0b.offset(2) <= L0BSizeBytes && l0c.offset(2) <= L0CSizeBytes);
    static_assert(output.offset(2) <= kPrefillProjectionBytes);
    static_assert(kPrefillProjectionBytes + kPrefillOwnerBytes <= UBSizeBytes);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> l1_ready{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    notify<PIPE_MTE1, PIPE_MTE2, stages>(l1_free);
    notify<PIPE_M, PIPE_MTE1, 2>(l0_free);

    uint32_t tile_m, tile_n;
    swizzled_block(asc_get_block_idx(), 8, 4, 4, false, true, tile_m, tile_n);
    const uint32_t row = first + tile_m * kProjectionRows, col = tile_n * kProjectionCols;
    const gm_ptr<bfloat16_t> x(hidden, a.x), wkv(hidden, a.wkv), wgate(hidden, a.wgate);
    const auto prefetch = [&](uint32_t panel) __aicore__ {
        const uint32_t slot = panel % stages, k = panel * panel_k;
        wait(l1_free, slot);
        copy_gm_to_l1(l1a[slot], x.index(row, k), kProjectionRows, panel_k);
        copy_gm_to_l1(l1b[2 * slot], wkv.index(col, k), kProjectionCols, panel_k);
        copy_gm_to_l1(l1b[2 * slot + 1], wgate.index(col, k), kProjectionCols, panel_k);
        notify(l1_ready, slot);
    };
    #pragma unroll
    for (uint32_t panel = 0; panel < stages - 1; ++panel)
        prefetch(panel);

    for (uint32_t panel = 0; panel < panels; ++panel) {
        if (panel + stages - 1 < panels) prefetch(panel + stages - 1);
        const uint32_t slot = panel % stages;
        wait(l1_ready, slot);
        #pragma unroll
        for (uint32_t part = 0; part < 2; ++part) {
            #pragma unroll
            for (uint32_t p = 0; p < panel_k / mad_k; ++p) {
                wait(l0_free, p);
                if (part == 0) copy_l1_to_l0a(l0a[p], l1a[slot], 0, p * mad_k);
                copy_l1_to_l0b(l0b[p], l1b[2 * slot + part], 0, p * mad_k);
                notify(l0_ready, p);
                wait(l0_ready, p);
                const bool final = panel + 1 == panels && p + 1 == panel_k / mad_k;
                mad(l0c[part], l0a[p], l0b[p], kProjectionRows, kProjectionCols, mad_k,
                    final ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                    panel == 0 && p == 0);
                notify(l0_free, p);
            }
            if (panel + 1 == panels) {
                // Both Vectors must finish reading wave zero before reusing their UB.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
                if (first && part == 0) {
                    wait_intra_block(PIPE_FIX, 0, 2);
                    wait_intra_block(PIPE_FIX, 1, 2);
                }
#else
                if (first && part == 0) asc_sync_block_wait(PIPE_FIX, 2);
#endif
                copy_l0c_to_ub(output[part], l0c[part], kProjectionRows, kProjectionCols,
                               asc_dual_dst_mode::DUAL_DST_SPLIT_M);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
                if (part == 1) {
                    set_intra_block(PIPE_FIX, 0, 0);
                    set_intra_block(PIPE_FIX, 1, 0);
                }
#else
                if (part == 1) asc_sync_block_arrive(PIPE_FIX, 0);
#endif
            }
        }
        notify(l1_free, slot);
    }
    wait<PIPE_MTE1, PIPE_MTE2, stages>(l1_free);
    wait<PIPE_M, PIPE_MTE1, 2>(l0_free);
}

template <bool PackedOwner>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void pool_prefill_tile_vf(
    __ubuf__ const Args* a, uint32_t row, uint32_t column, uint32_t start) {
    constexpr uint32_t rows = kProjectionRows / 2, cols = kProjectionCols, quads = cols / 4;
    const auto kv = reinterpret_cast<__ubuf__ const float*>(kPrefillTileOffset);
    const auto gate = kv + rows * cols;
    const auto keys = reinterpret_cast<__ubuf__ const FourFloats*>(kv);
    const auto scores = reinterpret_cast<__ubuf__ const FourFloats*>(gate);
    const uint32_t thread = threadIdx.x;
    #pragma unroll
    for (uint32_t i = thread; i < (rows / 2) * quads; i += kEpilogueThreads) {
        const uint32_t pair = i / quads, group = i % quads, offset = 2 * pair * quads + group;
        FourFloats x0 = keys[offset], x1 = keys[offset + quads];
        const FourFloats g0 = scores[offset], g1 = scores[offset + quads];
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const float peak = fmaxf(g0[j], g1[j]);
            // Preserve NaN propagation for nonfinite maxima with fast math disabled.
            const float max_weight = 1.f + (peak - peak);
            const float weight = expf(-fabsf(g0[j] - g1[j]));
            const float w0 = g0[j] >= g1[j] ? max_weight : weight;
            const float w1 = g0[j] >= g1[j] ? weight : max_weight;
            x0[j] = fmaf(x1[j], w1, x0[j] * w0) * (1.f / (w0 + w1));
            if constexpr (!PackedOwner)
                x0[j] = __bfloat162float(__float2bfloat16_rn(x0[j]));
        }
        const uint32_t q = (row / 2 + pair) * (kHeadDim / 4) + column / 4 + group;
        if constexpr (PackedOwner) {
            const uint64_t bits = pack_bf16_quad(x0);
            if (pair % 4 == column / cols) {
                const auto local = reinterpret_cast<__ubuf__ uint64_t*>(kPrefillProjectionBytes);
                local[(pair / 4) * quads + group] = bits;
            } else {
                reinterpret_cast<__gm__ uint64_t*>(a->scratch)[q] = bits;
            }
        } else {
            reinterpret_cast<__gm__ FourFloats*>(a->scratch)[q] = x0;
        }
    }

    // Preserve the original FP32 projections for every retained token.
    const uint32_t oldest = a->tokens - min(a->tokens, a->ring_size);
    const uint32_t block = uint32_t(reinterpret_cast<__gm__ const int32_t*>(a->blocks)[0]);
    if (block >= a->state_blocks || oldest >= row + rows) return;
    const uint32_t begin = oldest > row ? oldest - row : 0;
    const uint32_t kv_offset = a->state_gate_first ? kHeadDim : 0;
    const auto ring = reinterpret_cast<__gm__ float*>(a->state) + uint64_t(block) * a->state_stride;
    for (uint32_t i = begin * cols + thread; i < rows * cols; i += kEpilogueThreads) {
        const uint32_t r = i / cols, c = i % cols;
        const auto slot = (uint64_t(start) + row + r) % a->ring_size;
        const auto dst = ring + slot * (2 * kHeadDim) + column + c;
        dst[kv_offset] = kv[i];
        dst[kHeadDim - kv_offset] = gate[i];
    }
}

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void finish_pooled_vf(
    __ubuf__ const Args* a, uint32_t first, uint32_t vector) {
    constexpr uint32_t vectors = 64;
    const auto projected = reinterpret_cast<__gm__ const float*>(a->scratch);
    const uint32_t warp = threadIdx.x / kWarpSize;
    for (uint32_t j = warp * vectors + vector; j < kPrefillWaveRows / 2; j += vectors * kWarpsPerVector) {
        const uint32_t row = first / 2 + j;
        const auto values = projected + row * kHeadDim;
        if (((a->gamma | a->out) & 7u) == 0 && ((a->cache | a->page_stride) & 3u) == 0)
            process_prefill_row<1, RecordBytes, RotaryDim, Neox>(a, row, values, values, values);
        else
            process_row<1, RecordBytes, RotaryDim, Neox>(a, row, values, values, values);
    }
}

// Each of the four column owners completes 16 entire output rows. One stripe
// stays private until this VF retires; the other three arrive through GM.
template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void finish_owned_prefill_vf(
    __ubuf__ const Args* a, uint32_t first_pair, uint32_t stripe) {
    constexpr uint32_t stripes = kHeadDim / kProjectionCols;
    constexpr uint32_t owned_rows = (kProjectionRows / 2) / 2 / stripes;
    constexpr uint32_t quads = kProjectionCols / 4;
    static_assert(stripes == 4 && quads == kWarpSize);
    static_assert(owned_rows * quads * sizeof(uint64_t) == kPrefillOwnerBytes);
    const auto local = reinterpret_cast<__ubuf__ const uint64_t*>(kPrefillProjectionBytes);
    const auto remote = reinterpret_cast<__gm__ const uint64_t*>(a->scratch);
    for (uint32_t i = threadIdx.x / kWarpSize; i < owned_rows; i += kWarpsPerVector) {
        const uint32_t row = first_pair + i * stripes + stripe;
        const auto values = reinterpret_cast<__gm__ const float*>(remote + row * (kHeadDim / 4));
        process_prefill_row<1, RecordBytes, RotaryDim, Neox, true>(
            a, row, values, nullptr, nullptr, local + i * quads, stripe);
    }
}

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__aicore__ inline void run_pooled_prefill(const Args& a, uint32_t start) {
    if DG_IS_AIV { copy_prefill_args_to_ub(a); }
    for (uint32_t first = 0, wave = 0; first < a.tokens; first += kPrefillWaveRows, ++wave) {
        if DG_IS_AIC {
            project_prefill_tiles(a, first);
        } else {
            const uint32_t sub = asc_get_sub_block_id();
            uint32_t tile_m, tile_n;
            swizzled_block(asc_get_block_idx(), 8, 4, 4, false, true, tile_m, tile_n);
            const auto args = reinterpret_cast<__ubuf__ const Args*>(0);
            const uint32_t row = first + tile_m * kProjectionRows + sub * (kProjectionRows / 2);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            const bool packed = ((a.gamma | a.out | a.scratch) & 7u) == 0 && ((a.cache | a.page_stride) & 3u) == 0;
#else
            constexpr bool packed = false;
#endif
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            wait_intra_block(PIPE_V, sub, 0);
#else
            asc_sync_block_wait(PIPE_V, 0);
#endif
            if (packed)
                asc_vf_call<pool_prefill_tile_vf<true>>(
                    cce::dim3(kEpilogueThreads), args, row, tile_n * kProjectionCols, start);
            else
                asc_vf_call<pool_prefill_tile_vf<false>>(
                    cce::dim3(kEpilogueThreads), args, row, tile_n * kProjectionCols, start);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            if (wave == 0) set_intra_block(PIPE_V, sub, 2);
#else
            if (wave == 0) asc_sync_block_arrive(PIPE_V, 2);
#endif
            // RMSNorm reads all four 128-channel fragments for each output row.
            // Keep the publication counters independent of the two-wave tile handshake.
            // Keep the cross-AIV publications disjoint from paired ready 0 / release 2.
            const uint32_t published = 4 + wave;
            asc_sync_inter_arrive(PIPE_V, published);
            asc_sync_inter_wait(PIPE_V, published);
            if (packed)
                asc_vf_call<finish_owned_prefill_vf<RecordBytes, RotaryDim, Neox>>(
                    cce::dim3(kEpilogueThreads), args, row / 2, tile_n);
            else
                asc_vf_call<finish_pooled_vf<RecordBytes, RotaryDim, Neox>>(
                    cce::dim3(kEpilogueThreads), args, first, asc_get_block_idx() * 2 + sub);
        }
    }
    if DG_IS_AIV { asc_sync_pipe(PIPE_ALL); }
}

} // namespace deep_gemm::mega_compressor
