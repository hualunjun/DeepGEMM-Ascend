#pragma once

#include <deep_gemm/mega_compressor_prefill.hpp>
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include <deep_gemm/simd/mega_compressor_group_decode.hpp>
#include <deep_gemm/simd/mega_compressor_decode_b16.hpp>
#include <deep_gemm/mega_compressor_project_b16.hpp>
#endif

namespace deep_gemm::mega_compressor {

// GM scratch is token-major [KV(512), gate(512)]. Each tile has one writer
// and accumulates the entire hidden dimension in FP32 on its owning Cube.
template <uint32_t Hidden, uint32_t Cores, uint32_t kM, uint32_t kN,
          uint32_t kMadK = 128, uint32_t kStep = 512>
__aicore__ __forceinline__ void project(const Args& a, uint32_t first = 0, uint32_t last = 0xffffffffu) {
    static_assert(Hidden > 0 && Hidden % 128 == 0 && Cores > 0);
    static_assert(kM % FRAC_MN == 0 && 512 % kN == 0 && kN % FRAC_MN == 0);
    constexpr uint32_t kStages = 2;
    constexpr uint32_t kK = Hidden % kStep == 0 ? kStep : (Hidden % 256 == 0 ? 256 : 128);
    static_assert(kK % kMadK == 0);
    constexpr l1_ptr<bfloat16_t> l1a(kM, kK);
    constexpr l1_ptr<bfloat16_t> l1b(kN, kK, l1a.offset(kStages));
    constexpr l0a_ptr<bfloat16_t> l0a(kM, kMadK);
    constexpr l0b_ptr<bfloat16_t> l0b(kN, kMadK);
    constexpr l0c_ptr<float> l0c(kM, kN);
    static_assert(l1b.offset(kStages) <= L1SizeBytes && l0c.offset(1) <= L0CSizeBytes);
    static_assert(l0a.offset(kStages) <= L0ASizeBytes && l0b.offset(kStages) <= L0BSizeBytes);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> l1_ready{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    notify<PIPE_MTE1, PIPE_MTE2, kStages>(l1_free);
    notify<PIPE_M, PIPE_MTE1, kStages>(l0_free);

    const gm_ptr<bfloat16_t> x(Hidden, a.x);
    const gm_ptr<float> dst(1024, a.scratch);
    const uint32_t tiles_n = (a.wgate ? 1024u : 512u) / kN;
    last = min(last, a.tokens);
    const uint64_t tasks = ceil_div(uint64_t(last - first), kM) * tiles_n;
    for (uint64_t task = asc_get_block_idx(); task < tasks; task += Cores) {
        const uint32_t tile_m = uint32_t(a.wgate ? task / (1024 / kN) : task / (512 / kN));
        const uint32_t row = first + tile_m * kM;
        const uint32_t col = uint32_t(task & (tiles_n - 1)) * kN;
        const uint32_t rows = min(kM, last - row);
        const gm_ptr<bfloat16_t> w(Hidden, col < 512 ? a.wkv : a.wgate);
        const auto wt = w.index(col % 512, 0);
        const auto acc = l0c.as_mad_aligned(rows, kN);
        for (uint32_t k = 0; k < Hidden; k += kK) {
            const uint32_t l1 = k / kK % kStages;
            wait(l1_free, l1);
            copy_gm_to_l1(l1a[l1], x.index(row, k), rows, kK);
            copy_gm_to_l1(l1b[l1], wt.index(0, k), kN, kK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            notify(l1_ready, l1);
            wait(l1_ready, l1);
            for (uint32_t inner = 0; inner < kK; inner += kMadK) {
                const uint32_t stage = (k + inner) / kMadK % kStages;
                const auto at = l0a[stage].as_mad_aligned(rows, kMadK);
                wait(l0_free, stage);
                copy_l1_to_l0a(at, l1a[l1], 0, inner);
                copy_l1_to_l0b(l0b[stage], l1b[l1], 0, inner);
                notify(l0_ready, stage);
                wait(l0_ready, stage);
                const auto flag = k + inner + kMadK == Hidden
                    ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
                mad(acc, at, l0b[stage], rows, kN, kMadK, flag, k + inner == 0);
                notify(l0_free, stage);
            }
            notify(l1_free, l1);
        }
        copy_l0c_to_gm(dst.index(row, col).ptr(), acc, rows, kN, dst.stride_outer);
    }
    wait<PIPE_MTE1, PIPE_MTE2, kStages>(l1_free);
    wait<PIPE_M, PIPE_MTE1, kStages>(l0_free);
}

// Only complete rows below 'last' have been published. Previous waves retain
// their projection rows in scratch, including the one needed by an odd start.
template <uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void prefill_wave_vf(
    __ubuf__ const Args* a, uint32_t first, uint32_t last, uint32_t vec, uint32_t vectors) {
    const auto seq = reinterpret_cast<__gm__ const int32_t*>(a->cu);
    const auto out = reinterpret_cast<__gm__ const int32_t*>(a->cu_out);
    const uint32_t begin = seq ? uint32_t(seq[0]) : 0, end = seq ? uint32_t(seq[1]) : a->tokens;
    const uint32_t out_begin = uint32_t(out[0]), out_end = uint32_t(out[1]);
    if (end < begin || end > a->tokens || out_end < out_begin || out_end > a->out_rows) return;
    const int32_t start0 = reinterpret_cast<__gm__ const int32_t*>(a->starts)[0];
    const uint32_t used = a->used ? uint32_t(reinterpret_cast<__gm__ const int32_t*>(a->used)[0]) : end - begin;
    if (start0 < 0 || used > end - begin) return;
    const uint32_t start = uint32_t(start0), boundary = (Ratio - 1) - start % Ratio;
    const uint32_t kv_offset = a->state_gate_first ? kHeadDim : 0;
    __gm__ float* ring = nullptr;
    if (a->state && used) {
        const auto blocks = reinterpret_cast<__gm__ const int32_t*>(a->blocks);
        const uint32_t block = uint32_t(blocks[a->blocks_per_token ? begin : 0]);
        if (block >= a->state_blocks) return;
        ring = reinterpret_cast<__gm__ float*>(a->state) + uint64_t(block) * a->state_stride;
    }
    const uint64_t first_boundary = uint64_t(begin) + boundary;
    const uint64_t count = out_end - out_begin;
    const uint64_t lo = first <= first_boundary ? 0 : (first - first_boundary + Ratio - 1) / Ratio;
    const uint64_t upper = last <= first_boundary ? 0 : (last - first_boundary + Ratio - 1) / Ratio;
    const uint64_t hi = last == a->tokens || upper > count ? count : upper;
    const auto projected = reinterpret_cast<__gm__ const float*>(a->scratch);
    const uint32_t thread = threadIdx.x, lane = thread % kWarpSize, warp = thread / kWarpSize;
    // Interleave warps across Vector cores so short final waves use every core.
    for (uint64_t j = lo + warp * vectors + vec; j < hi; j += vectors * kWarpsPerVector) {
        const uint64_t t = j * Ratio + boundary;
        const uint32_t row = out_begin + uint32_t(j);
        if (t >= used) {
            const auto dst = reinterpret_cast<__gm__ bfloat16_t*>(a->out) + uint64_t(row) * kHeadDim;
            #pragma unroll
            for (uint32_t i = 0; i < kChunks; ++i) dst[i * kWarpSize + lane] = __float2bfloat16_rn(0.f);
        } else {
            const auto current = projected + (begin + t) * (2 * kHeadDim);
            __gm__ const float* previous_kv = nullptr;
            __gm__ const float* previous_gate = nullptr;
            if constexpr (Ratio == 2) {
                if (t) {
                    previous_kv = current - 2 * kHeadDim;
                    previous_gate = current - kHeadDim;
                } else {
                    const auto prev = ring + uint64_t((start - 1) % a->ring_size) * (2 * kHeadDim);
                    previous_kv = prev + kv_offset;
                    previous_gate = prev + kHeadDim - kv_offset;
                }
            }
            if (((a->scratch | a->state) & 15u) == 0 && (a->state_stride & 3u) == 0 &&
                ((a->gamma | a->out) & 7u) == 0 && ((a->cache | a->page_stride) & 3u) == 0)
                process_prefill_row<Ratio, RecordBytes, RotaryDim, Neox>(a, row, current, previous_kv, previous_gate);
            else
                process_row<Ratio, RecordBytes, RotaryDim, Neox>(a, row, current, previous_kv, previous_gate);
        }
    }
    // Shard zero consumes any previous invocation history. Only that same
    // shard mutates the ring after it has consumed the final wave.
    if (last == a->tokens && vec == 0 && ring) {
        asc_syncthreads();
        const uint32_t retain = min(used, a->ring_size);
        for (uint32_t t = used - retain; t < used; ++t) {
            const auto src = projected + (uint64_t(begin) + t) * (2 * kHeadDim);
            const auto dst = ring + ((uint64_t(start) + t) % a->ring_size) * (2 * kHeadDim);
            #pragma unroll
            for (uint32_t i = 0; i < kHeadDim / kEpilogueThreads; ++i) {
                const uint32_t c = thread + i * kEpilogueThreads;
                dst[kv_offset + c] = src[c];
                dst[kHeadDim - kv_offset + c] = src[kHeadDim + c];
            }
        }
    }
}

template <uint32_t Hidden, uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__aicore__ inline void run_prefill_waves(const Args& a) {
    constexpr uint32_t wave_rows = 1024;
    if DG_IS_AIV { copy_prefill_args_to_ub(a); }
    for (uint32_t first = 0, wave = 0; first < a.tokens; ++wave) {
        const uint32_t last = first + min(wave_rows, a.tokens - first);
        const uint32_t parity = wave & 1u;
        if DG_IS_AIC {
            project<Hidden, Cores, 128, 256, 64, 256>(a, first, last);
            // Balance each parity with both consumers before reusing its signal.
            if (wave >= 2) {
                wait_intra_block(PIPE_FIX, 0, 2 + parity);
                wait_intra_block(PIPE_FIX, 1, 2 + parity);
            }
            asc_sync_inter_arrive(PIPE_FIX, parity);
            asc_sync_inter_wait(PIPE_FIX, parity);
            set_intra_block(PIPE_FIX, 0, parity);
            set_intra_block(PIPE_FIX, 1, parity);
        } else {
            const uint32_t sub = asc_get_sub_block_id();
            wait_intra_block(PIPE_V, sub, parity);
            asc_vf_call<prefill_wave_vf<Ratio, RecordBytes, RotaryDim, Neox>>(
                cce::dim3(kEpilogueThreads), reinterpret_cast<__ubuf__ const Args*>(0),
                first, last, asc_get_block_idx() * 2 + sub, Cores * 2);
            asc_sync_pipe(PIPE_ALL);
            if (a.tokens - last > wave_rows)
                set_intra_block(PIPE_V, sub, 2 + parity);
        }
        first = last;
    }
}

template <uint32_t Hidden, uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__global__ __mix__(1, 2) void mega_compressor_impl(Args) {
    asc_init();
    const auto& a = get_replicated_args<Args>();
    if constexpr (Hidden == 5120 && Ratio == 2 && Cores == 32) {
        if (a.batch == 1 && a.cu_out && a.state && a.wgate && a.tokens == 4096 && a.out_rows == 2048) {
            const auto seq = reinterpret_cast<__gm__ const int32_t*>(a.cu);
            const auto out = reinterpret_cast<__gm__ const int32_t*>(a.cu_out);
            const int32_t start = reinterpret_cast<__gm__ const int32_t*>(a.starts)[0];
            const uint32_t block = uint32_t(reinterpret_cast<__gm__ const int32_t*>(a.blocks)[0]);
            if (start >= 0 && start % 2 == 0 && block < a.state_blocks && out[0] == 0 && out[1] == 2048 &&
                (!seq || (seq[0] == 0 && seq[1] == 4096)) &&
                (!a.used || reinterpret_cast<__gm__ const int32_t*>(a.used)[0] == 4096)) {
                run_pooled_prefill<RecordBytes, RotaryDim, Neox>(a, uint32_t(start));
                return;
            }
        }
    }
    if constexpr (Hidden == 5120) {
        if (a.batch == 1 && a.cu_out && a.tokens >= 1024) {
            run_prefill_waves<Hidden, Cores, Ratio, RecordBytes, RotaryDim, Neox>(a);
            return;
        }
    }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    constexpr bool kSingleB16 = Hidden == 5120 && Cores == 32 && Ratio == 2 && RotaryDim == 64 &&
                                !Neox && (RecordBytes == 288 || RecordBytes == 528);
    const bool single_b16 = kSingleB16 && a.batch == 16 && a.tokens == 16 && !a.cu && !a.cu_out &&
                            a.state && a.wgate;
#endif
    if DG_IS_AIC {
        if constexpr (Hidden == 5120) {
            // Two 48-row tiles and sixteen 64-column tiles fill a 32-Cube wave.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            if (kSingleB16 && a.batch == 16 && a.tokens == 96 && !a.cu && !a.cu_out &&
                a.state && a.wgate && a.ring_size > 6)
                project_b16(a);
            else
#endif
            if (a.tokens == 96)
                project<Hidden, Cores, 48, 64, 256, 1024>(a);
            else if (a.tokens >= 512)
                // A wide prefill tile reuses both inputs over a full 128x128 output.
                project<Hidden, Cores, 128, 128>(a);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            else if (single_b16)
                project<Hidden, Cores, 16, 32, 256, 1024>(a);
#endif
            else
                project<Hidden, Cores, 64, 32>(a);
        } else {
            project<Hidden, Cores, 64, 32>(a);
        }
        // Even idle Cubes join: a single compressed row spans multiple producers.
        asc_sync_inter_arrive(PIPE_FIX, 0);
        asc_sync_inter_wait(PIPE_FIX, 0);
        set_intra_block(PIPE_FIX, 0, 0);
        set_intra_block(PIPE_FIX, 1, 0);
    } else {
        const uint32_t sub = asc_get_sub_block_id();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if constexpr (Ratio == 2) {
            if (single_b16) {
                if (2 * asc_get_block_idx() + sub < a.batch)
                    run_single_token<RecordBytes, RotaryDim, Neox>(a, sub, Cores * 2);
                else
                    // Each idle vector must consume its Cube publication too.
                    wait_intra_block(PIPE_MTE2, sub, 0);
                return;
            }
            if constexpr (Hidden == 5120 && RecordBytes == 528 && RotaryDim == 64 && !Neox) {
                if (a.batch == a.tokens && !a.cu && !a.cu_out && a.batch > Cores * 2 && a.batch <= Cores * 4) {
                    run_single_token<RecordBytes, RotaryDim, Neox>(a, sub, Cores * 2);
                    return;
                }
            }
            const uint32_t groups = decode_groups_per_request(a, Cores * 2);
            if constexpr (Hidden == 5120 && Cores == 32 && RotaryDim == 64 && !Neox &&
                          (RecordBytes == 288 || RecordBytes == 528)) {
                if (a.batch == 16 && a.tokens == 96 && groups == 3 && !a.cu && !a.cu_out &&
                    a.state && a.wgate && a.ring_size > 6) {
                    run_decode_b16_groups<RecordBytes, RotaryDim, Neox>(a, sub);
                    return;
                }
            }
            if (groups) {
                run_decode_groups<RecordBytes, RotaryDim, Neox>(a, groups, sub);
                return;
            }
        }
#endif
        wait_intra_block(PIPE_MTE2, sub, 0);
        constexpr PipeEvent<PIPE_MTE2, PIPE_V> projected{0};
        notify(projected);
        wait(projected);
        run_epilogue<Ratio, RecordBytes, RotaryDim, Neox>(a, asc_get_block_idx() * 2 + sub, Cores * 2);
    }
}

} // namespace deep_gemm::mega_compressor
