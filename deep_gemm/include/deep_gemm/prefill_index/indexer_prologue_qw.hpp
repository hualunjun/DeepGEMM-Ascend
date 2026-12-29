#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/prefill_index/simd/indexer_prologue_qw.hpp>

namespace deep_gemm::ipqw {

// FRACTAL_NZ weights are stored as [K/C0, N/16, 16, C0], C0 = 32 bytes.
// Describing both NZ tensors in bytes also handles BF16's 16-element C0.
template <bool kND, uint32_t kK, typename T>
__aicore__ inline void load_weight(l1_ptr<T> dst, __gm__ T* weight, uint32_t weight_rows, uint32_t first_n,
                                   uint32_t first_k) {
    if constexpr (kND) {
        const gm_ptr<T> src(kK, reinterpret_cast<uintptr_t>(weight));
        copy_gm_to_l1(dst, src.index(first_n, first_k), dst.shape_mn, dst.shape_k);
        return;
    }
    constexpr uint32_t c0 = get_frac_k<T>();
    const auto address = reinterpret_cast<uintptr_t>(weight + uint64_t(first_k) * weight_rows + first_n * c0);
    const l1_ptr<uint8_t> bytes(dst.shape_mn, dst.shape_k * sizeof(T), dst.addr);
    copy_gm_to_l1<true>(bytes, gm_ptr<uint8_t>(weight_rows * 32, address), dst.shape_mn, bytes.shape_k,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 1, weight_rows);
}

// The two bytes in each MX pair stay together across the DMA transpose.
__aicore__ inline void load_pairs(l1_ptr<int16_t> dst, __gm__ int16_t* sf, uint32_t pitch,
                                  uint32_t row, uint32_t pair, uint32_t rows) {
    const auto addr = reinterpret_cast<uintptr_t>(sf);
    if (pitch)
        copy_gm_to_l1_mx(dst, gm_ptr<int16_t, Major::MN>(pitch, addr).index(row, pair), rows, dst.shape_k);
    else
        copy_gm_to_l1_mx(dst, gm_ptr<int16_t>(1280 / 64, addr).index(row, pair), rows, dst.shape_k);
}

// Single-head Q and W projection. Short W tiles keep all 5120 channels in L1.
// Every vector output waits for one ready flag per AIV and returns the slot after use.
template <bool kND, bool kQ, uint32_t kM, bool kShortW = false, typename T>
__aicore__ inline void project(__gm__ T* x, __gm__ T* weight, __gm__ int16_t* x_sf, __gm__ int16_t* weight_sf,
                               uint32_t row, uint32_t head, uint32_t live_rows, bool first_weight,
                               uint32_t sequence, uint32_t x_pitch = 0, uint32_t weight_pitch = 0) {
    constexpr uint32_t kN = kQ ? 128 : 32;
    constexpr uint32_t kK = kQ ? 1280 : 5120;
    constexpr uint32_t kWeightRows = kQ ? 32 * kN : kN;
    constexpr bool kWideW = !kQ && !kShortW && kM == 128;
    constexpr uint32_t kL1K = (kQ || kShortW) ? kK : kWideW ? 512 : 1024;
    constexpr uint32_t kL0K = kShortW ? 512 : kWideW ? 128 : 256;
    constexpr uint32_t kScalePairs = kL1K / MX_SF_DIVISOR;
    constexpr uint32_t kL1Stages = (kQ || kShortW) ? 1 : 2;
    constexpr uint32_t kL0Stages = 2;
    constexpr l1_ptr<T> a1(kM, kL1K);
    constexpr l1_ptr<T> b1(kN, kL1K, a1.offset(kL1Stages));
    constexpr l1_ptr<int16_t> as1(kM, kScalePairs, b1.offset(kL1Stages));
    constexpr l1_ptr<int16_t> bs1(kN, kScalePairs, as1.offset(1));
    constexpr l0a_ptr<T> a0(kM, kL0K);
    constexpr l0b_ptr<T> b0(kN, kL0K);
    constexpr l0c_ptr<float> c0(kM, kN);
    static_assert((kQ ? bs1.offset(1) : b1.offset(kL1Stages)) <= L1SizeBytes);
    static_assert(a0.offset(kL0Stages) <= L0ASizeBytes && b0.offset(kL0Stages) <= L0BSizeBytes);
    static_assert(c0.offset(1) <= L0CSizeBytes);
    static_assert(kK % kL1K == 0 && kL1K % kL0K == 0);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> l1_ready{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const uint32_t issued_m = live_rows > 32 ? aligned(live_rows, 32u) : aligned(live_rows, FRAC_MN);
    const auto accum = c0.as_mad_aligned(issued_m, kN);
    const gm_ptr<T> input(kK, reinterpret_cast<uintptr_t>(x));
    notify<PIPE_MTE1, PIPE_MTE2, kL1Stages>(l1_free);
    notify<PIPE_M, PIPE_MTE1, kL0Stages>(l0_free);
    for (uint32_t k = 0; k < kK; k += kL1K) {
        const uint32_t l1 = (k / kL1K) % kL1Stages;
        wait(l1_free, l1);
        copy_gm_to_l1(a1[l1], input.index(row, k), live_rows, kL1K, cache);
        if (!kQ || first_weight)
            load_weight<kND, kK>(b1[l1], weight, kWeightRows, head * kN, k);
        if constexpr (kQ) {
            load_pairs(as1, x_sf, x_pitch, row, 0, live_rows);
            if (first_weight)
                load_pairs(bs1, weight_sf, weight_pitch, head * kN, 0, kN);
        }
        notify(l1_ready, l1);
        wait(l1_ready, l1);
        for (uint32_t inner = 0; inner < kL1K; inner += kL0K) {
            const uint32_t l0 = ((k + inner) / kL0K) % kL0Stages;
            wait(l0_free, l0);
            const auto a_tile = a0[l0].as_mad_aligned(issued_m, kL0K);
            copy_l1_to_l0a(a_tile, a1[l1], 0, inner);
            copy_l1_to_l0b(b0[l0], b1[l1], 0, inner);
            if constexpr (kQ) {
                copy_l1_to_l0a_mx(a_tile, as1, 0, inner / MX_SF_DIVISOR, kL0K);
                copy_l1_to_l0b_mx(b0[l0], bs1, 0, inner / MX_SF_DIVISOR, kL0K);
            }
            notify(l0_ready, l0);
            wait(l0_ready, l0);
            const auto flag =
                k + inner + kL0K == kK ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
            // Invalid tail rows are internal padding. Only live rows enter or leave GM.
            mad(accum, a_tile, b0[l0], issued_m, kN, kL0K, flag, k + inner == 0);
            notify(l0_free, l0);
        }
        notify(l1_free, l1);
    }
    wait<PIPE_M, PIPE_MTE1, kL0Stages>(l0_free);
    wait<PIPE_MTE1, PIPE_MTE2, kL1Stages>(l1_free);
    const uint32_t slot = sequence & 1;
    if (sequence >= 2) {
        wait_intra_block(PIPE_FIX, 0, 2 + slot);
        wait_intra_block(PIPE_FIX, 1, 2 + slot);
    }
    const ub_ptr<float> scores(64, kN, slot * 64 * 128 * sizeof(float));
    if (live_rows <= 32)
        copy_l0c_to_ub(scores, accum, live_rows, kN, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
    else
        copy_l0c_to_ub(scores, accum, issued_m, kN, asc_dual_dst_mode::DUAL_DST_SPLIT_M);
    set_intra_block(PIPE_FIX, 0, slot);
    set_intra_block(PIPE_FIX, 1, slot);
}

// Q heads in a group share the activation and its scales in L1. The short
// Ascend 950 schedule sends each 128-channel head to the Vector as it finishes.
// Larger groups project adjacent heads together and send each pair with one FIX.
template <bool kND, uint32_t kGroupHeads, uint32_t kStoreHeads = kGroupHeads>
__aicore__ inline void project_q_head_groups(__gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb,
                                             __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf, __gm__ float* sn,
                                             __gm__ float* cs, __gm__ uint8_t* q, __gm__ uint8_t* qsf,
                                             uint32_t tokens, uint32_t& sequence, NDInputs nd) {
    constexpr uint32_t kM = 128, kK = 1280;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    // Publish each of the short core's two heads to the AIVs as soon as it is complete.
    constexpr bool kEarlyHead = kGroupHeads == 2;
    constexpr uint32_t kWindow = kEarlyHead ? 256 : 640;
#else
    constexpr bool kEarlyHead = false;
    constexpr uint32_t kWindow = 640;
#endif
    constexpr uint32_t kN = kEarlyHead ? 128 : 256, kMadK = kEarlyHead ? 256 : 128;
    constexpr uint32_t kHeadsPerProjection = kN / 128;
    constexpr uint32_t kGroups = 32 / kGroupHeads, kWindows = kK / kWindow;
    constexpr uint32_t kMaxRowsPerAiv = kM / 2;
    constexpr uint32_t kScoreSlotBytes = kMaxRowsPerAiv * kN * sizeof(float);
    static_assert(2 * kScoreSlotBytes <= kSinOffset);
    static_assert(kStoreHeads % kHeadsPerProjection == 0 && kGroupHeads % kStoreHeads == 0 &&
                  32 % kGroupHeads == 0);
    const uint32_t tiles = ceil_div(tokens, kM);
    for (uint32_t task = block_idx; task < tiles * kGroups; task += get_block_num()) {
        const uint32_t row = task % tiles * kM, head = task / tiles * kGroupHeads;
        const uint32_t rows = min(kM, tokens - row);
        const uint32_t issued_m = rows <= 32 ? aligned(rows, FRAC_MN) : aligned(rows, 32u);
        if DG_IS_AIC {
            constexpr l1_ptr<float8_e4m3_t> a1(kM, kK), b1(kN, kWindow, a1.offset(1));
            constexpr l1_ptr<int16_t> as1(kM, kK / 64, b1.offset(2)), bs1(kN, kWindow / 64, as1.offset(1));
            constexpr l0a_ptr<float8_e4m3_t> a0(kM, kMadK);
            constexpr l0b_ptr<float8_e4m3_t> b0(kN, kMadK);
            constexpr l0c_ptr<float> c0(kM, kN);
            static_assert(bs1.offset(2) <= L1SizeBytes && a0.offset(2) <= L0ASizeBytes &&
                          b0.offset(2) <= L0BSizeBytes && c0.offset(2) <= L0CSizeBytes);
            constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
            constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> l1_ready{0};
            constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
            constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
            const gm_ptr<float8_e4m3_t> x(kK, reinterpret_cast<uintptr_t>(qr));
            copy_gm_to_l1(a1, x.index(row, 0), rows, kK);
            load_pairs(as1, qr_sf, nd.qr_pitch, row, 0, rows);
            notify<PIPE_MTE1, PIPE_MTE2, 2>(l1_free);
            notify<PIPE_M, PIPE_MTE1, 2>(l0_free);
            const auto prefetch = [&](uint32_t p) __aicore__ {
                const uint32_t slot = p & 1, inner = p % kWindows * kWindow;
                const uint32_t column = head * 128 + p / kWindows * kN;
                wait(l1_free, slot);
                load_weight<kND, kK>(b1[slot], wqb, 4096, column, inner);
                load_pairs(bs1[slot], wqb_sf, nd.wqb_pitch, column, inner / 64, kN);
                notify(l1_ready, slot);
            };
            prefetch(0);
            constexpr uint32_t kPhases = kGroupHeads / kHeadsPerProjection * kWindows;
            for (uint32_t p = 0; p < kPhases; ++p) {
                const uint32_t slot = p & 1, k0 = p % kWindows * kWindow;
                const auto accum = c0[sequence & 1].as_mad_aligned(issued_m, kN);
                if (p + 1 < kPhases)
                    prefetch(p + 1);
                wait(l1_ready, slot);
                for (uint32_t inner = 0; inner < kWindow; inner += kMadK) {
                    const uint32_t k = k0 + inner;
                    // Five MADs per short head: keep alternating L0 slots across the head boundary.
                    const uint32_t l0 = ((kEarlyHead ? p * kWindow + inner : k) / kMadK) & 1;
                    const auto a = a0[l0].as_mad_aligned(issued_m, kMadK);
                    wait(l0_free, l0);
                    copy_l1_to_l0a(a, a1, 0, k);
                    copy_l1_to_l0b(b0[l0], b1[slot], 0, inner);
                    copy_l1_to_l0a_mx(a, as1, 0, k / 64, kMadK);
                    copy_l1_to_l0b_mx(b0[l0], bs1[slot], 0, inner / 64, kMadK);
                    notify(l0_ready, l0);
                    wait(l0_ready, l0);
                    const auto mode =
                        k + kMadK == kK ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
                    mad(accum, a, b0[l0], issued_m, kN, kMadK, mode, k == 0);
                    notify(l0_free, l0);
                }
                notify(l1_free, slot);
                if (k0 + kWindow == kK) {
                    const uint32_t out = sequence & 1;
                    if (sequence >= 2) {
                        wait_intra_block(PIPE_FIX, 0, 2 + out);
                        wait_intra_block(PIPE_FIX, 1, 2 + out);
                    }
                    // FIX waits for both consumers before overwriting a score slot.
                    // Ready flags are 0/1, and the corresponding release flags are 2/3.
                    const ub_ptr<float> score(kMaxRowsPerAiv, kN, out * kScoreSlotBytes);
                    if (rows <= 32)
                        copy_l0c_to_ub(score, accum, rows, kN, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
                    else
                        copy_l0c_to_ub(score, accum, issued_m, kN, asc_dual_dst_mode::DUAL_DST_SPLIT_M);
                    set_intra_block(PIPE_FIX, 0, out);
                    set_intra_block(PIPE_FIX, 1, out);
                    ++sequence;
                }
            }
            wait<PIPE_M, PIPE_MTE1, 2>(l0_free);
            wait<PIPE_MTE1, PIPE_MTE2, 2>(l1_free);
        } else {
            const uint32_t sub = asc_get_sub_block_id(), half = rows <= 32 ? 32 : issued_m / 2;
            const uint32_t valid = rows > sub * half ? min(half, rows - sub * half) : 0;
            const uint64_t first = row + sub * half;
            constexpr uint32_t scale_pitch = aligned(kStoreHeads * 4u, 32u);
            constexpr ub_ptr<float> sine(64, 64, kSinOffset), cosine(64, 64, kCosOffset);
            // Gather all packed Q and scale records of this group before their two GM stores.
            constexpr ub_ptr<uint8_t> packed(kMaxRowsPerAiv, kStoreHeads * 64, kPackedOffset);
            constexpr ub_ptr<uint8_t> scale(kMaxRowsPerAiv, scale_pitch, packed.offset(1));
            static_assert(scale.offset(1) <= UBSizeBytes - 8 * 1024);
            if (valid) {
                load_rope<kND>(sn, cs, nd, first, valid);
            }
            // One row tile can keep its RoPE tables while retiring two independent 16-head bands.
            for (uint32_t band = 0; band < kGroupHeads; band += kStoreHeads) {
                for (uint32_t h = 0; h < kStoreHeads; h += kHeadsPerProjection) {
                    const uint32_t out = sequence & 1;
                    wait_intra_block(PIPE_V, sub, out);
                    if (valid) {
                        auto* scores = reinterpret_cast<__ubuf__ float*>(out * kScoreSlotBytes);
#pragma unroll
                        for (uint32_t i = 0; i < kHeadsPerProjection; ++i) {
                            vf_finish_q<kStoreHeads, kND>(scores + i * 128, sine.ptr(), cosine.ptr(),
                                                     packed.ptr() + (h + i) * 64, scale.ptr() + (h + i) * 4, valid, kN);
                        }
                    }
                    asc_sync_intra_arrive(PIPE_V, 2 + out);
                    ++sequence;
                }
                if (valid) {
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    const uint64_t offset = first * 32 + head + band;
                    copy_ub_to_gm(q + offset * 64, packed, valid, kStoreHeads * 64, 32 * 64);
                    copy_ub_to_gm(qsf + offset * 4, scale, valid, kStoreHeads * 4, 32 * 4);
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
                }
            }
        }
    }
    // Pair slots are 64 KiB. Release them before W reuses the lower UB with 32 KiB slots.
    if DG_IS_AIC {
        const uint32_t owned_slots = min(sequence, 2u);
        for (uint32_t i = sequence - owned_slots; i < sequence; ++i) {
            wait_intra_block(PIPE_FIX, 0, 2 + (i & 1));
            wait_intra_block(PIPE_FIX, 1, 2 + (i & 1));
        }
    }
    sequence = 0;
}

struct StoreFloatWeights {
    using Type = float;
    __aicore__ static inline void store(__ubuf__ float* scores, __gm__ float* w, float scale, uint32_t rows) {
        finish_w(scores, w, scale, rows);
    }
};

template <uint32_t kBlockM, bool kWFirst = false, typename WeightStore = StoreFloatWeights,
          uint32_t kStoreHeads = 16, bool kND = false>
__aicore__ inline void run(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
    __gm__ int16_t* descale_qr, __gm__ int16_t* descale_wqb, __gm__ float* rope_sin, __gm__ float* rope_cos,
    __gm__ uint8_t* q, __gm__ uint8_t* descale_q, __gm__ typename WeightStore::Type* w,
    uint32_t tokens, float softmax_scale, NDInputs nd = {}) {
    static_assert(kBlockM == 64);
    constexpr uint32_t kHeads = 32;
    constexpr uint32_t kQRows = 2 * kBlockM;
    uint32_t sequence = 0;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    // A 128-row W tile halves duplicate weights once all cores can own a full tile.
    const bool wide_w = tokens / kQRows >= get_block_num();
#else
    constexpr bool wide_w = false;
#endif
    const auto run_tile = [&](auto is_q, uint32_t start, uint32_t head, uint32_t rows, bool first_weight) __aicore__ {
        constexpr bool kQ = decltype(is_q)::value;
        const uint32_t slot = sequence & 1;
        if DG_IS_AIC {
            if constexpr (kQ)
                project<kND, true, kQRows>(qr, wqb, descale_qr, descale_wqb, start, head, rows, first_weight,
                                           sequence, nd.qr_pitch, nd.wqb_pitch);
            else if (tokens <= 128)
                project<kND, false, 16, true>(x, ww, nullptr, nullptr, start, 0, rows, true, sequence);
            else if (wide_w)
                project<kND, false, kQRows>(x, ww, nullptr, nullptr, start, 0, rows, true, sequence);
            else
                project<kND, false, kBlockM>(x, ww, nullptr, nullptr, start, 0, rows, true, sequence);
        } else {
            const uint32_t sub = asc_get_sub_block_id();
            wait_intra_block(PIPE_V, sub, slot);
            const uint32_t half = rows <= 32 ? 32 : aligned(rows, 32u) / 2;
            if (sub * half < rows) {
                const uint32_t valid = min(rows - sub * half, half);
                const uint64_t first = start + sub * half;
                auto* scores = reinterpret_cast<__ubuf__ float*>(slot * 64 * 128 * sizeof(float));
                if constexpr (kQ) {
                    const uint64_t token_head = first * kHeads + head;
                    load_rope<kND>(rope_sin, rope_cos, nd, first, valid);
                    finish_q<kND>(scores, q + token_head * 64, descale_q + token_head * 4, valid);
                } else {
                    WeightStore::store(scores, w + first * kHeads, softmax_scale, valid);
                }
            }
            asc_sync_intra_arrive(PIPE_V, 2 + slot);
        }
        ++sequence;
    };
    if constexpr (kWFirst) {
        // Exactly one 128-row W tile per block. Its release flags are
        // consumed by the second Q pair when FIX reuses score slot 0.
        run_tile(std::false_type{}, block_idx * kQRows, 0, kQRows, true);
    }
    // With one token tile, 16 cores each project a distinct pair of Q heads.
    // Other cores compute disjoint W row ranges during the Q projection.
    const bool concurrent = tokens <= kQRows && get_block_num() >= 24;
    if (concurrent) {
        if (block_idx < 16)
            project_q_head_groups<kND, 2>(qr, wqb, descale_qr, descale_wqb, rope_sin, rope_cos, q, descale_q,
                                         tokens, sequence, nd);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    } else if (tokens % (kQRows * get_block_num()) == 0) {
        // Whole waves of row tiles give every core a complete 32-head row tile.
        project_q_head_groups<kND, 32, kStoreHeads>(qr, wqb, descale_qr, descale_wqb, rope_sin, rope_cos, q,
                                                    descale_q, tokens, sequence, nd);
#endif
    } else if (tokens >= 256) {
        project_q_head_groups<kND, 16, kStoreHeads>(qr, wqb, descale_qr, descale_wqb, rope_sin, rope_cos, q,
                                                    descale_q, tokens, sequence, nd);
    } else {
        for (uint32_t head = block_idx; head < kHeads; head += get_block_num())
            for (uint32_t start = 0; start < tokens; start += kQRows)
                run_tile(std::true_type{}, start, head, min(kQRows, tokens - start), start == 0);
    }
    const uint32_t w_rows = tokens <= 128 ? 16u : wide_w ? kQRows : kBlockM;
    const uint32_t w_begin = concurrent ? 16u : 0u;
    if (!kWFirst && block_idx >= w_begin) {
        const uint32_t first = (block_idx - w_begin) * w_rows;
        const uint32_t stride = (get_block_num() - w_begin) * w_rows;
        for (uint32_t start = first; start < tokens; start += stride)
            run_tile(std::false_type{}, start, 0, min(w_rows, tokens - start), true);
    }
    if DG_IS_AIC {
        const uint32_t last_slots = min(sequence, 2u);
        for (uint32_t i = sequence - last_slots; i < sequence; ++i) {
            wait_intra_block(PIPE_FIX, 0, 2 + (i & 1));
            wait_intra_block(PIPE_FIX, 1, 2 + (i & 1));
        }
    }
}

template <uint32_t kBlockM>
__global__ __mix__(1, 2) void indexer_prologue_qw_impl(__gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr,
                                                       __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
                                                       __gm__ int16_t* descale_qr, __gm__ int16_t* descale_wqb,
                                                       __gm__ float* rope_sin, __gm__ float* rope_cos,
                                                       __gm__ uint8_t* q, __gm__ uint8_t* descale_q, __gm__ float* w,
                                                       uint32_t tokens, float softmax_scale) {
    asc_init();
    run<kBlockM>(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, q, descale_q, w,
                 tokens, softmax_scale);
}

template <uint32_t kBlockM>
__global__ __mix__(1, 2) void indexer_prologue_qw_nd_impl(
    __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb, __gm__ bfloat16_t* ww,
    __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf, __gm__ float* cache, __gm__ int32_t* positions,
    __gm__ uint8_t* q, __gm__ uint8_t* sf, __gm__ bfloat16_t* w, uint32_t tokens, float scale,
    uint32_t qr_pitch, uint32_t wqb_pitch, uint32_t cache_rows) {
    asc_init();
    run<kBlockM, false, StoreBFloatWeights, 16, true>(x, qr, wqb, ww, qr_sf, wqb_sf, nullptr, nullptr, q, sf, w,
                                                tokens, scale, {cache, positions, cache_rows, qr_pitch, wqb_pitch});
}

} // namespace deep_gemm::ipqw
