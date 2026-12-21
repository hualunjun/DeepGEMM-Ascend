#pragma once

inline constexpr bool kEarlyWB2Both = true;
inline constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kFirstWeightDone{1};

// Physical slots 0 and 1 hold odd and even steps respectively. Event IDs keep the logical parity.
struct EarlyWB2Layout {
    using Original = QWeightLayout<512>;
    static constexpr uint32_t kHalfN = Original::kHalfN, BLOCK_K = Original::BLOCK_K;
    static constexpr ub_ptr<uint8_t> kRaw{kHalfN, BLOCK_K, Original::kRaw[1].addr};
    static constexpr ub_ptr<uint8_t> kNZ{BLOCK_K / Original::FRAC_K, (kHalfN + 1) * Original::FRAC_K};
    static_assert(kRaw.size_per_stage() == 65536 and kRaw[1].addr == Original::kNZ.addr);
    static_assert(kRaw.addr >= TransformLayout<true>::kEnd and kRaw.addr >= TransformLayout<false>::kEnd);
    static_assert(kNZ.offset(1) <= kRaw.addr and kRaw.offset(2) <= UBSizeBytes);
};

template <asc_load_l2_cache_mode kL2CtrlB>
__aicore__ inline void prefetch_early_wb2(__gm__ float8_e4m3_t* weights, uint32_t core_idx, uint32_t subblock_idx) {
    using Layout = EarlyWB2Layout;
    constexpr uint32_t kHalfN = Layout::kHalfN, BLOCK_K = Layout::BLOCK_K;
    const uint32_t n_idx = (2 * core_idx + subblock_idx) * kHalfN;
    wait<PIPE_MTE3, PIPE_MTE2>(kFirstWeightDone);
    copy_gm_to_ub(Layout::kRaw[1], reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * kQLoraDim + 2 * BLOCK_K,
                  kHalfN, BLOCK_K, kQLoraDim, BLOCK_K, kL2CtrlB);
    notify<PIPE_MTE2, PIPE_V>(kRawFull, 0);
}

template <uint32_t SHAPE_N, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumL1Stages, asc_load_l2_cache_mode kL2CtrlB>
__aicore__ inline void stage_q_weight_early_wb2(__gm__ float8_e4m3_t* weights) {
    using Layout = QWeightLayout<BLOCK_N>;
    constexpr uint32_t BLOCK_K = Layout::BLOCK_K, FRAC_K = Layout::FRAC_K;
    constexpr uint32_t kHalfN = Layout::kHalfN, kNumKBlocks = kQLoraDim / BLOCK_K;
    constexpr uint32_t kNumRawStages = Layout::kNumRawStages, kNumNZStages = Layout::kNumNZStages;
    constexpr uint32_t kNumNWaves = ceil_div(SHAPE_N, kNumAICores * BLOCK_N);
    constexpr uint32_t kTailHalfN = SHAPE_N % (kNumAICores * BLOCK_N) / (2 * kNumAICores);
    constexpr bool kHasTailWave = kTailHalfN != 0;
    static_assert(BLOCK_M == 96 and BLOCK_N == 512 and BLOCK_K == 256 and kNumKBlocks == 5);
    static_assert(kNumL1Stages == 2 and kNumRawStages == 2 and kNumNZStages == 1);
    constexpr auto ub_raw = EarlyWB2Layout::kRaw, ub_nz = EarlyWB2Layout::kNZ;
    constexpr l1_ptr<uint8_t> l1(BLOCK_N, BLOCK_K, BLOCK_M * kQLoraDim);
    const uint32_t core_idx = block_idx, subblock_idx = asc_get_sub_block_id();
    constexpr uint32_t num_blocks = kNumNWaves * kNumKBlocks;

    const auto get_half_n = [&](uint32_t step_idx) __aicore__ {
        return kHasTailWave and step_idx >= (kNumNWaves - 1) * kNumKBlocks ? kTailHalfN : kHalfN;
    };
    const auto load = [&](uint32_t step_idx) __aicore__ {
        const uint32_t raw_stage_idx = step_idx % kNumRawStages, half_n = get_half_n(step_idx);
        const uint32_t wave_idx = step_idx / kNumKBlocks;
        const uint32_t n_idx = wave_idx * kNumAICores * BLOCK_N + (2 * core_idx + subblock_idx) * half_n;
        copy_gm_to_ub(ub_raw[raw_stage_idx ^ 1], reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * kQLoraDim + step_idx % kNumKBlocks * BLOCK_K,
                      half_n, BLOCK_K, kQLoraDim, BLOCK_K, kL2CtrlB);
        notify<PIPE_MTE2, PIPE_V>(kRawFull, raw_stage_idx);
    };

    // Both high slots are already full. The first NZ write must follow the last transform store.
    notify<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);

    // Repack weights and refill raw slots independently of L1 credits
    for (uint32_t step_idx = 1; step_idx < num_blocks; ++ step_idx) {
        const uint32_t raw_stage_idx = step_idx % kNumRawStages, half_n = get_half_n(step_idx);
        const uint32_t nz_stage_idx = step_idx % kNumNZStages, l1_stage_idx = step_idx % kNumL1Stages;
        wait<PIPE_MTE2, PIPE_V>(kRawFull, raw_stage_idx);
        wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
        if (not kHasTailWave or half_n == kHalfN)
            vf_nd_to_nz<kHalfN, BLOCK_K>(ub_raw[raw_stage_idx ^ 1].ptr(), ub_nz[nz_stage_idx].ptr());
        else
            vf_nd_to_nz<kTailHalfN, BLOCK_K>(ub_raw[raw_stage_idx ^ 1].ptr(), ub_nz[nz_stage_idx].ptr());
        notify<PIPE_V, PIPE_MTE2>(kRawEmpty, raw_stage_idx);
        notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
        if (step_idx + kNumRawStages < num_blocks) {
            wait<PIPE_V, PIPE_MTE2>(kRawEmpty, raw_stage_idx);
            load(step_idx + kNumRawStages);
        }
        wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
        wait_intra_block(PIPE_MTE3, subblock_idx, kWeightFreeEventBase + l1_stage_idx);
        asc_copy_ub2l1(l1[l1_stage_idx].ptr() + subblock_idx * half_n * FRAC_K, ub_nz[nz_stage_idx].ptr(), BLOCK_K / FRAC_K,
                       half_n, 1, BLOCK_N - half_n);
        set_intra_block(PIPE_MTE3, subblock_idx, kWeightReadyEventBase + l1_stage_idx);
        notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
    }

    // Drain UB rings and returned L1 credits
    wait<PIPE_V, PIPE_MTE2, kNumRawStages>(kRawEmpty);
    wait<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);
    wait_intra_blocks<PIPE_MTE3, kNumL1Stages, kWeightFreeEventBase>(subblock_idx);
    set_intra_block(PIPE_MTE3, subblock_idx, kWeightDrainEvent);
}
