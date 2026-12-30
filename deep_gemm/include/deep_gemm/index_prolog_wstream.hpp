#pragma once

#include <deep_gemm/indexer_prologue_qw.hpp>

namespace deep_gemm::index_prolog {

template <bool NZ, uint32_t Rows>
__aicore__ inline void project_kwq_stream(__gm__ bfloat16_t* latent, __gm__ bfloat16_t* wk,
                                          __gm__ bfloat16_t* x, __gm__ bfloat16_t* ww,
                                          __gm__ float8_e4m3_t* qr, __gm__ float8_e4m3_t* wqb,
                                          __gm__ int16_t* qr_sf, __gm__ int16_t* wqb_sf,
                                          uint32_t s, uint32_t rank, uint64_t x_stride, uint64_t w_stride) {
    constexpr uint32_t m = 128, n = 32, k = 5120, window = 512, mad_k = 128;
    constexpr uint32_t stages = 3, stride = 32 * 1024;
    static_assert(Rows == 64 || Rows == 128);
    constexpr l1_ptr<bfloat16_t> k_a1(Rows, window), k_b1(m, window, 128 * 1024);
    constexpr l0a_ptr<bfloat16_t> k_a0(Rows, mad_k);
    constexpr l0b_ptr<bfloat16_t> k_b0(m, mad_k);
    constexpr l0c_ptr<float> k_c0(Rows, m);
    constexpr l1_ptr<bfloat16_t> a1(m, window), b1(n, window, a1.offset(1));
    constexpr uint32_t slot_bytes = b1.offset(1);
    constexpr l0a_ptr<bfloat16_t> a0(m, mad_k);
    constexpr l0b_ptr<bfloat16_t> b0(n, mad_k);
    constexpr l0c_ptr<float> c0(m, n, 64 * 1024);
    static_assert(k_a1.offset(1) <= k_b1.addr && k_b1.offset(1) <= 2 * slot_bytes);
    static_assert(k_a0.offset(2) <= L0ASizeBytes && k_b0.offset(2) <= L0BSizeBytes);
    static_assert(k_c0.offset(1) <= c0.addr);
    static_assert(stages * slot_bytes == 480 * 1024);
    static_assert(a0.offset(2) <= L0ASizeBytes && b0.offset(2) <= L0BSizeBytes);
    static_assert(c0.offset(1) <= L0CSizeBytes && k % window == 0 && window % mad_k == 0);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> l1_ready{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> w_ready{2};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> q_ready{3};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> k_free{2};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_FIX, PIPE_M> c_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    const uint32_t row = rank * m, k_row = rank * Rows;
    const gm_ptr<bfloat16_t> input(k, reinterpret_cast<uintptr_t>(x));
    const auto w_offset = [](uint32_t slot) __aicore__ {
        return (slot == 0 ? 2 : slot - 1) * slot_bytes;
    };
    const auto load = [&](uint32_t p, uint32_t slot) __aicore__ {
        copy_gm_to_l1(a1.offset_bytes(w_offset(slot)), input.index(row, p * window), m, window,
                      asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        ipqw::load_weight<false, k>(b1.offset_bytes(w_offset(slot)), ww, n, 0, p * window);
    };

    // Rows64 exchanges one Q slot for a wider W continuation and a shorter prefix.
    constexpr uint32_t q_slots = Rows == 64 ? 3 : 4, prefix = Rows == 64 ? 1 : 4;
    constexpr uint32_t w_chunk = Rows == 64 ? 384 : 256;
    constexpr uint32_t q_n = 256, q_k = 1280, chunk = 256, pairs = 16, chunks = q_k / chunk;
    constexpr uint32_t head_n = q_n / 2, full_pairs = pairs - 2, first_head = 2 * full_pairs;
    constexpr uint32_t first_single = full_pairs * chunks, q_windows = first_single + 4 * 3;
    static_assert(first_single == 70 && q_windows == 82 && 2 * window + chunk == q_k);
    constexpr l1_ptr<float8_e4m3_t> qa1(m, q_k), qb1(q_n, chunk, qa1.offset(1));
    constexpr l1_ptr<bfloat16_t> tail_a(m, w_chunk, qb1.offset(q_slots)), tail_b(n, w_chunk, tail_a.offset(1));
    // AS can arrive before the first W window has retired from [320,480) KiB.
    constexpr l1_ptr<int16_t> qas1(m, q_k / 64, 496 * 1024), qbs1(q_n, chunk / 64, qas1.offset(1));
    static_assert(qa1.offset(1) == slot_bytes && qb1.offset(2) <= 2 * slot_bytes);
    static_assert(tail_a.addr == (Rows == 64 ? 352 : 416) * 1024 && tail_b.addr == (Rows == 64 ? 448 : 480) * 1024);
    static_assert(tail_b.offset(1) == (Rows == 64 ? 472 : 496) * 1024 && qas1.addr >= stages * slot_bytes);
    // Rows64 can load the even pair before p0 retires. The odd pair arrives after p0.
    constexpr l1_ptr<int16_t> bs_odd(q_n, q_k / 64, 472 * 1024), bs_even(q_n, q_k / 64, bs_odd.offset(1));
    static_assert(Rows != 64 || tail_b.offset(1) == bs_odd.addr);
    static_assert(bs_even.addr == 482 * 1024 && bs_even.addr >= stages * slot_bytes && bs_even.offset(1) <= qas1.addr);
    // Rows128 refills tail slots 2,3 before 0,1. Retire the high segment first.
    constexpr l1_ptr<int16_t> bs_first(q_n, window / 64, qbs1.offset(2)), bs_next(q_n, window / 64, qbs1.addr);
    constexpr l1_ptr<int16_t> bs_last(q_n, chunk / 64, qbs1.offset(4));
    static_assert(bs_next.addr == 501 * 1024 && bs_next.offset(1) == bs_first.addr && bs_first.addr == 505 * 1024);
    static_assert(bs_first.offset(1) == bs_last.addr && bs_last.addr == 509 * 1024 && bs_last.offset(1) <= L1SizeBytes);
    static_assert(prefix * window + 12 * w_chunk == k && chunks == 5);
    const auto pair_bs = [&](uint32_t pair, uint32_t u) __aicore__ {
        if constexpr (Rows == 64)
            return (pair & 1) ? bs_odd : bs_even;
        else
            return u < 2 ? bs_first : u < 4 ? bs_next : bs_last;
    };
    const gm_ptr<float8_e4m3_t> q_input(q_k, reinterpret_cast<uintptr_t>(qr));
    const gm_ptr<int16_t> xs(q_k / 64, reinterpret_cast<uintptr_t>(qr_sf));
    const gm_ptr<int16_t> ws(q_k / 64, reinterpret_cast<uintptr_t>(wqb_sf));
    const auto load_q = [&](uint32_t j) __aicore__ {
        const uint32_t h = j % q_slots;
        // Select by the window being loaded, including refills issued before the single-head loop.
        if (j < first_single) {
            const uint32_t pair = j / chunks, u = j % chunks;
            const uint32_t column = pair * q_n, inner = u * chunk;
            ipqw::load_weight<false, q_k>(qb1[h], wqb, 4096, column, inner);
            if (Rows == 64 ? u == 0 : (u & 1) == 0) {
                const auto bs = pair_bs(pair, u);
                copy_gm_to_l1_mx(bs, ws.index(column, inner / 64), q_n, bs.shape_k);
            }
        } else {
            const uint32_t tail = j - first_single, u = tail % 3, column = (first_head + tail / 3) * head_n;
            const uint32_t width = u == 2 ? chunk : window;
            const l1_ptr<float8_e4m3_t> b(head_n, width, qb1.offset(h));
            ipqw::load_weight<false, q_k>(b, wqb, 4096, column, u * window);
            if constexpr (Rows == 64) {
                if (tail % 6 == 0)
                    copy_gm_to_l1_mx(pair_bs(column / q_n, 0), ws.index(column, 0), q_n, q_k / 64);
            } else {
                const l1_ptr<int16_t> bs(head_n, width / 64, qbs1.offset(h));
                copy_gm_to_l1_mx(bs, ws.index(column, u * (window / 64)), head_n, width / 64);
            }
        }
        notify(q_ready, h);
    };
    const auto load_tail = [&](uint32_t i) __aicore__ {
        const uint32_t col = prefix * window + i * w_chunk;
        copy_gm_to_l1(tail_a, input.index(row, col), m, w_chunk, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        ipqw::load_weight<false, k>(tail_b, ww, n, 0, col);
        notify(l1_ready, 7);
    };

    asc_set_mmad_direction_m();
    if (k_row < s) {
        const gm_ptr<bfloat16_t> input_k(x_stride, reinterpret_cast<uintptr_t>(latent));
        copy_gm_to_l1(k_a1, input_k.index(k_row, 0), min(Rows, s - k_row), window);
        notify(l1_ready, 0);
        if constexpr (NZ) {
            const l1_ptr<uint8_t> bytes(m, window * 2, k_b1.addr);
            const gm_ptr<uint8_t> src(m * 32, reinterpret_cast<uintptr_t>(wk));
            copy_gm_to_l1<true>(bytes, src, m, window * 2, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 1, m);
        } else {
            const gm_ptr<bfloat16_t> weights(w_stride, reinterpret_cast<uintptr_t>(wk));
            copy_gm_to_l1(k_b1, weights.index(0, 0), m, window);
        }
        notify(w_ready, 0);
    }
    // The first W window starts at 320 KiB, clear of both K operands.
    load(0, 0);
    notify(l1_ready, 6);
    if (k_row < s) {
        notify<PIPE_M, PIPE_MTE1, 2>(k_free);
        wait(l1_ready, 0);
        wait(w_ready, 0);
        for (uint32_t col = 0; col < window; col += mad_k) {
            const uint32_t phase = (col / mad_k) & 1;
            wait(k_free, phase);
            copy_l1_to_l0a(k_a0[phase], k_a1, 0, col);
            copy_l1_to_l0b(k_b0[phase], k_b1, 0, col);
            notify(l0_ready, phase);
            wait(l0_ready, phase);
            mad(k_c0, k_a0[phase], k_b0[phase], Rows, m, mad_k,
                col + mad_k == window ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, col == 0);
            notify(k_free, phase);
        }
        notify(l1_free, 5);
        wait(l1_free, 5);
    }
    if constexpr (Rows == 64) {
        copy_gm_to_l1(qa1, q_input.index(row, 0), m, q_k);
        copy_gm_to_l1_mx(qas1, xs.index(row, 0), m, q_k / 64);
        load_q(0);
        load_q(1);
    } else {
        for (uint32_t p = 1; p < stages; ++p) {
            load(p, p);
            notify(l1_ready, p);
        }
    }
    if (k_row < s) {
        // W reuses both K operand banks. Retire both K phases first.
        wait<PIPE_M, PIPE_MTE1, 2>(k_free);
        constexpr ub_ptr<bfloat16_t> projected(Rows / 2, m, 128 * 1024);
        copy_l0c_to_ub(projected, k_c0, Rows / 2, m, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
        set_intra_block(PIPE_FIX, 0, 4);
        copy_l0c_to_ub(projected, k_c0.offset_nz_m(Rows / 2), Rows / 2, m,
                       asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
        set_intra_block(PIPE_FIX, 1, 4);
    }
    // Both operand banks use a 32 KiB physical stride even for the smaller W weights and Q input.
    constexpr l0a_ptr<float8_e4m3_t> qa0(m, mad_k);
    constexpr l0b_ptr<float8_e4m3_t> qb0(head_n, mad_k);
    constexpr l0c_ptr<float> qc0(m, q_n), pair_c(m, head_n);
    constexpr ub_ptr<float> q_scores(m / 2, q_n), scores(m / 2, n, 232 * 1024);
    static_assert(a0.offset(1) == stride && b0.offset(1) <= stride && 2 * stride <= L0ASizeBytes);
    static_assert(qa0.offset(1) <= stride && qb0.offset(2) == stride && qb0.offset(4) <= L0BSizeBytes);
    static_assert(qb0.offset(1) == 16 * 1024 && pair_c.offset(1) == 64 * 1024 && pair_c.offset(4) == qc0.offset(2));
    static_assert(2 * head_n == q_n && head_n * sizeof(float) == 512);
    static_assert(c0.offset(1) <= qc0.offset(1) && qc0.offset(2) <= L0CSizeBytes);
    static_assert(q_scores.offset(2) == 128 * 1024 && scores.offset(1) <= UBSizeBytes - 8 * 1024);
    notify<PIPE_M, PIPE_MTE1, 2>(l0_free);
    const auto accum = c0.as_mad_aligned(m, n);
    const auto w_step = [&](l1_ptr<bfloat16_t> left, l1_ptr<bfloat16_t> right, uint32_t inner,
                            bool init, bool last, uint32_t flip) __aicore__ {
        const uint32_t phase = ((inner / mad_k) & 1) ^ flip;
        const auto a = a0[phase].as_mad_aligned(m, mad_k);
        const auto b = b0.offset_bytes(phase * stride);
        wait(l0_free, phase);
        copy_l1_to_l0a(a, left, 0, inner);
        copy_l1_to_l0b(b, right, 0, inner);
        notify(l0_ready, phase);
        wait(l0_ready, phase);
        mad(accum, a, b, m, n, mad_k, last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
            init);
        notify(l0_free, phase);
    };
    for (uint32_t p = 0; p < prefix; ++p) {
        const uint32_t slot = p % stages;
        wait(l1_ready, p == 0 ? 6u : slot);
#pragma unroll
        for (uint32_t inner = 0; inner < window; inner += mad_k)
            w_step(a1.offset_bytes(w_offset(slot)), b1.offset_bytes(w_offset(slot)), inner, p == 0 && inner == 0,
                   false, 0);
        // Keep the prefix returns distinct from rolling Q slots 0..3 and the W tail slot 4.
        const uint32_t done = slot == 2 ? 5u : 6u + slot;
        notify(l1_free, done);
        wait(l1_free, done);
        if constexpr (Rows == 64) {
            // Both the last Q weight slot and the W continuation overlap the prefix.
            load_q(2);
            load_tail(0);
        } else if (p == 0) {
            load(3, 0);
            notify(l1_ready, 0);
        } else if (p == 1) {
            copy_gm_to_l1(qa1, q_input.index(row, 0), m, q_k);
            copy_gm_to_l1_mx(qas1, xs.index(row, 0), m, q_k / 64);
        } else if (p == 2) {
            load_q(0);
            load_q(1);
        } else {
            load_q(2);
            load_q(3);
            load_tail(0);
        }
    }

    for (uint32_t i = 0; i < full_pairs; ++i) {
        const uint32_t out = (i + 1) & 1;
        // Keep Q high while W occupies [64,80) KiB of L0C. UB slots alternate throughout.
        const uint32_t g = i < 12 ? 1u : out;
        const auto q_left = pair_c[2 * g].as_mad_aligned(m, head_n);
        const auto q_right = pair_c[2 * g + 1].as_mad_aligned(m, head_n);
        // Each K384 continuation consumes three phases. After twelve the initial parity is restored.
        const uint32_t flip = Rows == 64 && i < 12 ? i & 1 : 0u;
        for (uint32_t u = 0; u < chunks; ++u) {
            const uint32_t j = i * chunks + u, h = j % q_slots;
            wait(q_ready, h);
#pragma unroll
            for (uint32_t step = 0; step < 2; ++step) {
                const uint32_t inner = step * mad_k, col = u * chunk + inner, phase = step ^ flip;
                const auto a = qa0.offset_bytes(phase * stride).as_mad_aligned(m, mad_k);
                // Both heads share this A slice. Load the two B tiles in their own L0B layouts.
                const auto left = qb0[2 * phase], right = qb0[2 * phase + 1];
                const auto bs = pair_bs(i, u);
                const uint32_t bs_col = (Rows == 64 ? col : col % window) / 64;
                wait(l0_free, phase);
                copy_l1_to_l0a(a, qa1, 0, col);
                copy_l1_to_l0b(left, qb1[h], 0, inner);
                copy_l1_to_l0b(right, qb1[h], head_n, inner);
                copy_l1_to_l0a_mx(a, qas1, 0, col / 64, mad_k);
                copy_l1_to_l0b_mx(left, bs, 0, bs_col, mad_k);
                copy_l1_to_l0b_mx(right, bs, head_n, bs_col, mad_k);
                notify(l0_ready, phase);
                wait(l0_ready, phase);
                if (col == 0 && i != 0)
                    wait(c_free, i >= 13 ? (i & 1) : 0u);
                const auto mode = col + mad_k == q_k ? asc_unit_flag_mode::ENABLE_UPDATE
                                                      : asc_unit_flag_mode::ENABLE_KEEP;
                mad(q_left, a, left, m, head_n, mad_k, mode, col == 0);
                mad(q_right, a, right, m, head_n, mad_k, mode, col == 0);
                notify(l0_free, phase);
            }
            notify(l1_free, h);
            if (j + q_slots < q_windows) {
                wait(l1_free, h);
                load_q(j + q_slots);
            }
        }
        if (i >= 2) {
            wait_intra_block(PIPE_FIX, 0, 2 + out);
            wait_intra_block(PIPE_FIX, 1, 2 + out);
        }
        // Publish the pair only after both 128-column halves of each UB row are complete.
        const ub_ptr<float> right_scores(m / 2, q_n, q_scores.offset(out) + head_n * sizeof(float));
        copy_l0c_to_ub(q_scores[out], q_left, m, head_n, asc_dual_dst_mode::DUAL_DST_SPLIT_M);
        copy_l0c_to_ub(right_scores, q_right, m, head_n, asc_dual_dst_mode::DUAL_DST_SPLIT_M);
        set_intra_block(PIPE_FIX, 0, out);
        set_intra_block(PIPE_FIX, 1, out);
        notify(c_free, i == 13 ? 1u : 0u);

        if (i < 12) {
            wait(l1_ready, 7);
            w_step(tail_a, tail_b, 0, false, false, flip);
            if constexpr (Rows == 64) {
                w_step(tail_a, tail_b, mad_k, false, false, flip);
                w_step(tail_a, tail_b, 2 * mad_k, false, i == 11, flip);
            } else {
                w_step(tail_a, tail_b, mad_k, false, i == 11, flip);
            }
            notify(l1_free, 4);
            wait(l1_free, 4);
            if (i < 11) {
                load_tail(i + 1);
            } else {
                copy_l0c_to_ub(scores, accum, m, n, asc_dual_dst_mode::DUAL_DST_SPLIT_M);
                set_intra_block(PIPE_FIX, 0, 5);
                set_intra_block(PIPE_FIX, 1, 5);
                notify(c_free, 1);
            }
        }
    }
    // Each of the two remaining pairs owns one L0C slot and one UB slot.
    // Publish its first head as soon as its ten MADs have completed.
    constexpr l0c_ptr<float> head_c(m, head_n);
    constexpr ub_ptr<float> head_scores(m / 2, head_n);
    static_assert(head_c.offset(4) == qc0.offset(2) && head_scores.offset(4) == q_scores.offset(2));
    for (uint32_t head = first_head; head < 2 * pairs; ++head) {
        const uint32_t i = head / 2, out = (i + 1) & 1, part = head & 1;
        const uint32_t dst = 2 * out + part;
        const auto head_accum = head_c[dst].as_mad_aligned(m, head_n);
        for (uint32_t u = 0; u < 3; ++u) {
            const uint32_t j = first_single + (head - first_head) * 3 + u, h = j % q_slots;
            const uint32_t width = u == 2 ? chunk : window;
            const l1_ptr<float8_e4m3_t> b1_head(head_n, width, qb1.offset(h));
            const auto bs_head = Rows == 64 ? pair_bs(i, 0) : l1_ptr<int16_t>(head_n, width / 64, qbs1.offset(h));
            wait(q_ready, h);
            for (uint32_t inner = 0; inner < width; inner += mad_k) {
                const uint32_t phase = (inner / mad_k) & 1, col = u * window + inner;
                const auto a = qa0.offset_bytes(phase * stride).as_mad_aligned(m, mad_k);
                const l0b_ptr<float8_e4m3_t> b(head_n, mad_k, phase * stride);
                wait(l0_free, phase);
                copy_l1_to_l0a(a, qa1, 0, col);
                copy_l1_to_l0b(b, b1_head, 0, inner);
                copy_l1_to_l0a_mx(a, qas1, 0, col / 64, mad_k);
                copy_l1_to_l0b_mx(b, bs_head, Rows == 64 ? part * head_n : 0, (Rows == 64 ? col : inner) / 64, mad_k);
                notify(l0_ready, phase);
                wait(l0_ready, phase);
                if (part == 0 && col == 0)
                    wait(c_free, i - full_pairs);
                const auto mode = col + mad_k == q_k ? asc_unit_flag_mode::ENABLE_UPDATE
                                                      : asc_unit_flag_mode::ENABLE_KEEP;
                mad(head_accum, a, b, m, head_n, mad_k, mode, col == 0);
                notify(l0_free, phase);
            }
            notify(l1_free, h);
            if (j + q_slots < q_windows) {
                wait(l1_free, h);
                load_q(j + q_slots);
            }
        }
        if (part == 0) {
            wait_intra_block(PIPE_FIX, 0, 2 + out);
            wait_intra_block(PIPE_FIX, 1, 2 + out);
        }
        copy_l0c_to_ub(head_scores[dst], head_accum, m, head_n, asc_dual_dst_mode::DUAL_DST_SPLIT_M);
        const uint32_t ready = part == 0 ? 6 + out : out;
        set_intra_block(PIPE_FIX, 0, ready);
        set_intra_block(PIPE_FIX, 1, ready);
    }
    wait<PIPE_M, PIPE_MTE1, 2>(l0_free);
    wait<PIPE_MTE1, PIPE_MTE2, q_slots>(l1_free);
    for (uint32_t i = pairs - 2; i < pairs; ++i) {
        wait_intra_block(PIPE_FIX, 0, 2 + ((i + 1) & 1));
        wait_intra_block(PIPE_FIX, 1, 2 + ((i + 1) & 1));
    }
}

} // namespace deep_gemm::index_prolog
