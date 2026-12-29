#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/prefill_index/simd/index_prolog_k.hpp>

namespace deep_gemm::index_k {

template <uint32_t H, bool NZ>
__aicore__ inline void project(__gm__ bfloat16_t* x, __gm__ bfloat16_t* wk, __gm__ bfloat16_t* projected,
                               uint32_t row, uint32_t live, uint64_t x_stride, uint64_t w_stride) {
    constexpr uint32_t m = 16, n = 128, k = H % 128 == 0 ? 128 : H % 64 == 0 ? 64 : H % 32 == 0 ? 32 : 16;
    constexpr l1_ptr<bfloat16_t> a1(m, k), b1(n, k, a1.offset(2));
    constexpr l0a_ptr<bfloat16_t> a0(m, k);
    constexpr l0b_ptr<bfloat16_t> b0(n, k);
    constexpr l0c_ptr<float> c0(m, n);
    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> l1_ready{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    const gm_ptr<bfloat16_t> a(x_stride, reinterpret_cast<uintptr_t>(x));
    const gm_ptr<bfloat16_t> b(w_stride, reinterpret_cast<uintptr_t>(wk));
    notify<PIPE_MTE1, PIPE_MTE2, 2>(l1_free);
    notify<PIPE_M, PIPE_MTE1, 2>(l0_free);
    for (uint32_t col = 0; col < H; col += k) {
        const uint32_t stage = (col / k) % 2;
        wait(l1_free, stage);
        copy_gm_to_l1(a1[stage], a.index(row, col), live, k);
        if constexpr (NZ) {
            // Physical BF16 NZ is [H/16,128/16,16,16], contiguous through the full N tile.
            const l1_ptr<uint8_t> bytes(n, k * 2, b1[stage].addr);
            const gm_ptr<uint8_t> src(n * 32, reinterpret_cast<uintptr_t>(wk + uint64_t(col) * n));
            copy_gm_to_l1<true>(bytes, src, n, k * 2, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 1, n);
        } else {
            copy_gm_to_l1(b1[stage], b.index(0, col), n, k);
        }
        notify(l1_ready, stage);
        wait(l1_ready, stage);
        wait(l0_free, stage);
        copy_l1_to_l0a(a0[stage], a1[stage], 0, 0);
        copy_l1_to_l0b(b0[stage], b1[stage], 0, 0);
        notify(l1_free, stage);
        notify(l0_ready, stage);
        wait(l0_ready, stage);
        mad(c0, a0[stage], b0[stage], m, n, k,
            col + k == H ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, col == 0);
        notify(l0_free, stage);
    }
    wait<PIPE_M, PIPE_MTE1, 2>(l0_free);
    wait<PIPE_MTE1, PIPE_MTE2, 2>(l1_free);
    copy_l0c_to_gm(projected + uint64_t(row) * n, c0, live, n, n);
}

// Two ready flags and two release flags connect each Cube with its own Vector subcores.
// As in indexer_prologue_qw, FIX publishes BF16 to UB while the next tile is in flight.
template <bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, bool Fused>
__aicore__ inline void project_and_store(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* wk, __gm__ bfloat16_t* gamma,
    __gm__ std::conditional_t<Pos64, int64_t, int32_t>* positions, __gm__ float* cos_sin,
    __gm__ int32_t* slots, __gm__ uint8_t* cache, uint32_t tokens, uint32_t page_size,
    uint64_t pages, uint64_t page_stride, uint64_t x_stride, uint64_t w_stride, uint64_t trig_stride,
    float eps_hi, float eps_lo, uint32_t rank, uint32_t blocks) {
    constexpr uint32_t m = aligned(Rows, 16u), n = 128, h = 512, k = 128;
    constexpr uint32_t half = Rows >= 32 ? Rows / 2 : Rows;
    // In full-wave prefill, W and Q may publish low-UB scores while the
    // vector subcores are still consuming their single upper-UB K tile.
    constexpr bool ahead = Rows == 64 || Rows == 128;
    constexpr uint32_t ready_base = ahead ? 4 : 0;
    constexpr ub_ptr<bfloat16_t> projected(half, n, ahead ? 128 * 1024 : 0);
    const uint32_t step = blocks * Rows;
    if DG_IS_AIC {
        constexpr l1_ptr<bfloat16_t> a1(m, h), b1(n, h, a1.offset(2));
        constexpr l0a_ptr<bfloat16_t> a0(m, k);
        constexpr l0b_ptr<bfloat16_t> b0(n, k);
        constexpr l0c_ptr<float> c0(m, n);
        static_assert(b1.offset(1) <= L1SizeBytes && a0.offset(2) <= L0ASizeBytes &&
                      b0.offset(2) <= L0BSizeBytes && c0.offset(2) <= L0CSizeBytes);
        constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> a_free{0};
        constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> a_ready{0};
        constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
        constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
        asc_set_mmad_direction_n();
        const gm_ptr<bfloat16_t> input(x_stride, reinterpret_cast<uintptr_t>(x));
        notify<PIPE_MTE1, PIPE_MTE2, 2>(a_free);
        notify<PIPE_M, PIPE_MTE1, 2>(l0_free);
        uint32_t sequence = 0;
        for (uint32_t row = rank * Rows; row < tokens; row += step, ++sequence) {
            const uint32_t slot = sequence & 1, live = min(Rows, tokens - row);
            wait(a_free, slot);
            copy_gm_to_l1(a1[slot], input.index(row, 0), live, h);
            notify(a_ready, slot);
            // Publish each K slice separately, so MTE1 and MAD can start while the
            // remaining projection weights are still being copied into this Cube's L1.
            constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> w_ready{2};
            if (sequence == 0) {
                for (uint32_t col = 0; col < h; col += k) {
                    const l1_ptr<bfloat16_t> slice(n, k, b1.addr + col * n * sizeof(bfloat16_t));
                    if constexpr (NZ) {
                        const l1_ptr<uint8_t> bytes(n, k * 2, slice.addr);
                        const gm_ptr<uint8_t> src(n * 32, reinterpret_cast<uintptr_t>(wk + col * n));
                        copy_gm_to_l1<true>(bytes, src, n, k * 2, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 1, n);
                    } else {
                        const gm_ptr<bfloat16_t> weights(w_stride, reinterpret_cast<uintptr_t>(wk));
                        copy_gm_to_l1(slice, weights.index(0, col), n, k);
                    }
                    notify(w_ready, col / k);
                }
            }
            wait(a_ready, slot);
            for (uint32_t col = 0; col < h; col += k) {
                if (sequence == 0)
                    wait(w_ready, col / k);
                const uint32_t phase = col / k % 2;
                wait(l0_free, phase);
                copy_l1_to_l0a(a0[phase], a1[slot], 0, col);
                copy_l1_to_l0b(b0[phase], b1, 0, col);
                notify(l0_ready, phase);
                wait(l0_ready, phase);
                mad(c0[slot], a0[phase], b0[phase], m, n, k,
                    col + k == h ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, col == 0);
                notify(l0_free, phase);
            }
            notify(a_free, slot);
            if (sequence >= 2) {
                wait_intra_block(PIPE_FIX, Rows < 32 ? slot : 0, 2 + slot);
                if constexpr (Rows >= 32)
                    wait_intra_block(PIPE_FIX, 1, 2 + slot);
            }
            // Export both complete halves before W reuses L0C, including
            // padding on the final K tile. Each BF16 cast has one destination.
            const uint32_t transfer = ahead ? m : live;
            copy_l0c_to_ub(projected[slot], c0[slot], min(half, transfer), n, asc_dual_dst_mode::DUAL_DST_DISABLE,
                           Rows < 32 ? slot : 0);
            set_intra_block(PIPE_FIX, Rows < 32 ? slot : 0, ready_base + slot);
            if constexpr (Rows >= 32) {
                if (transfer > half)
                    copy_l0c_to_ub(projected[slot], c0[slot].offset_nz_m(half), transfer - half, n,
                                   asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                set_intra_block(PIPE_FIX, 1, ready_base + slot);
            }
        }
        wait<PIPE_M, PIPE_MTE1, 2>(l0_free);
        wait<PIPE_MTE1, PIPE_MTE2, 2>(a_free);
    } else {
        const uint32_t sub = asc_get_sub_block_id();
        // On Decode, alternate whole tiles between the two AIVs. Both can prepare
        // metadata before FIX signals that their own projection is ready.
        if (Rows < 32 && rank * Rows + sub * step >= tokens)
            return;
        using Pos = std::conditional_t<Pos64, int64_t, int32_t>;
        constexpr ub_ptr<bfloat16_t> weight(1, n, projected.offset(ahead ? 1 : 2));
        constexpr ub_ptr<float> table(half, Dr, weight.offset(1));
        constexpr ub_ptr<uint8_t> data(half, 64, table.offset(1)), scales(half, 32, data.offset(1));
        constexpr ub_ptr<Pos> pos(1, aligned(half, 8u), scales.offset(1));
        constexpr ub_ptr<int32_t> local(1, aligned(half, 8u), pos.offset(1));
        constexpr ub_ptr<int32_t> suffix(1, Rows < 32 ? 256 : ahead ? 4096 : 8192, local.offset(1));
        constexpr ub_ptr<uint32_t> seen(1, Rows < 32 ? 8 : 8192, suffix.offset(1));
        constexpr ub_ptr<uint32_t> collision(1, 8, seen.offset(1));
        constexpr ub_ptr<uint32_t> packed_scale(1, 8, collision.offset(1));
        static_assert(packed_scale.offset(1) <= UBSizeBytes - 8 * 1024);
        const uint64_t limit = pages * page_size;
        const uint32_t max_slot = limit < 0x80000000ull ? uint32_t(limit) : 0x80000000u;
        asc_copy_gm2ub_align(weight.ptr(), gamma, n * sizeof(bfloat16_t));
        uint32_t sequence = 0;
        for (uint32_t row = rank * Rows; row < tokens; row += step, ++sequence) {
            const uint32_t slot = sequence & 1;
            if (Rows < 32 && slot != sub)
                continue;
            const uint32_t first = Rows < 32 ? row : row + sub * half;
            const uint32_t live = first < tokens ? min(half, tokens - first) : 0;
            const uint32_t stop = first + live, tail = stop < tokens ? tokens - stop : 0;
            bool all_valid = true;
            if (live) {
                asc_copy_gm2ub_align(local.ptr(), slots + first, live * sizeof(int32_t));
                asc_copy_gm2ub_align(pos.template ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(positions + first),
                                     live * sizeof(Pos));
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
                if (tail)
                    asc_copy_gm2ub_align(suffix.ptr(), slots + stop, tail * sizeof(int32_t));
                for (uint32_t i = 0; i < live; ++i) {
                    const uint32_t dest = uint32_t(local.ptr()[i]);
                    if (dest < max_slot) {
                        asc_copy_gm2ub_align(table.ptr() + i * Dr, cos_sin + uint64_t(pos.ptr()[i]) * trig_stride,
                                             Dr * sizeof(float));
                        if constexpr (Rows >= 32)
                            seen.ptr()[dest & 8191u] = 0;
                    } else if constexpr (Fused) {
                        all_valid = false;
                    }
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (tail) {
                    if constexpr (Rows < 32) {
                        match_suffix(local.ptr(), suffix.ptr(), seen.ptr(), live, tail);
                    } else {
                        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
                        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
                        mark_suffix(seen.ptr(), suffix.ptr(), tail, max_slot);
                    }
                }
            }
            wait_intra_block(PIPE_V, sub, ready_base + slot);
            if (live && all_valid) {
                finish_rows<Dr, NeoX>(projected[slot].ptr(), weight.ptr(), table.ptr(), data.ptr(),
                                      scales.template ptr<uint32_t>(), eps_hi, eps_lo, live);
            } else if constexpr (Fused) {
                // Invalid slots have no table row. Issue only contiguous valid runs.
                uint32_t i = 0;
                while (i < live) {
                    if (uint32_t(local.ptr()[i]) >= max_slot) {
                        ++i;
                        continue;
                    }
                    const uint32_t begin = i++;
                    while (i < live && uint32_t(local.ptr()[i]) < max_slot)
                        ++i;
                    finish_rows<Dr, NeoX>(projected[slot].ptr() + begin * n, weight.ptr(), table.ptr() + begin * Dr,
                                          data.ptr() + begin * 64, scales.template ptr<uint32_t>() + begin * 8,
                                          eps_hi, eps_lo, i - begin);
                }
            }
            if (row + 2 * step < tokens)
                asc_sync_intra_arrive(PIPE_V, 2 + slot);
            if (live) {
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                // Cheap probe: are this tile's slots one consecutive run inside one page?
                // Exits on the first mismatch, so scattered tiles pay ~2 scalar reads.
                const uint32_t first_dest = uint32_t(local.ptr()[0]);
                bool contiguous = true;
                for (uint32_t i = 1; i < live; ++i) {
                    if (uint32_t(local.ptr()[i]) != first_dest + i) {
                        contiguous = false;
                        break;
                    }
                }
                const uint32_t first_offset = first_dest % page_size;
                if (contiguous && live > 1 && first_offset + live <= page_size) {
                    // Fast path: decide once, then one key DMA + 32 B scale chunks.
                    uint32_t written = 0;
                    for (uint32_t i = 0; i < live; ++i) {
                        const uint32_t dest = first_dest + i;
                        bool keep = dest < max_slot;
                        if (keep && tail) {
                            if constexpr (Rows < 32) {
                                keep = seen.ptr()[i] == 0;
                            } else if (seen.ptr()[dest & 8191u]) {
                                if (limit <= 8192) {
                                    keep = false;
                                } else {
                                    match_suffix(local.ptr() + i, suffix.ptr(), collision.ptr(), 1, tail);
                                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
                                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
                                    keep = collision.ptr()[0] == 0;
                                }
                            }
                        }
                        if (keep)
                            written |= 1u << i;
                    }
                    if (written == (1u << live) - 1u) {
                        auto page = cache + uint64_t(first_dest / page_size) * page_stride;
                        asc_copy_ub2gm_align(page + 64ull * first_offset, data.ptr(), 1, live * 64,
                                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                        uint32_t j = 0;
                        while (j < live) {
                            if (live - j >= 8 && ((first_offset + j) & 7u) == 0) {
                                for (uint32_t t = 0; t < 8; ++t)
                                    packed_scale.ptr()[t] = scales.ptr<uint32_t>()[(j + t) * 8];
                                asc_copy_ub2gm_align(page + 64ull * page_size + 4ull * (first_offset + j),
                                                     reinterpret_cast<__ubuf__ uint8_t*>(packed_scale.ptr()),
                                                     1, 32, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                                j += 8;
                            } else {
                                asc_copy_ub2gm_align(page + 64ull * page_size + 4ull * (first_offset + j),
                                                     scales.ptr() + j * 32, 1, 4,
                                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                                ++j;
                            }
                        }
                    } else {
                        // Some row is a duplicate loser: store the survivors one by one.
                        auto page_base = cache + uint64_t(first_dest / page_size) * page_stride;
                        for (uint32_t i = 0; i < live; ++i) {
                            if (!(written & (1u << i)))
                                continue;
                            const uint32_t offset = first_offset + i;
                            asc_copy_ub2gm_align(page_base + 64ull * offset, data.ptr() + i * 64, 1, 64,
                                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                            asc_copy_ub2gm_align(page_base + 64ull * page_size + 4ull * offset,
                                                 scales.ptr() + i * 32, 1, 4,
                                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                        }
                    }
                } else {
                for (uint32_t i = 0; i < live; ++i) {
                    const uint32_t dest = uint32_t(local.ptr()[i]);
                    if (dest >= max_slot)
                        continue;
                    // Same-AIV stores are ordered. Other AIVs must never race a later writer.
                    if constexpr (Rows < 32) {
                        if (tail && seen.ptr()[i])
                            continue;
                    } else if (tail && seen.ptr()[dest & 8191u]) {
                        if (limit <= 8192)
                            continue;
                        match_suffix(local.ptr() + i, suffix.ptr(), collision.ptr(), 1, tail);
                        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
                        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
                        if (collision.ptr()[0])
                            continue;
                    }
                    const uint32_t offset = dest % page_size;
                    auto page = cache + uint64_t(dest / page_size) * page_stride;
                    asc_copy_ub2gm_align(page + 64ull * offset, data.ptr() + i * 64, 1, 64,
                                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                    asc_copy_ub2gm_align(page + 64ull * page_size + 4ull * offset, scales.ptr() + i * 32,
                                         1, 4, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                }
                }
                if (row + step < tokens) {
                    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
                    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
                    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
            }
        }
    }
}

template <uint32_t H, bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, bool Fused = false>
__aicore__ inline void run(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* wk, __gm__ bfloat16_t* gamma,
    __gm__ std::conditional_t<Pos64, int64_t, int32_t>* positions, __gm__ float* cos_sin,
    __gm__ int32_t* slots, __gm__ uint8_t* cache, __gm__ bfloat16_t* projected,
    uint32_t tokens, uint32_t page_size, uint64_t pages, uint64_t page_stride,
    uint64_t x_stride, uint64_t w_stride, uint64_t trig_stride, float eps_hi, float eps_lo,
    uint32_t rank, uint32_t cores) {
    if constexpr (Rows != 0) {
        static_assert(H == 512 && (Rows <= 8 || Rows == 32 || Rows == 64 || Rows == 128));
        project_and_store<NZ, Pos64, Dr, NeoX, Rows, Fused>(
            x, wk, gamma, positions, cos_sin, slots, cache, tokens, page_size, pages, page_stride,
            x_stride, w_stride, trig_stride, eps_hi, eps_lo, rank, cores);
        return;
    }
    // The GM fallback always participates with the entire physical grid.
    if DG_IS_AIC {
        asc_set_mmad_direction_n();
        for (uint32_t row = block_idx * 16; row < tokens; row += cores * 16)
            project<H, NZ>(x, wk, projected, row, min(16u, tokens - row), x_stride, w_stride);
        // Each slot owner may need a projection produced by a different Cube.
        asc_sync_inter_arrive(PIPE_FIX, 0);
        asc_sync_inter_wait(PIPE_FIX, 0);
        set_intra_block(PIPE_FIX, 0, 0);
        set_intra_block(PIPE_FIX, 1, 0);
    } else {
        constexpr uint32_t chunk = 128;
        constexpr ub_ptr<bfloat16_t> weight(1, 128), input(1, 128, weight.offset(1));
        constexpr ub_ptr<float> table(1, Dr, input.offset(1));
        constexpr ub_ptr<uint8_t> data(1, 64, table.offset(1)), scales(1, 32, data.offset(1));
        constexpr ub_ptr<int32_t> mapping(1, chunk, scales.offset(1));
        using Pos = std::conditional_t<Pos64, int64_t, int32_t>;
        constexpr ub_ptr<Pos> pos(1, chunk, mapping.offset(1));
        const uint32_t sub = asc_get_sub_block_id(), owner = 2 * block_idx + sub;
        asc_copy_gm2ub_align(weight.ptr(), gamma, 128 * sizeof(bfloat16_t));
        wait_intra_block(PIPE_MTE2, sub, 0);
        for (uint32_t start = 0; start < tokens; start += chunk) {
            const uint32_t count = min(chunk, tokens - start);
            asc_copy_gm2ub_align(mapping.ptr(), slots + start, count * sizeof(int32_t));
            asc_copy_gm2ub_align(pos.template ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(positions + start),
                                 count * sizeof(Pos));
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            // Serialize repeated physical slots on one AIV in input order.
            for (uint32_t i = 0; i < count; ++i) {
                const int32_t slot = mapping.ptr()[i];
                if (slot < 0 || uint64_t(slot) >= pages * page_size || uint32_t(slot) % (2 * cores) != owner)
                    continue;
                const auto position = pos.ptr()[i];
                asc_copy_gm2ub_align(input.ptr(), projected + uint64_t(start + i) * 128, 128 * sizeof(bfloat16_t));
                asc_copy_gm2ub_align(table.ptr(), cos_sin + uint64_t(position) * trig_stride, Dr * sizeof(float));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                finish_rows<Dr, NeoX>(input.ptr(), weight.ptr(), table.ptr(), data.ptr(), scales.template ptr<uint32_t>(), eps_hi, eps_lo, 1);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                const uint32_t offset = uint32_t(slot) % page_size;
                auto page = cache + uint64_t(uint32_t(slot) / page_size) * page_stride;
                asc_copy_ub2gm_align(page + 64ull * offset, data.ptr(), 1, 64, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                asc_copy_ub2gm_align(page + 64ull * page_size + 4ull * offset, scales.ptr(), 1, 4, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
            // The metadata load for the next chunk must follow the final scalar read.
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);
        }
    }
}

template <uint32_t H, bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows>
__global__ __mix__(1, 2) void kernel(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* wk, __gm__ bfloat16_t* gamma,
    __gm__ std::conditional_t<Pos64, int64_t, int32_t>* positions, __gm__ float* cos_sin,
    __gm__ int32_t* slots, __gm__ uint8_t* cache, __gm__ bfloat16_t* projected,
    uint32_t tokens, uint32_t page_size, uint64_t pages, uint64_t page_stride,
    uint64_t x_stride, uint64_t w_stride, uint64_t trig_stride, float eps_hi, float eps_lo) {
    asc_init();
    run<H, NZ, Pos64, Dr, NeoX, Rows>(x, wk, gamma, positions, cos_sin, slots, cache, projected,
                                      tokens, page_size, pages, page_stride, x_stride, w_stride, trig_stride,
                                      eps_hi, eps_lo, block_idx, get_block_num());
}

} // namespace deep_gemm::index_k
