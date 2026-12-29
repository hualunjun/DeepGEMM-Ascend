#pragma once

#include <deep_gemm/prefill_index/simd/index_prolog_qpair.hpp>

namespace deep_gemm::index_prolog {

__aicore__ inline void load_pair_tables(__gm__ float* sin, __gm__ float* cos, uint64_t first) {
    // The upper part of K's suffix is dead once both scalar and vector readers retire.
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
    constexpr ub_ptr<float> sine(64, 64, 192 * 1024), cosine(64, 64, sine.offset(1));
    copy_gm_to_ub(sine.ptr(), sin + first * 64, 64, 64, 64 * sizeof(float));
    copy_gm_to_ub(cosine.ptr(), cos + first * 64, 64, 64, 64 * sizeof(float));
}

template <bool Pos64, bool NeoX>
__aicore__ inline void finish_k_q0(
    __gm__ bfloat16_t* gamma, __gm__ std::conditional_t<Pos64, int64_t, int32_t>* positions,
    __gm__ float* cos_sin, __gm__ int32_t* slots, __gm__ uint8_t* cache, uint32_t tokens,
    uint32_t page_size, uint64_t pages, uint64_t page_stride, uint64_t trig_stride,
    float eps_hi, float eps_lo, __gm__ float* sin, __gm__ float* cos) {
    using Pos = std::conditional_t<Pos64, int64_t, int32_t>;
    constexpr uint32_t half = 64, n = 128, Dr = 64;
    constexpr ub_ptr<bfloat16_t> projected(half, n, 128 * 1024), weight(1, n, projected.offset(1));
    constexpr ub_ptr<float> table(half, Dr, weight.offset(1));
    constexpr ub_ptr<uint8_t> data(half, 64, table.offset(1)), scales(half, 32, data.offset(1));
    constexpr ub_ptr<Pos> pos(1, half, scales.offset(1));
    constexpr ub_ptr<int32_t> local(1, half, pos.offset(1));
    constexpr ub_ptr<uint32_t> seen(1, 6144, local.offset(1));
    constexpr ub_ptr<int32_t> suffix(1, 4096, seen.offset(1));
    static_assert(table.offset(1) == 160 * 1024 + 256 && scales.offset(1) == 166 * 1024 + 256);
    static_assert(seen.offset(1) <= 191 * 1024 && suffix.offset(1) <= 207 * 1024);
    const uint32_t sub = asc_get_sub_block_id(), row = block_idx * 128;
    const uint32_t first = row + sub * half;
    const uint32_t live = first < tokens ? min(half, tokens - first) : 0;
    const uint32_t stop = first + live, tail = stop < tokens ? tokens - stop : 0;
    const uint32_t max_slot = uint32_t(pages * page_size);
    bool all_valid = true;
    if (live) {
        asc_copy_gm2ub_align(weight.ptr(), gamma, n * sizeof(bfloat16_t));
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
                seen.ptr()[dest] = 0;
            } else {
                all_valid = false;
            }
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (tail) {
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
            // All legal slots fit the 13-bit hash. No later suffix lookup is needed.
            index_k::mark_suffix(seen.ptr(), suffix.ptr(), tail, max_slot);
        }
    }
    load_pair_tables(sin, cos, first);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
    // FIX writes both halves even when this subcore has no valid K rows.
    if (row < tokens)
        wait_intra_block(PIPE_V, sub, 4);
    if (live) {
        if (all_valid) {
            index_k::finish_rows<Dr, NeoX>(projected.ptr(), weight.ptr(), table.ptr(), data.ptr(),
                                           scales.template ptr<uint32_t>(), eps_hi, eps_lo, live);
        } else {
            uint32_t i = 0;
            while (i < live) {
                if (uint32_t(local.ptr()[i]) >= max_slot) {
                    ++i;
                    continue;
                }
                const uint32_t begin = i++;
                while (i < live && uint32_t(local.ptr()[i]) < max_slot)
                    ++i;
                index_k::finish_rows<Dr, NeoX>(projected.ptr() + begin * n, weight.ptr(), table.ptr() + begin * Dr,
                                               data.ptr() + begin * 64, scales.template ptr<uint32_t>() + begin * 8,
                                               eps_hi, eps_lo, i - begin);
            }
        }
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    const auto scatter = [&](uint32_t begin, uint32_t end) __aicore__ {
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t dest = uint32_t(local.ptr()[i]);
            if (dest >= max_slot || (tail && seen.ptr()[dest]))
                continue;
            const uint32_t offset = dest % page_size;
            auto page = cache + uint64_t(dest / page_size) * page_stride;
            asc_copy_ub2gm_align(page + 64ull * offset, data.ptr() + i * 64, 1, 64,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0, 0);
            asc_copy_ub2gm_align(page + 64ull * page_size + 4ull * offset, scales.ptr() + i * 32,
                                 1, 4, asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0, 0);
        }
    };
    const uint32_t split = min(live, 32u);
    scatter(0, split);
    // Band 0 ends at 160 KiB, below both pending K store sources.
    constexpr ub_ptr<uint8_t> packed(64, 8 * 64, 128 * 1024);
    constexpr ub_ptr<float> sine(64, 64, packed.offset(2)), cosine(64, 64, sine.offset(1));
    constexpr ub_ptr<uint8_t> sf(64, 8 * 4, cosine.offset(1));
    static_assert(packed.offset(1) == 160 * 1024 && sf.offset(1) == 226 * 1024);
    wait_intra_block(PIPE_V, sub, 1);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vf_finish_q_pair(reinterpret_cast<__ubuf__ float*>(64 * 1024), sine.ptr(), cosine.ptr(), packed.ptr(), sf.ptr());
    asc_sync_intra_arrive(PIPE_V, 3);
    scatter(split, live);
}

template <uint32_t Rows, typename WeightStore>
__aicore__ inline void finish_prefill_pairs(__gm__ float* sin, __gm__ float* cos, __gm__ uint8_t* q,
                                           __gm__ uint8_t* q_sf, __gm__ typename WeightStore::Type* w, float scale, bool early = false) {
    static_assert(Rows == 64 || Rows == 128);
    const uint32_t sub = asc_get_sub_block_id();
    const uint64_t first = block_idx * 128 + sub * 64;

    // K stores can still read their data and scales. Only the metadata may be reused now.
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID2);
    constexpr ub_ptr<uint8_t> packed(64, 8 * 64, 128 * 1024);
    constexpr ub_ptr<float> sine(64, 64, packed.offset(2)), cosine(64, 64, sine.offset(1));
    constexpr ub_ptr<uint8_t> scales(64, 8 * 4, cosine.offset(1));
    constexpr ub_ptr<float> w_scores(64, 32, 232 * 1024);
    static_assert(scales.offset(2) == 228 * 1024 && w_scores.offset(1) <= UBSizeBytes - 8 * 1024);
    if (!early) {
        load_pair_tables(sin, cos, first);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    // The first physical band avoids K's live MTE3 sources for either row count.
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> ready{2};
    constexpr PipeEvent<PIPE_MTE3, PIPE_V> free_band{0};
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t slot = (band & 1) ^ (Rows == 64);
        if (band == 1)
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID2);
        if (band >= 2)
            wait(free_band, slot);
        for (uint32_t pair = early && band == 0 ? 1 : 0; pair < 4; ++pair) {
            const uint32_t out = (1 + pair) & 1;
            auto* scores = reinterpret_cast<__ubuf__ float*>(out * 64 * 1024);
            auto* bytes = packed[slot].ptr() + pair * 128;
            auto* sf = scales[slot].ptr() + pair * 8;
            if (band == 3 && pair >= 2) {
                wait_intra_block(PIPE_V, sub, 6 + out);
                vf_finish_q_rows(scores, sine.ptr(), cosine.ptr(), bytes, sf);
                wait_intra_block(PIPE_V, sub, out);
                vf_finish_q_rows(scores + 64 * 128, sine.ptr(), cosine.ptr(), bytes + 64, sf + 4);
            } else {
                wait_intra_block(PIPE_V, sub, out);
                vf_finish_q_pair(scores, sine.ptr(), cosine.ptr(), bytes, sf);
            }
            asc_sync_intra_arrive(PIPE_V, 2 + out);
        }
        if (band == 2) {
            wait_intra_block(PIPE_V, sub, 5);
            WeightStore::store(w_scores.ptr(), w + first * 32, scale, 64);
        }
        notify(ready, slot);
        wait(ready, slot);
        const uint64_t offset = first * 32 + band * 8;
        copy_ub_to_gm(q + offset * 64, packed[slot], 64, 8 * 64, 32 * 64);
        copy_ub_to_gm(q_sf + offset * 4, scales[slot], 64, 8 * 4, 32 * 4);
        notify(free_band, slot);
    }
    wait<PIPE_MTE3, PIPE_V, 2>(free_band);
}

} // namespace deep_gemm::index_prolog
