#pragma once

#include <deep_gemm/simd/mega_compressor_group_decode.hpp>

namespace deep_gemm::mega_compressor {

// The 48 window teams own disjoint pairs of state slots. The 16 remaining
// vectors clear the complementary output rows, one whole request per vector.
struct DecodeB16Plan {
    uintptr_t record, trig;
    uint32_t begin, used, state_block, group;
};
static_assert(kDecodeGroupPlanOffset % alignof(DecodeB16Plan) == 0);
static_assert(kDecodeGroupPlanOffset + sizeof(DecodeB16Plan) <= 256);

__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void decode_b16_zero_vf(
    uintptr_t output, uint32_t begin, uint32_t used, uint32_t parity) {
    const auto out = reinterpret_cast<__gm__ bfloat16_t*>(output);
    #pragma unroll
    for (uint32_t t = 0; t < 6; ++t) {
        if (t >= used || t % 2 == parity) {
            auto row = out + uint64_t(begin + t) * kHeadDim;
            row[threadIdx.x] = __float2bfloat16_rn(0.f);
            row[threadIdx.x + kEpilogueThreads] = __float2bfloat16_rn(0.f);
        }
    }
}

template <uint32_t RecordBytes>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void decode_b16_group_vf(
    __ubuf__ const Args* a, __ubuf__ const DecodeB16Plan* p, uint32_t slot0, uint32_t emit) {
    const uint32_t thread = threadIdx.x;
    const auto scratch = reinterpret_cast<__gm__ const float*>(a->scratch);
    const auto ring = reinterpret_cast<__gm__ float*>(a->state) + uint64_t(p->state_block) * a->state_stride;
    const uint32_t kv_offset = a->state_gate_first ? kHeadDim : 0;
    // With ring_size > 6, none of the six slots aliases the history at
    // start - 1. Each group owns two slots, including non-emitting tokens.
    static_assert(kEpilogueThreads == 256 && 2 * kHeadDim == 4 * kEpilogueThreads && sizeof(FourFloats) == 16);
    const bool aligned = ((a->scratch | a->state) & 15u) == 0 && (a->state_stride & 3u) == 0;
    // The second slot is three rows later, so it can wrap at most once.
    const uint32_t next = slot0 + 3;
    const uint32_t slot1 = next >= a->ring_size ? next - a->ring_size : next;
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t t = p->group + i * 3;
        if (t >= p->used) continue;
        const uint32_t slot = i == 0 ? slot0 : slot1;
        const auto src = scratch + uint64_t(p->begin + t) * (2 * kHeadDim);
        const auto dst = ring + uint64_t(slot) * (2 * kHeadDim);
        if (aligned) {
            // Gate-first storage swaps the two 128-quad halves.
            const auto from = reinterpret_cast<__gm__ const FourFloats*>(src);
            const auto to = reinterpret_cast<__gm__ FourFloats*>(dst);
            to[thread ^ (kv_offset / 4)] = from[thread];
        } else {
            #pragma unroll
            for (uint32_t c = thread; c < kHeadDim; c += kEpilogueThreads) {
                dst[kv_offset + c] = src[c];
                dst[kHeadDim - kv_offset + c] = src[kHeadDim + c];
            }
        }
    }
    // Even a partial window must have copied its valid state rows above.
    // The emission predicate is uniform across all eight warps.
    if (emit >= p->used)
        return;
    const uint32_t row = p->begin + emit;
    const auto curr = scratch + uint64_t(row) * (2 * kHeadDim);
    __gm__ const float* prev_kv;
    __gm__ const float* prev_gate;
    if (emit == 0) {
        // Only group zero can reach here, so slot0 is start % ring_size.
        const uint32_t history = slot0 ? slot0 - 1 : a->ring_size - 1;
        const auto previous = ring + uint64_t(history) * (2 * kHeadDim);
        prev_kv = previous + kv_offset;
        prev_gate = previous + (kHeadDim - kv_offset);
    } else {
        prev_kv = curr - 2 * kHeadDim;
        prev_gate = prev_kv + kHeadDim;
    }
    const uint32_t warp = thread / kWarpSize, lane = thread % kWarpSize;
    const uint32_t c0 = 2 * kWarpSize * warp + lane;
    const auto gamma = reinterpret_cast<__gm__ const bfloat16_t*>(a->gamma);
    const auto out = reinterpret_cast<__gm__ bfloat16_t*>(a->out) + uint64_t(row) * kHeadDim;
    float values[2];
    float sum = 0.f;
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t c = c0 + i * kWarpSize;
        const float g0 = prev_gate[c], g1 = curr[kHeadDim + c];
        const float peak = fmaxf(g0, g1);
        const float w0 = expf(g0 - peak), w1 = expf(g1 - peak);
        const float pooled = fmaf(curr[c], w1, prev_kv[c] * w0) * (1.f / (w0 + w1));
        const float value = __bfloat162float(__float2bfloat16_rn(pooled));
        values[i] = value;
        sum = fmaf(value, value, sum);
    }
    #pragma unroll
    for (uint32_t d = kWarpSize / 2; d; d /= 2)
        sum += asc_shfl_xor(sum, d);
    const auto partial = reinterpret_cast<__ubuf__ volatile float*>(sizeof(Args));
    if (lane == 0)
        partial[warp] = sum;
    asc_syncthreads();
    sum = lane < kWarpsPerVector ? partial[lane] : 0.f;
    #pragma unroll
    for (uint32_t d = kWarpsPerVector / 2; d; d /= 2)
        sum += asc_shfl_xor(sum, d);
    const float rstd = 1.f / sqrtf(asc_shfl(sum, 0) * (1.f / kHeadDim) + a->eps);
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t c = c0 + i * kWarpSize;
        const auto normalized = __float2bfloat16_rn((values[i] * rstd) * __bfloat162float(gamma[c]));
        out[c] = normalized;
        values[i] = __bfloat162float(normalized);
    }
    if (!p->record)
        return;
    const auto record = reinterpret_cast<__gm__ uint8_t*>(p->record);
    const auto trig = reinterpret_cast<__gm__ const float*>(p->trig);
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t c = c0 + i * kWarpSize;
        float value = values[i];
        if (c >= kHeadDim - 64) {
            const uint32_t angle = (c - (kHeadDim - 64)) / 2;
            const float partner = asc_shfl_xor(value, 1);
            const float co = trig[angle], si = trig[angle + 32];
            value = (c & 1) ? fmaf(partner, si, value * co) : fmaf(value, co, -partner * si);
            value = __bfloat162float(__float2bfloat16_rn(value));
        }
        write_quantized_chunk<RecordBytes>(record, c, value);
    }
}

using B16FloatPair = float __attribute__((ext_vector_type(2), may_alias));
using B16Word [[gnu::may_alias]] = uint32_t;

template <uint32_t RecordBytes>
__simt_callee__ __aicore__ inline void write_b16_pair(
    __gm__ uint8_t* record, uint32_t c, float x, float y) {
    constexpr uint32_t group = RecordBytes == 288 ? 16 : 32;
    float amax = fmaxf(fabsf(x), fabsf(y));
    #pragma unroll
    for (uint32_t d = group / 4; d; d /= 2)
        amax = fmaxf(amax, asc_shfl_xor(amax, d));
    if constexpr (RecordBytes == 288) {
        const float scale = fminf(fmaxf(amax, 6.f / 512.f) * (1.f / 6.f), 448.f);
        const uint32_t code = __asc_cvt_float_to_fp8(scale, __ASC_SATFINITE, __ASC_E4M3);
        const float inv = 1.f / positive_e4m3_value(code);
        record[c / 2] = static_cast<uint8_t>(encode_e2m1(x * inv) | (encode_e2m1(y * inv) << 4));
        if (c % group == 0)
            record[256 + c / group] = static_cast<uint8_t>(code);
    } else {
        const float scale = fmaxf(amax, 1.e-4f) * (1.f / 448.f);
        const uint32_t code = ((__float_as_uint(scale) - 1) >> 23) + 1;
        const float inv = __uint_as_float((254u - code) << 23);
        // Odd page strides can change alignment from one record to the next.
        if ((reinterpret_cast<uintptr_t>(record) & 1u) == 0) {
            using Payload [[gnu::may_alias]] = uint16_t;
            const auto packed = __asc_cvt_float2_to_fp8x2(
                float2{x * inv, y * inv}, __ASC_SATFINITE, __ASC_E4M3);
            reinterpret_cast<__gm__ Payload*>(record)[c / 2] = packed;
        } else {
            record[c] = __asc_cvt_float_to_fp8(x * inv, __ASC_SATFINITE, __ASC_E4M3);
            record[c + 1] = __asc_cvt_float_to_fp8(y * inv, __ASC_SATFINITE, __ASC_E4M3);
        }
        if (c % group == 0)
            record[512 + c / group] = static_cast<uint8_t>(code);
    }
}

template <uint32_t RecordBytes>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void decode_b16_pair_vf(
    __ubuf__ const Args* a, __ubuf__ const DecodeB16Plan* p, uint32_t slot0, uint32_t emit) {
    static_assert(kHeadDim == 2 * kEpilogueThreads && sizeof(B16FloatPair) == 8);
    constexpr uint32_t half_pairs = kHeadDim / 2;
    const uint32_t thread = threadIdx.x, c = 2 * thread;
    const uint32_t row = p->begin + emit;
    const uint32_t prev_slot = slot0 ? slot0 - 1 : a->ring_size - 1;
    const uint32_t kv = a->state_gate_first ? half_pairs : 0;
    const uint32_t gate = half_pairs - kv;
    const auto ring = reinterpret_cast<__gm__ B16FloatPair*>(a->state)
                    + uint64_t(p->state_block) * (a->state_stride / 2);
    const auto scratch = reinterpret_cast<__gm__ const B16FloatPair*>(a->scratch);
    const auto curr = scratch + uint64_t(row) * kHeadDim;
    const auto dst = ring + uint64_t(slot0) * kHeadDim;
    const auto prior = ring + uint64_t(prev_slot) * kHeadDim;
    const B16FloatPair x1 = curr[thread], g1 = curr[half_pairs + thread];
    B16FloatPair x0, g0;
    if (emit != 0) {
        const auto prev = curr - kHeadDim;
        x0 = prev[thread];
        g0 = prev[half_pairs + thread];
        prior[kv + thread] = x0;
        prior[gate + thread] = g0;
    } else {
        // Odd start. History at start-1 cannot alias any write for ring_size > 6.
        x0 = prior[kv + thread];
        g0 = prior[gate + thread];
        const uint32_t tail = slot0 + 5;
        const uint32_t slot5 = tail >= a->ring_size ? tail - a->ring_size : tail;
        const auto src = scratch + uint64_t(p->begin + 5) * kHeadDim;
        const auto last = ring + uint64_t(slot5) * kHeadDim;
        reinterpret_cast<__gm__ FourFloats*>(last)[thread ^ (kv / 2)] =
            reinterpret_cast<__gm__ const FourFloats*>(src)[thread];
    }
    dst[kv + thread] = x1;
    dst[gate + thread] = g1;

    // Issue the independent loads before pooling and the block reduction.
    const B16Word gamma_word = reinterpret_cast<__gm__ const B16Word*>(a->gamma)[thread];
    float co = 0.f, si = 0.f;
    if (p->record && c >= kHeadDim - 64) {
        const uint32_t angle = (c - (kHeadDim - 64)) / 2;
        const auto trig = reinterpret_cast<__gm__ const float*>(p->trig);
        co = trig[angle];
        si = trig[angle + 32];
    }
    float v[2];
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const float peak = fmaxf(g0[i], g1[i]);
        const float w0 = expf(g0[i] - peak), w1 = expf(g1[i] - peak);
        const float pooled = fmaf(x1[i], w1, x0[i] * w0) * (1.f / (w0 + w1));
        v[i] = __bfloat162float(__float2bfloat16_rn(pooled));
    }
    // Reconstruct the old (c,c+32) pair for the sum only. Old lane L maps
    // to (L >> 1) | ((L & 1) << 4), so rotate the XOR masks as well.
    const uint32_t lane = thread % kWarpSize, warp = thread / kWarpSize;
    const float peer = asc_shfl_xor(lane < 16 ? v[1] : v[0], 16);
    const float lo = lane < 16 ? v[0] : peer;
    const float hi = lane < 16 ? peer : v[1];
    float sum = fmaf(lo, lo, 0.f);
    sum = fmaf(hi, hi, sum);
    #pragma unroll
    for (uint32_t d = 8; d; d /= 2)
        sum += asc_shfl_xor(sum, d);
    sum += asc_shfl_xor(sum, 16);
    const auto partial = reinterpret_cast<__ubuf__ volatile float*>(sizeof(Args));
    if (lane == 0)
        partial[warp] = sum;
    asc_syncthreads();
    sum = lane < kWarpsPerVector ? partial[lane] : 0.f;
    #pragma unroll
    for (uint32_t d = kWarpsPerVector / 2; d; d /= 2)
        sum += asc_shfl_xor(sum, d);
    const float rstd = 1.f / sqrtf(asc_shfl(sum, 0) * (1.f / kHeadDim) + a->eps);
    const float2 w = __bfloat1622float2(__builtin_bit_cast(bfloat16x2_t, gamma_word));
    const auto normalized = __floats2bfloat162_rn((v[0] * rstd) * w.x, (v[1] * rstd) * w.y);
    const auto out = reinterpret_cast<__gm__ B16Word*>(a->out);
    out[uint64_t(row) * half_pairs + thread] = __builtin_bit_cast(uint32_t, normalized);
    if (!p->record)
        return;
    float2 pair = __bfloat1622float2(normalized);
    if (c >= kHeadDim - 64) {
        const float even = fmaf(pair.x, co, -pair.y * si);
        const float odd = fmaf(pair.x, si, pair.y * co);
        pair = __bfloat1622float2(__floats2bfloat162_rn(even, odd));
    }
    write_b16_pair<RecordBytes>(reinterpret_cast<__gm__ uint8_t*>(p->record), c, pair.x, pair.y);
}

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__aicore__ inline void run_decode_b16_groups(const Args& a, uint32_t sub) {
    static_assert(RotaryDim == 64 && !Neox);
    constexpr uint32_t groups = 3, length = 6, windows = 16 * groups;
    const uint32_t vector = 2 * asc_get_block_idx() + sub;
    const bool zero = vector >= windows;
    const uint32_t request = zero ? vector - windows : vector / groups;
    const uint32_t begin = request * length;
    const int32_t start = reinterpret_cast<__gm__ const int32_t*>(a.starts)[request];
    const uint32_t used = a.used ? uint32_t(reinterpret_cast<__gm__ const int32_t*>(a.used)[request]) : length;
    const auto table = reinterpret_cast<__gm__ const int32_t*>(a.blocks);
    const uint32_t block = used && used <= length ? uint32_t(table[a.blocks_per_token ? begin : request]) : 0;
    const bool live = start >= 0 && used <= length && (!used || block < a.state_blocks);
    const uint32_t parity = uint32_t(start) % 2;
    const uint32_t group = vector % groups;
    const uint32_t emit = 1 - parity + 2 * group;
    const bool paired = live && !zero && used == length &&
                        ((a.scratch | a.state) & 15u) == 0 && (a.state_stride & 3u) == 0 &&
                        ((a.gamma | a.out) & 3u) == 0;
    uint32_t slot0 = 0;
    auto plan = reinterpret_cast<__ubuf__ DecodeB16Plan*>(kDecodeGroupPlanOffset);
    if (live && !zero) {
        plan->begin = begin;
        plan->used = used;
        plan->state_block = block;
        plan->group = group;
        slot0 = (uint32_t(start) + (paired ? emit : group)) % a.ring_size;
        plan->record = plan->trig = 0;
        if (emit < used) {
            const uint32_t row = begin + emit;
            const int32_t slot = reinterpret_cast<__gm__ const int32_t*>(a.slots)[row];
            if (slot >= 0 && uint64_t(slot) < uint64_t(a.pages) * a.page_size) {
                const int64_t pos = a.pos64 ? reinterpret_cast<__gm__ const int64_t*>(a.positions)[row]
                                            : reinterpret_cast<__gm__ const int32_t*>(a.positions)[row];
                if (pos >= 0 && uint64_t(pos) < a.trig_rows) {
                    plan->record = a.cache + uint64_t(slot / a.page_size) * a.page_stride
                                 + uint64_t(slot % a.page_size) * RecordBytes;
                    plan->trig = a.trig + uint64_t(pos) * RotaryDim * sizeof(float);
                }
            }
        }
        copy_prefill_args_to_ub(a);
    }
    // All 64 Vector cores must consume the original publication once.
    wait_intra_block(PIPE_MTE2, sub, 0);
    if (live) {
        constexpr PipeEvent<PIPE_MTE2, PIPE_V> projected{0};
        notify(projected);
        wait(projected);
        if (zero)
            asc_vf_call<decode_b16_zero_vf>(cce::dim3(kEpilogueThreads), a.out, begin, used, parity);
        else if (paired)
            asc_vf_call<decode_b16_pair_vf<RecordBytes>>(
                cce::dim3(kEpilogueThreads), reinterpret_cast<__ubuf__ const Args*>(0),
                reinterpret_cast<__ubuf__ const DecodeB16Plan*>(kDecodeGroupPlanOffset), slot0, emit);
        else
            asc_vf_call<decode_b16_group_vf<RecordBytes>>(
                cce::dim3(kEpilogueThreads), reinterpret_cast<__ubuf__ const Args*>(0),
                reinterpret_cast<__ubuf__ const DecodeB16Plan*>(kDecodeGroupPlanOffset), slot0, emit);
        asc_sync_pipe(PIPE_ALL);
    }
}

} // namespace deep_gemm::mega_compressor
