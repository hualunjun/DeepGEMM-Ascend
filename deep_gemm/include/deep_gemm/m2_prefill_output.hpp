#pragma once
#include <deep_gemm/bf16_gemm.hpp>
#include <deep_gemm/m2_shared_sum.hpp>

namespace deep_gemm::mega_moe {

// FIX rounds the projection to BF16 in UB, just as the standalone linear
// operation does in GM. Apply the gate in FP32 before the single output store.
template <typename P, typename gate_t>
struct SharedProjection : epilogue::operators::Operator<P> {
    using epilogue::operators::Operator<P>::Operator;
    static constexpr uint32_t kPitch = kDataBlockBytes / sizeof(gate_t);
    static constexpr uint32_t kStages = P::kNumStagesPerAIV;
    static_assert(std::is_same_v<typename P::cd_dtype_t, bfloat16_t>);
    static_assert(P::MAD_N % 64 == 0 && 3072 % P::MAD_N == 0);

    constexpr __aicore__ uintptr_t ub_end() const {
        return this->ub_base + kStages * P::MAD_M * (P::MAD_N * sizeof(bfloat16_t) + kDataBlockBytes);
    }

    static __simd_vf__ inline void fuse(__ubuf__ bfloat16_t* values, __ubuf__ bfloat16_t* shared,
                                        __ubuf__ gate_t* gate, uint32_t rows, uint32_t pitch) {
        const auto mask = asc_create_mask_b32(PAT_ALL);
        for (uint32_t r = 0; r < rows; ++r) {
            vector_float scale;
            load_shared_gate(scale, gate + r * pitch);
            #pragma unroll
            for (uint32_t c = 0; c < P::MAD_N; c += 64)
                add_weighted_shared(values + r * P::MAD_N + c, shared + r * P::MAD_N + c, scale, mask);
        }
    }

    __aicore__ void process_mad_block(__ubuf__ bfloat16_t* values, __ubuf__ bfloat16_t*,
                                     epilogue::Args args, const epilogue::operators::MadBlock& block) const {
        const ub_ptr<bfloat16_t> shared(P::MAD_M, P::MAD_N, this->ub_base);
        const ub_ptr<gate_t> gates(P::MAD_M, kPitch, shared.offset(kStages));
        const auto slot = block.stage_idx;
        const auto event = static_cast<event_t>(slot);
        // args.bias holds [M, 3072]. args.sfd points to gates[:, 12], which can
        // be a strided column or a single broadcast value (stride zero).
        auto src = reinterpret_cast<__gm__ bfloat16_t*>(args.bias) + block.m_idx * 3072 + block.n_idx;
        auto scale = reinterpret_cast<__gm__ gate_t*>(args.sfd) + block.m_idx * args.sfd_stride;
        copy_gm_to_ub(shared[slot], src, block.num_rows, P::MAD_N * sizeof(bfloat16_t),
                      3072 * sizeof(bfloat16_t), P::MAD_N * sizeof(bfloat16_t));
        copy_gm_to_ub(gates[slot], scale, args.sfd_stride ? block.num_rows : 1u, sizeof(gate_t),
                      args.sfd_stride * sizeof(gate_t), kDataBlockBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, event);
        asc_sync_wait(PIPE_MTE2, PIPE_V, event);
        fuse(values, shared[slot].ptr(), gates[slot].ptr(), block.num_rows, args.sfd_stride ? kPitch : 0u);
        asc_sync_notify(PIPE_V, PIPE_MTE2, event);
        asc_sync_wait(PIPE_V, PIPE_MTE2, event);
    }
};

template <typename P>
using SharedGateFP32 = SharedProjection<P, float>;
template <typename P>
using SharedGateBF16 = SharedProjection<P, bfloat16_t>;
} // namespace deep_gemm::mega_moe
