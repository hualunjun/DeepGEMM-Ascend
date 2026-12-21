#pragma once

#include <deep_gemm/mega_compressor.hpp>

namespace deep_gemm::mega_compressor {

// The host selects this entry only for 96 single-token BSH requests on 32 Cubes.
template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__global__ __mix__(1, 2) void decode_b96_impl(Args) {
    asc_init();
    const auto& a = get_replicated_args<Args>();
    if DG_IS_AIC {
        project<5120, 32, 48, 64, 256, 1024>(a);
        asc_sync_inter_arrive(PIPE_FIX, 0);
        asc_sync_inter_wait(PIPE_FIX, 0);
        set_intra_block(PIPE_FIX, 0, 0);
        set_intra_block(PIPE_FIX, 1, 0);
    } else {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        run_single_token<RecordBytes, RotaryDim, Neox>(a, asc_get_sub_block_id(), 64u);
#else
        copy_prefill_args_to_ub(a);
        const uint32_t sub = asc_get_sub_block_id();
        const uint32_t request = asc_get_block_idx() * 2 + sub;
        wait_intra_block(PIPE_MTE2, sub, 0);
        constexpr PipeEvent<PIPE_MTE2, PIPE_V> projected{0};
        notify(projected);
        wait(projected);
        asc_vf_call<epilogue_vf<2, RecordBytes, RotaryDim, Neox>>(
            cce::dim3(kEpilogueThreads), reinterpret_cast<__ubuf__ const Args*>(0), request, 64u, 0u, 1u);
        asc_sync_pipe(PIPE_ALL);
#endif
    }
}

} // namespace deep_gemm::mega_compressor
