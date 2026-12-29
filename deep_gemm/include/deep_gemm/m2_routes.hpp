#pragma once

#include <deep_gemm/ascend.hpp>
#include <simt_api/asc_simt.h>

namespace deep_gemm::m2_prepare {

template <typename index_t, typename gate_t>
__simt_vf__ __aicore__ __launch_bounds__(32)
void copy_top12(__gm__ index_t* ids, __gm__ gate_t* gates, __gm__ int64_t* dst_ids, __gm__ float* dst_weights) {
    const uint32_t col = threadIdx.x;
    if (col >= 12)
        return;
    dst_ids[col] = static_cast<int64_t>(ids[col]);
    if constexpr (std::is_same_v<gate_t, float>)
        dst_weights[col] = gates[col];
    else
        dst_weights[col] = __builtin_bit_cast(float, static_cast<uint32_t>(gates[col]) << 16);
}

template <typename index_t, typename gate_t>
struct CopyRoutes {
    uintptr_t ids, gates, dst_ids, dst_weights, id_stride, gate_stride;

    __aicore__ void publish_cube_output() const {}

    __aicore__ void prepare_inputs(gm_ptr<bfloat16_t>, gm_ptr<bfloat16_t>,
                                   uint32_t rows, uint32_t core, uint32_t cores) const {
        // The first 3*M AIVs quantize shared input. Use the last M for routing.
        const uint32_t row = 2 * cores - 1 - (2 * core + asc_get_sub_block_id());
        if (row < rows)
            asc_vf_call<copy_top12<index_t, gate_t>>(
                cce::dim3(32), reinterpret_cast<__gm__ index_t*>(ids) + row * id_stride,
                reinterpret_cast<__gm__ gate_t*>(gates) + row * gate_stride,
                reinterpret_cast<__gm__ int64_t*>(dst_ids) + row * 12,
                reinterpret_cast<__gm__ float*>(dst_weights) + row * 12);
    }
};

} // namespace deep_gemm::m2_prepare
