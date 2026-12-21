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
__simt_vf__ __aicore__ __launch_bounds__(128)
void copy_routes_batch(__gm__ index_t* ids, __gm__ gate_t* gates, __gm__ int64_t* dst_ids,
                       __gm__ float* dst_weights, uint32_t rows, uint32_t first, uint32_t stride,
                       uintptr_t id_stride, uintptr_t gate_stride) {
    const uint32_t col = threadIdx.x % 16;
    const uint32_t row = first + (threadIdx.x / 16) * stride;
    if (col >= 12 || row >= rows)
        return;
    dst_ids[row * 12 + col] = static_cast<int64_t>(ids[row * id_stride + col]);
    const auto gate = gates[row * gate_stride + col];
    if constexpr (std::is_same_v<gate_t, float>)
        dst_weights[row * 12 + col] = gate;
    else
        dst_weights[row * 12 + col] = __builtin_bit_cast(float, static_cast<uint32_t>(gate) << 16);
}

template <typename index_t, typename gate_t, bool kBatch = false>
struct CopyRoutes {
    uintptr_t ids, gates, dst_ids, dst_weights, id_stride, gate_stride;

    __aicore__ void publish_cube_output() const {}

    __aicore__ void prepare_inputs(gm_ptr<bfloat16_t>, gm_ptr<bfloat16_t>,
                                   uint32_t rows, uint32_t core, uint32_t cores) const {
        // Start at the last AIV to leave the first 3*M to shared quantization for tiny M.
        // For larger M, each AIV handles up to eight rows spaced one AIV grid apart.
        const uint32_t row = 2 * cores - 1 - (2 * core + asc_get_sub_block_id());
        if (row >= rows)
            return;
        if constexpr (kBatch)
            asc_vf_call<copy_routes_batch<index_t, gate_t>>(
                cce::dim3(128), reinterpret_cast<__gm__ index_t*>(ids), reinterpret_cast<__gm__ gate_t*>(gates),
                reinterpret_cast<__gm__ int64_t*>(dst_ids), reinterpret_cast<__gm__ float*>(dst_weights),
                rows, row, 2 * cores, id_stride, gate_stride);
        else
            asc_vf_call<copy_top12<index_t, gate_t>>(
                cce::dim3(32), reinterpret_cast<__gm__ index_t*>(ids) + row * id_stride,
                reinterpret_cast<__gm__ gate_t*>(gates) + row * gate_stride,
                reinterpret_cast<__gm__ int64_t*>(dst_ids) + row * 12,
                reinterpret_cast<__gm__ float*>(dst_weights) + row * 12);
    }
};

} // namespace deep_gemm::m2_prepare
