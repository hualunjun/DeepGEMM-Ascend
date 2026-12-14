#pragma once

#include <deep_gemm/m2_prepare.hpp>

namespace deep_gemm::m2_prepare {

// Keep the decode task and its JIT instantiations independent of prefill.
// The derived task adds no arguments to the four-pointer kernel ABI.
template <uint32_t kTransferBytes, bool kRoutedFP4 = false>
struct PrepareGroupedInputs : PrepareInputs<true> {
    template <uint32_t kWidth, bool kFP4 = false>
    static __aicore__ void quantize_matrix(gm_ptr<bfloat16_t> x, uintptr_t data, uintptr_t sf,
                                          uint32_t rows, uint32_t aiv, uint32_t num_aivs) {
        // Transfer several adjacent rows together. Both
        // widths preserve MX32 group boundaries and packed scale order.
        constexpr uint32_t kCols = kTransferBytes / sizeof(bfloat16_t);
        static_assert(kCols % kWidth == 0 and kWidth % 256 == 0);
        constexpr uint32_t kRows = kCols / kWidth;
        quantize_input<kCols, kCols, kFP4>(x, data, sf, rows / kRows, aiv, num_aivs);

        // The grouped loop drains its UB slots before the one-row tail.
        const uint32_t tail = rows % kRows;
        if (tail == 0) return;
        const uint64_t offset = static_cast<uint64_t>(rows - tail) * kWidth;
        quantize_input<kWidth, kWidth, kFP4>(x.index(rows - tail, 0), data + offset / (kFP4 ? 2 : 1),
                                      sf + offset / MX_SF_DIVISOR * sizeof(uint16_t), tail, aiv, num_aivs);
    }

    __aicore__ void prepare_inputs(gm_ptr<bfloat16_t> x, gm_ptr<bfloat16_t> projected,
                                   uint32_t rows, uint32_t core, uint32_t cores) const {
        const uint32_t sub = asc_get_sub_block_id(), aiv = core * 2 + sub;
        quantize_matrix<3072>(x, shared, shared_sf, rows, aiv, 2 * cores);
        wait_intra_block(PIPE_MTE2, sub, 0);
        quantize_matrix<1536, kRoutedFP4>(projected, routed, routed_sf, rows, aiv, 2 * cores);
    }
};

using PreparePrefillInputs = PrepareGroupedInputs<48 * 1024>;

static_assert(sizeof(PreparePrefillInputs) == sizeof(PrepareInputs<true>));

} // namespace deep_gemm::m2_prepare
