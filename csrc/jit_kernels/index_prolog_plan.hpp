#pragma once

#include <cstdint>

namespace deep_gemm::index_prolog {

struct Plan {
    uint32_t rows;     // 0 uses the general K projection with a GM temporary.
    uint32_t k_begin;  // Nonzero only when K has a dedicated block range.
};

constexpr Plan plan(uint32_t t, uint32_t s, uint32_t hidden, uint32_t blocks, int arch) {
    if (hidden != 512 || s > 8192 || !s)
        return {0, 0};
    if (arch == 3510 && blocks >= 24) {
        if (t <= 128 && s <= 256) {
            const uint32_t first = 16 + (t + 15) / 16;
            if (blocks > first) {
                const uint32_t vectors = 2 * (blocks - first);
                const uint32_t rows = (s + vectors - 1) / vectors;
                return {rows < 8 ? rows : 8, first};
            }
        }
        // One K tile per block. Its suffix scan fits in the high half of UB.
        if (t == 128 * blocks && s > 256 && s <= t && s <= 4096)
            return {s <= 64 * blocks ? 64u : 128u, 0};
    }
    return {s <= 256 ? 2u : 32u, 0};
}

} // namespace deep_gemm::index_prolog
