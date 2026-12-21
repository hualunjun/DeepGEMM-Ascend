// Host-only layout and coverage checks. Build with c++ -std=c++20 -O2.
#include "../csrc/jit_kernels/index_prolog_plan.hpp"
#include <cstdio>
#include <cstdlib>

using deep_gemm::index_prolog::plan;

static void check(bool ok) {
    if (!ok) std::abort();
}

static void verify(unsigned t, unsigned s, unsigned blocks) {
    const auto [rows, first] = plan(t, s, 512, blocks, 3510);
    const unsigned w_tiles = (t + 15) / 16;
    if (first) {
        check(blocks >= 24 && first == 16 + w_tiles && first < blocks);
        check(t <= 128 && s <= 256 && rows >= 1 && rows <= 8);
        // No W tile may be assigned to a block diverted to K.
        for (unsigned tile = 0; tile < w_tiles; ++tile)
            check(16 + tile % (blocks - 16) < first);
    } else if (rows >= 64) {
        check(t == 128 * blocks && s <= 4096 && s <= rows * blocks);
        check(rows == 64 || rows == 128);
        const unsigned ub = 128 * 1024 + (rows / 2) * (256 + 512 + 96 + 12)
                            + 256 + (4096 + 8192) * 4 + 32;
        check(ub <= 248 * 1024);
    } else {
        check(rows == ((!s || s > 8192) ? 0u : s <= 256 ? 2u : 32u));
    }
    if (!rows) return;
    const unsigned step = (blocks - first) * rows;
    unsigned count = 0;
    for (unsigned rank = 0; rank < blocks - first; ++rank) {
        unsigned seq = 0;
        for (unsigned row = rank * rows; row < s; row += step, ++seq) {
            if (rows >= 64) check(seq == 0);
            const unsigned half = rows < 32 ? rows : rows / 2;
            for (unsigned sub = 0; sub < 2; ++sub) {
                if (rows < 32 && (seq & 1) != sub) continue;
                const unsigned start = rows < 32 ? row : row + sub * half;
                const unsigned live = start >= s ? 0 : (s - start < half ? s - start : half);
                if (live) {
                    check(s - start - live <= (rows < 32 ? 256u : rows >= 64 ? 4096u : 8192u));
                    // Invert the row mapping to prove unique ownership.
                    check(start / rows % (blocks - first) == rank && start / step == seq);
                    count += live;
                }
            }
        }
    }
    check(count == s);
}

int main() {
    constexpr auto decode = plan(96, 96, 512, 32, 3510);
    static_assert(decode.k_begin == 22 && decode.rows == 5);
    static_assert(plan(4096, 2048, 512, 32, 3510).rows == 64);
    static_assert(plan(4096, 2049, 512, 32, 3510).rows == 128);
    static_assert(plan(4096, 4096, 512, 32, 3510).rows == 128);
    static_assert(plan(96, 96, 576, 32, 3510).rows == 0);
    static_assert(plan(128, 128, 512, 24, 3510).k_begin == 0);
    static_assert(plan(4096, 4096, 512, 32, 2201).rows == 32);
    unsigned cases = 0;
    for (unsigned c = 1; c <= 32; ++c) {
        for (unsigned t = 1; t <= 129; ++t)
            for (unsigned s = 0; s <= 257; ++s) {
                verify(t, s, c);
                ++cases;
            }
        for (unsigned s = 0; s <= 8193; ++s) {
            verify(128 * c, s, c);
            verify(128 * c + 1, s, c);
            cases += 2;
        }
    }
    std::printf("Index_prolog schedule checks passed for %u cases\n", cases);
}
