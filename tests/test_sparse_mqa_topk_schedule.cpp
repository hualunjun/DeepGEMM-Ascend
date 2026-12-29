// Host-only property test for partial-row ownership, including empty ranges.
// c++ -std=c++20 -O2 -Ideep_gemm/include tests/test_sparse_mqa_topk_schedule.cpp -o /tmp/test_schedule
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <random>
#include <tuple>

#include <deep_gemm/sparse_mqa_logits_topk/layout/sparse_mqa_topk.hpp>

using namespace deep_gemm::sparse_topk;

int main() {
    static_assert(use_ub_rows(96, 8192, 32, 512, true, 32, 32768));
    static_assert(!use_ub_rows(96, 8200, 32, 512, true, 32, 32768));
    static_assert(use_ub_rows(48, 2048, 32, 512, true, 32, 8 * 8192));
    static_assert(!use_ub_rows(48, 4096, 32, 512, true, 32, 8 * 16384));
    static_assert(!use_ub_rows(96, 8192, 32, 512, true, 32, 96 * 32768));
    static_assert(!use_ub_rows(96, 1024, 32, 512, false, 32, 4096));
    static_assert(!use_ub_rows(96, 1024, 32, 511, true, 32, 4096));
    static_assert(!use_ub_rows(96, 1024, 12, 512, true, 32, 4096));
    for (unsigned k = 1; k <= kMaxK; ++k) {
        assert(pool_capacity(k) >= padded_k(k) + kSplitKV);
        assert(pool_capacity(k) % 256 == 0 && padded_k(k) % 16 == 0);
    }

    std::mt19937 rng(1792);
    for (int trial = 0; trial < 100000; ++trial) {
        constexpr unsigned limit = 32;
        const unsigned groups = 1 + rng() % limit, cores = 1 + rng() % limit;
        std::array<unsigned, limit> splits{}, owners{}, hits{};
        std::array<unsigned, 2 * kBlockQ * limit> written{};
        std::array<ScheduleBoundary, limit + 1> cuts{};
        for (unsigned g = 0; g < groups; ++g)
            splits[g] = rng() % 15;
        for (unsigned b = 1; b < cores; ++b) {
            const uint32_t g = rng() % groups;
            cuts[b].query_begin = g;
            cuts[b].kv_split_begin = rng() % std::max(splits[g], 1u);
        }
        cuts[cores] = {groups, 0};
        std::sort(cuts.begin(), cuts.begin() + cores, [](const auto& x, const auto& y) {
            return std::tie(x.query_begin, x.kv_split_begin) < std::tie(y.query_begin, y.kv_split_begin);
        });

        // One row per group is sufficient to expose collisions between slots.
        for (unsigned core = 0; core < cores; ++core) {
            auto [group, left] = cuts[core];
            const auto [end, right] = cuts[core + 1];
            while (group < end || (group == end && left < right)) {
                ++owners[group];
                if (left || (group == end && right < splits[group])) {
                    auto& dst = written[slot(core, left != 0, 0)];
                    assert(!dst);
                    dst = group + 1;
                }
                ++group;
                left = 0;
            }
        }
        for (unsigned b = 1; b < cores; ++b) {
            if (!first_cut(cuts[b - 1], cuts[b]))
                continue;
            const unsigned group = cuts[b].query_begin;
            for (unsigned core = b - 1; core < cores; ++core) {
                if (core >= b && cuts[core].query_begin != group)
                    break;
                if (same_boundary(cuts[core], cuts[core + 1]))
                    continue;
                assert(written[slot(core, core != b - 1, 0)] == group + 1);
                ++hits[group];
            }
        }
        for (unsigned g = 0; g < groups; ++g)
            assert(hits[g] == (owners[g] == 1 ? 0 : owners[g]));
    }
    std::cout << "PASS 100000 schedules and 4096 K values\n";
}
