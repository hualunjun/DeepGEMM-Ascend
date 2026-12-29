#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/sparse_mqa_logits.hpp>

namespace deep_gemm {

struct SparseMQALogitsTask {
    uint32_t query_begin, num_q_block_queries;
    uint32_t kv_split_begin, kv_split_end;
};

template <uint32_t kSparseBlockKV, bool kWholeRows = false>
struct SparseMQALogitsScheduler {
    __aicore__ SparseMQALogitsScheduler(
        uint32_t core_idx, __gm__ layout::sparse_mqa_logits::QBlockHeader* q_block_headers,
        __gm__ layout::sparse_mqa_logits::ScheduleBoundary* schedule, uint32_t num_q_tokens
    ) : q_block_headers(q_block_headers) {
        if constexpr (kWholeRows) {
            // Metadata groups always start at a multiple of kBlockQ, including a short final group.
            next_query_idx = core_idx * layout::sparse_mqa_logits::kBlockQ;
            end_query_idx = num_q_tokens;
            next_kv_split_idx = end_kv_split_idx = 0;
        } else {
            next_query_idx = schedule[core_idx].query_begin;
            next_kv_split_idx = schedule[core_idx].kv_split_begin;
            end_query_idx = schedule[core_idx + 1].query_begin;
            end_kv_split_idx = schedule[core_idx + 1].kv_split_begin;
        }
    }

    __aicore__ bool peek(SparseMQALogitsTask& task) const {
        if (next_query_idx > end_query_idx ||
            (next_query_idx == end_query_idx && next_kv_split_idx >= end_kv_split_idx))
            return false;
        const auto header = q_block_headers + next_query_idx;
        constexpr uint32_t kBlocksPerSplitKV = layout::sparse_mqa_logits::kSplitKV / kSparseBlockKV;
        task = {next_query_idx, header->num_q_block_queries, next_kv_split_idx,
                next_query_idx == end_query_idx ? end_kv_split_idx : (header->num_merged_kv_blocks + kBlocksPerSplitKV - 1) / kBlocksPerSplitKV};
        return true;
    }

    __aicore__ bool next(SparseMQALogitsTask& task) {
        if (!peek(task))
            return false;
        if constexpr (kWholeRows)
            next_query_idx += layout::sparse_mqa_logits::kBlockQ * get_block_num();
        else
            next_query_idx += task.num_q_block_queries;
        next_kv_split_idx = 0;
        return true;
    }

private:
    __gm__ layout::sparse_mqa_logits::QBlockHeader* q_block_headers;
    uint32_t next_query_idx, next_kv_split_idx, end_query_idx, end_kv_split_idx;
};

} // namespace deep_gemm
