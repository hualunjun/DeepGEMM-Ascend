"""Paired Prefill timings and index diagnostics; run on an idle Ascend device."""
import argparse
import json
from statistics import median

import torch
import torch_npu  # noqa: F401
import deep_gemm as dg


def run(rows, bound, block, rounds, iterations):
    torch.manual_seed(1226)
    start = 70003
    packed = start + bound

    def inputs(shape):
        return (torch.randint(-128, 128, (*shape, 64), dtype=torch.int8, device='npu'),
                torch.full((*shape, 2), 0x7f7f, dtype=torch.int16, device='npu'))

    q, kv = inputs((rows, 32)), inputs((packed,))
    weights = torch.randn((rows, 32), dtype=torch.bfloat16, device='npu')
    starts = torch.full((rows,), start, dtype=torch.int32, device='npu')
    lengths = torch.full_like(starts, bound)
    lengths[:min(rows, 6)] = torch.tensor([0, 1, 511, 512, 513, bound][:min(rows, 6)],
                                         device='npu', dtype=torch.int32)
    ends = starts + lengths
    args = q, kv, weights, starts, ends, bound, 512
    local_blocks = torch.empty((rows, 2048), dtype=torch.int32, device='npu') if block else None
    global_blocks = torch.empty_like(local_blocks) if block else None

    def call(global_ids):
        return dg.fp8_fp4_mqa_logits_topk(
            *args, candidate_blocks=global_blocks if global_ids else local_blocks,
            candidate_block_size=block, return_global_indices=global_ids)

    def baseline():
        ids = call(False)
        invalid = ids == torch.iinfo(torch.int32).max
        ids.add_(starts[:, None])
        return ids.masked_fill_(invalid, -1)

    def fused():
        return call(True)

    reference, actual = baseline().cpu(), fused().cpu()
    counts = lengths.cpu().clamp(max=512)
    for row, count in enumerate(counts.tolist()):
        valid = actual[row, :count]
        assert (actual[row, count:] == -1).all()
        assert ((valid >= start) & (valid < start + int(lengths[row]))).all()
        assert valid.unique().numel() == count
    # Sample exact BF16 scores, keeping large-Q benchmarks bounded in memory.
    sample = sorted(set([0, min(rows - 1, 5), rows - 1]))
    sample_t = torch.tensor(sample, device='npu')
    sq = (q[0][sample_t].contiguous(), q[1][sample_t].contiguous())
    scores = dg.fp8_fp4_mqa_logits(sq, kv, weights[sample_t], starts[sample_t],
                                  ends[sample_t], bound).cpu().float()
    for j, row in enumerate(sample):
        count = int(counts[row])
        expected = scores[j, :int(lengths[row])].topk(count).values
        for ids in (reference, actual):
            selected = scores[j, (ids[row, :count] - start).long()].sort(descending=True).values
            torch.testing.assert_close(selected, expected, rtol=0, atol=0)

    def measure(fn):
        begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        begin.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) * 1000 / iterations

    for _ in range(3):
        baseline(); fused()
    torch.npu.synchronize()
    times = {'relative_plus_postprocess': [], 'global': []}
    calls = [('relative_plus_postprocess', baseline), ('global', fused)]
    for r in range(rounds):
        for name, fn in calls[::1 if r % 2 == 0 else -1]:
            times[name].append(measure(fn))
    result = dict(rows=rows, bound=bound, candidate_block_size=block,
                  indices_equal=torch.equal(reference, actual),
                  differing_token_entries=int((reference != actual).sum()),
                  candidate_blocks_equal=None if not block else torch.equal(local_blocks, global_blocks),
                  samples_us=times, median_us={k: median(v) for k, v in times.items()},
                  correctness='sampled exact BF16 scores, all-row bounds/padding/uniqueness')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=135)
    parser.add_argument('--bound', type=int, default=131088)
    parser.add_argument('--block', type=int, default=8)
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--iterations', type=int, default=10)
    options = parser.parse_args()
    torch.set_num_threads(2)
    run(options.rows, options.bound, options.block, options.rounds, options.iterations)
