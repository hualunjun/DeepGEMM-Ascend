"""Compare nonpaged SparseMQALogits + DeepSelect with a single fused launch on Ascend."""

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import median

import torch
import deep_gemm
import deep_select

from test_attention import ceil_div, make_sparse_kv_block_indices, quantize_mqa_tensor
from test_mqa_logits_topk import check_indices, measure_us


def quantized(shape, fp4):
    # Chunk the CPU quantizer to bound temporary allocations for the 256K KV case.
    chunks = []
    scales = []
    for begin in range(0, shape[0], 8192):
        part_shape = (min(8192, shape[0] - begin), *shape[1:])
        data, sf, _ = quantize_mqa_tensor(torch.randn(part_shape, dtype=torch.bfloat16), fp4)
        chunks.append(data)
        scales.append(sf)
    if len(chunks) == 1:
        return chunks[0].npu(), scales[0].npu()
    # Concatenate FP8 as bytes to also work on CPUs without float8 cat kernels.
    data = torch.cat([chunk.view(torch.uint8) for chunk in chunks]).view(chunks[0].dtype)
    return data.npu(), torch.cat(scales).npu()


def make_case(q_len, kv_len, heads, block, capacity, fp4, edge=False):
    torch.manual_seed(q_len * 7 + kv_len)
    q = quantized((q_len, heads, 128), fp4)
    kv = quantized((kv_len, 128), fp4)
    weights = torch.randn((q_len, heads), dtype=torch.bfloat16)
    if edge:
        # A whole empty Q block, an empty row following a valid row, a partial
        # physical tail, and rows of length k-1, k, k+1 for the tested k=17.
        ranges = [0, 0, 0, 0, 1, 0, 16, 17, 18, 37, 1341, 2101, 2782]
        starts = [(i * 7 + 1) % (2 * block) for i in range(q_len)]
        ends = [min(kv_len, s + ranges[i]) for i, s in enumerate(starts)]
        selected_rows = []
        lengths = []
        for i, (s, e) in enumerate(zip(starts, ends)):
            available = range(s // block, s // block + ceil_div(e - s, block))
            selected = list(available)
            if len(available) > capacity:
                selected = sorted(random.Random(i).sample(available[:-1], capacity - 1) + [available[-1]])
            selected_rows.append(selected + [-1] * (capacity - len(selected)))
            lengths.append(sum(min(block, e - (j * block + s % block)) for j in selected))
        weights[-1].zero_()  # All BF16 scores tied across the cutoff.
        weights[-2].fill_(-1)  # All scores nonpositive.
        indices = torch.tensor(selected_rows, dtype=torch.int32, device='npu')
    else:
        starts, ends = [0] * q_len, [kv_len] * q_len
        # Match the existing sparse MQA benchmark's neighboring-query block overlap.
        indices, counts = make_sparse_kv_block_indices(ends, None, block, capacity, kv_len, overlap=0.8)
        lengths = [count * block for count in counts]
    def to_npu_i32(values):
        return torch.tensor(values, dtype=torch.int32, device='npu')
    metadata = deep_gemm.get_sparse_mqa_logits_metadata(
        to_npu_i32(starts), to_npu_i32(ends), kv_len, indices, q[0].dtype, block)
    return (q, kv, weights.npu(), metadata, capacity, block), to_npu_i32(lengths)


def capture_calls(call, iterations):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(iterations - 1):
            call()
        last_output = call()
    graph.replay()
    return graph, last_output


def run_case(q_len, kv_len, capacity, heads, block, k, fp4, opts, edge=False):
    args, lengths = make_case(q_len, kv_len, heads, block, capacity, fp4, edge)

    def logits():
        return deep_gemm.fp8_fp4_sparse_mqa_logits(*args)

    def topk(scores):
        return deep_select.topk(scores, k, end=lengths, sorted_index=True,
                                indices_type=torch.int32, return_value=False)[1]

    def chain():
        return topk(logits())

    def fused():
        return deep_gemm.fp8_fp4_sparse_mqa_logits_topk(*args, k, sorted_index=True)

    scores = logits()
    ref = topk(scores)
    calls = {'baseline': chain}
    to_check = [ref]
    if not opts.baseline_only:
        to_check.append(fused())
        calls['fused'] = fused
    # DeepSelect can choose a different subset of equal scores in shuffled pages.
    # Check the exact top-k BF16 values, sorted compact indices, uniqueness and padding.
    for result in to_check:
        check_indices(result, scores, lengths, k)
        idx = result.cpu()
        assert (idx[:, 1:] >= idx[:, :-1]).all(), 'indices must be ascending before INT32_MAX padding'
    if edge:
        if not opts.baseline_only:
            # The fused operator breaks BF16 ties in favor of earlier compact columns.
            n = min(k, int(lengths[-1].item()))
            expected = torch.full((k,), torch.iinfo(torch.int32).max, dtype=torch.int32)
            expected[:n] = torch.arange(n, dtype=torch.int32)
            torch.testing.assert_close(to_check[1][-1].cpu(), expected)
        print(f'PASS ragged rows={q_len} kv={kv_len} block={block} k={k} fp4={fp4}', flush=True)
        return
    same_rows = '' if opts.baseline_only else int((ref.cpu() == to_check[1].cpu()).all(dim=1).sum().item())
    if opts.stages:
        calls.update(sparse=logits, select=lambda: topk(scores))
    for _ in range(opts.warmup):
        for fn in calls.values():
            fn()
    torch.npu.synchronize()
    if opts.graph:
        graphs = {name: capture_calls(fn, opts.iterations) for name, fn in calls.items()}
        for name, expected in zip(('baseline', 'fused'), to_check):
            assert torch.equal(graphs[name][1].cpu(), expected.cpu()), f'{name} graph replay differs from eager'
        torch.npu.synchronize()
    samples = {name: [] for name in calls}
    for round_idx in range(opts.rounds):
        order = list(calls) if round_idx % 2 == 0 else list(reversed(calls))
        for name in order:
            # Put the start event behind a device delay so the CPU can enqueue the
            # measured launches before the NPU gets to them, including at KV=1K.
            deep_gemm._C.npu_sleep(20_000_000)
            if opts.graph:
                us = measure_us(graphs[name][0].replay, 1) / opts.iterations
            else:
                us = measure_us(calls[name], opts.iterations)
            samples[name].append(us)
    row = dict(mode='graph' if opts.graph else 'eager', q=q_len, kv=kv_len,
               heads=heads, head_dim=128, dtype='fp4' if fp4 else 'fp8',
               block_kv=block, blocks=capacity, candidates=capacity * block, k=k, checked_rows=q_len,
               identical_index_rows=same_rows)
    row.update({name + '_us': round(median(times), 3) for name, times in samples.items()})
    if not opts.baseline_only:
        row['speedup'] = round(median(samples['baseline']) / median(samples['fused']), 4)
    row['samples_us'] = json.dumps(samples)
    print(' '.join(f'{key}={value}' for key, value in row.items() if key != 'samples_us'), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q', type=int, default=128)
    parser.add_argument('--kv', type=int, nargs='+', default=[1024 << i for i in range(9)])
    parser.add_argument('--heads', type=int, default=32)
    parser.add_argument('--block', type=int, choices=(8, 16), default=8)
    parser.add_argument('--topk', type=int, default=512)
    parser.add_argument('--blocks', type=int, help='fixed maximum selected blocks per row')
    parser.add_argument('--fp8', action='store_true', help='use MXFP8 in place of default MXFP4')
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--skip-edges', action='store_true')
    parser.add_argument('--stages', action='store_true', help='also time the original operators separately')
    parser.add_argument('--graph', action='store_true', help='time one replay of a graph containing --iterations calls')
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--csv', type=Path)
    opts = parser.parse_args()
    max_blocks = min(4096, 65535 // opts.block)
    if (min(opts.q, *opts.kv, opts.rounds, opts.iterations) < 1 or opts.warmup < 0
            or not 1 <= opts.topk <= 4096 or opts.heads not in range(4, 33, 4)
            or any(kv % opts.block for kv in opts.kv)
            or (opts.blocks is not None and not 1 <= opts.blocks <= max_blocks)):
        parser.error('check sizes, head count, topk, block capacity and alignment of physical KV lengths')
    torch.set_num_threads(6)
    torch.npu.set_device(opts.device)
    if not opts.skip_edges:
        for fp4, block in ((True, 8), (False, 16)):
            run_case(13, 2803, 65, 12, block, 17, fp4, opts, edge=True)
            # Aligned K uses streaming selection with ragged, empty and tied rows.
            run_case(13, 2803, 65, 12, block, 16, fp4, opts, edge=True)
            # All candidates fit, even for the longest row. Exercise padding with an
            # unaligned k and an empty four-query group in the vector-only kernel.
            run_case(13, 2803, 31, 12, block, 513, fp4, opts, edge=True)
        # Cover both the UB-resident row and split-KV plans with K=512.
        run_case(13, 32769, 128, 32, 8, 512, True, opts, edge=True)
        run_case(13, 32769, 2048, 32, 8, 512, True, opts, edge=True)
        run_case(13, 32769, 1024, 32, 8, 512, True, opts, edge=True)
    rows = []
    for kv in opts.kv:
        # 25% of physical blocks until the format's maximum column count is reached.
        available = kv // opts.block
        capacity = min(opts.blocks or ceil_div(available, 4), available, max_blocks)
        rows.append(run_case(opts.q, kv, capacity, opts.heads, opts.block,
                             opts.topk, not opts.fp8, opts))
    if opts.csv:
        with opts.csv.open('x', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
