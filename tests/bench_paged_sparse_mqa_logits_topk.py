"""Time paged sparse MQA + DeepSelect and the fused operator, separating FIRST and REUSE."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import torch
import deep_gemm
import deep_select

from bench_sparse_mqa_logits_topk import capture_calls
from test_attention import ceil_div, make_sparse_kv_block_indices, quantize_mqa_tensor
from test_mqa_logits_topk import PAD, check_indices, measure_us


def make_pages(num_pages, page, fp4):
    """Fill independent pages in [page DATA | page SF] format, bounding CPU temporaries."""
    data_bytes = 64 if fp4 else 128
    storage = torch.empty((num_pages, page * (data_bytes + 4)), device='npu', dtype=torch.uint8)
    for start in range(0, num_pages, 256):
        rows = min(256, num_pages - start)
        data = torch.randint(0, 256, (rows, page * data_bytes), dtype=torch.uint8)
        if not fp4:
            # Replace both NaN encodings in E4M3FN, preserving the sign of finite data.
            data.masked_fill_((data & 127) == 127, 0)
        sf = torch.randint(124, 129, (rows, page * 4), dtype=torch.uint8)
        storage[start:start + rows].copy_(torch.cat((data, sf), dim=1))
    return storage.view(num_pages, page, 1, data_bytes + 4)


def make_case(rows, kv, opts, capacity, edge=False):
    page, block = opts.page, opts.block
    torch.manual_seed(71 * rows + kv)
    req = [i // opts.request_tokens for i in range(rows)]
    if edge:
        contexts = [0, 1, 16, 17, 18, 0, 127, 129, 283, kv - 4, kv]
        assert rows == len(contexts)
    else:
        contexts = [kv] * rows
    logical_pages = ceil_div(kv, page)
    num_pages = (req[-1] + 1) * logical_pages
    table = torch.randperm(num_pages, dtype=torch.int32).view(-1, logical_pages)
    table = table[req].contiguous().npu()
    raw = make_pages(num_pages, page, not opts.fp8)
    q, sf, _ = quantize_mqa_tensor(torch.randn(rows, 1, opts.heads, 128, dtype=torch.bfloat16), not opts.fp8)
    q = (q.npu(), sf.npu())
    weights = torch.randn((rows, opts.heads), dtype=torch.bfloat16)
    if edge:
        weights[-1].zero_()
        weights[-2].fill_(-1)
    weights = weights.npu()
    indices, counts = make_sparse_kv_block_indices(contexts, req, block, capacity, kv, overlap=0.8)
    if edge:
        # Exercise both including and omitting the truncated final logical block.
        host = indices.cpu()
        for i, (count, length) in enumerate(zip(counts, contexts)):
            if i == rows - 2 and count <= length // block:
                host[i, :count] = torch.arange(count, dtype=host.dtype)
            elif count:
                host[i, count - 1] = (length - 1) // block
        indices = host.npu()
    host_indices = indices.cpu().tolist()
    valid = [sum(min(block, length - b * block) for b in bs[:count])
             for length, bs, count in zip(contexts, host_indices, counts)]
    lens = torch.tensor(contexts, dtype=torch.int32, device='npu')
    req = torch.tensor(req, dtype=torch.int32, device='npu')

    def prepare():
        return deep_gemm.get_paged_sparse_mqa_logits_metadata(lens, table, req, page, indices, q[0].dtype, block)

    return (q, raw, weights), prepare, torch.tensor(valid, dtype=torch.int32, device='npu')


def run_case(rows, kv, capacity, k, opts, edge=False):
    args, prepare, lengths = make_case(rows, kv, opts, capacity, edge)
    q, raw, weights = args
    meta_base, meta_fused = prepare(), prepare()
    sparse = deep_gemm.fp8_fp4_paged_sparse_mqa_logits
    fused = getattr(deep_gemm, 'fp8_fp4_paged_sparse_mqa_logits_topk', None)
    if not opts.baseline_only and fused is None:
        raise RuntimeError('fp8_fp4_paged_sparse_mqa_logits_topk is missing')

    def select(x):
        return deep_select.topk(x, k, end=lengths, sorted_index=True,
                                indices_type=torch.int32, return_value=False)[1]

    def chain(meta):
        return select(sparse(*args, meta, capacity, opts.block))

    def single(meta):
        return fused(*args, meta, capacity, opts.block, k, sorted_index=True)

    # The page indices, split descriptors and physical source addresses are immutable
    # after prepare. FIRST rewrites the compact KV snapshot. Saving just the host flag
    # lets both paths repeat the full FIRST kernel without timing the prepare kernel.
    first_state = meta_base._paged_sparse_mqa_state
    scores = sparse(*args, meta_base, capacity, opts.block)
    ref = select(scores)
    results = {'baseline': ref}
    if not opts.baseline_only:
        if edge:
            try:
                fused(*args, meta_fused, capacity, opts.block, 0)
            except (RuntimeError, ValueError):
                assert meta_fused._paged_sparse_mqa_state[1], 'failed FIRST call consumed the snapshot'
            else:
                raise AssertionError('invalid k=0 was accepted')
        results['fused'] = single(meta_fused)
    for out in results.values():
        check_indices(out, scores, lengths, k)
        host = out.cpu()
        assert (host[:, 1:] >= host[:, :-1]).all(), 'indices must be sorted, including padding'
    same = '' if opts.baseline_only else int((ref.cpu() == results['fused'].cpu()).all(dim=1).sum())
    if edge:
        if not opts.baseline_only:
            # New weights change scores; replacing the source cache must only affect
            # freshly prepared metadata. Cross the two public APIs in both directions.
            new_weights = torch.ones_like(weights)
            stale_raw = torch.zeros_like(raw)
            expected = sparse(q, raw, new_weights, prepare(), capacity, opts.block)
            cached = sparse(q, stale_raw, new_weights, meta_fused, capacity, opts.block)
            fresh = sparse(q, stale_raw, new_weights, prepare(), capacity, opts.block)
            active = torch.arange(capacity * opts.block)[None] < lengths.cpu()[:, None]
            ev = expected.cpu()[active]
            torch.testing.assert_close(cached.cpu()[active], ev, rtol=0, atol=0)
            assert (ev != fresh.cpu()[active]).any(), 'snapshot test failed to change a valid score'
            reused = fused(q, stale_raw, new_weights, meta_base, capacity, opts.block, k)
            check_indices(reused, expected, lengths, k)
            n = min(k, int(lengths[-1].item()))
            tied = torch.full((k,), PAD, dtype=torch.int32)
            tied[:n] = torch.arange(n, dtype=torch.int32)
            torch.testing.assert_close(results['fused'][-1].cpu(), tied)
        print(f'PASS paged ragged Q={rows} KV={kv} block={opts.block} page={opts.page} k={k}', flush=True)
        return []

    def measure_phase(phase):
        def call_base():
            if phase == 'first':
                meta_base._paged_sparse_mqa_state = first_state
            return chain(meta_base)

        def call_fused():
            if phase == 'first':
                meta_fused._paged_sparse_mqa_state = first_state
            return single(meta_fused)

        calls = {'baseline': call_base}
        if not opts.baseline_only:
            calls['fused'] = call_fused
        for name, fn in calls.items():
            value = fn()
            torch.testing.assert_close(value.cpu(), results[name].cpu(), rtol=0, atol=0)
        for _ in range(opts.warmup):
            for fn in calls.values():
                fn()
        torch.npu.synchronize()
        if opts.graph:
            graphs = {name: capture_calls(fn, opts.iterations) for name, fn in calls.items()}
            for name, (_, out) in graphs.items():
                torch.testing.assert_close(out.cpu(), results[name].cpu(), rtol=0, atol=0)
            torch.npu.synchronize()
        samples = {name: [] for name in calls}
        for r in range(opts.rounds):
            order = list(calls) if r % 2 == 0 else list(reversed(calls))
            for name in order:
                deep_gemm._C.npu_sleep(20_000_000)
                if opts.graph:
                    t = measure_us(graphs[name][0].replay, 1) / opts.iterations
                else:
                    t = measure_us(calls[name], opts.iterations)
                samples[name].append(t)
        row = dict(mode='graph' if opts.graph else 'eager', phase=phase, q=rows,
                   request_tokens=opts.request_tokens, kv=kv, heads=opts.heads, head_dim=128,
                   dtype='fp8' if opts.fp8 else 'fp4', page_kv=opts.page, block_kv=opts.block,
                   blocks=capacity, candidates=capacity * opts.block, k=k, checked_rows=rows,
                   identical_index_rows=same, rounds=opts.rounds, iterations=opts.iterations)
        row.update({name + '_us': round(median(values), 3) for name, values in samples.items()})
        if not opts.baseline_only:
            row['speedup'] = round(median(samples['baseline']) / median(samples['fused']), 4)
        row['samples_us'] = json.dumps(samples)
        print(' '.join(f'{key}={value}' for key, value in row.items() if key != 'samples_us'), flush=True)
        return row

    return [measure_phase(phase) for phase in opts.phases]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q', type=int, default=128)
    parser.add_argument('--kv', type=int, nargs='+', default=[1024 << i for i in range(9)])
    parser.add_argument('--request-tokens', type=int, default=4)
    parser.add_argument('--heads', type=int, default=32)
    parser.add_argument('--fp8', action='store_true')
    parser.add_argument('--page', type=int, choices=(64, 128), default=128)
    parser.add_argument('--block', type=int, choices=(8, 16), default=8)
    parser.add_argument('--topk', type=int, default=512)
    parser.add_argument('--blocks', type=int, help='override the default 25%% sparse block selection')
    parser.add_argument('--phases', nargs='+', choices=['first', 'reuse'], default=['first', 'reuse'])
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--skip-edges', action='store_true')
    parser.add_argument('--graph', action='store_true')
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--csv', type=Path)
    opts = parser.parse_args()
    blocks_per_page = opts.page // opts.block
    max_blocks = 16384 // opts.block
    if (min(opts.q, opts.request_tokens, *opts.kv, opts.rounds, opts.iterations) < 1
            or opts.warmup < 0 or not 1 <= opts.topk <= 4096 or opts.heads not in range(4, 33, 4)
            or (opts.blocks is not None and (not 1 <= opts.blocks <= max_blocks or opts.blocks % blocks_per_page))):
        parser.error('invalid dimensions, iteration count or page-aligned sparse capacity')
    torch.set_num_threads(6)
    torch.npu.set_device(opts.device)
    if not opts.skip_edges:
        for fp8, page, block, capacity, k, heads in [(False, 128, 8, 32, 17, 12), (True, 64, 16, 16, 513, 12),
                                                     (False, 128, 8, 2048, 512, 12), (True, 64, 16, 1024, 4096, 32),
                                                     (False, 128, 8, 256, 1024, 32)]:
            edges = argparse.Namespace(**{**vars(opts), 'fp8': fp8, 'page': page, 'block': block, 'heads': heads})
            run_case(11, 16513, capacity, k, edges, edge=True)
    records = []
    for kv in opts.kv:
        cap = opts.blocks or min(ceil_div(ceil_div(kv, opts.block), 4 * blocks_per_page) * blocks_per_page, max_blocks)
        records.extend(run_case(opts.q, kv, cap, opts.topk, opts))
    if opts.csv:
        with opts.csv.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)


if __name__ == '__main__':
    main()
