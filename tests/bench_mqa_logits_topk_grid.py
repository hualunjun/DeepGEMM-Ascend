"""Measure the dense MQA + index-only TopK chain on a Cartesian Q/KV grid."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import torch
import deep_gemm
import deep_select

from test_mqa_logits_topk import check_indices, make_case, measure_us


def slice_queries(args, lo, hi):
    q, kv, weights, start, end, width = args
    data, scales = q
    heads = weights.size(1)
    scales = scales[lo * heads:hi * heads].T.contiguous().T
    return (data[lo:hi], scales), kv, weights[lo:hi], start[lo:hi], end[lo:hi], width


def reference(args, lengths, k):
    logits = deep_gemm.fp8_fp4_mqa_logits(*args)
    return deep_select.topk(logits, k, indices_type=torch.int32, end=lengths,
                            sorted_index=False, return_value=False)[1]


def fused(args, k):
    return deep_gemm.fp8_fp4_mqa_logits_topk(*args, k)


def verify_samples(args, lengths, indices, k):
    # Cover the beginning, middle and end independently, including >16-bit KV indices.
    rows = indices.shape[0]
    for lo in sorted({0, max(0, rows // 2 - 4), max(0, rows - 8)}):
        hi = min(rows, lo + 8)
        scores = deep_gemm.fp8_fp4_mqa_logits(*slice_queries(args, lo, hi))
        check_indices(indices[lo:hi], scores, lengths[lo:hi], k)


def time_calls(calls, warmup, rounds, iterations):
    for _ in range(warmup):
        for fn in calls:
            fn()
    torch.npu.synchronize()
    times = [[] for _ in calls]
    for i in range(rounds):
        order = range(len(calls)) if i % 2 == 0 else reversed(range(len(calls)))
        for j in order:
            times[j].append(measure_us(calls[j], iterations))
    return times


def is_oom(exc):
    message = str(exc).lower()
    return any(word in message for word in ('out of memory', 'memory allocation', 'alloc device memory failed'))


def run_shape(rows, keys, options):
    h, d, k = options.heads, options.dim, options.topk
    torch.manual_seed(rows * 17 + keys)
    args, lengths = make_case(rows, keys, h, d, k, fp4=options.fp4)
    def chain():
        return reference(args, lengths, k)
    def candidate():
        return fused(args, k)

    verify_samples(args, lengths, candidate(), k)
    torch.npu.synchronize()
    torch.npu.empty_cache()
    row = dict(q=rows, kv=keys, heads=h, dim=d, k=k, dtype='fp4' if options.fp4 else 'fp8',
               free_bytes=torch.npu.mem_get_info()[0], mode='full', checked='fused',
               baseline_us='', fused_us='', speedup='', chunk_rows='', chunk_baseline_us='',
               chunk_fused_us='', chunk_speedup='', baseline_rounds_us='', fused_rounds_us='', detail='')
    try:
        verify_samples(args, lengths, chain(), k)
    except RuntimeError as exc:
        if not is_oom(exc):
            raise
        row['mode'] = 'baseline_oom'
        row['detail'] = str(exc).splitlines()[0][:320]
    if row['mode'] == 'full':
        baseline, new = time_calls((chain, candidate), options.warmup, options.rounds, options.iterations)
        row.update(checked='both', baseline_us=median(baseline), fused_us=median(new),
                   speedup=median(baseline)/median(new), baseline_rounds_us=json.dumps(baseline),
                   fused_rounds_us=json.dumps(new))
    else:
        torch.npu.empty_cache()
        new, = time_calls((candidate,), options.warmup, options.rounds, options.iterations)
        row.update(fused_us=median(new), fused_rounds_us=json.dumps(new))
        # Measure two identically partitioned calls separately from the native fused time.
        chunk = rows // 2
        while chunk:
            parts = [(slice_queries(args, i, min(i + chunk, rows)), lengths[i:i + chunk])
                     for i in range(0, rows, chunk)]
            def split_chain():
                return torch.cat([reference(part, n, k) for part, n in parts])
            def split_fused():
                return torch.cat([fused(part, k) for part, _ in parts])
            try:
                verify_samples(args, lengths, split_chain(), k)
                verify_samples(args, lengths, split_fused(), k)
                base, new = time_calls((split_chain, split_fused), options.warmup, options.rounds, options.iterations)
                row.update(checked='native fused and both chunked', chunk_rows=chunk,
                           chunk_baseline_us=median(base), chunk_fused_us=median(new),
                           chunk_speedup=median(base)/median(new))
                break
            except RuntimeError as exc:
                if not is_oom(exc):
                    raise
                torch.npu.empty_cache()
                chunk //= 2
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q', type=int, nargs='+', default=[1024, 2048, 8192, 16384, 32768])
    parser.add_argument('--kv', type=int, nargs='+', default=[4096, 8192, 16384, 32768, 65536, 131072, 262144])
    parser.add_argument('--heads', type=int, default=32)
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--topk', type=int, default=512)
    parser.add_argument('--fp4', action='store_true')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--csv', required=True, type=Path)
    opts = parser.parse_args()
    if min(*opts.q, *opts.kv, opts.rounds, opts.iterations) < 1 or opts.warmup < 0:
        parser.error('sizes, rounds and iterations must be positive; warmup must be nonnegative')
    torch.set_num_threads(6)
    with opts.csv.open('x', newline='') as out:
        writer = None
        for q in opts.q:
            for kv in opts.kv:
                torch.npu.empty_cache()
                row = run_shape(q, kv, opts)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
                print(f"Q={q} KV={kv} {row['mode']} baseline_us={row['baseline_us']} "
                      f"fused_us={row['fused_us']:.3f} speedup={row['speedup']} "
                      f"chunk_speedup={row['chunk_speedup']}", flush=True)


if __name__ == '__main__':
    main()
