"""Validate and time paged MQA logits + DeepSelect against fused index-only TopK."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import torch
import deep_gemm

from test_attention import ceil_div, quantize_mqa_tensor
from test_mqa_logits_topk import PAD, check_indices, measure_us


def make_case(rows, kv, heads=32, dim=128, fp4=True, page=128, ascend_layout=False,
              request_tokens=4, contexts=None, max_context_len=None):
    # The last row of each request must contain its maximum context length.
    req = [r // request_tokens for r in range(rows)]
    ragged = contexts is not None
    contexts = [kv] * rows if contexts is None else contexts
    width = kv if max_context_len is None else max_context_len
    assert len(contexts) == rows and 0 <= min(contexts) <= max(contexts) <= width <= kv
    for start in range(0, rows, request_tokens):
        group = contexts[start:start + request_tokens]
        assert group[-1] == max(group)
    logical_pages = ceil_div(kv, page)
    num_pages = (req[-1] + 1) * logical_pages
    torch.manual_seed(47 * rows + kv)
    table = torch.randperm(num_pages, dtype=torch.int32).view(-1, logical_pages)[req].contiguous().npu()
    data_bytes, sf_bytes = dim // (2 if fp4 else 1), dim // 32
    stride = page * (data_bytes + sf_bytes)
    raw = torch.empty((num_pages, stride), device='npu', dtype=torch.uint8)
    # Bound CPU temporaries even for 32 independent 256K caches. Scales are
    # finite UE8M0 encodings. All random FP4 patterns are finite.
    for start in range(0, num_pages, 256):
        count = min(256, num_pages - start)
        x = torch.randint(256, (count, page, data_bytes), dtype=torch.uint8)
        if not fp4:
            x.masked_fill_((x & 127) == 127, 0)
        sf = torch.randint(124, 129, (count, page, sf_bytes), dtype=torch.uint8)
        if ascend_layout:
            x = x.view(count, page, -1, 32).permute(0, 2, 1, 3)
            sf = sf.view(torch.int16).reshape(count, page // 16, 16, -1).permute(0, 1, 3, 2)
            sf = sf.contiguous().view(torch.uint8)
        raw[start:start + count].copy_(torch.cat((x.reshape(count, -1), sf.reshape(count, -1)), dim=1))
    raw = raw.view(num_pages, page, 1, data_bytes + sf_bytes)
    q, sf, _ = quantize_mqa_tensor(torch.randn(rows, 1, heads, dim, dtype=torch.bfloat16), fp4)
    sf = sf.reshape(rows * heads, dim // 64).T.contiguous().npu().T
    q = (q.npu(), sf)
    weights = torch.randn((rows, heads), dtype=torch.bfloat16)
    if ragged:
        weights[-2].fill_(-1)
        weights[-1].zero_()
    lens = torch.tensor(contexts, dtype=torch.int32, device='npu').view(rows, 1)
    requests = torch.tensor(req, dtype=torch.int32, device='npu')
    meta = deep_gemm.get_paged_mqa_logits_metadata(lens, heads, requests)
    return (q, raw, weights.npu(), lens, table, meta, width, requests), lens.view(-1)


def make_calls(args, lengths, k, ascend_layout, baseline_only):
    import deep_select

    def logits():
        return deep_gemm.fp8_fp4_paged_mqa_logits(*args, use_ascend_kv_layout=ascend_layout)

    def select(scores):
        return deep_select.topk(scores, k, end=lengths, sorted_index=True, indices_type=torch.int32,
                                return_value=False)[1]

    def fused():
        return deep_gemm.fp8_fp4_paged_mqa_logits_topk(*args, topk=k, use_ascend_kv_layout=ascend_layout,
                                                       sorted_index=True)

    calls = {'baseline': lambda: select(logits())}
    if not baseline_only:
        calls['fused'] = fused
    return logits, select, calls


def check_result(idx, scores, lengths, k):
    check_indices(idx, scores, lengths, k)
    idx = idx.cpu()
    assert (idx[:, 1:] >= idx[:, :-1]).all(), 'column indices must be ascending, including padding'
    return idx


# Each consecutive group of four rows shares one page table. Cases with few
# requests and long contexts make the scheduler split a request across cores.
EDGE_CASES = (
    (1031, 4, 64, True, 64, False, 1),
    (1025, 12, 128, False, 64, True, 17),
    (513, 32, 128, True, 128, True, 4096),
    (131091, 64, 64, True, 64, True, 4096),
    (65543, 32, 128, False, 128, False, 512),
    (4099, 32, 128, True, 64, False, 512),
    (65539, 32, 128, True, 64, False, 512),
)


def check_edge(kv, h, d, fp4, p, layout, k, contexts, request_tokens, width, baseline_only):
    args, lengths = make_case(len(contexts), kv, h, d, fp4, p, layout, request_tokens, contexts, width)
    logits, _, calls = make_calls(args, lengths, k, layout, baseline_only)
    scores = logits()
    assert scores.shape == (len(contexts), width)
    for name, fn in calls.items():
        idx = check_result(fn(), scores, lengths, k)
        if name == 'fused':
            n = min(k, contexts[-1])
            assert torch.equal(idx[-1, :n], torch.arange(n, dtype=torch.int32)), 'tie break at cutoff'
            assert (idx[-1, n:] == PAD).all()
    print(f'PASS ragged Q={len(contexts)} request_tokens={request_tokens} KV={kv} width={width} '
          f'H={h} D={d} FP4={fp4} page={p} AscendKV={layout} k={k}', flush=True)


def check_edges(baseline_only):
    for kv, h, d, fp4, p, layout, k in EDGE_CASES:
        lens = [0, min(1, k - 1), min(kv, k - 1), min(k, kv), min(kv, k + 1), min(kv, max(k + 1, 513)),
                kv - 1, kv]
        check_edge(kv, h, d, fp4, p, layout, k, lens, 4, kv, baseline_only)

    # Seven consecutive rows per request put odd request starts and core boundaries
    # inside Q groups on the 32-core target. Two entire requests contain no KV.
    for kv, width, k in ((4352, 4099, 512), (9472, 9221, 512), (256, 113, 17)):
        lens = []
        for request in range(21):
            end = width if request == 20 else width - (19 * request + 1) % (width // 5)
            if request in (3, 12):
                end = 0
            lens.extend(max(0, end - offset) for offset in (66, 37, 19, 11, 7, 3, 0))
        check_edge(kv, 32, 128, True, 128, False, k, lens, 7, width, baseline_only)

    # Page-64 decode with an empty request, partial pages and a tied final row.
    lens = [0] * 6 + [0, 511, 512, 513, 32767, 32768] * 15
    check_edge(32768, 32, 128, True, 64, False, 512, lens, 6, 32768, baseline_only)

    # The 129th KV tile has either one or 511 valid indices above uint16 range.
    lens = [65535, 65536, 65537, 66047] * 24
    check_edge(66047, 32, 128, True, 64, False, 512, lens, 1, 66047, baseline_only)


def benchmark(kv, opts):
    args, lens = make_case(opts.q, kv, opts.heads, opts.dim, not opts.fp8, opts.page, opts.ascend_layout,
                           opts.request_tokens)
    logits, select, calls = make_calls(args, lens, opts.topk, opts.ascend_layout, opts.baseline_only)
    scores = logits()
    expected = {name: check_result(fn(), scores, lens, opts.topk) for name, fn in calls.items()}
    same = '' if opts.baseline_only else int((expected['baseline'] == expected['fused']).all(dim=1).sum())
    if opts.stages:
        calls.update(logits=logits, select=lambda: select(scores))
    for _ in range(opts.warmup):
        for fn in calls.values():
            fn()
    torch.npu.synchronize()
    if opts.graph:
        from bench_sparse_mqa_logits_topk import capture_calls
        graphs = {name: capture_calls(fn, opts.iterations) for name, fn in calls.items()}
        for name, value in expected.items():
            torch.testing.assert_close(graphs[name][1].cpu(), value, rtol=0, atol=0)
        torch.npu.synchronize()
    samples = {name: [] for name in calls}
    for r in range(opts.rounds):
        for name in (list(calls) if r % 2 == 0 else list(reversed(calls))):
            deep_gemm._C.npu_sleep(20_000_000)
            t = (measure_us(graphs[name][0].replay, 1) / opts.iterations if opts.graph else
                 measure_us(calls[name], opts.iterations))
            samples[name].append(t)
    row = dict(mode='graph' if opts.graph else 'eager', q=opts.q, kv=kv, heads=opts.heads, head_dim=opts.dim,
               dtype='fp8' if opts.fp8 else 'fp4', page_kv=opts.page, ascend_layout=opts.ascend_layout,
               request_tokens=opts.request_tokens, k=opts.topk, checked_rows=opts.q, identical_index_rows=same,
               rounds=opts.rounds, iterations=opts.iterations)
    row.update({name + '_us': round(median(ts), 3) for name, ts in samples.items()})
    if not opts.baseline_only:
        row['speedup'] = round(median(samples['baseline']) / median(samples['fused']), 4)
    print(' '.join(f'{key}={val}' for key, val in row.items()), flush=True)
    row['samples_us'] = json.dumps(samples)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--q', type=int, default=128)
    p.add_argument('--kv', type=int, nargs='+', default=[1024 << i for i in range(9)])
    p.add_argument('--heads', type=int, default=32)
    p.add_argument('--dim', type=int, default=128, choices=(64, 128))
    p.add_argument('--fp8', action='store_true')
    p.add_argument('--page', type=int, choices=(64, 128), default=128)
    p.add_argument('--ascend-layout', action='store_true')
    p.add_argument('--request-tokens', type=int, default=4)
    p.add_argument('--topk', type=int, default=512)
    p.add_argument('--rounds', type=int, default=9)
    p.add_argument('--iterations', type=int, default=16)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--baseline-only', action='store_true')
    p.add_argument('--graph', action='store_true')
    edges = p.add_mutually_exclusive_group()
    edges.add_argument('--skip-edges', action='store_true')
    edges.add_argument('--edges-only', action='store_true', help='run correctness cases without timing')
    p.add_argument('--stages', action='store_true', help='also time logits and DeepSelect individually')
    p.add_argument('--csv', type=Path)
    opts = p.parse_args()
    if (min(opts.q, *opts.kv, opts.request_tokens, opts.rounds, opts.iterations) < 1 or opts.warmup < 0
            or opts.heads not in range(4, 65, 4) or not 1 <= opts.topk <= 4096):
        p.error('invalid workload dimensions or repetition counts')
    if opts.csv and opts.csv.exists():
        p.error(f'output file already exists: {opts.csv}')
    torch.set_num_threads(6)
    torch.npu.set_device(opts.device)
    if not opts.skip_edges:
        check_edges(opts.baseline_only)
    if opts.edges_only:
        return
    for i, kv in enumerate(opts.kv):
        row = benchmark(kv, opts)
        if opts.csv:
            with opts.csv.open('a' if i else 'x', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=row)
                if not i:
                    writer.writeheader()
                writer.writerow(row)


if __name__ == '__main__':
    main()
