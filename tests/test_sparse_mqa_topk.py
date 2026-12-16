"""Run with PYTHONPATH=. python3 tests/test_sparse_mqa_topk.py [--bench] [--profile]."""
import argparse
import random
from statistics import median

import torch
import torch_npu  # noqa: F401

import deep_gemm as dg
from test_attention import quantize_mqa_tensor


def make_case(rows, length, capacity, block=8, heads=32, fp4=True, ragged=True, ties=False, batch=1):
    rng = random.Random(47)
    torch.manual_seed(47)
    start, stop, ids, lengths = [], [], [], []
    for row in range(rows):
        s = (row * 3) % block if ragged else 0
        size = (0, 1, block - 1, block, block + 1, 511, 512, 513)[row % 8] if ragged and row % 11 < 8 else length
        size = min(size, length)
        n = (size + block - 1) // block
        # Identical adjacent requests in the benchmark share most of their K blocks.
        chosen = sorted(rng.sample(range(n), min(capacity, n)))
        if not ragged and row % 4 and n >= capacity:
            kept = rng.sample(ids[-1], int(0.8 * capacity))
            remaining = set(range(n)).difference(kept)
            chosen = sorted(kept + rng.sample(sorted(remaining), capacity - len(kept)))
        count = sum(min(block, size - i * block) for i in chosen)
        ids.append(chosen + [-1] * (capacity - len(chosen)))
        start.append(s)
        stop.append(s + size)
        lengths.append(count)
    # Include non-aligned starts crossing a physical block boundary as well.
    if ragged:
        for i in range(1, rows, 2):
            start[i] += block
            stop[i] += block
            ids[i] = [b + 1 if b >= 0 else b for b in ids[i]]
    # Place each request in a disjoint part of a single token-major KV tensor.
    request_blocks = (max(stop) + block - 1) // block
    for i in range(rows):
        base = (i * batch // rows) * request_blocks
        start[i] += base * block
        stop[i] += base * block
        ids[i] = [b + base if b >= 0 else b for b in ids[i]]
    tokens = max(1, max(stop))
    q, qs, _ = quantize_mqa_tensor(torch.randn(rows, heads, 128, dtype=torch.bfloat16), fp4)
    kv, ks, _ = quantize_mqa_tensor(torch.randn(tokens, 128, dtype=torch.bfloat16), fp4)
    w = torch.randn(rows, heads, dtype=torch.bfloat16)
    if ties:
        w.zero_()
    starts, ends, blocks, valid = [torch.tensor(x, dtype=torch.int32, device='npu') for x in (start, stop, ids, lengths)]
    q, qs, kv, ks, w = [x.to('npu') for x in (q, qs, kv, ks, w)]
    meta = dg.get_sparse_mqa_logits_metadata(starts, ends, tokens, blocks, q.dtype, block)
    args = ((q, qs), (kv, ks), w, meta, capacity, block)
    return args, starts, blocks, valid


def check(case, k):
    args, starts, blocks, valid = case
    block = args[-1]
    logits = dg.fp8_fp4_sparse_mqa_logits(*args).cpu()
    values, indices = dg.sparse_mqa_logits_topk(*args, k)
    compact = dg.fp8_fp4_sparse_mqa_logits_topk(*args, k).cpu()
    assert compact.dtype == torch.int32 and compact.shape == indices.shape
    assert values.dtype == torch.bfloat16 and indices.dtype == torch.int32
    assert values.shape == indices.shape == (len(starts), k)
    values, indices = values.cpu(), indices.cpu()
    starts, blocks = starts.cpu(), blocks.cpu()
    for row, n in enumerate(valid.cpu().tolist()):
        count = min(n, k)
        pos = torch.arange(n)
        keys = blocks[row, pos // block] * block + starts[row] % block + pos % block
        scores = logits[row, :n]
        # Stable descending by score, then emit in ascending global token order.
        best = scores.float().argsort(descending=True, stable=True)[:count].sort().values
        actual = indices[row, :count]
        assert (indices[row, count:] == -1).all() and values[row, count:].isneginf().all(), (row, n, k, 'padding')
        assert (actual[1:] > actual[:-1]).all(), (row, n, k, 'order', actual[:16])
        offsets = torch.searchsorted(keys, actual)
        assert (offsets < n).all() and torch.equal(keys[offsets], actual), (row, n, k, 'invalid index', actual[:16])
        assert torch.equal(compact[row, :count].long(), offsets), (row, n, k, 'compact index')
        assert (compact[row, count:] == torch.iinfo(torch.int32).max).all(), (row, n, k, 'compact padding')
        assert torch.equal(scores[offsets], values[row, :count]), (row, n, k, 'value/index pairing')
        # Equal-valued boundary elements are interchangeable.
        assert torch.equal(scores[best].sort().values, values[row, :count].sort().values), (row, n, k, 'incorrect topk')
    print('PASS', tuple(logits.shape), 'K', k, 'cores', min(len(starts), dg.get_num_sms()), flush=True)


def time_us(fn, iters=20):
    for _ in range(4):
        fn()
    torch.npu.synchronize()
    durations = []
    for _ in range(5):
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        begin.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        durations.append(begin.elapsed_time(end) * 1000 / iters)
    return round(median(durations), 2)


def report_work(logits, metadata, block, k, capacity):
    """Replay pool occupancy from actual device metadata outside the timed region."""
    import numpy as np

    words = metadata.cpu().numpy().view(np.uint32)
    offsets = words[:8].view(np.uint64) // 4
    schedule = words[int(offsets[3]):].reshape(-1, 2).tolist()
    headers = words[128:128 + 2 * len(logits)].reshape(-1, 2).tolist()
    stride = (logits.shape[1] + 511) // 512
    ranges = words[int(offsets[2]):][:len(logits) * stride * 12].reshape(-1, 12)
    raw = logits.cpu().view(torch.int16).numpy().view(np.uint16)
    scores = raw ^ np.where(raw >= 32768, 0xffff, 0x8000).astype(np.uint16)
    align = (k + 15) // 16 * 16
    total = accepted = rebuilds = partials = eager = 0
    for (group, left), (stop, right) in zip(schedule, schedule[1:]):
        while group < stop or (group == stop and left < right):
            blocks, rows = headers[group]
            splits = (blocks * block + 511) // 512
            end = right if group == stop else splits
            if left or end < splits:
                partials += rows
            for row in range(rows):
                pool = np.zeros(capacity, dtype=np.uint16)
                size = threshold = 0
                for r in ranges[group * stride + left:group * stride + end, row].tolist():
                    col, count = r & 65535, r >> 16
                    if not count:
                        continue
                    if size + count > capacity or (size >= k + 512 and not threshold):
                        pool[:size].partition(size - k)
                        threshold = pool[size - k]
                        pool[:k] = pool[size - k:size].copy()
                        pool[k:align] = 0
                        size = align
                        rebuilds += 1
                    keys = scores[group + row, col:col + count]
                    passing = keys[keys > threshold]
                    pool[size:size + len(passing)] = passing
                    size += len(passing)
                    total += count
                    accepted += len(passing)
                    eager += 1
                rebuilds += 1
            group += rows
            left = 0
    print(f'CPU replay: {accepted}/{total} admitted, {rebuilds} local selections, '
          f'{eager} nonempty splits across rows, {partials} partial rows, '
          f'{8 * align * partials} bytes of candidate reads+writes')


def benchmark(rows, k, profile, stats):
    import deep_select
    args, starts, blocks, valid = make_case(rows, 65536, 2048, ragged=False)

    def plain():
        return dg.fp8_fp4_sparse_mqa_logits(*args)

    def fused():
        return dg.sparse_mqa_logits_topk(*args, k)

    def separate():
        return deep_select.topk(plain(), k, end=valid, sorted_index=True, indices_type=torch.int32,
                                idx_oob_fill_value=-1)

    def mapped():
        values, idx = separate()
        # Benchmark rows are full and zero-based.
        return values, blocks.gather(1, (idx // 8).long()) * 8 + idx % 8

    check((args, starts, blocks, valid), k)
    expected, expected_idx = mapped()
    actual, actual_idx = fused()
    expected, expected_idx = expected.cpu(), expected_idx.cpu()
    actual, actual_idx = actual.cpu(), actual_idx.cpu()
    assert torch.equal(expected.sort().values, actual.sort().values)
    # Strictly better-than-cutoff entries must have the same global indices.
    cutoff = expected.amin(dim=1, keepdim=True)
    assert torch.equal(expected_idx[expected > cutoff], actual_idx[actual > cutoff])
    for name, fn in [('plain', plain), ('plain+DeepSelect', separate), ('plain+DeepSelect+map', mapped), ('fused', fused)]:
        print(f'T={rows} K={k} {name} {time_us(fn)} us', flush=True)
    if stats:
        capacity = 2816 if k <= 512 else 2048 if k <= 1024 else 3328 if k <= 2048 else 5120
        report_work(plain(), args[3], args[-1], k, capacity)
    if profile:
        from deep_gemm.testing.bench import bench_msprof
        for name, fn in [('plain', plain), ('fused', fused)]:
            p = bench_msprof(fn, kernel_names='sparse_mqa_logits_impl', num_tests=15, flush_l2=False)
            print(name, vars(p), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--bench', action='store_true')
    p.add_argument('--profile', action='store_true')
    p.add_argument('--stats', action='store_true', help='replay benchmark metadata on CPU')
    p.add_argument('--rows', type=int, default=1024)
    p.add_argument('--k', type=int, default=512)
    opt = p.parse_args()
    torch.set_num_threads(4)
    cores = dg.get_num_sms()
    try:
        if opt.bench or opt.profile or opt.stats:
            benchmark(opt.rows, opt.k, opt.profile, opt.stats)
            return
        dg.set_num_sms(1)
        single = make_case(4, 8192, 1024, ragged=False)
        check(single, 512)
        for invalid in (0, 4097):
            try:
                dg.sparse_mqa_logits_topk(*single[0], invalid)
            except (ValueError, RuntimeError) as e:
                assert 'topk' in str(e)
            else:
                raise AssertionError(f'accepted K={invalid}')
        check(make_case(4, 65536, 4096, ragged=False), 512)
        dg.set_num_sms(min(8, cores))
        check(make_case(9, 65536, 2048), 512)
        if opt.smoke:
            return
        ragged = make_case(19, 32771, 2048)
        for k in (1, 17, 127, 511, 512, 513, 1024, 2048, 4096):
            check(ragged, k)
        check(make_case(9, 65536, 2048, ties=True), 511)
        check(make_case(19, 65536, 4096), 4095)
        check(make_case(3, 0, 16), 17)
        for length in (129, 257, 385):
            check(make_case(1, length, 64, ragged=False), 127)
        check(make_case(13, 8195, 1024, ragged=False, batch=3), 511)
        check(make_case(21, 16387, 1024, batch=5), 513)
        check(make_case(1, 513, 65, 8, 4, False, False), 127)
        check(make_case(11, 16385, 1024, 16, 12, True), 513)
        check(make_case(9, 65535, 2048, 16, 32, False), 4096)
        dg.set_num_sms(cores)
        # Whole rows, including an empty group, an unaligned tail, ties,
        # a second wave of groups and the first capacity over the UB limit.
        check(make_case(7, 0, 128), 512)
        check(make_case(129, 8192, 256, ties=True), 512)
        check(make_case(96, 32767, 1024), 512)
        check(make_case(96, 32777, 1025, ragged=False), 512)
        for batch, seq in [(1, 96), (96, 1), (16, 6), (8, 6)]:
            check(make_case(batch * seq, 4096, 128, ragged=False, batch=batch), 512)
        check(make_case(37, 131073, 4096), 2048)
        check(make_case(129, 16381, 1024, 8, 32, False), 512)
    finally:
        dg.set_num_sms(cores)


if __name__ == '__main__':
    main()
