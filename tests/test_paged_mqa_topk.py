"""NPU checks for fused paged MQA. Run directly, add --bench for DeepSelect."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import time

import torch
import torch_npu  # noqa: F401

import deep_gemm as dg
from pmqa_topk_golden import PAD, select
from test_attention import quantize_mqa_tensor


def inputs(requests, page=64, ascend=False, fp4=True, heads=32, dim=128, ties=False, seed=123, cache=None,
           shared_prefix_pages=0):
    torch.manual_seed(seed)
    lengths = torch.tensor([n for req in requests for n in req], dtype=torch.int32).view(-1, 1)
    ids = torch.tensor([i for i, req in enumerate(requests) for _ in req], dtype=torch.int32)
    rows = len(ids)
    width = int(lengths.max())
    pages = max(1, (width + page - 1) // page)
    num_pages = len(requests) * pages
    # A padded row stride and a nonmonotonic physical page map.
    table = torch.empty((rows, pages + 3), dtype=torch.int32)
    table[:, :pages] = torch.randperm(num_pages, dtype=torch.int32).view(-1, pages)[ids.long()]
    if shared_prefix_pages:
        assert 0 < shared_prefix_pages <= pages
        table[:, :shared_prefix_pages] = table[:1, :shared_prefix_pages].clone()
    q, qs, _ = quantize_mqa_tensor(torch.randn(rows, 1, heads, dim, dtype=torch.bfloat16), fp4)
    weights = torch.randn(rows, heads + 4, dtype=torch.bfloat16)
    if ties:
        weights.zero_()
    if cache is not None:
        assert fp4 and page == 64 and dim == 128 and not ascend and len(cache) >= num_pages
        cache = cache[:num_pages]
    else:
        # Generate large KV caches in bounded chunks.
        cache = torch.empty(num_pages, page, 1, dim // (2 if fp4 else 1) + dim // 32, dtype=torch.uint8)
        for chunk in cache.split(32768 // page):
            n = len(chunk)
            kv, sf, _ = quantize_mqa_tensor(torch.randn(n, page, dim, dtype=torch.bfloat16), fp4)
            if ascend:
                kv = kv.reshape(n, page, -1, 32).transpose(1, 2).contiguous()
                sf = sf.reshape(n, page // 16, 16, -1).transpose(2, 3).contiguous()
            chunk.view(n, -1).copy_(torch.cat([x.view(torch.uint8).view(n, -1) for x in (kv, sf)], 1))
    q, qs, weights, cache, lengths, table, ids = [
        x.npu() for x in (q, qs, weights, cache, lengths, table, ids)]
    metadata = dg.get_paged_mqa_logits_metadata(lengths, heads, ids)
    return (q, qs), cache, weights[:, :heads], lengths, table[:, :pages], metadata, width, ids


def check(args, k, ascend=False):
    actual = dg.paged_mqa_logits_topk(*args, k, ascend).cpu()
    assert actual.dtype == torch.int32 and tuple(actual.shape) == (len(args[3]), k)
    again = dg.fp8_fp4_paged_mqa_logits_topk(*args, k, ascend).cpu()
    assert torch.equal(again, actual)
    logits = dg.fp8_fp4_paged_mqa_logits(*args, ascend).cpu() if args[6] else None
    for row, n in enumerate(args[3].flatten().cpu().tolist()):
        take = min(n, k)
        assert (actual[row, take:] == PAD).all(), (row, n, actual[row])
        if take:
            # Compare valid scores from unfused PMQA, including signed-zero ties.
            ref = select(logits[row, :n].tolist(), k)
            assert actual[row].tolist() == ref, (row, n, k, actual[row], ref)
    return actual


def smoke(idle_card=None):
    for requests in ([[0], [7, 67, 514, 4099], [1007]], [[4050, 4099, 4100]] * 16):
        wait_for_idle(idle_card)
        args = inputs(requests)
        check(args, 512)
        print('PASS', len(args[3]), args[6], flush=True)


def regression(idle_card=None):
    smoke(idle_card)
    cases = [
        ([[0], [0, 0]], {}, (1, 511)),
        ([[9, 127, 255, 256, 257], [512], [513]], {}, (1, 7, 127, 511, 512, 4096)),
        ([[131072]], {}, (1, 257, 512, 1025, 4096)),
        ([[0, 2047, 65535, 65536, 65537, 131071]], {}, (17, 512, 4096)),
        ([[5432, 10000], [131072]], dict(ties=True), (1, 513, 4096)),
        ([[0], [127], [513, 2051]] * 9, {}, (1, 255, 1024, 4096)),
        ([[131072] * 33], {}, (512, 4096)),
        ([[1, 127, 512, 513, 16383, 16384]] * 8, {}, (512,)),
        # B8 S6 shares pages across cores. Exercise both request boundaries,
        # different lengths within a pair, and the independent-request fallback.
        ([[16384] * 6] * 8, {}, (512,)),
        ([[1, 511, 512, 8193, 14336, 16383]] * 8, dict(ties=True), (512,)),
        ([[14336]] * 48, {}, (512,)),
        ([[16384] * 48], {}, (512,)),
        # Split-KV six-query blocks. Both half tiles can become inactive
        # independently. Include a short final block and K fallbacks.
        ([[32768] * 6] * 8, {}, (512,)),
        ([[0, 511, 512, 513, 8193, 32771]] * 8, {}, (511, 512, 513)),
        ([[1, 513, 16385, 32768, 65536, 65537]] * 8, dict(ties=True), (512,)),
        ([[0], [511, 513], [1, 2, 65537], [7, 63, 127, 513, 8193],
          [1, 513, 1023, 1024, 16385, 65536, 65541]] * 2, {}, (512,)),
        # Change from six-row to four-row blocks inside one batch.
        ([[0, 511, 512, 8193, 32769, 65537], [512, 513, 65539],
          [1, 8192, 16384, 32769, 65539, 65541, 65546]] * 3, {}, (512,)),
        ([[32769] * 48], {}, (512,)),
        ([[32769]] * 48, {}, (512,)),
        # Independent decode rows. Alternate AIV-assisted full splits and
        # AIC-only tails, including across requests in the same SF pipeline.
        ([[32768]] * 96, {}, (512,)),
        ([[0], [511], [512], [513], [32767], [32768], [32769], [33791]] * 12, {}, (512,)),
        ([[511], [530, 32768], [32768], [1], [32769]] * 16, {}, (511, 512, 513)),
        ([[32768] * 6] * 16, {}, (512,)),
        # Forked Decode: distinct request IDs share a prefix. Lengths move
        # within a core and the last split can be visited before the wrap.
        ([[32846 + b + i // 2 for i in range(6)] for b in range(16)],
         dict(shared_prefix_pages=511), (512,)),
        ([[32767, 32768, 32769, 32770, 32771, 32772]] * 16,
         dict(shared_prefix_pages=511, ties=True), (512,)),
        # A single matching first page is only a hint. All other pages
        # diverge, including the partial last page.
        ([[8193, 8194, 8703]] * 32, dict(shared_prefix_pages=1), (512,)),
        ([[65533, 65534, 65535]] * 32, dict(shared_prefix_pages=2), (512,)),
        # T=96 keeps whole-row ownership on 32 cores, including at the
        # 16-bit column boundary. Mix partial splits and rows shorter than K.
        ([[0, 511, 8192], [1, 8192, 8193], [513, 9729, 16384], [0, 65535, 65536],
          [512, 65536, 65537], [1, 2, 8193], [127, 513, 65535], [0, 0, 16383]] * 4, {}, (512,)),
        ([[511, 8193, 16384]] * 32, dict(ties=True), (512,)),
        ([[8193, 9217, 16383]] * 32, dict(page=128, ascend=True), (512,)),
        # Shared pages, including a non-power-of-two split count and equal
        # scores across the wrap. The earliest logical columns must win.
        ([[10240] * 96], dict(ties=True), (512,)),
        ([[16384] * 96], {}, (512,)),
        # FP8 uses 256-token splits. With 33 splits a rotated prefix can
        # contain only 256 columns, so its padding must lose to valid scores.
        ([[8448] * 96], dict(fp4=False), (512,)),
        ([[65536] * 96], {}, (512,)),
        ([[16385] * 96], {}, (512,)),
        ([[8192, 16384, 16385, 32769, 65541, 65548]] * 8, {}, (512,)),
        ([[0, 63, 512, 16383, 16384]] * 20, dict(ties=True), (512,)),
        ([[65537] * 96], {}, (512,)),
        ([[0, 63, 64, 129, 513, 65537]], dict(page=128, ascend=True), (7, 512, 2049)),
        ([[33, 65, 127, 129, 511, 728, 1025]], dict(heads=12, dim=64), (31, 513)),
        ([[751, 1303, 1409]] * 11, dict(fp4=False, page=128), (1, 512)),
        ([[12, 64, 513, 8203]], dict(fp4=False, ascend=True), (15, 512)),
        ([[1, 67, 4099]], dict(heads=64, page=128), (63, 4096)),
    ]
    for requests, options, ks in cases:
        wait_for_idle(idle_card)
        args = inputs(requests, **options)
        for k in ks:
            check(args, k, options.get('ascend', False))
            print('PASS', len(args[3]), args[6], k, options, flush=True)
    for k in (0, 4097):
        try:
            dg.paged_mqa_logits_topk(*args, k)
        except RuntimeError as exc:
            assert 'topk' in str(exc)
        else:
            raise AssertionError(f'invalid k={k} accepted')


def time_us(fn, rounds=7, iters=20):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(rounds):
        begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        if hasattr(dg._C, 'npu_sleep'):
            dg._C.npu_sleep(3000000)
        begin.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        times.append(round(begin.elapsed_time(end) * 1000 / iters, 4))
    return times


def benchmark_cache(opt):
    if opt.kv_file:
        data, scales = torch.load(opt.kv_file, weights_only=True, mmap=True, map_location='cpu')
    else:
        # Reproduce the seed-47 MXFP4 KV pool used for the sparse benchmarks.
        torch.manual_seed(47)
        tokens = 96 * max(opt.kv) * 1024
        data = torch.empty(tokens, 64, dtype=torch.int8)
        scales = torch.empty(tokens, 2, dtype=torch.int16)
        for d, sf in zip(data.split(32768), scales.split(32768)):
            x = torch.randn(len(d), 128, dtype=torch.bfloat16)
            d[:], sf[:], _ = quantize_mqa_tensor(x, True)
    cache = torch.cat([t.view(torch.uint8).view(len(t) // 64, -1) for t in (data, scales)], 1)
    return cache.view(-1, 64, 1, 68).npu()


def wait_for_idle(card):
    """Yield between cases on a shared 950DT. Use the physical device ID."""
    if card is None:
        return
    idle = 0
    for _ in range(120):
        time.sleep(1)
        info = subprocess.check_output(['npu-smi', 'info', '-t', 'usages', '-i', str(card)],
                                       text=True, timeout=15)
        samples = [int(line.split()[-1]) for line in info.splitlines()
                   if 'Aicore Usage Rate' in line or 'Aivector Usage Rate' in line]
        if len(samples) != 2:
            raise RuntimeError('npu-smi did not report AIC and AIV utilization')
        idle = idle + 1 if max(samples) == 0 else 0
        if idle >= 3:
            return
    raise TimeoutError(f'No idle window on card {card}')


def benchmark(opt):
    if not opt.profile:
        import deep_select
    wait_for_idle(opt.idle_card)
    cache = benchmark_cache(opt)
    results = []
    for b, s in ((1, 96), (96, 1), (16, 6), (8, 6), (1, 1)):
        for size in opt.kv:
            wait_for_idle(opt.idle_card)
            width = 1024 * size
            args = inputs([[width] * s] * b, cache=cache, seed=47 + width + b * s)
            valid = args[3].flatten()

            def fused():
                return dg.paged_mqa_logits_topk(*args, 512)

            def plain():
                return dg.fp8_fp4_paged_mqa_logits(*args)

            def chain():
                return deep_select.topk(plain(), 512, end=valid, sorted_index=True,
                                        indices_type=torch.int32, return_value=False)[1]

            if opt.profile:
                from deep_gemm.testing.bench import bench_msprof, close_persistent_profiler
                profile = {}
                for name, fn in [('plain', plain), ('fused', fused)]:
                    sample = bench_msprof(fn, kernel_names='paged_mqa_logits_impl',
                                          num_tests=15, flush_l2=False)
                    profile[name] = vars(sample)
                    print(f'B{b}S{s} {size}K', name, sample, flush=True)
                close_persistent_profiler()
                results.append(dict(batch=b, seq=s, kv_k=size, profile=profile))
                if opt.output:
                    opt.output.write_text(json.dumps(results, indent=2) + '\n')
                continue

            actual, reference = fused().cpu(), chain().cpu()
            assert torch.equal(actual, fused().cpu())
            scores = plain().cpu().float()
            top = scores.topk(512, dim=1).values
            for out in (actual, reference):
                assert out.shape == (b*s, 512) and out.min() >= 0 and out.max() < width
                assert (out[:, 1:] > out[:, :-1]).all()
                assert torch.equal(scores.gather(1, out.long()).sort(descending=True).values, top)
            overlap = [len(set(a) & set(r)) / 512 for a, r in zip(actual.tolist(), reference.tolist())]
            assert min(overlap) > .95, (b, s, size, min(overlap))
            times = {key: time_us(fn) for key, fn in [('plain', plain), ('fused', fused), ('chain', chain)]}
            ratio = median(times['chain']) / median(times['fused'])
            results.append(dict(batch=b, seq=s, kv_k=size, min_overlap=min(overlap),
                                mean_overlap=sum(overlap)/len(overlap), samples_us=times, speedup=ratio))
            print(f'B{b}S{s} {size}K overlap {min(overlap):.4%} plain/fused/chain',
                  *(round(median(t), 2) for t in times.values()), f'{ratio:.2f}x', flush=True)
            if opt.output:
                opt.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--profile', action='store_true', help='measure AIC/AIV counters separately')
    parser.add_argument('--kv', nargs='+', type=int, default=[4, 8, 16, 32, 64, 128])
    parser.add_argument('--kv-file', type=Path, help='optional pre-quantized MXFP4 (data, scales) pool')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--idle-card', type=int, help='wait between cases for an idle physical NPU')
    options = parser.parse_args()
    if options.bench or options.profile:
        benchmark(options)
    else:
        regression(options.idle_card)
