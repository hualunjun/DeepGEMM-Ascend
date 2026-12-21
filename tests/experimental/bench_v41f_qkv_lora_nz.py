"""Compare QKV LoRA with resident ND and FRACTAL_NZ weights on the same device.

Run python tests/experimental/bench_v41f_qkv_lora_nz.py --csv nz.csv.
Only the projection weights change format. Each pass times both a fixed pair
and a rotation through 24 pairs. Conversion is timed separately on the NPU.
"""
import argparse
import csv
from functools import partial
from pathlib import Path
from statistics import median

import torch

import deep_gemm
from bench_v41f_qkv_lora_revisions import measure
from test_v41_flash import init_qkv_case, make_qkv_case
from test_v41f_qkv_lora_nz import as_nz, check_layouts, weight_layouts


def stream_time(fn, samples):
    # A stream interval includes dispatch gaps and allocation overhead that
    # reaches the device. Keep conversion out of the resident kernel timings.
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(samples):
        fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / samples


def benchmark(m, n, passes, samples):
    case = make_qkv_case(m, n)
    init_qkv_case(case)
    case['positions'].copy_(torch.arange(m, dtype=torch.int32) % case['cos_sin'].size(0))
    case['slots'].copy_(torch.arange(m - 1, -1, -1, dtype=torch.int32))
    check_layouts(case)
    replicas = [weight_layouts({key: tuple(t.clone() for t in case[key]) for key in ('qkv_weight', 'q_b_weight')})
                for _ in range(24)]
    layouts = list(replicas[0])
    timings = {}
    for run in range(passes):
        for layout in (layouts if run % 2 == 0 else reversed(layouts)):
            pairs = [replica[layout] for replica in replicas]
            for mode, us in measure(case, pairs, run * len(pairs) // passes, samples).items():
                timings.setdefault((layout, mode), []).append(us)
        print(f'M={m} N={n} pass {run + 1}/{passes}', flush=True)

    def median_time(fn):
        return median(stream_time(fn, samples) for _ in range(passes))

    pack = {key: median_time(partial(as_nz, case[key])) for key in ('qkv_weight', 'q_b_weight')}
    print(f'ND to NZ stream time (us) {pack}')
    fused = partial(deep_gemm.experimental.v41f_qkv_lora, **case)
    resident = {layout: median_time(partial(fused, **replicas[0][layout])) for layout in layouts}

    def pack_and_run():
        fused(qkv_weight=as_nz(case['qkv_weight']), q_b_weight=as_nz(case['q_b_weight']))

    repack = median_time(pack_and_run)
    print(f'Fixed pair stream time (us) {resident}, repack both and run {repack:.3f}')
    for mode in ('fixed', 'rotating'):
        baseline = median(timings['nd_nd', mode])
        for layout in layouts:
            times = timings[layout, mode]
            elapsed = median(times)
            us = sum(value for fmt, value in zip(layout.split('_'), pack.values()) if fmt == 'nz')
            print(f'{mode} {layout} {elapsed:.3f} us ({baseline / elapsed:.4f}x)')
            yield dict(m=m, n=n, weights=mode, layout=layout, samples=samples,
                       kernel_us=elapsed, speedup=baseline / elapsed, pack_us=us,
                       resident_stream_us=resident[layout] if mode == 'fixed' else '',
                       repack_stream_us=repack if mode == 'fixed' and layout == 'nz_nz' else '',
                       pass_means_us=' '.join(f'{t:.6f}' for t in times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--m', type=int, default=96)
    parser.add_argument('--n', type=int, nargs='+', default=[32768, 36864], choices=(32768, 36864))
    parser.add_argument('--passes', type=int, default=6)
    parser.add_argument('--samples', type=int, default=48)
    args = parser.parse_args()
    if not 0 < args.m < 65536 or args.passes < 2 or args.passes % 2 or args.samples < 1 or args.samples % 24:
        parser.error('Use a supported M, an even number of passes and a positive multiple of 24 samples')
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    rows = [row for n in args.n for row in benchmark(args.m, n, args.passes, args.samples)]
    with args.csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
