"""Compare V41F QKV LoRA device time against the headers of a baseline checkout."""
import argparse
import csv
from functools import partial
from itertools import cycle
from pathlib import Path
from statistics import median

import torch

import deep_gemm
from deep_gemm.testing import bench_msprof
from test_v41_flash import check_qkv_reference, init_qkv_case, make_qkv_case


def measure(case, replicas, fixed_index, samples):
    fused = partial(deep_gemm.experimental.v41f_qkv_lora, **case)

    def time_call(fn):
        profile = bench_msprof(fn, kernel_names='v41f_qkv_lora_kernel', num_warmups=12,
                               num_tests=samples, flush_l2=False, backend='fast')
        return profile.dur_us

    fixed = partial(fused, **replicas[fixed_index])
    rotation = cycle(replicas)
    return {'fixed': time_call(fixed), 'rotating': time_call(lambda: fused(**next(rotation)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-root', type=Path, required=True, help='Baseline DeepGemm-Ascend checkout')
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--m', nargs='+', type=int, default=[1, 48, 64, 96, 128])
    parser.add_argument('--n', nargs='+', type=int, choices=(32768, 36864), default=[32768, 36864])
    parser.add_argument('--passes', type=int, default=4)
    parser.add_argument('--samples', type=int, default=24)
    args = parser.parse_args()
    if min(args.m) < 1 or args.passes < 2 or args.samples < 1:
        parser.error('Use positive token/sample counts and at least two passes')
    baseline = args.baseline_root.resolve() / 'deep_gemm'
    current = Path(deep_gemm.__file__).resolve().parent
    header = Path('include/deep_gemm/experimental/v41f_qkv_lora.hpp')
    if not (baseline / header).is_file() or (baseline / header).read_bytes() == (current / header).read_bytes():
        parser.error('The baseline checkout must contain a different V41F QKV LoRA kernel')

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    rows = []
    weights = {}
    try:
        for n in args.n:
            cases = {}
            for m in args.m:
                case = make_qkv_case(m, n)
                init_qkv_case(case, weight_cache=weights)
                # Include the KV update for decode, including the single-token case.
                case['positions'].copy_(torch.arange(m, dtype=torch.int32) % case['cos_sin'].size(0))
                case['slots'].copy_(torch.arange(m - 1, -1, -1, dtype=torch.int32))
                cases[m] = case

            # The 24 independent weight pairs occupy >1 GiB. Both arms use the
            # same addresses. Vary the resident pair across passes to sample allocation placement.
            replicas = [{key: tuple(x.clone() for x in case[key]) for key in ('qkv_weight', 'q_b_weight')}
                        for _ in range(24)]
            snapshots = {}
            timings = {}
            for run in range(args.passes):
                arms = [('baseline', baseline), ('optimized', current)]
                for name, root in (arms if run % 2 == 0 else reversed(arms)):
                    torch.npu.synchronize()
                    deep_gemm._C.init(deep_gemm.__version__, str(root))
                    for m, case in cases.items():
                        if run == 0:
                            case['cache'].fill_(0x35)
                            case['q'].fill_(float('nan'))
                            deep_gemm.experimental.v41f_qkv_lora(**case)
                            check_qkv_reference(case)
                            if name == 'baseline':
                                snapshots[m] = (case['q'].cpu(), case['cache'].cpu())
                            else:
                                for key, expected in zip(('q', 'cache'), snapshots[m]):
                                    if not torch.equal(case[key].cpu(), expected):
                                        raise AssertionError(f'{key} differs from baseline for M={m}, N={n}')
                        pair = measure(case, replicas, run * len(replicas) // args.passes, args.samples)
                        for mode, us in pair.items():
                            timings.setdefault((m, mode, name), []).append(us)
                print(f'N={n} pass {run + 1}/{args.passes} complete', flush=True)
            for m in args.m:
                for mode in ('fixed', 'rotating'):
                    before = timings[m, mode, 'baseline']
                    after = timings[m, mode, 'optimized']
                    a, b = median(before), median(after)
                    rows.append(dict(tokens=m, output_width=n, weights=mode, samples_per_pass=args.samples,
                                     baseline_us=a, optimized_us=b, speedup=a / b,
                                     baseline_passes_us=' '.join(f'{us:.4f}' for us in before),
                                     optimized_passes_us=' '.join(f'{us:.4f}' for us in after)))
                    print(f'M={m} N={n} {mode}: {a:.3f} -> {b:.3f} us ({a / b:.3f}x)', flush=True)
    finally:
        torch.npu.synchronize()
        deep_gemm._C.init(deep_gemm.__version__, str(current))
    with args.csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
