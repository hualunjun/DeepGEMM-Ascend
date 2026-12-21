"""Check and profile ND, FRACTAL_NZ and explicitly packed FP8 weights.

Run after rebuilding deep_gemm:
    python tests/experimental/test_v41f_wv_o_proj_nz.py --m 96 127 192 513 --bench

Pack only the data tensor of each (data, scale) pair, once when loading the
weights. Wv and O can use different formats. The scales keep their MN strides.
"""

from argparse import ArgumentParser
from itertools import cycle
from statistics import median
from time import perf_counter_ns

import torch
import torch_npu

import deep_gemm
from deep_gemm.testing import bench_msprof
from test_v41_flash import (assert_bitwise_equal, check_o_proj_alignment, check_o_proj_reference,
                            fill_fp8_pair, make_o_proj_case)


KEYS = ('wv_weight', 'o_weight')
OP = deep_gemm.experimental.v41f_wv_o_proj


def pack_nz(w):
    """Rearrange contiguous ND bytes into explicit [..., K/32, N/16, 16, 32] panels."""
    *batch, n, k = w.shape
    blocks = w.view(torch.uint8).reshape(*batch, n // 16, 16, k // 32, 32)
    return blocks.movedim(-2, -4).contiguous().view(w.dtype)


def native_nz(w):
    return torch_npu.npu_format_cast(w, 29)


def make_weights(seed):
    case = make_o_proj_case(1)
    for i, key in enumerate(KEYS):
        fill_fp8_pair(case[key], seed + i)
    return {key: case[key] for key in KEYS}


def convert(weights, layout, pack):
    result = {}
    for key, flag in zip(KEYS, layout):
        w, sf = weights[key]
        result[key] = (pack(w) if flag == 'Z' else w, sf)
    return result


def expect_invalid(case):
    try:
        OP(**case)
    except (ValueError, RuntimeError):
        return
    raise AssertionError('invalid weight accepted')


def check_formats(case, weights):
    OP(**case)
    check_o_proj_reference(case)
    gold = case['y'].cpu()
    for pack in (pack_nz, native_nz):
        both = convert(weights[0], 'ZZ', pack)
        if pack is native_nz:
            for w, _ in both.values():
                assert 'FRACTAL_NZ' in str(torch_npu.get_npu_format(w))
        for layout in ('ZN', 'NZ', 'ZZ'):
            args = dict(case)
            for key, flag in zip(KEYS, layout):
                if flag == 'Z':
                    args[key] = both[key]
            args['y'].fill_(float('nan'))
            OP(**args)
            assert_bitwise_equal(args['y'], gold)

        if pack is pack_nz:
            check_o_proj_alignment(args)
            for key in KEYS:
                w, sf = both[key]
                expect_invalid(dict(args, **{key: (w.flatten(-2), sf)}))
                expect_invalid(dict(args, **{key: (w, sf.contiguous())}))

        # Replay against the same storage after replacing both FP8 data and scales.
        for key, (w, sf) in both.items():
            args[key] = (w, sf.clone())
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            OP(*args.values())
        replacement = convert(weights[1], 'ZZ', pack)
        for key in KEYS:
            args[key][0].copy_(replacement[key][0])
            args[key][1].copy_(replacement[key][1])
        ref = dict(case, **weights[1], y=torch.empty_like(case['y']))
        OP(**ref)
        args['y'].fill_(float('nan'))
        graph.replay()
        assert_bitwise_equal(args['y'], ref['y'])
        print(f"M={len(gold)} {pack.__name__} mixed layouts and updated graph replay passed", flush=True)


def pack_time_us(weights, layout):
    elapsed = []
    for i in range(12):
        torch.npu.synchronize()
        start = perf_counter_ns()
        packed = convert(weights[i % len(weights)], layout, native_nz)
        torch.npu.synchronize()
        elapsed.append((perf_counter_ns() - start) / 1000)
        del packed
    return median(elapsed[4:])


def benchmark(case, weights, rounds):
    layouts = ['NN', 'ZN', 'NZ', 'ZZ']
    packing = {key: pack_time_us(weights, key) for key in layouts[1:]}
    calls = {key: [dict(case, **convert(w, key, native_nz)) for w in weights] for key in layouts}
    samples = {key: [] for key in layouts}
    for i in range(rounds):
        shift = i % len(layouts)
        for key in layouts[shift:] + layouts[:shift]:
            it = cycle(calls[key])
            profile = bench_msprof(lambda: OP(**next(it)), kernel_names='v41f_wv_o_proj_kernel',
                                   num_warmups=4, num_tests=24, flush_l2=False, backend='persistent')
            samples[key].append(profile.dur_us)
    for key, times in samples.items():
        us = median(times)
        print(f"M={len(case['y'])} Wv/O={key} kernel={us:.3f} us "
              f"speedup={median(samples['NN']) / us:.4f}x pack={packing.get(key, 0):.1f} us", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--m', type=int, nargs='+', default=[96])
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--rounds', type=int, default=8)
    args = parser.parse_args()
    if min(args.m) < 1 or args.rounds < 1:
        parser.error('M and rounds must be positive')
    weights = [make_weights(2027 + i * 211) for i in range(4 if args.bench else 2)]
    for m in args.m:
        case = make_o_proj_case(m)
        case.update(weights[0])
        fill_fp8_pair(case['x'], 2026)
        check_formats(case, weights)
        if args.bench:
            benchmark(case, weights, args.rounds)


if __name__ == '__main__':
    main()
