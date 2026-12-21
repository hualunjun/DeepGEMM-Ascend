"""Compare unfused V41F QKV LoRA stages with the fused kernel on valid decode slots.

Run python tests/experimental/bench_v41f_qkv_lora.py --csv results.csv.
Times are medians of device-task durations with resident weights. Inter-kernel
gaps and the one-time preparation of constant norm weights and RoPE tables are excluded.
"""
import argparse
import csv
import tempfile
from functools import partial
from pathlib import Path
from statistics import median

import torch
import torch_npu
from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

import deep_gemm
from test_v41_flash import assert_close, check_qkv_reference, init_qkv_case, make_qkv_case


def quantize(values):
    data, scales = torch_npu.npu_dynamic_mx_quant(values, dst_type=torch.float8_e4m3fn, scale_alg=1)
    return data, scales.view(torch.uint8).reshape(values.size(0), -1)


class SplitQKV:
    def __init__(self, case):
        self.case = case
        self.m = case['q'].size(0)
        self.qkv = torch.empty((self.m, 1792), dtype=torch.bfloat16, device=case['q'].device)
        self.q_gamma = case['q_norm_weight'] * 2
        cos, sin = case['cos_sin'].chunk(2, dim=-1)
        self.cos = cos.repeat_interleave(2, dim=-1)
        self.sin = sin.repeat_interleave(2, dim=-1)

    def down(self):
        deep_gemm.fp8_gemm_nt(self.case['x'], self.case['qkv_weight'], self.qkv, recipe=(1, 1, 32))

    def q_norm(self):
        self.qa = torch_npu.npu_rms_norm(self.qkv[:, :1280].contiguous(), self.q_gamma, self.case['eps'])[0]

    def q_quant(self):
        data, scales = quantize(self.qa)
        self.q_pair = data, scales.view(torch.int16).T.contiguous().T

    def kv_norm(self):
        self.kv = torch_npu.npu_rms_norm(self.qkv[:, 1280:].contiguous(), self.case['kv_norm_weight'], self.case['eps'])[0]

    def rope(self):
        positions = self.case['positions']
        cos = self.cos.index_select(0, positions).view(self.m, 1, 1, 64)
        sin = self.sin.index_select(0, positions).view(self.m, 1, 1, 64)
        tail = self.kv[:, 448:].float().reshape(self.m, 1, 1, 64)
        rotated = torch_npu.npu_rotary_mul(tail, cos, sin, rotary_mode='interleave')
        self.rotated = torch.cat((self.kv[:, :448], rotated.view(self.m, 64).bfloat16()), dim=-1)

    def kv_quant(self):
        data, scales = quantize(self.rotated)
        self.rows = torch.cat((data.view(torch.uint8), scales), dim=-1)

    def cache_write(self):
        torch_npu.npu_scatter_nd_update_(self.case['cache'].view(-1, 528), self.case['slots'].view(-1, 1), self.rows)

    def up(self):
        deep_gemm.fp8_gemm_nt(self.q_pair, self.case['q_b_weight'], self.case['q'], recipe=(1, 1, 32))


def capture(stages, fused, rounds):
    # Identify the exact launches in each stage before profiling the uninterrupted chain.
    def mark():
        deep_gemm._C.npu_sleep(1000)

    mark()
    torch.npu.synchronize()
    with tempfile.TemporaryDirectory() as directory:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                     on_trace_ready=tensorboard_trace_handler(directory)):
            for operation in (*stages, fused):
                mark()
                operation()
            mark()
            for r in range(rounds):
                if r % 2:
                    fused()
                for stage in stages:
                    stage()
                if r % 2 == 0:
                    fused()
            torch.npu.synchronize()
        details, = Path(directory).rglob('kernel_details.csv')
        with details.open(newline='') as f:
            return [(row['Name'].strip(), float(row['Duration(us)'])) for row in csv.DictReader(f)]


def summarize(tasks, stages, rounds):
    markers = [i for i, (name, _) in enumerate(tasks) if 'sleep' in name.lower()]
    if len(markers) != len(stages) + 2:
        raise ValueError(f'Incomplete calibration markers: {markers}')
    names = [stage.__name__ for stage in stages] + ['fused']
    patterns = {name: [op for op, _ in tasks[a + 1:b]] for name, a, b in zip(names, markers, markers[1:])}
    if not all(patterns.values()):
        raise ValueError(f'Missing device tasks in calibration: {patterns}')
    offset = markers[-1] + 1
    samples = {name: [] for name in names}
    split_totals = []
    for r in range(rounds):
        order = ['fused', *names[:-1]] if r % 2 else names
        for name in order:
            expected = patterns[name]
            group = tasks[offset:offset + len(expected)]
            if [op for op, _ in group] != expected:
                raise ValueError(f'Unexpected launches in {name} at task {offset}: {group}')
            samples[name].append(sum(us for _, us in group))
            offset += len(group)
        split_totals.append(sum(samples[name][-1] for name in names[:-1]))
    if offset != len(tasks):
        raise ValueError(f'Unexpected trailing tasks: {tasks[offset:]}')
    result = {name + '_us': median(values) for name, values in samples.items()}
    result['split_us'] = median(split_totals)
    result['speedup'] = result['split_us'] / result['fused_us']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--m', type=int, nargs='+', default=[1, 48, 64, 96, 128])
    parser.add_argument('--n', type=int, choices=(32768, 36864), nargs='+', default=[32768, 36864])
    parser.add_argument('--rounds', type=int, default=15)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or min(args.m) < 1:
        parser.error('token count and rounds must be positive')

    torch.set_num_threads(4)
    torch.npu.set_device(args.device)
    weights = {}
    results = []
    for n in args.n:
        for m in args.m:
            case = make_qkv_case(m, n)
            init_qkv_case(case, weight_cache=weights)
            case['positions'].copy_(torch.arange(m, dtype=torch.int32) % case['cos_sin'].size(0))
            case['slots'].copy_(torch.arange(m - 1, -1, -1, dtype=torch.int32))
            split = SplitQKV(case)
            stages = (split.down, split.q_norm, split.q_quant, split.kv_norm, split.rope,
                      split.kv_quant, split.cache_write, split.up)
            fused = partial(deep_gemm.experimental.v41f_qkv_lora, **case)
            for stage in stages:
                stage()
            check_qkv_reference(case)
            split_q = case['q'].clone()
            case['cache'].fill_(0x35)
            fused()
            check_qkv_reference(case)
            assert_close(case['q'], split_q)
            times = summarize(capture(stages, fused, args.rounds), stages, args.rounds)
            print(f"M={m} N={n} split={times['split_us']:.3f} us fused={times['fused_us']:.3f} us "
                  f"speedup={times['speedup']:.2f}x", flush=True)
            results.append(dict(tokens=m, output_width=n, rounds=args.rounds, **times))
    if args.csv:
        with args.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)


if __name__ == '__main__':
    main()
