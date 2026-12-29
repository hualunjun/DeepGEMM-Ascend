"""Profile sparse MQA and DeepSelect device task durations, excluding inter-kernel gaps.

Collect: python tests/profile_sparse_mqa_logits_topk.py --trace-dir TRACE --csv paired.csv
Analyze a saved capture on any CPU: python tests/profile_sparse_mqa_logits_topk.py --analyze TRACE --csv paired.csv
"""

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path
from statistics import median


BLOCK = 8
HEADS = 32
TOPK = 512


def capacity(kv):
    # Same 25% sparse block selection and cap as bench_sparse_mqa_logits_topk.py.
    return min((kv // BLOCK + 3) // 4, 4096)


def schedule(kvs, rounds):
    for r in range(rounds):
        for kv in kvs:
            for path in (('chain', 'fused') if r % 2 == 0 else ('fused', 'chain')):
                yield r, kv, path


def collect(opts):
    import torch
    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler
    import deep_gemm
    import deep_select
    from bench_sparse_mqa_logits_topk import make_case

    torch.set_num_threads(6)
    torch.npu.set_device(opts.device)
    inputs = {kv: make_case(opts.q, kv, HEADS, BLOCK, capacity(kv), fp4=True) for kv in opts.kv}

    def launch(kv, path):
        args, lengths = inputs[kv]
        if path == 'fused':
            return deep_gemm.sparse_mqa_logits_topk(*args, TOPK, sorted_index=True)
        logits = deep_gemm.fp8_fp4_sparse_mqa_logits(*args)
        return deep_select.topk(logits, TOPK, end=lengths, sorted_index=True,
                                indices_type=torch.int32, return_value=False)[1]

    for _, kv, path in schedule(opts.kv, 1):
        launch(kv, path)
    torch.npu.synchronize()
    opts.trace_dir.mkdir(parents=True, exist_ok=True)
    if any(opts.trace_dir.rglob('kernel_details.csv')):
        raise ValueError(f'{opts.trace_dir} already contains a kernel_details.csv; choose a new capture directory')
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                 on_trace_ready=tensorboard_trace_handler(str(opts.trace_dir))):
        for _, kv, path in schedule(opts.kv, opts.rounds):
            launch(kv, path)
        torch.npu.synchronize()


def read_device_tasks(path):
    if path.is_dir():
        matches = list(path.rglob('kernel_details.csv'))
        if len(matches) != 1:
            raise ValueError(f'expected one kernel_details.csv below {path}, found {len(matches)}')
        path = matches[0]
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        duration_col = next((c for c in ('Duration(us)', 'Task Duration(us)') if c in columns), None)
        if not duration_col or not {'Start Time(us)', 'Name'} <= set(columns):
            raise ValueError(f'missing task timing or name columns in {path}: {columns}')
        tasks = []
        for row in reader:
            name = row['Name']
            start, duration = Decimal(row['Start Time(us)'].strip()), Decimal(row[duration_col].strip())
            if not start.is_finite() or not duration.is_finite() or duration <= 0:
                raise ValueError(f'invalid task time at CSV line {reader.line_num}: {start}, {duration}')
            tasks.append((start, duration, name))
    return sorted(tasks, key=lambda task: task[0])


def analyze(path, opts):
    tasks = read_device_tasks(path)
    expected = 3 * len(opts.kv) * opts.rounds
    if len(tasks) != expected:
        raise ValueError(f'found {len(tasks)} device tasks, expected {expected} for these KV lengths and rounds')
    samples = {kv: {key: [] for key in ('sparse', 'select', 'baseline', 'fused')} for kv in opts.kv}
    idx = 0
    for r, kv, path_name in schedule(opts.kv, opts.rounds):
        sample = samples[kv]
        for expected_kind in (('sparse', 'select') if path_name == 'chain' else ('fused',)):
            start, duration, name = tasks[idx]
            lower_name = name.lower()
            # Classify the fused symbol before the generic DeepSelect TopK match.
            if 'paged_sparse_mqa' in lower_name:
                raise ValueError(f'unexpected paged task {idx + 1}: {name!r}')
            if 'sparse_mqa_logits_topk' in lower_name or 'sparse_mqa_all_indices' in lower_name:
                kind = 'fused'
            elif 'sparse_mqa_logits_impl' in lower_name:
                # Historical padded TopK kernels shared the logits entry with a nonzero capacity.
                kind = 'sparse' if 'ELj0EE' in name or name == 'sparse_mqa_logits_impl' else 'fused'
            elif 'select' in lower_name or 'topk' in lower_name:
                kind = 'select'
            else:
                raise ValueError(f'unexpected task {idx + 1}: {name!r}')
            if kind != expected_kind:
                raise ValueError(f'task {idx + 1} (round {r + 1}, KV={kv}, {start} us): '
                                 f'expected {expected_kind}, found {name!r}')
            sample[kind].append(duration)
            idx += 1
        if path_name == 'chain':
            sample['baseline'].append(sample['sparse'][-1] + sample['select'][-1])
    rows = []
    for kv, sample in samples.items():
        row = dict(mode='device_task_duration', includes_inter_kernel_gaps=False, q=opts.q, kv=kv,
                   heads=HEADS, head_dim=128, dtype='fp4', block_kv=BLOCK, blocks=capacity(kv),
                   candidates=capacity(kv) * BLOCK, k=TOPK, rounds=opts.rounds)
        for key, durations in sample.items():
            row[key + '_us'] = median(durations)
            row[key + '_rounds_us'] = json.dumps([float(d) for d in durations])
        row['speedup'] = round(row['baseline_us'] / row['fused_us'], 4)
        print(f"Q={opts.q} KV={kv} candidates={row['candidates']} baseline_us={row['baseline_us']} "
              f"fused_us={row['fused_us']} speedup={row['speedup']}", flush=True)
        rows.append(row)
    with opts.csv.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--trace-dir', type=Path, help='collect a new device trace in this directory')
    mode.add_argument('--analyze', type=Path, help='read an existing trace directory or kernel_details.csv')
    parser.add_argument('--csv', type=Path, required=True, help='new per-KV result file')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--q', type=int, default=128)
    parser.add_argument('--kv', type=int, nargs='+', default=[1024 << i for i in range(9)])
    parser.add_argument('--rounds', type=int, default=15)
    opts = parser.parse_args()
    if min(opts.q, opts.rounds, *opts.kv) <= 0 or any(kv % BLOCK for kv in opts.kv):
        parser.error('positive Q, rounds and block-aligned KV lengths are required')
    if len(opts.kv) != len(set(opts.kv)):
        parser.error('KV lengths must be unique and in capture order')
    if opts.trace_dir:
        collect(opts)
    analyze(opts.analyze or opts.trace_dir, opts)


if __name__ == '__main__':
    main()
