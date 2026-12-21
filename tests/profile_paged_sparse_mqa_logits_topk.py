"""Collect per-kernel durations for paged sparse MQA + DeepSelect and fused TopK.

Collect: python tests/profile_paged_sparse_mqa_logits_topk.py --trace-dir TRACE --csv paired.csv
Analyze the same trace on CPU: python tests/profile_paged_sparse_mqa_logits_topk.py --analyze TRACE --csv replay.csv
"""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

from profile_sparse_mqa_logits_topk import read_device_tasks


def schedule(phases, rounds, baseline_only):
    paths = ('baseline',) if baseline_only else ('baseline', 'fused')
    for r in range(rounds):
        for phase in (phases if r % 2 == 0 else reversed(phases)):
            for path in (paths if r % 2 == 0 else reversed(paths)):
                yield r, phase, path


def capture_shape(opts, case, directory):
    import torch
    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler
    import deep_gemm
    import deep_select
    from bench_paged_sparse_mqa_logits_topk import make_case

    args, prepare, lengths = make_case(opts.q, case['kv'], opts, case['blocks'])
    metas = {'baseline': prepare()}
    if not opts.baseline_only:
        metas['fused'] = prepare()
    first_states = {path: meta._paged_sparse_mqa_state for path, meta in metas.items()}

    def launch(phase, path):
        meta = metas[path]
        if phase == 'first':
            meta._paged_sparse_mqa_state = first_states[path]
        else:
            assert not meta._paged_sparse_mqa_state[1], 'REUSE needs a populated snapshot'
        if path == 'fused':
            return deep_gemm.fp8_fp4_paged_sparse_mqa_logits_topk(
                *args, meta, case['blocks'], opts.block, opts.topk, sorted_index=True)
        logits = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(*args, meta, case['blocks'], opts.block)
        return deep_select.topk(logits, opts.topk, end=lengths, sorted_index=True,
                                indices_type=torch.int32, return_value=False)[1]

    for path in metas:
        launch('first', path)
    for _, phase, path in schedule(opts.phases, opts.warmup, opts.baseline_only):
        launch(phase, path)
    torch.npu.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                 on_trace_ready=tensorboard_trace_handler(str(directory))):
        for _, phase, path in schedule(opts.phases, opts.rounds, opts.baseline_only):
            launch(phase, path)
        torch.npu.synchronize()


def kernel_kind(name):
    if 'paged_sparse_mqa_all_indices' in name:
        return 'reuse', 'all_indices'
    if 'topk_select_kernel' in name:
        return None, 'select'
    symbol = 'paged_sparse_mqa_logits_impl'
    if symbol in name:
        args = name.split(symbol, 1)[1]
        enc = re.match(r'I((?:L[a-z]\d+E)+)E', args)
        demangled = re.match(r'<([^>]+)>', args)
        if enc:
            values = [int(v) for v in re.findall(r'L[a-z](\d+)E', enc[1])]
        elif demangled:
            values = []
            for arg in demangled[1].lower().split(','):
                arg = arg.strip()
                if arg in ('true', 'false'):
                    values.append(int(arg == 'true'))
                else:
                    values.append(int(arg.rstrip('ul')))
        else:
            values = []
        # Original logits, fused, and fused with an explicit per-row UB capacity.
        if len(values) in (6, 8, 9) and values[0] in (0, 1):
            phase = 'first' if values[0] else 'reuse'
            flags = (0, 0) if len(values) == 6 else tuple(values[6:8])
            operations = {(0, 0): 'sparse', (1, 0): 'fused', (1, 1): 'gather_all_indices'}
            if flags in operations:
                return phase, operations[flags]
    raise ValueError(f'unrecognized paged sparse MQA/DeepSelect device kernel {name!r}')


def analyze_shape(case, metadata, directory):
    tasks = read_device_tasks(directory)
    phases = metadata['phases']
    rounds = metadata['rounds']
    baseline_only = metadata['baseline_only']
    expected_count = len(phases) * rounds * (2 if baseline_only else 3)
    if len(tasks) != expected_count:
        raise ValueError(f'{directory}: expected {expected_count} device tasks, found {len(tasks)}')
    samples = {phase: {key: [] for key in ('sparse', 'select', 'baseline')} for phase in phases}
    if not baseline_only:
        for row in samples.values():
            row['fused'] = []
    short = case['blocks'] * metadata['block'] <= metadata['topk']
    fused_kind = {'first': 'gather_all_indices', 'reuse': 'all_indices'} if short else dict.fromkeys(phases, 'fused')
    idx = 0
    for r, phase, path in schedule(phases, rounds, baseline_only):
        expected = [(phase, 'sparse'), (None, 'select')] if path == 'baseline' else [(phase, fused_kind[phase])]
        sample = samples[phase]
        for expected_task in expected:
            start, duration, name = tasks[idx]
            if kernel_kind(name) != expected_task:
                raise ValueError(f'{directory} task {idx + 1}, round {r + 1}, {start} us: '
                                 f'expected {expected_task}, found {name!r}')
            sample['fused' if path == 'fused' else expected_task[1]].append(duration)
            idx += 1
        if path == 'baseline':
            sample['baseline'].append(sample['sparse'][-1] + sample['select'][-1])

    for phase, sample in samples.items():
        row = dict(mode='device_task_duration', phase=phase, q=metadata['q'], request_tokens=metadata['request_tokens'],
                   kv=case['kv'], heads=metadata['heads'], head_dim=128, dtype='fp4', page_kv=metadata['page'],
                   block_kv=metadata['block'], blocks=case['blocks'], candidates=case['blocks'] * metadata['block'],
                   k=metadata['topk'], rounds=rounds)
        for key, durations in sample.items():
            row[key + '_us'] = median(durations)
            row[key + '_rounds_us'] = json.dumps([float(d) for d in durations])
        row['sparse_share_pct'] = round(100 * sum(sample['sparse']) / sum(sample['baseline']), 2)
        if not baseline_only:
            row['fused_kernel'] = fused_kind[phase]
            row['speedup'] = round(row['baseline_us'] / row['fused_us'], 4)
        print(' '.join(f'{k}={v}' for k, v in row.items() if not k.endswith('_rounds_us')), flush=True)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--trace-dir', type=Path, help='new or empty capture directory')
    mode.add_argument('--analyze', type=Path, help='analyze a saved capture using its recorded workload')
    parser.add_argument('--csv', type=Path, required=True, help='new per-shape/phase CSV, including raw samples')
    parser.add_argument('--q', type=int, default=128)
    parser.add_argument('--request-tokens', type=int, default=4)
    parser.add_argument('--kv', type=int, nargs='+', default=[1024 << i for i in range(9)])
    parser.add_argument('--phases', nargs='+', choices=('first', 'reuse'), default=['first', 'reuse'])
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=15)
    parser.add_argument('--device', type=int, default=0)
    opts = parser.parse_args()
    if min(opts.q, opts.request_tokens, opts.rounds, opts.warmup, *opts.kv) < 1:
        parser.error('positive dimensions, rounds and warmup are required')
    if len(set(opts.kv)) != len(opts.kv) or len(set(opts.phases)) != len(opts.phases):
        parser.error('duplicate KV lengths or phases')
    if opts.csv.exists():
        parser.error(f'output file already exists: {opts.csv}')
    root = opts.trace_dir or opts.analyze
    manifest = root / 'capture.json'
    if opts.trace_dir:
        import torch
        import torch_npu

        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            parser.error(f'capture directory is not empty: {root}')
        opts.heads, opts.fp8, opts.page, opts.block, opts.topk = 32, False, 128, 8, 512
        torch.set_num_threads(6)
        torch.npu.set_device(opts.device)
        metadata = {key: getattr(opts, key) for key in ('q', 'request_tokens', 'heads', 'page', 'block', 'topk',
                                                        'rounds', 'phases', 'baseline_only')}
        # Match the benchmark's page-aligned quarter density and the 16384-token format limit.
        cases = [dict(kv=kv, blocks=min((kv + 4 * opts.page - 1) // (4 * opts.page) * (opts.page // opts.block),
                                        16384 // opts.block)) for kv in opts.kv]
        metadata['cases'] = cases
        manifest.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        for case in cases:
            capture_shape(opts, case, root / f"kv-{case['kv']}")
            torch.npu.empty_cache()
    else:
        metadata = json.loads(manifest.read_text(encoding='utf-8'))
    rows = [row for case in metadata['cases']
            for row in analyze_shape(case, metadata, root / f"kv-{case['kv']}")]
    with opts.csv.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
