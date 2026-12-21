"""Collect or replay device-task timings for paged MQA logits plus DeepSelect and fused TopK."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

from profile_sparse_mqa_logits_topk import read_device_tasks


def order(round_id, baseline_only):
    if baseline_only:
        return ('baseline',)
    return ('baseline', 'fused') if round_id % 2 == 0 else ('fused', 'baseline')


def capture(case, cfg, directory):
    import torch
    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler
    from bench_paged_mqa_logits_topk import make_case, make_calls

    args, lengths = make_case(cfg['q'], case, cfg['heads'], cfg['head_dim'], cfg['dtype'] == 'fp4',
                              cfg['page_kv'], cfg['ascend_layout'], cfg['request_tokens'])
    _, _, calls = make_calls(args, lengths, cfg['k'], cfg['ascend_layout'], cfg['baseline_only'])
    for _ in range(cfg['warmup']):
        for fn in calls.values():
            fn()
    torch.npu.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                 on_trace_ready=tensorboard_trace_handler(str(directory))):
        for r in range(cfg['rounds']):
            for name in order(r, cfg['baseline_only']):
                calls[name]()
        torch.npu.synchronize()


def kernel_kind(symbol):
    if 'topk_select_kernel' in symbol:
        return 'select'
    name = 'paged_mqa_logits_impl'
    if name in symbol:
        tail = symbol.split(name, 1)[1]
        encoded = re.match(r'I((?:L[a-z]\d+E)+)E', tail)
        readable = re.match(r'<([^>]+)>', tail)
        if encoded:
            args = [int(s) for s in re.findall(r'L[a-z](\d+)E', encoded[1])]
        elif readable:
            args = []
            for arg in readable[1].lower().split(','):
                arg = arg.strip()
                args.append(int(arg == 'true') if arg in ('true', 'false') else int(arg.rstrip('ul')))
        else:
            args = []
        # Original instantiation has ten parameters. The fused entry appends
        # kSelect and kSelectMode to the same paged kernel template.
        if len(args) == 10 or (len(args) == 12 and args[10:] == [0, 0]):
            return 'logits'
        if len(args) == 12 and args[10] == 1 and args[11] > 0:
            return 'fused'
    raise ValueError(f'unrecognized paged MQA or DeepSelect device symbol {symbol!r}')


def analyze(case, cfg, directory):
    tasks = read_device_tasks(directory)
    expected_count = (2 if cfg['baseline_only'] else 3) * cfg['rounds']
    if len(tasks) != expected_count:
        raise ValueError(f'{directory}: expected {expected_count} timed kernels, found {len(tasks)}')
    keys = ('logits', 'select', 'baseline') if cfg['baseline_only'] else ('logits', 'select', 'baseline', 'fused')
    samples = {name: [] for name in keys}
    i = 0
    for r in range(cfg['rounds']):
        for name in order(r, cfg['baseline_only']):
            for expected in (('logits', 'select') if name == 'baseline' else ('fused',)):
                start, duration, symbol = tasks[i]
                if kernel_kind(symbol) != expected:
                    raise ValueError(f'{directory} round {r+1}, task {i+1} ({start} us): expected {expected}, got {symbol!r}')
                samples[expected].append(duration)
                i += 1
            if name == 'baseline':
                samples['baseline'].append(samples['logits'][-1] + samples['select'][-1])
    row = {key: cfg[key] for key in ('q', 'heads', 'head_dim', 'dtype', 'page_kv', 'ascend_layout', 'request_tokens', 'k', 'rounds')}
    row.update(mode='device_task_duration', kv=case, includes_inter_kernel_gaps=False)
    for name, durations in samples.items():
        row[name + '_us'] = median(durations)
        row[name + '_rounds_us'] = json.dumps([float(value) for value in durations])
    if not cfg['baseline_only']:
        row['speedup'] = round(row['baseline_us'] / row['fused_us'], 4)
    print(' '.join(f'{k}={v}' for k, v in row.items() if not k.endswith('_rounds_us')), flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--trace-dir', type=Path)
    mode.add_argument('--analyze', type=Path)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=25)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--q', type=int, default=128)
    p.add_argument('--kv', type=int, nargs='+', default=[1024 << i for i in range(9)])
    p.add_argument('--heads', type=int, default=32)
    p.add_argument('--dim', type=int, choices=(64, 128), default=128)
    p.add_argument('--page', choices=(64, 128), type=int, default=128)
    p.add_argument('--ascend-layout', action='store_true')
    p.add_argument('--fp8', action='store_true')
    p.add_argument('--request-tokens', type=int, default=4)
    p.add_argument('--topk', type=int, default=512)
    p.add_argument('--baseline-only', action='store_true')
    p.add_argument('--device', type=int, default=0)
    opts = p.parse_args()
    if opts.csv.exists():
        p.error(f'output file already exists: {opts.csv}')
    root = opts.trace_dir or opts.analyze
    manifest = root / 'capture.json'
    if opts.trace_dir:
        if (min(opts.q, opts.rounds, opts.request_tokens, opts.warmup, *opts.kv) < 1 or
                opts.heads not in range(4, 65, 4) or not 1 <= opts.topk <= 4096 or len(set(opts.kv)) != len(opts.kv)):
            p.error('invalid or duplicate workload dimensions')
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            p.error(f'trace directory is not empty: {root}')
        import torch
        import torch_npu

        torch.npu.set_device(opts.device)
        torch.set_num_threads(6)
        cfg = dict(q=opts.q, kv=opts.kv, heads=opts.heads, head_dim=opts.dim, dtype='fp8' if opts.fp8 else 'fp4',
                   page_kv=opts.page, ascend_layout=opts.ascend_layout, request_tokens=opts.request_tokens, k=opts.topk,
                   rounds=opts.rounds, warmup=opts.warmup, baseline_only=opts.baseline_only)
        manifest.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    else:
        cfg = json.loads(manifest.read_text(encoding='utf-8'))

    for i, kv in enumerate(cfg['kv']):
        directory = root / f'kv-{kv}'
        if opts.trace_dir:
            capture(kv, cfg, directory)
            torch.npu.empty_cache()
        row = analyze(kv, cfg, directory)
        with opts.csv.open('a' if i else 'x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row)
            if not i:
                writer.writeheader()
            writer.writerow(row)


if __name__ == '__main__':
    main()
