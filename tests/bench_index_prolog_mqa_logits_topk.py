"""Same-stream paired msprof timings for Index_prolog + dense MQA TopK."""
import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path
from statistics import median
import subprocess


def order(i):
    chain = ('prolog', 'cast', 'transpose', 'transpose', 'dense')
    return chain + ('fused',) if i % 2 == 0 else ('fused',) + chain


def timings(root, repeats):
    files = list(root.rglob('op_summary*.csv'))
    if not files:
        profiles = [p for p in root.rglob('PROF_*') if (p / 'host').is_dir()]
        if len(profiles) != 1:
            raise ValueError(f'Expected one profile in {root}')
        subprocess.run(['msprof', '--export=on', '--output=' + str(profiles[0])], check=True)
        files = list(root.rglob('op_summary*.csv'))
    events, streams = [], set()
    for path in files:
        with path.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                name = row['Op Name']
                if 'dense_kernel' in name:
                    op = 'fused'
                elif 'mqa_logits_topk_impl' in name:
                    op = 'dense'
                elif 'index_prolog6kernel' in name or 'index_prolog::kernel' in name:
                    op = 'prolog'
                elif 'cast' in name.lower():
                    op = 'cast'
                elif 'transpose' in name.lower() or 'permute' in name.lower():
                    op = 'transpose'
                else:
                    raise ValueError(f'Unexpected task {name}')
                streams.add((row['Device_id'], row['Stream ID']))
                ts, us = (Decimal(row[f'Task {key}(us)'].strip()) for key in ('Start Time', 'Duration'))
                if not ts.is_finite() or not us.is_finite() or us <= 0:
                    raise ValueError(f'Invalid task time in {path}')
                events.append((ts, op, us))
    if len(streams) != 1 or len(events) != 6*repeats or len(set(e[0] for e in events)) != len(events):
        raise ValueError(f'Expected {6*repeats} distinct tasks on one stream. Got {len(events)} on {streams}')
    events.sort()
    samples = []
    for i in range(repeats):
        group = events[6*i:6*i+6]
        if tuple(op for _, op, _ in group) != order(i):
            raise ValueError(f'Unexpected task order {group}')
        # The standalone API packs Q scales first and KV scales second.
        sample = {op: us for _, op, us in group if op != 'transpose'}
        sample['q_pack'], sample['kv_pack'] = [us for _, op, us in group if op == 'transpose']
        sample['split'] = sample['prolog'] + sample['dense']
        sample['chain'] = sample['split'] + sample['cast'] + sample['q_pack'] + sample['kv_pack']
        samples.append(sample)
    return samples


def report(root, repeats):
    samples = timings(root, repeats)
    with (root / 'samples.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    times = {key: median([s[key] for s in samples]) for key in samples[0]}
    ratio = times['split'] / times['fused']
    return dict(case=root.name, repeats=repeats, **{key+'_us': float(value) for key, value in times.items()},
                speedup=float(ratio), with_conversions=float(times['chain']/times['fused']),
                target_us=float(times['split']/Decimal('1.2')), passed=ratio >= Decimal('1.2'))


def capture(root, shape, args):
    import torch
    import torch_npu
    import deep_gemm as dg
    from test_index_prolog_mqa_logits_topk import inputs, check

    torch.npu.set_device(args.device)
    t, s, n, k = shape
    with torch.inference_mode():
        case = inputs(dg, t, s, n, k)
        check(case)
        chain, fused, actual, expected, *_ = case

        def pair(i):
            if i % 2:
                got, _ = fused()
                want = chain()
            else:
                want = chain()
                got, _ = fused()
            return got, want

        for i in range(args.warmup):
            pair(i)
        torch.npu.synchronize()
        p = torch_npu.profiler
        config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                       l2_cache=False, data_simplification=False)
        with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                       experimental_config=config, on_trace_ready=p.tensorboard_trace_handler(str(root))):
            for i in range(args.repeats):
                got, want = pair(i)
            torch.npu.synchronize()
        torch.testing.assert_close(got.cpu(), want.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', nargs='+', default=['96:96:4096:512', '128:128:1024:512',
                   '128:128:4096:512', '128:128:8192:512', '128:128:16384:512',
                   '4096:2048:4096:512', '4096:4096:4096:512', '128:128:512:512'])
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--repeats', type=int, default=30)
    p.add_argument('--warmup', type=int, default=6)
    p.add_argument('--summarize-only', action='store_true')
    args = p.parse_args()
    if args.repeats < 2 or args.warmup < 1:
        p.error('Need at least two repeats and one warmup')
    rows = []
    for shape in args.cases:
        dims = tuple(map(int, shape.split(':')))
        if len(dims) != 4 or min(dims) < 1:
            p.error('Use positive T:S:N:k')
        root = args.out / '-'.join(map(str, dims))
        if not args.summarize_only:
            root.mkdir(parents=True, exist_ok=False)
            capture(root, dims, args)
        rows.append(report(root, args.repeats))
        print(json.dumps(rows[-1]), flush=True)
    (args.out/'summary.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
