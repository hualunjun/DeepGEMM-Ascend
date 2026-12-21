"""Report DeepInfer indexer device tasks or benchmark the standalone Q/W operators with msprof."""
import argparse
import csv
from decimal import Decimal
from functools import partial
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


class DslSmallOps:
    """Standalone decomposition of the CANNBot DSL contract."""

    def __init__(self, args, scale, w_backend):
        import torch
        import torch_npu
        self.t = args['qr'].size(0)
        self.x = args['x'][:self.t]
        self.qr = args['qr']
        self.wqb_t = args['wqb'].T
        self.w_backend = w_backend
        # A model loader can prepare this immutable W matrix once. The standalone
        # DeepGEMM GEMM takes ND, while the fused kernels take FRACTAL_NZ.
        self.ww = torch_npu.npu_format_cast(args['ww'], 2) if w_backend.startswith('deepgemm-') else args['ww']
        self.a_scale = args['descale_qr'].view(torch.float8_e8m0fnu)
        self.b_scale = args['descale_wqb'].view(torch.float8_e8m0fnu).transpose(0, 1)
        self.sin = args['rope_sin'].view(self.t, 1, 1, 64)
        self.cos = args['rope_cos'].view(self.t, 1, 1, 64)
        self.softmax_scale = scale

    def __call__(self):
        import torch
        import torch_npu
        import deep_gemm
        matrix = torch_npu.npu_quant_matmul(
            self.qr, self.wqb_t, self.b_scale, pertoken_scale=self.a_scale,
            output_dtype=torch.float32, group_sizes=[1, 1, 32],
        ).view(self.t, 1, 32, 128)
        tail = torch_npu.npu_rotary_mul(matrix[..., 64:], self.cos, self.sin, rotary_mode='interleave')
        rotated = torch.cat((matrix[..., :64], tail), dim=-1).view(self.t, 32, 128)
        packed, scales = torch_npu.npu_dynamic_mx_quant(
            rotated, axis=-1, round_mode='rint', dst_type=296, block_size=32, scale_alg=2,
        )
        packed = packed.view(torch.uint8).view(self.t, 32, 64)
        scales = scales.view(torch.uint8).view(self.t, 32, 2, 2)
        # DynamicMxQuant encodes an all-zero group with byte 0. The prologue ABI
        # returns byte 127 (unit scale) for that group.
        signed_scales = scales.view(torch.int8)
        signed_scales.masked_fill_(signed_scales == 0, 127)
        if self.w_backend == 'mm-nz':
            w = torch.mm(self.x, self.ww.T, out_dtype=torch.float32)
        else:
            w = torch.empty((self.t, 32), dtype=torch.float32, device=self.x.device)
            alpha = self.softmax_scale if self.w_backend == 'deepgemm-alpha' else None
            deep_gemm.bf16_gemm_nt(self.x, self.ww, w, alpha=alpha)
        if self.w_backend != 'deepgemm-alpha':
            w.mul_(self.softmax_scale)
        return packed, scales, w


def compare_packed(actual, expected, path):
    import torch
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f'{path} q has unexpected shape or dtype: {actual.shape}, {actual.dtype}')
    if torch.equal(actual, expected):
        return 0
    signed_zeros = 0
    for lane, shift in enumerate((0, 4)):
        observed = (actual >> shift) & 15
        reference = (expected >> shift) & 15
        differs = observed != reference
        both_zero = ((observed & 7) == 0) & ((reference & 7) == 0)
        bad = differs if path == 'native' else differs & ~both_zero
        if bad.any():
            where = bad.nonzero()
            examples = []
            for token, head, byte in where[:5].tolist():
                idx = token, head, byte
                examples.append((token, head, 2 * byte + lane, int(observed[idx]), int(reference[idx])))
            raise AssertionError(f'{path} Q has {len(where)} differing nibbles in lane {lane}, '
                                 f'(token, head, channel, got, expected): {examples}')
        signed_zeros += int((differs & both_zero).sum())
    return signed_zeros


def check(outputs, want, path):
    import torch
    signed_zeros = 0
    for name, actual, expected in zip(('q', 'descale_q', 'w'), outputs, want, strict=True):
        actual = actual.cpu()
        if name == 'q':
            signed_zeros = compare_packed(actual, expected, path)
            continue
        try:
            # The DSL scales split-K FP32 partials before their final reduction.
            # Its published W tolerance covers that different rounding order.
            tolerance = 0.02 if name == 'w' else 0
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        except AssertionError as exc:
            raise AssertionError(f'{path} {name} does not match its CPU reference: {exc}') from exc
    return signed_zeros


def read_samples(root, path, repeats):
    files = sorted(root.rglob('op_summary*.csv'))
    if not files:
        profiles = [p for p in root.rglob('PROF_*') if p.is_dir() and (p / 'host').is_dir()]
        if len(profiles) != 1:
            raise RuntimeError(f'Expected one raw CANN profile in {root}, found {profiles}')
        subprocess.run(['msprof', '--export=on', '--output=' + str(profiles[0])], check=True)
        files = sorted(root.rglob('op_summary*.csv'))
    if not files:
        raise RuntimeError(f'Missing msprof op_summary in {root}')
    rows = []
    seen = set()
    for source in files:
        with source.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                start = Decimal(row['Task Start Time(us)'].strip())
                if not start.is_finite():
                    raise ValueError(f'Invalid task timestamp in {source}: {start}')
                identity = (row['Device_id'], row['Stream ID'], row['Task ID'], start)
                if identity in seen:
                    raise ValueError(f'Duplicate device task in {source}: {identity}')
                seen.add(identity)
                duration = Decimal(row['Task Duration(us)'].strip())
                if not duration.is_finite() or duration <= 0:
                    raise ValueError(f'Invalid task duration in {source}: {row}')
                label = (row['OP Type'], row['Task Type'])
                rows.append((start, label, duration, row['Op Name']))
    rows.sort(key=lambda r: r[0])
    width, remainder = divmod(len(rows), repeats)
    if remainder or (width < 4 if path in ('small', 'dsl-small') else width != 1):
        raise ValueError(f'{path}: {len(rows)} task rows cannot represent {repeats} complete calls')
    batches = [rows[i:i + width] for i in range(0, len(rows), width)]
    signature = [r[1] for r in batches[0]]
    if any([r[1] for r in batch] != signature for batch in batches):
        raise ValueError(f'{path}: per-call kernel sequence changed; inspect {root}')
    name = batches[0][0][3].lower().replace('_', '')
    marker = {'dsl': 'kernelindexerprologueqw', 'native': 'deepgemm4ipqw'}
    if path in marker and marker[path] not in name:
        raise ValueError(f'{path}: unexpected kernel {batches[0][0][3]}')
    samples = [float(sum(r[2] for r in batch)) for batch in batches]
    kernels = []
    for index, (op, task_type) in enumerate(signature):
        values = [float(batch[index][2]) for batch in batches]
        kernels.append(dict(index=index, op=op, task_type=task_type, name=batches[0][index][3],
                            median_us=median(values), samples_us=values))
    return dict(raw=[str(f) for f in files], kernels_per_call=width, median_us=median(samples),
                samples_us=samples, kernels=kernels)


def capture(args, t, path, root):
    import torch
    import torch_npu
    import deep_gemm

    from test_indexer_prologue_qw import golden, make_inputs, to_device

    torch.set_num_threads(8)
    torch.npu.set_device(args.device)
    scale = 128 ** -0.5
    inputs = make_inputs(t)
    want = golden(inputs, scale)
    tensors = to_device(inputs)
    if path == 'dsl-small':
        call = DslSmallOps(tensors, scale, args.small_w)
    else:
        if path == 'dsl':
            if args.dsl_path:
                sys.path.insert(0, str(args.dsl_path.resolve()))
            from indexer_prologue_qw import indexer_prologue_qw as op
        else:
            op = deep_gemm.indexer_prologue_qw
        call = partial(op, **tensors, softmax_scale=scale)
    signed_zeros = check(call(), want, path)
    for _ in range(args.warmup):
        call()
    torch.npu.synchronize()
    p = torch_npu.profiler
    config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                   l2_cache=False, data_simplification=False)
    with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                   experimental_config=config, on_trace_ready=p.tensorboard_trace_handler(str(root))):
        for _ in range(args.repeats):
            outputs = call()
        torch.npu.synchronize()
    if check(outputs, want, path) != signed_zeros:
        raise ValueError(f'{path}: capture changed the number of signed-zero differences')
    return signed_zeros


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paths', choices=('small', 'dsl-small', 'dsl', 'native'), nargs='+',
                   help='small reads DeepInfer model tasks; dsl-small runs the standalone DSL decomposition')
    p.add_argument('--deepinfer-profile-root', type=Path,
                   help='DeepInfer data directory with Decode/Prefill workbooks, its parent, or a legacy CSV export root')
    p.add_argument('--t', nargs='+', type=int, default=[96, 4096])
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--dsl-path', type=Path)
    p.add_argument('--small-w', choices=('deepgemm-nd', 'deepgemm-alpha', 'mm-nz'), default='deepgemm-alpha')
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--repeats', type=int, default=15)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--summarize-only', action='store_true', help='read existing per-path raw captures')
    args = p.parse_args()
    archived_small = args.summarize_only and all(
        (args.out / f't{t}-small' / 'capture.json').is_file() for t in args.t)
    if args.paths is None:
        args.paths = ['dsl', 'native']
        if args.deepinfer_profile_root or archived_small:
            args.paths.insert(0, 'small')
    if not 9 <= args.repeats <= 21 or args.warmup < 1 or min(args.t) < 1 or max(args.t) > 262144:
        p.error('require 9 to 21 repeats, positive warmup and T in [1,262144]')
    if len(set(args.t)) != len(args.t) or len(set(args.paths)) != len(args.paths):
        p.error('choose each shape and path once')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if 'small' in args.paths:
        if args.deepinfer_profile_root is None:
            if archived_small:
                if 'dsl-small' in args.paths:
                    p.error('choose dsl-small once to read the historical standalone captures')
                print('Reading historical small captures as dsl-small (CANNBot DSL decomposition).')
                args.paths[args.paths.index('small')] = 'dsl-small'
            else:
                p.error('small requires --deepinfer-profile-root; use dsl-small for the standalone DSL decomposition')
        else:
            from deepinfer_indexer_profile import report_model_profiles
            report_model_profiles(args.deepinfer_profile_root, args.t, args.out)
            args.paths.remove('small')
            if not args.paths:
                return
    summary = []
    for t in args.t:
        for path in args.paths:
            root = args.out / f't{t}-{path}'
            if args.summarize_only and path == 'dsl-small' and not root.exists():
                root = args.out / f't{t}-small'
            if not args.summarize_only:
                root.mkdir()
                zeros = capture(args, t, path, root)
                (root / 'capture.json').write_text(json.dumps(dict(t=t, path=path, repeats=args.repeats,
                    warmup=args.warmup, seed=t + 714, signed_zero_nibbles=zeros, small_w=args.small_w)))
            info = json.loads((root / 'capture.json').read_text())
            result = read_samples(root, path, info['repeats'])
            row = dict(info, path=path, metric='Task Duration(us)', **result)
            (root / 'durations.json').write_text(json.dumps(row, indent=2))
            print(f'T={t} {path} kernels/call={result["kernels_per_call"]} median={result["median_us"]} us', flush=True)
            if path == 'dsl-small':
                for kernel in result['kernels']:
                    op = kernel['op']
                    if 'bf16_gemm_impl' in op:
                        op = 'DeepGEMM bf16_gemm_impl'
                    print(f'  {kernel["index"] + 1}. {op} ({kernel["task_type"]}) '
                          f'median={kernel["median_us"]:.3f} us')
            summary.append(row)
    (args.out / 'durations.json').write_text(json.dumps(summary, indent=2))
    with (args.out / 'durations.csv').open('w', newline='') as f:
        fields = ['t', 'path', 'metric', 'repeats', 'kernels_per_call', 'median_us', 'samples_us']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in summary)
    with (args.out / 'kernel-durations.csv').open('w', newline='') as f:
        fields = ['t', 'path', 'index', 'op', 'task_type', 'name', 'median_us', 'samples_us']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            for kernel in row['kernels']:
                writer.writerow(dict(t=row['t'], path=row['path'], **kernel))
    by_t = {t: {r['path']: r['median_us'] for r in summary if r['t'] == t} for t in args.t}
    if 'native' in args.paths and len(args.paths) > 1:
        with (args.out / 'speedups.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['t', 'reference', 'reference_us', 'native_us', 'speedup'])
            for t, times in by_t.items():
                for path in args.paths:
                    if path != 'native':
                        writer.writerow([t, path, times[path], times['native'], times[path] / times['native']])


if __name__ == '__main__':
    main()
