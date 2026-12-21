"""Measure isolated kernels, their serial chain and fused routing at DeepInfer Prefill T=4096."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess

import torch
import torch_npu
import deep_gemm
from test_mega_gate import make_physical_map
from test_mega_mhc import assert_bitwise_equal, make_inputs, make_outputs


T, H, E, K = 4096, 5120, 384, 6
# Four balanced orders, repeated twice. Each arm occupies every position.
ORDERS = [('mhc', 'gate', 'fused', 'serial'), ('gate', 'serial', 'mhc', 'fused'),
          ('serial', 'fused', 'gate', 'mhc'), ('fused', 'mhc', 'serial', 'gate')]
STAGES = {'mhc': ('mhc',), 'gate': ('gate',), 'serial': ('mhc', 'gate'), 'fused': ('fused',)}


def make_case(inputs, weight, gate, mode):
    ref = make_outputs(inputs, 'row', mode)
    act = make_outputs(inputs, 'row', mode)

    def buffers():
        return (torch.empty((T, K), device=weight.device, dtype=torch.int64),
                torch.empty((T, K), device=weight.device, dtype=torch.float32))

    ref_route, act_route = buffers(), buffers()

    def mhc():
        deep_gemm.mega_mhc(**inputs, **ref)

    def gate_only():
        deep_gemm.bf16_mega_gate(ref['y_bf16'], weight, **gate, out=ref_route)

    def serial():
        mhc()
        gate_only()

    def fused():
        deep_gemm.mega_mhc_gate(**inputs, **act, gate_weight=weight, **gate, out=act_route)

    def verify():
        torch.npu.synchronize()
        assert_bitwise_equal(act, ref, mode)
        torch.testing.assert_close(act_route[0], ref_route[0], atol=0, rtol=0)
        torch.testing.assert_close(act_route[1], ref_route[1], atol=2e-7, rtol=2e-6)
        return (act_route[1] - ref_route[1]).abs().max().item()

    return {'mhc': mhc, 'gate': gate_only, 'serial': serial, 'fused': fused}, verify


def export_tasks(root):
    files = list(root.rglob('op_summary*.csv'))
    if not files:
        [profile] = [p for p in root.rglob('PROF_*') if (p / 'host').is_dir()]
        subprocess.run(['msprof', '--export=on', '--output=' + str(profile)], check=True)
        files = list(root.rglob('op_summary*.csv'))
    [path] = files
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    tasks = []
    for r in rows:
        name = r['Op Name']
        if 'mega_mhc_kernelI' in name:
            stage = 'fused' if 'GateStage' in name else 'mhc'
        elif 'mega_gate_implI' in name:
            stage = 'gate'
        else:
            continue
        tasks.append((Decimal(r['Task Start Time(us)'].strip()), stage, r))
    tasks.sort(key=lambda x: x[0])
    if len({(r['Device_id'], r['Stream ID'], r['Task ID'], ts) for ts, _, r in tasks}) != len(tasks):
        raise ValueError('Duplicate kernel records')
    if len({(r['Device_id'], r['Stream ID']) for _, _, r in tasks}) != 1:
        raise ValueError('Expected one device stream')
    return path, tasks


def measure(out, repeats):
    torch.set_num_threads(8)
    torch.npu.set_device(0)
    inputs, _ = make_inputs(T, H, 2026)
    torch.manual_seed(731)
    device = inputs['x'].device
    weight = torch.randn(E, H, device=device, dtype=torch.bfloat16) / H**0.5
    bias = torch.randn(E, device=device) * 0.01
    gate = dict(num_topk=K, use_shared_as_routed=False, num_shared_experts=0,
                routed_scaling_factor=1.5, ep_rank=0, bias=bias, image_bias=-bias,
                image_token_mask=torch.arange(T, device=device) % 2 == 0)
    physical, counts = make_physical_map(E)
    model_gate = dict(gate, to_physical_map=physical, logical_count=counts,
                      force_random=torch.zeros(T, device=device, dtype=torch.bool))
    cases = {'model_layout': make_case(inputs, weight, model_gate, 'both'),
             'bf16_control': make_case(inputs, weight, gate, 'bf16')}
    for name, (ops, check) in cases.items():
        for _ in range(5):
            ops['serial']()
            ops['fused']()
        print(name, 'warmup and correctness:', check(), flush=True)
    schedule = []
    for batch in range(8):
        for name in (list(cases) if batch % 2 == 0 else list(reversed(cases))):
            for arm in ORDERS[batch % len(ORDERS)]:
                schedule.append((batch + 1, name, arm))

    prof = torch_npu.profiler
    with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                      experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1,
                                                                   l2_cache=False, data_simplification=False),
                      on_trace_ready=prof.tensorboard_trace_handler(str(out))):
        for batch, name, arm in schedule:
            run = cases[name][0][arm]
            for _ in range(repeats):
                run()
            torch.npu.synchronize()
    error = {name: check() for name, (_, check) in cases.items()}
    raw, tasks = export_tasks(out)
    expected = sum(len(STAGES[arm]) * repeats for _, _, arm in schedule)
    if len(tasks) != expected:
        raise ValueError(f'Expected {expected} target tasks, got {len(tasks)}')
    data = iter(tasks)
    samples = []
    for batch, name, arm in schedule:
        for i in range(1, repeats + 1):
            sample = dict(batch=batch, case=name, arm=arm, call=i, mhc_us='', gate_us='', fused_us='')
            total = Decimal(0)
            for stage in STAGES[arm]:
                _, actual, r = next(data)
                if actual != stage:
                    raise ValueError((batch, name, arm, i, actual, stage))
                duration = Decimal(r['Task Duration(us)'].strip())
                if not duration.is_finite() or duration <= 0:
                    raise ValueError(r)
                sample[stage + '_us'] = duration
                total += duration
            sample['duration_us'] = total
            samples.append(sample)
    with (out / 'samples.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    for name in cases:
        print(name, {arm: str(median(r['duration_us'] for r in samples if r['case'] == name and r['arm'] == arm))
                     for arm in STAGES}, flush=True)
    metadata = dict(seed_inputs=2026, seed_weights=731, tokens=T, hidden=H, experts=E, topk=K,
                    chip=torch.npu.get_device_name(0), torch=torch.__version__, torch_npu=torch_npu.__version__,
                    rounds=8, calls_per_arm_per_round=repeats, max_abs_gate_weight_error=error,
                    raw=str(raw.relative_to(out)), raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                    module=str(deep_gemm.__file__), extension_sha256=hashlib.sha256(Path(deep_gemm._C.__file__).read_bytes()).hexdigest())
    source = Path(deep_gemm.__file__).resolve().parent.parent
    headers = [p for parent in ('deep_gemm/include', 'csrc/apis', 'csrc/jit_kernels')
               for p in (source / parent).rglob('*.hpp') if 'mega_mhc' in p.name or 'mega_gate' in p.name]
    metadata['source_sha256_lf'] = {str(p.relative_to(source)): hashlib.sha256(
        p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in sorted(headers)}
    (out / 'capture.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--repeats', type=int, default=12)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    args.out.mkdir(parents=True, exist_ok=False)
    measure(args.out, args.repeats)
