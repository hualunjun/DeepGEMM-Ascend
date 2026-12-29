"""Pair the QW/Cast/SparseTopK chain with the single kernel using msprof durations."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
from statistics import median
import subprocess

SHAPES = [(1, 4096), (1, 8192), (96, 4096), (128, 8192), (128, 32768), (4096, 4096)]


def order(i):
    return ("split", "fused") if i % 2 == 0 else ("fused", "split")


def capture(root, repeats, warmup, device):
    import torch
    import torch_npu
    import deep_gemm as dg
    from test_index_qw_sparse_mqa_topk import make_case, split

    torch.npu.set_device(device)
    cases = [make_case(dg, t, n, n // 32)[:2] for t, n in SHAPES]
    outputs = {}

    def run(i, idx):
        a, b = cases[idx]
        for op in order(i):
            outputs[idx, op] = split(dg, a, b) if op == "split" else dg.index_qw_sparse_mqa_topk(**a, **b)

    def compare():
        for idx in range(len(cases)):
            torch.testing.assert_close(outputs[idx, "split"].cpu(), outputs[idx, "fused"].cpu(), rtol=0, atol=0)

    with torch.inference_mode():
        for idx in range(len(cases)):
            for i in range(warmup):
                run(i, idx)
        compare()
        torch.npu.synchronize()
        p = torch_npu.profiler
        config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                       l2_cache=False, data_simplification=False)
        with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                       experimental_config=config, on_trace_ready=p.tensorboard_trace_handler(str(root))):
            for idx in range(len(cases)):
                for i in range(repeats):
                    run(i, idx)
            torch.npu.synchronize()
        compare()
    info = dict(soc=torch.npu.get_device_name(device), blocks=dg.get_num_sms(), torch=torch.__version__,
                torch_npu=torch_npu.__version__, repeats=repeats, warmup=warmup, shapes=SHAPES)
    (root / "capture.json").write_text(json.dumps(info, indent=2))


def analyze(root):
    info = json.loads((root / "capture.json").read_text())
    files = sorted(root.rglob("op_summary*.csv"))
    if not files:
        profiles = [p for p in root.rglob("PROF_*") if (p / "host").is_dir()]
        if len(profiles) != 1:
            raise ValueError(f"Expected one raw profile in {root}")
        subprocess.run(["msprof", "--export=on", "--output=" + str(profiles[0])], check=True)
        files = sorted(root.rglob("op_summary*.csv"))
    events, streams = [], set()
    for path in files:
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                streams.add((row["Device_id"], row["Stream ID"]))
                name = row["Op Name"].lower()
                if "qw_sparse" in name:
                    op = "fused"
                elif "indexer_prologue_qw_impl" in name:
                    op = "qw"
                elif "sparse_mqa_logits_topk" in name or "sparse_mqa_logits_impl" in name:
                    op = "sparse"
                elif "cast" in name or "cast" in row.get("OP Type", "").lower():
                    op = "cast"
                else:
                    raise ValueError(f"Unaccounted task {name} in {path}")
                start = Decimal(row["Task Start Time(us)"].strip())
                us = Decimal(row["Task Duration(us)"].strip())
                if not start.is_finite() or not us.is_finite() or us <= 0:
                    raise ValueError("Invalid msprof task")
                events.append((start, op, us))
    repeats = info["repeats"]
    if len(streams) != 1 or len(events) != 4 * repeats * len(info["shapes"]):
        raise ValueError(f"Unexpected task count or streams: {len(events)} {streams}")
    events.sort()
    summary = []
    for idx, (t, n) in enumerate(info["shapes"]):
        pairs = []
        for i in range(repeats):
            offset = 4 * (idx * repeats + i)
            group = events[offset:offset + 4]
            expected = [op for call in order(i) for op in (("qw", "cast", "sparse") if call == "split" else ("fused",))]
            if [e[1] for e in group] != expected:
                raise ValueError(f"Unexpected task order {group}")
            sample = {op: us for _, op, us in group}
            sample["split"] = sample["qw"] + sample["cast"] + sample["sparse"]
            pairs.append(sample)
        times = {name: median([s[name] for s in pairs]) for name in ("qw", "cast", "sparse", "split", "fused")}
        times["gain"] = times["split"] - times["fused"]
        summary.append(dict(t=t, kv=n, candidates=n // 4, topk=512, repeats=repeats,
                            **{key + "_us": float(v) for key, v in times.items()},
                            speedup=float(times["split"] / times["fused"])))
        print(summary[-1])
    (root / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if not args.analyze:
        if args.warmup < 1 or args.repeats < 2:
            parser.error("Expected positive warmup and at least two repeats")
        args.out.mkdir(parents=True, exist_ok=False)
        capture(args.out, args.repeats, args.warmup, args.device)
    analyze(args.out)
