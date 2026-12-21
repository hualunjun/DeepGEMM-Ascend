"""Measure paired QW + K and single-kernel Index_prolog durations with CANN msprof."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
from statistics import median
import subprocess


def order(i):
    return ("qw", "k", "fused") if i % 2 == 0 else ("fused", "qw", "k")


def read_samples(root, repeats):
    files = sorted(root.rglob("op_summary*.csv"))
    if not files:
        profiles = [p for p in root.rglob("PROF_*") if (p / "host").is_dir()]
        if len(profiles) != 1:
            raise ValueError(f"Expected exactly one raw profile in {root}, got {profiles}")
        subprocess.run(["msprof", "--export=on", "--output=" + str(profiles[0])], check=True)
        files = sorted(root.rglob("op_summary*.csv"))
    events = []
    streams = set()
    for path in files:
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                start = Decimal(row["Task Start Time(us)"].strip())
                us = Decimal(row["Task Duration(us)"].strip())
                if not start.is_finite() or not us.is_finite() or us <= 0:
                    raise ValueError(f"Invalid timestamp or duration in {path}")
                streams.add((row["Device_id"], row["Stream ID"]))
                name = row["Op Name"]
                if "indexer_prologue_qw_impl" in name:
                    op = "qw"
                elif "index_k6kernel" in name or "index_k::kernel" in name:
                    op = "k"
                elif "index_prolog6kernel" in name or "index_prolog::kernel" in name:
                    op = "fused"
                else:
                    raise ValueError(f"Unexpected extra kernel {name} in {path}")
                events.append((start, op, us))
    events.sort()
    if len(streams) != 1 or len(events) != 3 * repeats or len({e[0] for e in events}) != len(events):
        raise ValueError(f"Expected {3 * repeats} distinct tasks on one stream, got {len(events)} on {streams}")
    result = []
    for i in range(repeats):
        group = events[i * 3:i * 3 + 3]
        if tuple(e[1] for e in group) != order(i):
            raise ValueError(f"Unexpected task order at repeat {i}: {group}")
        sample = {op: us for _, op, us in group}
        sample["split"] = sample["qw"] + sample["k"]
        result.append(sample)
    return result


def summarize(samples):
    times = {name: median([s[name] for s in samples]) for name in ("qw", "k", "split", "fused")}
    ratio = times["split"] / times["fused"]
    return {**{name + "_us": float(us) for name, us in times.items()},
            "speedup": float(ratio), "target_us": float(times["split"] / Decimal("1.5")),
            "passed": ratio >= Decimal("1.5")}


def capture(root, t, s, block, args):
    import torch
    import torch_npu
    import deep_gemm as dg
    from test_index_prolog import make_case, run_and_compare

    torch.npu.set_device(args.device)
    with torch.inference_mode():
        _, a, b, caches = make_case(t, s, block)
        actual, cache, expected, reference_cache = caches
        run_and_compare(dg, a, b, caches)
        calls = dict(qw=lambda: dg.indexer_prologue_qw(**a),
                     k=lambda: dg.index_prolog_k(**b, index_k_cache=reference_cache),
                     fused=lambda: dg.index_prolog(**a, **b, index_k_cache=cache))
        outputs = {}

        def run(i):
            for op in order(i):
                outputs[op] = calls[op]()

        for i in range(args.warmup):
            run(i)
        # Fresh sentinels catch missing writes during the measured calls.
        actual.fill_(0xA5)
        expected.fill_(0xA5)
        torch.npu.synchronize()
        p = torch_npu.profiler
        config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                       l2_cache=False, data_simplification=False)
        with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                       experimental_config=config, on_trace_ready=p.tensorboard_trace_handler(str(root))):
            for i in range(args.repeats):
                run(i)
            torch.npu.synchronize()
        for fused, standalone in zip(outputs["fused"][:3], outputs["qw"], strict=True):
            torch.testing.assert_close(fused.cpu(), standalone.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
        info = dict(t=t, s=s, block=block, warmup=args.warmup, repeats=args.repeats, device=args.device,
                    soc=torch.npu.get_device_name(args.device), arch=dg.get_npu_arch(), blocks=dg.get_num_sms(),
                    torch=torch.__version__, torch_npu=torch_npu.__version__, module=dg.__file__)
        (root / "capture.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def shape(text):
    try:
        t, s, b = map(int, text.split(":"))
        if min(t, s, b) > 0:
            return t, s, b
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use positive query_rows:key_rows:page_size")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=shape, nargs="+", default=[(96, 96, 64), (4096, 4096, 128), (4096, 2048, 64)])
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.repeats < 2 or args.warmup < 1:
        p.error("Use at least two repeats and one warmup")
    results = []
    for t, s, b in args.cases:
        root = args.out / f"q{t}-k{s}-b{b}"
        if not args.summarize_only:
            root.mkdir(parents=True, exist_ok=False)
            capture(root, t, s, b, args)
        info = json.loads((root / "capture.json").read_text(encoding="utf-8"))
        if (info["t"], info["s"], info["block"]) != (t, s, b):
            raise ValueError(f"Profile does not match {root}")
        samples = read_samples(root, info["repeats"])
        with (root / "samples.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=("qw", "k", "split", "fused"))
            writer.writeheader()
            writer.writerows(samples)
        result = dict(**info, **summarize(samples))
        print(json.dumps(result), flush=True)
        results.append(result)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if not all(r["passed"] for r in results):
        raise SystemExit("At least one shape missed the 1.5x target")


if __name__ == "__main__":
    main()
