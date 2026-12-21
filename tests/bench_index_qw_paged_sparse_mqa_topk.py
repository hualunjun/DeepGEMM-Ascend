"""Measure paged QW+TopK FIRST and REUSE from paired msprof Task Duration rows."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
from statistics import median
import subprocess


def order(repeat):
    return ("fused", "split") if repeat % 2 else ("split", "fused")


def capture(root, device, contexts, repeats, warmup):
    import torch
    import torch_npu
    import deep_gemm as dg
    from test_index_qw_paged_sparse_mqa_topk import make_case, compare, fused, split

    torch.npu.set_device(device)
    cases, shapes, results = [], [], {}
    for n in contexts:
        for group in (6, 1):
            capacity = min(2048, n // 32)
            a, b, prepare, _ = make_case(dg, 96, n, group, capacity)
            ref, new = prepare(), prepare()
            cases.append((a, b, {"split": ref, "fused": new}, ref._paged_sparse_mqa_state))
            shapes.append(dict(t=96, kv=n, requests=96 // group, group=group, candidates=capacity * 8))
    calls = {"split": split, "fused": fused}

    def run(idx, i):
        a, b, metadata, first_state = cases[idx]
        # Re-arm the host flag only. FIRST fully rebuilds each private snapshot from
        # the unchanged page map. No metadata-prepare tasks enter the timed region.
        for phase in ("first", "reuse"):
            for op in order(i):
                meta = metadata[op]
                if phase == "first":
                    meta._paged_sparse_mqa_state = first_state
                results[idx, phase, op] = calls[op](dg, a, b, meta)

    def check():
        for idx in range(len(cases)):
            for phase in ("first", "reuse"):
                compare(results[idx, phase, "fused"], results[idx, phase, "split"])
            compare(results[idx, "first", "fused"], results[idx, "reuse", "fused"])

    with torch.inference_mode():
        for idx in range(len(cases)):
            for i in range(warmup):
                run(idx, i)
        check()
        torch.npu.synchronize()
        p = torch_npu.profiler
        config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                       l2_cache=False, data_simplification=False)
        with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                       experimental_config=config, on_trace_ready=p.tensorboard_trace_handler(str(root))):
            for idx in range(len(cases)):
                for i in range(repeats):
                    run(idx, i)
            torch.npu.synchronize()
        check()
    info = dict(shapes=shapes, repeats=repeats, warmup=warmup, soc=torch.npu.get_device_name(device),
                blocks=dg.get_num_sms(), page=128, block=8, k=512, torch=torch.__version__,
                torch_npu=torch_npu.__version__)
    (root / "capture.json").write_text(json.dumps(info, indent=2))


def read_events(root):
    files = sorted(root.rglob("op_summary*.csv"))
    if not files:
        profiles = [p for p in root.rglob("PROF_*") if (p / "host").is_dir()]
        if len(profiles) != 1:
            raise ValueError("Expected one CANN profile")
        subprocess.run(["msprof", "--export=on", "--output=" + str(profiles[0])], check=True)
        files = sorted(root.rglob("op_summary*.csv"))
    events, streams = [], set()
    for file in files:
        with file.open(newline="", encoding="utf-8-sig") as fp:
            for row in csv.DictReader(fp):
                streams.add((row["Device_id"], row["Stream ID"]))
                name = row["Op Name"]
                if "qw_paged_sparse" in name:
                    op = "fused"
                elif "indexer_prologue_qw_impl" in name:
                    op = "qw"
                elif "paged_sparse_mqa_logits_impl" in name:
                    op = "sparse"
                elif row["OP Type"].lower() == "cast":
                    op = "cast"
                else:
                    raise ValueError(f"Unaccounted task {name}")
                if op in ("sparse", "fused"):
                    # FIRST is the first boolean template parameter for both kernels.
                    if "ILb1E" in name or "<true," in name:
                        op += "_first"
                    elif "ILb0E" in name or "<false," in name:
                        op += "_reuse"
                    else:
                        raise ValueError(f"Unknown phase for {name}")
                start = Decimal(row["Task Start Time(us)"].strip())
                duration = Decimal(row["Task Duration(us)"].strip())
                if not start.is_finite() or not duration.is_finite() or duration <= 0:
                    raise ValueError("Invalid msprof timestamp or duration")
                events.append((start, op, duration))
    if len(streams) != 1 or len(set(e[0] for e in events)) != len(events):
        raise ValueError(f"Expected distinct tasks on one stream, got {streams}")
    return sorted(events)


def summarize(info, events):
    repeats = info["repeats"]
    if len(events) != 8 * repeats * len(info["shapes"]):
        raise ValueError(f"Unexpected msprof task count {len(events)}")
    summary = []
    for idx, shape in enumerate(info["shapes"]):
        for phase_idx, phase in enumerate(("first", "reuse")):
            samples = []
            for i in range(repeats):
                offset = (idx * repeats + i) * 8 + phase_idx * 4
                tasks = events[offset:offset + 4]
                chain = ["qw", "cast", "sparse_" + phase]
                single = ["fused_" + phase]
                expected = chain + single if order(i)[0] == "split" else single + chain
                if [e[1] for e in tasks] != expected:
                    raise ValueError(f"Unexpected order at {shape} {phase} repeat {i}: {tasks}")
                times = {op.split("_")[0]: us for _, op, us in tasks}
                times["split"] = times["qw"] + times["cast"] + times["sparse"]
                samples.append(times)
            med = {key: median([s[key] for s in samples]) for key in samples[0]}
            summary.append(dict(**shape, phase=phase, repeats=repeats,
                                **{key + "_us": float(us) for key, us in med.items()},
                                gain_us=float(med["split"] - med["fused"]),
                                speedup=float(med["split"] / med["fused"]),
                                wins=sum(s["split"] > s["fused"] for s in samples)))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--kv", type=int, nargs="+", default=[8192, 32768, 65536])
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if not args.analyze:
        if args.warmup < 1 or args.repeats < 2 or any(n <= 2048 or n % 512 for n in args.kv):
            parser.error("Expected positive warmup, >=2 repeats, and KV >2048 in multiples of 512")
        args.out.mkdir(parents=True, exist_ok=False)
        capture(args.out, args.device, args.kv, args.repeats, args.warmup)
    summary = summarize(json.loads((args.out / "capture.json").read_text()), read_events(args.out))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for r in summary:
        print(r["kv"], r["group"], r["phase"], *(round(r[k], 5) for k in
              ("qw_us", "cast_us", "sparse_us", "split_us", "fused_us", "gain_us", "speedup", "wins")))
