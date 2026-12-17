"""Capture kernel_details for all four dense MQA calls in 64 synthetic prefill steps."""
import argparse
import csv
from pathlib import Path
import tempfile

import torch
import torch_npu
import deep_gemm as dg
from bench_mqa_topk_profile import cases
from test_mqa_logits_topk import make_case


def prepare(case):
    kind, _, k, bound, starts, ends = case
    n = len(starts)
    torch.manual_seed(47)
    q, kv, w = make_case(n, k, 32, 128, 512, fp4=True)[0][:3]
    q = q[0], q[1].contiguous().view(n, 32, 2)
    kv = kv[0], kv[1].contiguous()
    ks, ke = [torch.tensor(x, dtype=torch.int32, device="npu") for x in (starts, ends)]
    kwargs = {}
    if kind == "source":
        kwargs.update(candidate_blocks=torch.empty(n, 2048, dtype=torch.int32, device="npu"),
                      candidate_block_size=8)
    use_global = getattr(dg._C, "mqa_topk_supports_global_indices", False)
    if use_global:
        kwargs["return_global_indices"] = True

    def call():
        ids = dg.fp8_fp4_mqa_logits_topk(q, kv, w, ks, ke, bound, 512, **kwargs)
        if not use_global:
            pad = ids == torch.iinfo(torch.int32).max
            ids.add_(ks.unsqueeze(1))
            ids.masked_fill_(pad, -1)
        return ids

    return call


def profile(path, calls):
    p = torch_npu.profiler
    with p.profile(activities=[p.ProfilerActivity.NPU],
                   schedule=p.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
                   on_trace_ready=p.tensorboard_trace_handler(str(path)),
                   experimental_config=p._ExperimentalConfig(
                       profiler_level=p.ProfilerLevel.Level1, aic_metrics=p.AiCMetrics.PipeUtilization,
                       l2_cache=False, data_simplification=False)) as prof:
        for _ in range(3):
            dg._C.npu_sleep(200000)
            for step in range(64):
                dense, source = calls[2*(step % 11):2*(step % 11)+2]
                for _ in range(3):
                    dense()
                source()
            dg._C.npu_sleep(200000)
        torch.npu.synchronize()
        prof.step()
    files = list(path.rglob("kernel_details.csv"))
    assert len(files) == 1, files
    with files[0].open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def classify(name):
    for key, op in [("sleep_impl", "marker"), ("Transpose", "sf"), ("mqa_candidate_topk_impl", "mqa"),
                    ("mqa_logits_impl", "mqa"), ("EqScalar", "eq"), ("Add_", "add"),
                    ("MaskedFill", "fill")]:
        if key in name:
            return op
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    calls = [prepare(c) for c in cases(False, False)]
    for call in calls:
        for _ in range(3):
            call()
    torch.npu.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        rows = profile(Path(tmp), calls)
    stops = [i for i, r in enumerate(rows) if "sleep_impl" in r["Name"]]
    assert len(stops) == 6
    expected = ["mqa"] if getattr(dg._C, "mqa_topk_supports_global_indices", False) else [
        "sf", "sf", "mqa", "eq", "add", "fill"]
    data = []
    for run, (start, stop) in enumerate(zip(stops[::2], stops[1::2])):
        tasks = rows[start+1:stop]
        assert [classify(r["Name"]) for r in tasks] == expected * 256
        for index, row in enumerate(tasks):
            call = index // len(expected)
            data.append([run, call//4, call%4, classify(row["Name"]), row["Duration(us)"].strip()])
    with open(args.output, "x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["run", "step", "layer", "stage", "us"])
        writer.writerows(data)
    print("Verified 3 x 64 steps", len(data), "kernels")


if __name__ == "__main__":
    main()
