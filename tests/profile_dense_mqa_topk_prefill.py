"""Compare the 4K DeepInfer indexer layer with identical ordered output on 32 Cubes."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path
from statistics import median

import torch
import torch_npu

import deep_gemm
import deep_select
from test_mqa_logits_topk import PAD, check_indices, make_case


K = 512
ROWS = 128
CHUNKS = 32


def make_layer(prefix_kv=0):
    if deep_gemm.get_num_sms() * 4 != ROWS:
        raise RuntimeError("This replay requires a 32-Cube device")
    dst = torch.empty((ROWS * CHUNKS, K), device="npu", dtype=torch.int32)
    segments = []
    for chunk in range(CHUNKS):
        (q, key, weights, starts, _, width), _ = make_case(ROWS, prefix_kv + 2048, 32, 128, K, fp4=True)
        if not chunk:
            kv = key
        first = chunk * ROWS
        ends = torch.tensor([prefix_kv + (i + 1) // 2 for i in range(first, first + ROWS)],
                            dtype=torch.int32, device="npu")
        segments.append(((q, kv, weights, starts, ends, width), dst[first:first + ROWS]))

    def split():
        for args, out in segments:
            deep_select.topk(deep_gemm.fp8_fp4_mqa_logits(*args), K, end=args[4],
                             sorted_index=True, idx_oob_fill_value=-1, output_idx_offset=args[3],
                             output_idx=out, indices_type=torch.int32, return_value=False)
        return dst

    def fused():
        # This compact specialization emits ascending positions. All starts are zero.
        # Keep concat and the conversion of the public padding sentinel inside profiling.
        joined = torch.cat([deep_gemm.fp8_fp4_mqa_logits_topk(*args, K) for args, _ in segments])
        return joined.masked_fill_(joined == PAD, -1)

    reference, actual = split().cpu(), fused().cpu()
    assert torch.equal(reference, actual), "ordered indices differ from DeepSelect"
    for (args, _), idx in zip(segments, actual.split(ROWS)):
        indices = idx.masked_fill(idx == -1, PAD)
        assert (indices[:, 1:] >= indices[:, :-1]).all()
        check_indices(indices.npu(), deep_gemm.fp8_fp4_mqa_logits(*args), args[4], K)
    return split, fused


def order(round_id):
    return (0, 1) if round_id % 2 == 0 else (1, 0)


def summarize(path, rounds):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: Decimal(row["Start Time(us)"].strip()))
    assert len(rows) == (3 * CHUNKS + 3) * rounds
    samples = {k: [] for k in ("logits", "topk", "split", "kernel", "post", "fused")}
    offset = 0
    for r in range(rounds):
        for arm in order(r):
            count = CHUNKS + 3 if arm else 2 * CHUNKS
            batch = rows[offset:offset + count]
            offset += count
            names = [row["Name"] for row in batch]
            us = [Decimal(row["Duration(us)"].strip()) for row in batch]
            assert all(t.is_finite() and t > 0 for t in us)
            if arm:
                assert all("mqa_logits_topk_impl" in n for n in names[:CHUNKS])
                assert all(op in n for op, n in zip(("Concat", "Equal", "MaskedFill"), names[CHUNKS:]))
                samples["kernel"].append(sum(us[:CHUNKS]))
                samples["post"].append(sum(us[CHUNKS:]))
                samples["fused"].append(sum(us))
            else:
                assert all("mqa_logits_impl" in n for n in names[::2])
                assert all("topk_select_kernel" in n for n in names[1::2])
                samples["logits"].append(sum(us[::2]))
                samples["topk"].append(sum(us[1::2]))
                samples["split"].append(sum(us))
    times = {name: median(values) for name, values in samples.items()}
    print("Median duration (us)", times)
    print(f"Speedup {times['split'] / times['fused']:.3f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--prefix-kv", type=int, choices=(0, 2048), default=0,
                        help="Compressed keys visible before the 4096-token chunk")
    opts = parser.parse_args()
    if opts.rounds < 1:
        parser.error("--rounds must be positive")
    opts.trace_dir.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(opts.device)
    torch.manual_seed(1214)
    arms = make_layer(opts.prefix_kv)
    for r in range(3):
        for arm in order(r):
            arms[arm]()
    torch.npu.synchronize()
    p = torch_npu.profiler
    with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                   on_trace_ready=p.tensorboard_trace_handler(str(opts.trace_dir))):
        for r in range(opts.rounds):
            for arm in order(r):
                arms[arm]()
        torch.npu.synchronize()
    [path] = opts.trace_dir.rglob("kernel_details.csv")
    summarize(path, opts.rounds)


if __name__ == "__main__":
    main()
