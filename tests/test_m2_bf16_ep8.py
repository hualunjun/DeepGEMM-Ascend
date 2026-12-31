"""Projected M2 BF16 experts, EP8 throughput, with optional CANN comparison.

torchrun --standalone --nproc-per-node=8 tests/test_m2_bf16_ep8.py --cann
--cann requires the projected cann_ops_transformer package and its OPP.
"""
import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

import deep_gemm as dg

MMA = "bf16xbf16+bf16xbf16"
H, D, K, E, EP = 1536, 3072, 12, 512, 8
LOCAL = E // EP


def matrix(rows, cols, fan_in, seed):
    rng = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, cols, generator=rng) / math.sqrt(fan_in)).bfloat16().npu()


def inputs(rank, m):
    # Same dense inputs and masks as the projected CANN test, including holes
    # in the middle of Top-12 so a shifted probability cannot go unnoticed.
    rng = torch.Generator().manual_seed(7201 + rank)
    x = torch.randn(m, D, generator=rng).bfloat16().npu()
    slots = torch.arange(K)
    ids = (torch.arange(m)[:, None] + slots % EP * LOCAL + slots // EP + rank) % E
    ids[::127] = -1
    ids[1 + rank::17, 2:5] = -1
    ids[8::31, :4] = -1
    ids[9::47, 1::2] = -1
    ids[10::59, :-1] = -1
    prob = torch.randn(m, K, generator=rng).softmax(dim=1)
    sw = 2 * torch.rand(m, 1, generator=rng) - 1
    sw[::7], sw[1::7] = 0, 1
    return x, ids.int().npu(), torch.cat((prob, sw), 1).npu()


def ffn(x, w1, w2):
    gate, up = F.linear(x, w1).float().chunk(2, dim=-1)
    beta = torch.tensor([10.0], dtype=torch.float32, device=x.device)
    act = beta * (gate / beta).tanh() * gate.sigmoid() * (beta * (up / beta).tanh())
    return F.linear(act.bfloat16(), w2)


def expert_outputs(x, ids, down, raw, rank, max_m):
    # Only the owner computes each (source rank, row, slot). No algorithm from
    # either fused operator is used for dispatch or the reference reduction.
    def gather(t, fill):
        padded = F.pad(t, (0, 0, 0, max_m - len(t)), value=fill)
        out = torch.empty((max_m * EP, t.size(1)), dtype=t.dtype, device=t.device)
        dist.all_gather_into_tensor(out, padded.contiguous())
        return out

    all_ids = gather(ids, -1).cpu()
    latent = gather(x @ down, 0)
    parts = torch.zeros(len(latent), K, H, dtype=torch.float32, device=x.device)
    counts = []
    for e in range(LOCAL):
        rows, slots = torch.where(all_ids == rank * LOCAL + e)
        counts.append(len(rows))
        if len(rows):
            rows = rows.npu()
            parts[rows, slots.npu()] = ffn(latent.index_select(0, rows), raw[0][e], raw[1][e]).float()
    dist.all_reduce(parts)
    return parts[rank * max_m:rank * max_m + len(x)].clone(), torch.tensor(counts)


def measure(actual, reference):
    assert actual.shape == reference.shape and actual.dtype == reference.dtype == torch.bfloat16
    a, b = actual.float().cpu(), reference.float().cpu()
    diff = (a - b).abs()
    bad = (diff > 0.02 + 0.02 * b.abs()) | ~diff.isfinite()
    norm = b.double().square().sum().item()
    err = diff.double().square().sum().item()
    rms = math.sqrt(err / norm) if norm else (0.0 if err == 0 else float("inf"))
    return dict(numel=a.numel(), max_abs=diff.max().item() if a.numel() else 0.,
                relative_rms=rms, bad=int(bad.sum()), different=int((diff != 0).sum()),
                nonfinite=int((~diff.isfinite()).sum()), passed=not bad.any().item() and rms <= 0.01)


@torch.no_grad()
def check_rounding(buf, cann, rank, bf16_situglu="baseline", bf16_aiv0_share=0.):
    """Distinguish FP32 accumulation, premature BF16 rounding and early route weighting."""
    # Project to all ones. SiTUGLU for the two pairs below rounds to 1 and
    # 1.015625. Channel 2 adds 11 small terms across K tiles before activation.
    x = torch.ones(4, D, dtype=torch.bfloat16, device="npu")
    down = torch.zeros(D, H, dtype=torch.bfloat16)
    down[0] = 1
    down = down.npu()
    up = torch.zeros(H, D, dtype=torch.bfloat16)
    up[:4, :4] = torch.eye(4)
    up = up.npu()
    w1 = torch.zeros(2 * H, H, dtype=torch.bfloat16)
    w1[:H, 0], w1[H:, 0] = 1.03125, 1.328125
    w1[1, 0], w1[H + 1, 0] = 1.0390625, 1.3359375
    w1[2, 128::128] = 1 / 512
    w2 = torch.zeros(H, H, dtype=torch.bfloat16)
    w2[0, 0], w2[1, 1], w2[2, 2] = 1, 1.375, 1
    w2[3, 0], w2[3, 128::128] = 1, 1 / 512
    raw = tuple(w.npu().repeat(LOCAL, 1, 1) for w in (w1, w2))
    shared = tuple(torch.zeros(n, D, device=x.device, dtype=x.dtype) for n in (2 * D, D))
    rw = dg.transform_weights_for_mega_moe(*raw, activation="situglu", mma_type=MMA)
    sw = dg.transform_weights_for_mega_moe(*shared, activation="situglu", mma_type=MMA)
    ids = (torch.arange(K, dtype=torch.int32) * 41).repeat(4, 1)
    ids[1:] = -1
    ids[1, 7], ids[2, 11] = 257, 511
    gates = torch.zeros(4, K + 1)
    gates[0, 0], gates[0, 1:K] = 1, 1 / 512
    gates[1, 7], gates[2, 11] = 0.625, 1
    ids, gates = ids.npu(), gates.npu()
    outputs = {"dg": dg.m2_mega_moe(x, ids, gates, down, up.t().contiguous(), *rw, *sw, buf,
                                    low_latency=False, bf16_situglu=bf16_situglu, bf16_aiv0_share=bf16_aiv0_share)}
    if cann is not None:
        from cann_ops_transformer.ops import mega_moe
        outputs["cann"], _ = mega_moe(x, ids, gates, [raw[0]], [raw[1]], cann,
                                       activation="situglu", activation_params={"beta": 10., "linear_beta": 10.},
                                       shared_l1_weights=[shared[0][None]], shared_l2_weights=[shared[1][None]],
                                       w_down=down, w_up=up)
    for name, output in outputs.items():
        y = output.cpu()
        # BF16 partial sums would give 1 for Combine and Linear2. Applying the
        # gate before Linear2 would give 0.87109375 instead of 0.875.
        values = [y[0, 0].item(), y[1, 1].item(), y[2, 2].item(), y[2, 3].item()]
        print(rank, name, "combine, gate, linear1, linear2", values, flush=True)
        assert values == [1.0234375, 0.875, 1.03125, 1.0234375] and not y[3].any()


@torch.no_grad()
def run(args, buf, cann, rank):
    down = matrix(D, H, D, 7300)
    up = matrix(H, D, H, 7301)
    up_nt = up.t().contiguous()
    shared = matrix(2 * D, D, D, 7302), matrix(D, D, D, 7303)
    raw = tuple(torch.stack([matrix(n, H, H, 8000 + 2 * e + layer)
                             for e in range(rank * LOCAL, (rank + 1) * LOCAL)])
                for layer, n in enumerate((2 * H, H)))
    rw = dg.transform_weights_for_mega_moe(*raw, activation="situglu", mma_type=MMA)
    sw = dg.transform_weights_for_mega_moe(*shared, activation="situglu", mma_type=MMA)
    assert buf.x.dtype == torch.bfloat16 and buf.l2_acts.dtype == torch.bfloat16
    assert buf.x_sf is None and buf.shared_l2_acts_sf is None
    errors = 0
    args.output_dir.mkdir(exist_ok=True, parents=True)
    log = args.output_dir / f"rank{rank}.jsonl"
    with log.open("w") as f:
        for name in args.cases:
            max_m = 65 if name == "uneven" else int(name)
            m = 5 if name == "uneven" and rank == 0 else max_m
            x, ids, gate_fp32 = inputs(rank, m)
            parts, expected = expert_outputs(x, ids, down, raw, rank, max_m)
            shared_ref = ffn(x, *shared)
            for dtype in (torch.float32, torch.bfloat16):
                gates = gate_fp32.to(dtype)
                accum = torch.zeros_like(parts[:, 0])
                for slot in range(K):
                    accum += parts[:, slot] * gates[:, slot:slot+1].float()
                routed_up = accum.bfloat16() @ up
                final = (routed_up.float() + gates[:, K:].float() * shared_ref.float()).bfloat16()
                outputs = {}
                for stage, ref in (("routed_up", routed_up), ("shared", shared_ref), ("final", final)):
                    g = gates.clone()
                    if stage == "routed_up":
                        g[:, K] = 0
                    elif stage == "shared":
                        g[:, :K], g[:, K] = 0, 1
                    stats = torch.zeros(LOCAL, dtype=torch.int32, device=x.device)
                    out = dg.m2_mega_moe(x, ids, g, down, up_nt, *rw, *sw, buf, low_latency=False,
                                         fused_input_prepare=args.direct_down, bf16_situglu=args.bf16_situglu,
                                         bf16_aiv0_share=args.bf16_aiv0_share, cumulative_local_expert_recv_stats=stats)
                    outputs[stage] = out
                    tests = {"dg_ref": measure(out, ref)}
                    count_errors = int((stats.cpu() != expected).sum())
                    if cann is not None:
                        from cann_ops_transformer.ops import mega_moe
                        y, counts = mega_moe(x, ids, g, [raw[0]], [raw[1]], cann,
                                             activation="situglu", activation_params={"beta": 10., "linear_beta": 10.},
                                             shared_l1_weights=[shared[0][None]], shared_l2_weights=[shared[1][None]],
                                             w_down=down, w_up=up)
                        tests["cann_ref"] = measure(y, ref)
                        tests["dg_cann"] = measure(out, y)
                        count_errors += int((counts.cpu().reshape(-1) != expected).sum())
                    if stage == "final":
                        recombined = (outputs["routed_up"].float().cpu() +
                                      gates[:, K:].float().cpu() * outputs["shared"].float().cpu()).bfloat16()
                        tests["gate_only"] = measure(out, recombined)
                        tests["gate_only"]["passed"] = tests["gate_only"]["different"] == 0
                    passed = all(r["passed"] for r in tests.values()) and count_errors == 0
                    errors += int(not passed)
                    rec = dict(rank=rank, case=name, m=m, gates=str(dtype).split(".")[-1], stage=stage,
                               counts_mismatched=count_errors, local_routes=int(expected.sum()), tests=tests, passed=passed)
                    print(json.dumps(rec), file=f, flush=True)
                    if rank == 0:
                        print(name, dtype, stage, passed, {k: t["max_abs"] for k, t in tests.items()}, flush=True)
            del parts
    failures = torch.tensor([errors], device="npu", dtype=torch.int32)
    dist.all_reduce(failures)
    if failures.item():
        raise AssertionError(f"{failures.item()} failed comparisons, see {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["512", "uneven"])
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--bf16-situglu", choices=("baseline", "direct", "lookup"), default="baseline")
    parser.add_argument("--bf16-aiv0-share", type=float, default=0.)
    parser.add_argument("--direct-down", action="store_true")
    parser.add_argument("--cann", action="store_true")
    parser.add_argument("--check-rounding", action="store_true", help="run an exact rounding probe before dense cases")
    parser.add_argument("--output-dir", type=Path, default=Path(os.getenv("M2_OUTPUT_DIR", "m2-bf16")))
    args = parser.parse_args()
    assert all(0 < (65 if name == "uneven" else int(name)) <= args.capacity for name in args.cases)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    buf = cann = None
    try:
        assert dist.get_world_size() == EP
        ready = torch.ones(1, device="npu")
        dist.all_reduce(ready)
        assert ready.item() == EP  # Finish HCCL setup before registering both symmetric buffers.
        buf = dg.SymmBuffer(dist.group.WORLD, E, args.capacity, K, H, H, 1, mma_type=MMA, m2_projected=True)
        if args.cann:
            from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe
            cann = get_symm_buffer_for_mega_moe(dist.group.WORLD, E, args.capacity, K, H, H)
        if args.check_rounding:
            check_rounding(buf, cann, dist.get_rank(), args.bf16_situglu, args.bf16_aiv0_share)
        run(args, buf, cann, dist.get_rank())
        dist.barrier()
    finally:
        if cann is not None:
            cann.destroy()
        if buf is not None:
            buf.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
