"""M2 routed-only EP8 validation and graph latency benchmark on Ascend 950DT.

torchrun --standalone --nproc-per-node=8 tests/test_m2_routed_moe.py --task precision
torchrun --standalone --nproc-per-node=8 tests/test_m2_routed_moe.py --task perf
"""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

import deep_gemm as dg
from generators import ceil_to_ue8m0


HIDDEN = INTERMEDIATE = 1536
EXPERTS, TOPK, CAPACITY = 512, 12, 4096
SIZES = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096)
W8A8 = 'fp8xfp8+fp8xfp8'


def quantize(x, fp4=False):
    dtype = torch_npu.float4_e2m1fn_x2 if fp4 else torch.float8_e4m3fn
    values, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=dtype, scale_alg=0 if fp4 else 1)
    return (values.view(torch.int8) if fp4 else values), scales.reshape(*x.shape[:-1], -1).view(torch.int16)


def weights(rank, fp4):
    result = []
    for layer, (n, k) in enumerate(((2 * INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE))):
        generator = torch.Generator(device='npu').manual_seed(1729 + 100 * rank + layer)
        data, scales = [], []
        for _ in range(EXPERTS // dist.get_world_size()):
            raw = torch.randn((n, k), generator=generator, device='npu', dtype=torch.bfloat16)
            values, sf = quantize(raw * (0.15 if layer == 0 else 0.03), fp4)
            data.append(values.view(torch.uint8))
            scales.append(sf)
        result.append((torch.stack(data).view(values.dtype), torch.stack(scales)))
    return result


def inputs(rank, m, seed, masked):
    gen = torch.Generator().manual_seed(983 * rank + 31 * seed + m)
    x = torch.randn(m, HIDDEN, generator=gen, dtype=torch.bfloat16).npu()
    logits = torch.randn(m, EXPERTS, generator=gen)
    if masked:
        logits[:, :12] += 4  # A hot rank and experts with little or no traffic.
    selected, ids = logits.topk(TOPK)
    sink = torch.randn(m, 1, generator=gen)
    probabilities = torch.cat((selected, sink), dim=1).softmax(dim=1)[:, :TOPK].contiguous()
    if masked and m > 1:
        ids[0].fill_(-1)
        ids[1::5, ::3] = -1
    return x, ids.npu(), probabilities.npu()


def gather(x):
    other = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(other, x.contiguous())
    return torch.cat(other)


def linear(x, weight):
    output = torch.empty(x[0].size(0), weight[0].size(0), dtype=torch.bfloat16, device='npu')
    dg.fp8_gemm_nt(x, weight, output, recipe=(1, 1, 32))
    return output


def reference(rank, raw, x, ids, prob, betas, positions):
    # Keep all 12 contributions of every selected source token on all ranks.
    tokens = gather(x[positions])
    ids = gather(ids[positions]).cpu()
    prob = gather(prob[positions])
    assignments = torch.zeros(len(ids), TOPK, HIDDEN, dtype=torch.float32, device='npu')
    for local in range(len(raw[0][0])):
        rows, slots = torch.where(ids == rank * len(raw[0][0]) + local)
        if rows.numel() == 0:
            continue
        rows, slots = rows.npu(), slots.npu()
        l1, l2 = [(w[local], sf[local]) for w, sf in raw]
        gate, up = linear(quantize(tokens[rows]), l1).float().chunk(2, dim=1)
        b1, b2 = betas
        act = ((b1 * (gate / b1).tanh()) * gate.sigmoid() * (b2 * (up / b2).tanh()))
        act = (act * prob[rows, slots, None]).reshape(len(rows), -1, 32)
        sf = ceil_to_ue8m0(act.abs().amax(-1).clamp_min(1e-4) / 448)
        values = (act / sf.unsqueeze(-1)).flatten(1).to(torch.float8_e4m3fn)
        packed = (sf.view(torch.int32) // 2**23).to(torch.uint8).contiguous().view(torch.int16)
        assignments[rows, slots] = linear((values, packed), l2).float()
    dist.all_reduce(assignments)
    return assignments.sum(1).bfloat16().chunk(dist.get_world_size())[rank]


def align():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def graph_samples(op, repeats, samples):
    op()
    align()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        op()
    for _ in range(4):
        graph.replay()
    align()
    values = []
    for _ in range(samples):
        align()
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        duration = torch.tensor(start.elapsed_time(end) * 1000 / repeats, device='npu')
        dist.all_reduce(duration, op=dist.ReduceOp.MAX)
        values.append(duration.item())
    graph.reset()
    return values


@torch.no_grad()
def run(args):
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group('hccl')
    assert dist.get_world_size() == 8
    raw = weights(rank, args.mode != W8A8)
    buf = dg.SymmBuffer(dist.group.WORLD, EXPERTS, CAPACITY, TOPK, HIDDEN, INTERMEDIATE,
                        mma_type=args.mode, activation='situglu')
    l1, l2 = dg.transform_weights_for_mega_moe(*raw, mma_type=args.mode, activation='situglu')
    records = []
    precision_failures = []

    def record(**values):
        if rank == 0:
            result = dict(mode=args.mode, task=args.task, **values)
            records.append(result)
            print('M2_RESULT', json.dumps(result), flush=True)
    for seed in args.seeds:
        sizes = args.sizes if seed % 2 else list(reversed(args.sizes))
        for m in sizes:
            verify = args.task == 'precision'
            x, ids, prob = inputs(rank, m, seed, masked=verify and seed % 2 == 0)
            buf.topk_idx[:m].copy_(ids)
            buf.topk_weights[:m].copy_(prob)
            def prepare():
                dg._C._dynamic_mx_quant_into(x, buf.x[:m], buf.x_sf[:m], 0 if buf.linear1_fp4 else 1)
            prepare()
            out = torch.empty_like(x)
            if verify:
                assert args.mode == W8A8
                positions = torch.linspace(0, m - 1, min(m, args.reference_rows)).round().long().npu()
                gold = reference(rank, raw, x, ids, prob, args.betas, positions)
                valid = ids.cpu().flatten()
                counts = valid[valid >= 0].bincount(minlength=EXPERTS).int().npu()
                dist.all_reduce(counts)
                expected = counts.chunk(8)[rank]
            first = None
            for low in ((False, True) if seed % 2 else (True, False)):
                def op(stats=None):
                    dg.fp8_fp4_mega_moe(out, l1, l2, buf, low_latency=low, situglu_betas=tuple(args.betas),
                                        cumulative_local_expert_recv_stats=stats)
                if verify:
                    stats = torch.zeros_like(expected)
                    out.fill_(float('nan'))
                    op(stats)
                    align()
                    assert torch.equal(stats, expected) and out.isfinite().all().item(), (rank, m, low)
                    if first is None:
                        first = out.clone()
                    else:
                        assert torch.equal(first, out), (rank, m, 'template mismatch')
                    actual, ref = out[positions].float(), gold.float()
                    sq = (actual - ref).square()
                    denom = actual.square() + ref.square()
                    metrics = torch.stack((sq.sum() / denom.sum().clamp_min(1e-30),
                                           (sq.sum(1) / denom.sum(1).clamp_min(1e-30)).max()))
                    dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
                    record(m=m, seed=seed, low=low, rows_per_rank=len(positions), diff=metrics.tolist())
                    if metrics.max().item() >= 5e-6:
                        precision_failures.append((seed, m, low, metrics.tolist()))
                else:
                    for scope in args.scopes:
                        def timed():
                            if scope == 'bf16':
                                prepare()
                            op()
                        values = graph_samples(timed, args.repeats, args.samples)
                        record(m=m, seed=seed, low=low, scope=scope, us=values)
    align()
    if rank == 0:
        Path(args.output).write_text(json.dumps(records))
    buf.destroy()
    dist.destroy_process_group()
    if precision_failures:
        raise AssertionError(f"M2 precision exceeded 5e-6: {precision_failures}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('precision', 'perf'), required=True)
    parser.add_argument('--mode', choices=(W8A8, 'fp8xfp4', 'fp4xfp4+fp8xfp4'), default=W8A8)
    parser.add_argument('--sizes', nargs='+', type=int, default=SIZES)
    parser.add_argument('--seeds', nargs='+', type=int, default=[127, 542])
    parser.add_argument('--reference-rows', type=int, default=16,
                        help='Number of source tokens checked on each rank in a precision run')
    parser.add_argument('--betas', nargs=2, type=float, default=[10.0, 10.0])
    parser.add_argument('--scopes', nargs='+', choices=('prequant', 'bf16'), default=('prequant', 'bf16'))
    parser.add_argument('--samples', type=int, default=9)
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--output', default='m2-results.json')
    args = parser.parse_args()
    if args.reference_rows < 1:
        parser.error('--reference-rows must be positive')
    run(args)
