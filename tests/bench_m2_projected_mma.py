"""Matched EP8 BF16-to-BF16 projected M2 latency, including preparation and shared gating.

torchrun --standalone --nproc-per-node=8 tests/bench_m2_projected_mma.py --output latency.jsonl
"""
import argparse
import json
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist

import deep_gemm as dg
from test_m2_routed_moe import EXPERTS, HIDDEN, INTERMEDIATE, TOPK, W8A8, align, inputs, quantize, weights
from test_m2_projected_precision import MMA


@torch.no_grad()
def sample(op, m, windows):
    # Each timing window is the slowest rank's mean per graph replay.
    repeats = min(8, max(1, 4096 // m))
    expected = op().clone()
    align()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = op()
    for _ in range(8):
        graph.replay()
    align()
    assert torch.equal(output, expected) and expected.isfinite().all()
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(windows)]
    align()
    for start, end in events:
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
    torch.npu.synchronize()
    us = torch.tensor([a.elapsed_time(b) * 1000 / repeats for a, b in events], device='npu')
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    assert torch.equal(output, expected)
    graph.reset()
    align()
    return us.cpu().tolist(), expected


def run(args):
    assert dist.get_world_size() == 8
    rank = dist.get_rank()
    gen = torch.Generator(device='npu').manual_seed(2293)

    def matrix(n, k, scale):
        return torch.randn(n, k, generator=gen, dtype=torch.bfloat16, device='npu') * scale

    down, up = matrix(3072, HIDDEN, .02), matrix(3072, HIDDEN, .02)
    shared = dg.transform_weights_for_mega_moe(quantize(matrix(6144, 3072, .09)),
                                               quantize(matrix(3072, 3072, .02)), mma_type=W8A8)
    routed, buffers = {}, {}
    for mode in args.modes:
        # Identical BF16 generators for all modes. Transform weights outside graph capture.
        routed[mode] = dg.transform_weights_for_mega_moe(*weights(rank, mode != 'w8a8'), mma_type=MMA[mode])
        buffers[mode] = dg.SymmBuffer(dist.group.WORLD, EXPERTS, 32768, TOPK, HIDDEN, INTERMEDIATE,
                                      num_shared_experts=1, mma_type=MMA[mode], m2_projected=True)
    with open(args.output if rank == 0 else os.devnull, 'w', buffering=1) as f:
        for i, seed in enumerate(args.seeds):
            for j, m in enumerate(args.sizes if i % 2 == 0 else reversed(args.sizes)):
                _, ids, prob = inputs(rank, m, seed, masked=False)
                ids = ids.int().contiguous()
                gates = torch.cat((prob, torch.full_like(prob[:, :1], .125)), dim=1)
                rng = torch.Generator().manual_seed(17 * seed + rank + m)
                x = torch.randn(m, 3072, generator=rng, dtype=torch.bfloat16).npu()
                shift = (i + j) % len(args.modes)
                for index, mode in enumerate(args.modes[shift:] + args.modes[:shift]):
                    policies = [(m <= 1024, None)]
                    if args.hybrid_order:
                        policies = [(True, None), (False, True)]
                        if (i + j + index + (args.hybrid_order == 'reverse')) % 2:
                            policies.reverse()
                    reference = None
                    for low, projection in policies:
                        def op():
                            return dg.m2_mega_moe(x, ids, gates, down, up, *routed[mode], *shared, buffers[mode],
                                                  low_latency=low, low_latency_projection=projection,
                                                  fused_input_prepare=True)

                        us, output = sample(op, m, args.windows)
                        if reference is not None:
                            assert torch.equal(output, reference), (seed, rank, m, mode)
                        reference = output
                        result = dict(mode=mode, seed=seed, m=m, low=low, us=us, p50=statistics.median(us),
                                      p95=statistics.quantiles(us, n=100, method='inclusive')[94])
                        if args.hybrid_order:
                            result['low_latency_projection'] = projection
                        print(json.dumps(result), file=f)
                        if not rank:
                            label = mode if not args.hybrid_order else mode + ('/LL' if low else '/HT+decode')
                            print(seed, m, label, round(result['p50'], 2), round(result['p95'], 2), flush=True)
    for buf in buffers.values():
        buf.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', nargs='+', type=int, default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512,
                                                               640, 768, 896, 960, 1023, 1024, 1025, 1536,
                                                               2048, 2049, 3072, 4095, 4096,
                                                               8192, 16384, 32768])
    parser.add_argument('--modes', nargs='+', choices=MMA, default=list(MMA))
    parser.add_argument('--seeds', nargs='+', type=int, default=[127, 542, 983])
    parser.add_argument('--hybrid-order', choices=('forward', 'reverse'),
                        help='pair LL and HT with decode projections, alternating which runs first')
    parser.add_argument('--windows', type=int, default=60)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not all(1 <= m <= 32768 for m in args.sizes) or args.windows < 2:
        parser.error('expected 1..32768 rows and at least two timing windows')
    if args.hybrid_order and max(args.sizes) > 1024:
        parser.error('use --sizes with at most 1024 local tokens for paired decode timing')
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl')
    try:
        run(args)
    finally:
        dist.destroy_process_group()
