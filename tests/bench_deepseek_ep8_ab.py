"""Eight-rank graph replay A/B for DeepInfer's DeepSeek shapes."""
import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist
import torch_npu

import deep_gemm as dg


def make_weights(rank):
    generator = torch.Generator(device='npu')

    def quant(shape, fp4):
        data = torch.randn(shape, device='npu', dtype=torch.bfloat16, generator=generator) * 0.05
        dtype = torch_npu.float4_e2m1fn_x2 if fp4 else torch.float8_e4m3fn
        values, scales = torch_npu.npu_dynamic_mx_quant(data, dst_type=dtype, scale_alg=0 if fp4 else 1)
        return values.view(torch.int8) if fp4 else values, scales.reshape(*shape[:-1], -1).view(torch.int16)

    shapes = [(4608, 5120), (5120, 2304)]
    generator.manual_seed(2017 + rank)
    layers = []
    for shape in shapes:
        experts = [quant(shape, True) for _ in range(48)]
        layers.append(tuple(torch.stack(items) for items in zip(*experts)))
    generator.manual_seed(401)
    shared = [quant(shape, False) for shape in shapes]
    return [dg.transform_weights_for_mega_moe(*pair, mma_type='fp4xfp4+fp4xfp4') for pair in (layers, shared)]


def replay(op, expected, out, reps):
    op()
    torch.npu.synchronize()
    assert torch.equal(out, expected)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        op()
    for _ in range(4):
        graph.replay()
    torch.npu.synchronize()
    dist.barrier()
    a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(reps):
        graph.replay()
    b.record()
    torch.npu.synchronize()
    us = torch.tensor(a.elapsed_time(b) * 1000 / reps, device='npu')
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    out.fill_(float('nan'))
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out, expected)
    graph.reset()
    return us.item()


def measure(args, m, rank, weights):
    routed, shared = weights
    cap = max(4096, m)
    buf = dg.SymmBuffer(dist.group.WORLD, 384, cap, 6, 5120, 2304, num_shared_experts=1,
                        mma_type='fp4xfp4+fp4xfp4', shared_w8a8=True)
    try:
        gen = torch.Generator(device='npu').manual_seed(541 + rank)
        x = torch.randn((m, 5120), device='npu', dtype=torch.bfloat16, generator=gen)
        logits, ids = torch.randn((m, 384), device='npu', generator=gen).topk(6)
        buf.topk_idx[:m].copy_(ids)
        buf.topk_weights[:m].copy_(logits.softmax(-1))
        out = torch.empty_like(x)

        def core():
            dg.fp8_fp4_mega_moe(out, *routed, buf, *shared, activation='swiglu', activation_clamp=7.,
                                low_latency=m == 96)

        def layer():
            buf.prepare_fp4_fp8_inputs(x)
            core()

        variants = ['base', 'peer'] if args.branch == 'ep8' else {
            96: ['base', 'dual'], 4096: ['base', 'native', 'dual', 'native+dual'],
            8192: ['base', 'ahead2', 'ahead6', 'dual']}[m]
        for name in ('DG_PREFILL_NATIVE_4K', 'DG_PREFILL_LOOKAHEAD_8K', 'DG_DECODE_PEER_M96'):
            os.environ.pop(name, None)
        if args.branch == 'safe':
            os.environ['DG_PREFILL_NATIVE_4K'] = '0'
            buf._dual_quant_m96_only = False
            buf._dual_quant = False
        layer()
        expected = out.clone()
        assert torch.isfinite(expected).all()
        tensors = [buf.x, buf.x_sf, buf.shared_l1_acts, buf.shared_l1_acts_sf]
        ref = [t[:m].view(torch.uint8).clone() for t in tensors]
        samples = {v: [] for v in variants}
        for i in range(args.rounds):
            for v in variants if i % 2 == 0 else variants[::-1]:
                os.environ['DG_DECODE_PEER_M96'] = str(int(v == 'peer'))
                os.environ['DG_PREFILL_NATIVE_4K'] = str(int('native' in v))
                os.environ['DG_PREFILL_LOOKAHEAD_8K'] = {'ahead2': '2', 'ahead6': '6'}.get(v, '4')
                if args.branch == 'safe':
                    buf._dual_quant = 'dual' in v
                if 'dual' in v:
                    for t in tensors:
                        t[:m].view(torch.uint8).fill_(255)
                    buf.prepare_fp4_fp8_inputs(x)
                    assert all(torch.equal(t[:m].view(torch.uint8), r) for t, r in zip(tensors, ref))
                us = replay(layer if args.branch == 'safe' else core, expected, out, args.reps)
                samples[v].append(us)
                if rank == 0:
                    print(json.dumps(dict(m=m, variant=v, round=i, us=us)), flush=True)
        if rank == 0:
            print(json.dumps(dict(m=m, median_us={v: statistics.median(s) for v, s in samples.items()})), flush=True)
    finally:
        buf.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('branch', choices=['ep8', 'safe'])
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--reps', type=int, default=32)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group('hccl')
    try:
        assert dist.get_world_size() == 8
        weights = make_weights(rank)
        for m in ([96] if args.branch == 'ep8' else [96, 4096, 8192]):
            measure(args, m, rank, weights)
    finally:
        dist.destroy_process_group()
