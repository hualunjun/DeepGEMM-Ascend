"""EP8 and EP16 M2 regression using the projected CANN tolerances and a slot-ordered reference.

torchrun --standalone --nproc-per-node=8 tests/test_m2_projected_precision.py --compare-orders
"""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

import deep_gemm as dg
from generators import _FP4_BYTE_LUT, _FP4_VALUES, ceil_to_ue8m0
from test_m2_projected_moe import quantize_activation
from test_m2_routed_moe import (CAPACITY, EXPERTS, HIDDEN, INTERMEDIATE, TOPK, W8A8,
                                align, gather, inputs, quantize, weights)


MMA = {'w8a8': W8A8, 'w4a8': 'fp8xfp4+fp8xfp4', 'w4a4': 'fp4xfp4+fp4xfp4'}
SIZES = (1, 2, 3, 4, 8, 16, 24, 32, 48, 63, 64, 65, 80, 96, 112, 127, 128, 129, 144, 160,
         192, 224, 255, 256, 257, 272, 288, 320, 352, 384, 416, 448, 480, 511, 512, 513,
         544, 576, 608, 640, 672, 704, 736, 767, 768, 769, 800, 832, 864, 896, 928, 960,
         992, 1023, 1024)
SEEDS = (127, 542, 983, 741, 1729, 2503)


def unpack_mx(pair):
    x, scale = pair
    shape = (*x.shape[:-1], x.shape[-1] // 64, 2)
    return x, scale.view(torch.uint8).reshape(shape).view(torch.float8_e8m0fnu)


def mx_linear(activation, weight):
    x, sx = unpack_mx(activation)
    w, sw = unpack_mx(weight)
    return torch_npu.npu_quant_matmul(x, w.t(), sw.transpose(0, 1), pertoken_scale=sx,
                                      output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])


def expand_fp4(pair, lut):
    # E2M1 is exactly representable in E4M3. Keep MX exponents unchanged.
    data, sf = pair
    if data.dtype != torch.int8:
        return pair
    return lut[data.view(torch.uint8).long()].flatten(-2).to(torch.float8_e4m3fn), sf


def quantize_intermediate_fp4(act):
    # The epilogue rounds the scaled value to BF16 before ties-to-even E2M1 conversion.
    groups = act.unflatten(-1, (-1, 32))
    scale = ceil_to_ue8m0(groups.abs().amax(-1).clamp_min(1e-4) / 6)
    normalized = (groups / scale.unsqueeze(-1)).bfloat16().float()
    mag = normalized.abs()
    code = torch.zeros_like(mag, dtype=torch.int32)
    for i, mid in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        code += (mag >= mid) if i % 2 else (mag > mid)
    values = torch.tensor(_FP4_VALUES[:8], device=act.device)[code.long()] * normalized.sign()
    packed = (scale.view(torch.int32) // 2**23).to(torch.uint8).contiguous().view(torch.int16)
    return values.flatten(-2).to(torch.float8_e4m3fn), packed


def expert(x, layers, activation, betas, prob=None, fp4=False, lut=None):
    q = expand_fp4(quantize(x, fp4), lut)
    gate, up = mx_linear(q, layers[0]).float().chunk(2, dim=1)
    if activation == 'swiglu':
        act = torch.nn.functional.silu(gate) * up
    else:
        gate_beta, up_beta = betas
        act = (gate_beta * (gate / gate_beta).tanh()) * gate.sigmoid() * (up_beta * (up / up_beta).tanh())
    if prob is not None:
        act = act * prob  # Routed probability precedes the second MX quantization.
    return mx_linear(quantize_intermediate_fp4(act) if fp4 else quantize_activation(act), layers[1])


def ordered_sum(parts):
    acc = torch.zeros_like(parts[:, 0])
    for slot in range(TOPK):
        acc = acc + parts[:, slot]
    return acc


def references(rank, raw, shared, down, up, x, ids, gates, activation, betas, compare_orders, fp4=False):
    if activation == 'situglu':
        # A Python float divisor can lower to multiplication by a rounded reciprocal.
        # Broadcast FP32 tensor divisors to preserve the reference division before MX rounding.
        betas = torch.tensor(betas, dtype=torch.float32, device=x.device).split(1)
    lut = torch.tensor(_FP4_BYTE_LUT, device=x.device) if fp4 else None
    tokens = gather(x @ down)
    all_ids = gather(ids).cpu()
    prob = gather(gates[:, :TOPK].contiguous())
    contrib = tokens.new_zeros((len(tokens), TOPK, HIDDEN), dtype=torch.float32)
    local_experts = EXPERTS // dist.get_world_size()
    for e in range(local_experts):
        rows, slots = torch.where(all_ids == rank * local_experts + e)
        if not len(rows):
            continue
        rows, slots = rows.npu(), slots.npu()
        layers = [(w[e], sf[e]) for w, sf in raw]
        contrib[rows, slots] = expert(tokens[rows], layers, activation, betas, prob[rows, slots, None], fp4, lut).float()

    # Each (token, slot) has exactly one owner. Keep all slots separate across ranks.
    dist.all_reduce(contrib)
    parts = contrib.chunk(dist.get_world_size())[rank]
    shared_term = expert(x, shared, activation, betas).float() * gates[:, TOPK:].float()

    def finish(acc):
        projected = acc.bfloat16().npu() @ up.T
        return (projected.float() + shared_term).bfloat16()

    yield 'slot', finish(ordered_sum(parts))
    if compare_orders:
        yield 'sum', finish(contrib.sum(1).chunk(dist.get_world_size())[rank])
        order = ids.cpu().long().argsort(dim=1).npu()
        sorted_parts = parts[torch.arange(len(ids)).npu()[:, None], order]
        yield 'expert', finish(ordered_sum(sorted_parts))
        yield 'fp64', finish(parts.cpu().double().sum(1))


def measure(output, golden):
    # ops-transformer d64e4a3aa, test_mega_moe_projected_a5.py::check_dense_output
    assert output.shape == golden.shape and output.dtype == golden.dtype == torch.bfloat16
    actual, expected = output.float().cpu(), golden.float().cpu()
    assert actual.isfinite().all() and expected.isfinite().all()
    diff = (actual - expected).abs()
    rms = (diff.square().mean() / expected.square().mean()).sqrt().item()
    limit = 0.02 + 0.02 * expected.abs()
    exceed = int((diff > limit).sum())
    result = dict(size=diff.numel(), different=int((diff != 0).sum()), maximum=diff.max().item(),
                  rms=rms, exceed=exceed, ok=exceed == 0 and rms <= 0.01)
    if exceed:
        row, col = divmod(int((diff - limit).argmax()), diff.shape[1])
        result['worst'] = [row, col, actual[row, col].item(), expected[row, col].item(), limit[row, col].item()]
    return result


def verify_dispatch(rank, buf, down, up, rw, sw, check_projection):
    """Check local decode ownership and dispatch ring reuse against throughput."""
    # Every rank selects the same template. Individual ranks can select different
    # dispatch schedules even when the local token count is zero.
    # Mix the small-row schedule and the AIV0-assisted path within one EP16 group.
    uneven = (0, 3, 4, 16, 17, 64, 129, 1024, 1, 63, 65, 96, 128, 255, 512, 960)
    edge_rank = rank % 8
    cases = [('uneven', uneven[rank]),
             ('masked', 256), ('hot', 2048), ('shared', 256)]
    policies = [(True, None), (False, None)]
    if check_projection:
        cases.append(('projection_edges', (0, 2, 128, 129, 383, 384, 896, 1023)[edge_rank]))
        policies.extend([(False, True), (True, False)])
    if dist.get_world_size() == 8 and buf.mma_type == MMA['w4a4']:
        # Exercise different local Linear1 schedules and both route-copy tails.
        # Short decode shares a buffer with both adjacent schedules across ranks.
        cases.append(('short_decode', (1, 4, 6, 12, 24, 31, 32, 33)[rank]))
        # Cover each 8-lane group, empty peers and reuse of the same count slots.
        cases.extend([('short_hot', 32), ('short_shared', 6), ('short_masked', 24)])
        cases.append(('decode_edges', (3, 4, 8, 9, 32, 33, 64, 65)[rank]))
        cases.append(('route_edges', (96, 256, 257, 383, 384, 385, 512, 513)[rank]))
        cases.append(('routed_l1_edges', (16, 127, 128, 129, 640, 641, 768, 769)[rank]))
        # Mix single- and two-row dispatch, including tails and both range boundaries.
        cases.append(('dispatch_pair_edges', (639, 640, 641, 642, 1023, 1024, 1025, 1026)[rank]))
        # Cross each projection tile boundary with the same EP and mixed local batch sizes.
        cases.append(('projection_tile_edges', (640, 641, 767, 768, 769, 895, 896, 897)[rank]))
    if buf.mma_type == W8A8:
        # Exercise different local Linear2 schedules in one group and force
        # repeated ring reuse while the segmented schedule is active.
        cases.extend([('segment_edges', (0, 65, 511, 767, 768, 960, 1024, 1025)[edge_rank]),
                      ('segment_hot', 960)])
    for case, m in cases:
        _, ids, prob = inputs(rank, m, 741, masked=case in ('masked', 'short_masked'))
        if case in ('hot', 'segment_hot'):
            ids.copy_(torch.arange(TOPK, device=ids.device).expand(m, TOPK))
        if case == 'short_hot':
            hot = torch.tensor([0, 15, 16, 31, 32, 47, 48, 63, 64, 80, 96, 112], device=ids.device)
            ids.copy_(hot.expand(m, TOPK))
        if case in ('shared', 'short_shared'):
            ids.fill_(-1)
        x = torch.randn(m, 3072, generator=torch.Generator().manual_seed(741 + rank),
                        dtype=torch.bfloat16).npu()
        gates = torch.cat((prob, torch.full_like(prob[:, :1], 0.125)), dim=1)
        expected = ids.cpu().flatten()
        counts = expected[expected >= 0].bincount(minlength=EXPERTS).int().npu()
        by_source = None
        if case.startswith('short_'):
            peers = [torch.empty_like(counts) for _ in range(dist.get_world_size())]
            dist.all_gather(peers, counts)
            by_source = torch.stack(peers).chunk(dist.get_world_size(), dim=1)[rank].contiguous()
        dist.all_reduce(counts)
        local = counts.chunk(dist.get_world_size())[rank]
        first = None
        for low, projection in policies:
            stats = torch.zeros_like(local)
            output = dg.m2_mega_moe(x, ids.int(), gates, down, up, *rw, *sw, buf,
                                    low_latency=low, low_latency_projection=projection,
                                    fused_input_prepare=True, cumulative_local_expert_recv_stats=stats)
            align()
            assert output.shape == x.shape and output.isfinite().all(), (case, rank, low)
            assert torch.equal(stats, local), (case, rank, low)
            if by_source is not None:
                assert torch.equal(buf.expert_recv_count, by_source), (case, rank, low, 'source counts')
            if first is not None:
                assert torch.equal(output, first), (case, rank, low, projection, 'template mismatch')
            first = output.clone()
        if not rank:
            print(f'Dispatch check passed: {case}', flush=True)


@torch.no_grad()
def run(args, rank, buf):
    raw = weights(rank, buf.mma_type != W8A8)
    gen = torch.Generator(device='npu').manual_seed(2293)

    def matrix(n, k, scale):
        return torch.randn(n, k, generator=gen, dtype=torch.bfloat16, device='npu') * scale

    down, up = matrix(3072, HIDDEN, 0.02), matrix(3072, HIDDEN, 0.02)
    shared = (quantize(matrix(6144, 3072, 0.09)), quantize(matrix(3072, 3072, 0.02)))
    rw = dg.transform_weights_for_mega_moe(*raw, mma_type=buf.mma_type, activation=buf.activation)
    if buf.mma_type != W8A8:
        # Expand one expert at a time to bound temporary memory.
        lut = torch.tensor(_FP4_BYTE_LUT, device=down.device)
        raw = [(torch.stack([expand_fp4((w, None), lut)[0].view(torch.uint8) for w in layer]).view(torch.float8_e4m3fn), sf)
               for layer, sf in raw]
    sw = dg.transform_weights_for_mega_moe(*shared, mma_type=W8A8, activation=buf.activation)
    if args.check_dispatch:
        verify_dispatch(rank, buf, down, up, rw, sw, args.check_projection)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = {}
    with (args.output_dir / f'rank-{rank}.jsonl').open('w', buffering=1) as log:
        for index, seed in enumerate(args.seeds):
            for m in (args.sizes if index % 2 == 0 else args.sizes[::-1]):
                _, ids, prob = inputs(rank, m, seed, masked=False)
                ids = ids.int().contiguous()
                gates = torch.cat((prob, torch.full_like(prob[:, :1], 0.125)), dim=1)
                rng = torch.Generator().manual_seed(17 * seed + rank + m)
                x = torch.randn(m, 3072, generator=rng, dtype=torch.bfloat16).npu()
                counts = ids.cpu().flatten().bincount(minlength=EXPERTS).int().npu()
                dist.all_reduce(counts)
                local = counts.chunk(dist.get_world_size())[rank]
                for override in args.activations:
                    activation = buf.activation if override is None else override
                    betas = tuple(args.situglu_betas) if activation == 'situglu' else None
                    outputs = {}
                    modes = (True, False) if index % 2 == 0 else (False, True)
                    for low in modes if m <= CAPACITY else (False,):
                        stats = torch.zeros_like(local)
                        y = dg.m2_mega_moe(x, ids, gates, down, up, *rw, *sw, buf, low_latency=low,
                                           fused_input_prepare=True, cumulative_local_expert_recv_stats=stats,
                                           activation=override, situglu_betas=betas)
                        align()
                        torch.testing.assert_close(stats.cpu(), local.cpu(), atol=0, rtol=0)
                        assert y.shape == (m, 3072) and y.dtype == torch.bfloat16 and y.isfinite().all()
                        outputs[low] = y.clone()
                    # Check equality before using one copy for both templates' error metrics.
                    if True in outputs:
                        torch.testing.assert_close(outputs[True], outputs[False], atol=0, rtol=0)
                    if args.check_projection:
                        # Compare both overrides to the full tensor before sampling the reference.
                        for low in modes if m <= CAPACITY else (False,):
                            stats = torch.zeros_like(local)
                            mixed = dg.m2_mega_moe(
                                x, ids, gates, down, up, *rw, *sw, buf, low_latency=low,
                                low_latency_projection=not low, fused_input_prepare=True,
                                cumulative_local_expert_recv_stats=stats, activation=override, situglu_betas=betas)
                            torch.testing.assert_close(stats, local, atol=0, rtol=0)
                            torch.testing.assert_close(mixed, outputs[False], atol=0, rtol=0)
                    if args.check_unfused:
                        plain = dg.m2_mega_moe(x, ids, gates, down, up, *rw, *sw, buf, low_latency=False,
                                               activation=override, situglu_betas=betas)
                        torch.testing.assert_close(plain, outputs[False], atol=0, rtol=0)
                    results = {}
                    rows = slice(None)
                    if args.sample_rows and m > args.sample_rows:
                        rows = torch.linspace(0, m - 1, args.sample_rows).round().long().npu()
                    for name, ref in references(rank, raw, shared, down, up, x[rows], ids[rows], gates[rows],
                                                activation, betas, args.compare_orders, buf.linear1_fp4):
                        results[name] = measure(outputs[False][rows], ref)
                        failures[name] = failures.get(name, 0) + int(not results[name]['ok'])
                    print(json.dumps(dict(m=m, seed=seed, rank=rank, mode=args.mode, activation=activation,
                                          betas=betas, results=results)), file=log)
                    align()
            if rank == 0:
                print(f'Checked {len(args.sizes)} sizes for seed {seed}', flush=True)
    totals = torch.tensor(list(failures.values()), device='npu', dtype=torch.int32)
    dist.all_reduce(totals)
    failed = dict(zip(failures, totals.tolist()))
    if rank == 0:
        print(f'Failed rank outputs (slot required, other orders diagnostic): {failed}', flush=True)
    if failed['slot']:
        raise AssertionError(f"Slot-ordered reference failed on {failed['slot']} rank outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MMA, default='w8a8')
    parser.add_argument('--sample-rows', type=int, default=0, help='sample evenly spaced reference rows, default all')
    parser.add_argument('--check-projection', action='store_true',
                        help='also override the projection policy independently of the expert template')
    parser.add_argument('--check-dispatch', action='store_true',
                        help='compare templates on uneven ranks, sparse, concentrated and shared-only routes')
    parser.add_argument('--check-unfused', action='store_true', help='also compare with CANN input quantization')
    parser.add_argument('--sizes', nargs='+', type=int, default=SIZES)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--activations', nargs='+', choices=('situglu', 'swiglu'), default=[None],
                        help='per-call activation overrides tested on the same buffer')
    parser.add_argument('--buffer-activation', choices=('situglu', 'swiglu'))
    parser.add_argument('--situglu-betas', type=float, nargs=2, default=(10.0, 10.0))
    parser.add_argument('--output-dir', type=Path, default=Path('m2-precision'))
    parser.add_argument('--compare-orders', action='store_true', help='Also log three diagnostic reductions')
    args = parser.parse_args()
    if args.sample_rows < 0 or not all(1 <= m <= 32768 for m in args.sizes):
        parser.error('expected nonnegative sample rows and 1..32768 tokens')
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl')
    try:
        if dist.get_world_size() not in (8, 16):
            parser.error('this regression requires EP8 or EP16')
        buf = dg.SymmBuffer(dist.group.WORLD, EXPERTS, max(CAPACITY, max(args.sizes)), TOPK, HIDDEN, INTERMEDIATE,
                            num_shared_experts=1, mma_type=MMA[args.mode], activation=args.buffer_activation, m2_projected=True)
        try:
            run(args, dist.get_rank(), buf)
        finally:
            buf.destroy()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
