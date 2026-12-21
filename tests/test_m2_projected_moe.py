"""EP8 regression and device-graph latency for M2 with a local shared expert."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

import deep_gemm as dg
from test_m2_routed_moe import (CAPACITY, EXPERTS, HIDDEN, INTERMEDIATE, SIZES, TOPK, W8A8,
                                align, ceil_to_ue8m0, graph_samples, inputs, linear, quantize,
                                reference as routed_reference, weights)


def quantize_activation(act):
    groups = act.reshape(act.size(0), -1, 32)
    scale = ceil_to_ue8m0(groups.abs().amax(-1).clamp_min(1e-4) / 448)
    data = (groups / scale.unsqueeze(-1)).flatten(1).to(torch.float8_e4m3fn)
    packed = (scale.view(torch.int32) // 2**23).to(torch.uint8).contiguous().view(torch.int16)
    return data, packed


def shared_reference(x, w1, w2, betas=(10., 10.)):
    gate, up = linear(quantize(x), w1).float().chunk(2, dim=1)
    gate_beta, up_beta = betas
    act = (gate_beta * (gate / gate_beta).tanh()) * gate.sigmoid() * (up_beta * (up / up_beta).tanh())
    return linear(quantize_activation(act), w2)


def expand_experts(rank, raw, latent, ids, prob, betas=(10., 10.)):
    # The fast reference reuses MegaMoE's activation and can hide rounding
    # differences shared by both templates. Keep all 12 routes of each row.
    parts = []
    for start in range(0, len(latent), 2048):
        rows = torch.arange(start, min(start + 2048, len(latent)), device=latent.device)
        parts.append(routed_reference(rank, raw, latent, ids, prob, betas, rows).clone())
    return torch.cat(parts)


def check(actual, ref):
    a, b = actual.float(), ref.float()
    sq, norm = (a - b).square(), a.square() + b.square()
    values = torch.stack((sq.sum() / norm.sum().clamp_min(1e-30),
                          (sq.sum(1) / norm.sum(1).clamp_min(1e-30)).max() if len(a) else sq.sum()))
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    return values.tolist()


def check_shared_sum():
    # Exercise the gate layouts the projected-path reference with a constant gate cannot distinguish.
    gen = torch.Generator(device='npu').manual_seed(839)
    for m in (31, 65, 128, 4096, 4097):
        x = torch.randn(m, 3072, generator=gen, device='npu', dtype=torch.bfloat16)
        shared = torch.randn_like(x)
        for dtype in (torch.bfloat16, torch.float32):
            gates = torch.randn(m, 13, generator=gen, device='npu', dtype=dtype)
            for gate in (gates[:, 12], gates[:1, 12].expand(m)):
                actual = x.clone()
                dg._C._m2_shared_sum_(actual, shared, gate)
                expected = torch.addcmul(x.float(), shared.float(), gate[:, None].float()).bfloat16()
                assert torch.equal(actual, expected), (m, dtype, gate.stride())


def check_bf16_output_projection(m):
    # The first projection lands exactly halfway between two BF16 values.
    # The shared add must consume the rounded projection, even with a broadcast gate.
    w = torch.zeros(3072, 1536, device='npu', dtype=torch.bfloat16)
    w[:, :2] = 1
    x = w.new_zeros((m, 1536))
    x[:, 0], x[:, 1] = 1, 2.**-8
    shared = w.new_full((m, 3072), 2.**-8)
    projected = torch.nn.functional.linear(x, w)
    for dtype in (torch.float32, torch.bfloat16):
        gates = torch.ones(m, 13, device=x.device, dtype=dtype)
        gates[1::2, 12] = -1
        for gate in (gates[:, 12], gates[:1, 12].expand(m)):
            actual = dg._C._m2_project_and_add_shared(x, w, shared, gate)
            expected = torch.addcmul(projected.float(), shared.float(), gate[:, None].float()).bfloat16()
            assert actual is not None and torch.equal(actual, expected), (dtype, gate.stride())
    transposed = w.T.contiguous().T
    assert dg._C._m2_project_and_add_shared(x, transposed, shared, gates[:, 12]) is None


def check_fused_input_quantization():
    # An identity submatrix isolates quantization from GEMM accumulation order.
    w = torch.zeros(3072, 1536, dtype=torch.bfloat16, device='npu')
    diagonal = torch.arange(1536, device='npu')
    w[diagonal, diagonal] = 1.
    groups = torch.tensor([0., -0., 2.**-125, 2.**-100, 1e-4, 1., 1.75, 1.875,
                           448., 450., 2.**40, -2.**40], dtype=torch.bfloat16, device='npu')
    x = groups.repeat_interleave(32).repeat(2, 8)
    x[1, 0] = float('inf')
    x[1, 32] = float('nan')
    latent = x @ w
    scratch = torch.full_like(latent, float('nan'))
    for fp4 in (True, False):
        expected = (*quantize(latent, fp4), *quantize(x))
        actual = [torch.empty_like(t) for t in expected]
        for extra in ((), (scratch,)):
            for a in actual:
                a.view(torch.uint8).fill_(0x7f)
            dg._C._m2_prepare_inputs(x, w, *actual, *extra)
            for a, b in zip(actual, expected):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), ('fused MX mismatch', fp4)
        assert torch.equal(scratch[0], latent[0]), 'caller-provided BF16 scratch was not populated'

    # Exercise the full-row path and both grouped paths with incomplete tails.
    gen = torch.Generator(device=w.device).manual_seed(3647)
    for m in (32, 385, 1024, 1025, 2049, 4095, 4096, 4097):
        samples = torch.randn(m, 3072, dtype=torch.bfloat16, device=w.device, generator=gen)
        for fp4 in (False, True):
            expected = (*quantize(samples[:, :1536].contiguous(), fp4), *quantize(samples))
            outputs = [torch.empty_like(t) for t in expected]
            dg._C._m2_prepare_inputs(samples, w, *outputs, None, None, m < 1024)
            for result, reference in zip(outputs, expected):
                assert torch.equal(result.view(torch.uint8), reference.view(torch.uint8)), (m, fp4, result.shape)

    # A padded ID row includes masked experts. The last gate belongs to the
    # shared expert and must never spill into the next routed row.
    check_route_copy(w, 2, fp4=False, decode=False)
    for m in (2, 9, 65, 511, 512, 513):
        check_route_copy(w, m, fp4=True, decode=True)


def check_route_copy(w, m, *, fp4, decode):
    x = w.new_zeros((m, 3072))
    scratch = w.new_zeros((m, 1536))
    actual = (*quantize(scratch, fp4), *quantize(x))
    dst_ids = torch.empty((m, 12), device=x.device, dtype=torch.int64)
    dst_weights = torch.empty_like(dst_ids, dtype=torch.float32)
    for id_dtype in (torch.int32, torch.int64):
        ids = torch.arange(-1, m * 13 - 1, device=x.device, dtype=id_dtype).reshape(m, 13)[:, :12]
        for gate_dtype in (torch.bfloat16, torch.float32):
            gates = torch.arange(m * 13, device=x.device, dtype=torch.float32).reshape(m, 13).to(gate_dtype)
            for src_ids, src_gates in ((ids, gates), (ids.contiguous(), gates[:1].expand(m, -1)),
                                       (ids, gates.T.contiguous().T)):
                dst_ids.fill_(-2)
                dst_weights.fill_(-1)
                routes = (src_ids, src_gates, dst_ids, dst_weights)
                dg._C._m2_prepare_inputs(x, w, *actual, scratch, routes, decode)
                assert torch.equal(dst_ids, src_ids.long())
                assert torch.equal(dst_weights, src_gates[:, :12].float())


@torch.no_grad()
def run(args):
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group('hccl')
    assert dist.get_world_size() == 8
    shared_stream = torch.npu.Stream(device=rank) if args.overlap_inputs else None
    if args.task == 'precision':
        check_shared_sum()
        if args.bf16_up and dg.get_num_sms() == 32:
            # Cover both N tile widths, partial M tiles and the prefill boundary.
            for m in (17, 65, 128, 1024, 1025, 2049, 4095, 4097):
                check_bf16_output_projection(m)
        if args.fused_inputs:
            check_fused_input_quantization()
    capacity = max(CAPACITY, max(args.sizes))
    shape = (dist.group.WORLD, EXPERTS, capacity, TOPK, HIDDEN, INTERMEDIATE)
    betas = tuple(args.betas)
    fused = dg.SymmBuffer(*shape, num_shared_experts=1, mma_type=W8A8, activation='situglu', m2_projected=True)
    base = dg.SymmBuffer(*shape, mma_type=W8A8, activation='situglu', base=fused) if args.task == 'precision' else None
    # The per-expert reference gathers identical row ranges on every rank.
    expand = args.task == 'precision' and args.bf16_up and not (args.uneven or args.mixed_decode)
    raw = weights(rank, False)
    routed = dg.transform_weights_for_mega_moe(*raw, mma_type=W8A8)
    if not expand:
        del raw
    gen = torch.Generator(device='npu').manual_seed(2293)

    def matrix(n, k, scale):
        return torch.randn(n, k, generator=gen, dtype=torch.bfloat16, device='npu') * scale

    down = matrix(3072, 1536, 0.02)
    up = matrix(3072, 1536, 0.02)
    if not args.bf16_up:
        up = quantize(up)
    reference_up = up
    if args.prepack_up:
        up = (up[0], dg.transform_sf_into_required_layout(up[1], 3072, 1536, (1, 1, 32), is_sfa=False))
    shared_raw = (quantize(matrix(6144, 3072, 0.09)), quantize(matrix(3072, 3072, 0.02)))
    shared = dg.transform_weights_for_mega_moe(*shared_raw, mma_type=W8A8)
    records = []
    for seed in args.seeds:
        for case_m in (args.sizes if seed % 2 else reversed(args.sizes)):
            if args.mixed_decode:
                # A rank with few local tokens can still receive many rows per
                # expert, or more active experts than fit in the return ring.
                m = (1, 2, 3, 0, case_m, case_m, case_m, case_m)[rank]
            else:
                m = (0 if rank == 0 else max(1, case_m - rank)) if args.uneven else case_m
            _, ids, prob = inputs(rank, m, seed, masked=args.task == 'precision' and seed % 2 == 0)
            if args.task == 'precision' and (args.uneven or args.mixed_decode) and seed % 2 == 0:
                # Concentrate traffic across ranks, including experts with multiple 256-row blocks.
                hot = torch.arange(TOPK, device=ids.device) * (EXPERTS // TOPK)
                ids = torch.where(ids < 0, ids, hot)
            token_gen = torch.Generator().manual_seed(17 * seed + rank + m)
            x = torch.randn(m, 3072, generator=token_gen, dtype=torch.bfloat16).npu()
            if args.task == 'precision':
                # Exercise the decode helper with no routed work, on both sides
                # of the peer-return boundary and with multiple shared blocks.
                check_empty = case_m <= 65 or case_m in (128, 129, 512)
                variants = ['both', 'shared_only', 'routed_only'] if check_empty else ['both']
            else:
                variants = ['both']
            for variant in variants:
                routes = torch.full_like(ids, -1) if variant == 'shared_only' else ids
                weight = {'both': 0.125, 'routed_only': 0.0, 'shared_only': 0.375}[variant]
                gates = torch.cat((prob, torch.full_like(prob[:, :1], weight)), dim=1)
                if args.task == 'precision':
                    latent = x @ down
                    base.topk_idx[:m].copy_(routes)
                    base.topk_weights[:m].copy_(prob)
                    if m:
                        values, scales = quantize(latent)
                        base.x[:m].copy_(values)
                        base.x_sf[:m].copy_(scales)
                    routed_gold = torch.empty_like(latent)
                    dg.fp8_fp4_mega_moe(routed_gold, *routed, base, low_latency=False, situglu_betas=betas)
                    ref = x
                    expanded_ref = None
                    if m:
                        projected_gold = (routed_gold @ reference_up.T if args.bf16_up else
                                          linear(quantize(routed_gold), reference_up))
                        shared_gold = shared_reference(x, *shared_raw, betas).float() * weight
                        ref = (projected_gold.float() + shared_gold).bfloat16()
                        if expand and variant == 'both':
                            independent = expand_experts(rank, raw, latent, routes, prob, betas)
                            routed_errors = check(routed_gold, independent)
                            expanded_ref = ((independent @ reference_up.T).float() + shared_gold).bfloat16()
                    expected = routes.cpu().flatten()
                    counts = expected[expected >= 0].bincount(minlength=EXPERTS).int().npu()
                    dist.all_reduce(counts)
                    first = None
                modes = (False, True) if seed % 2 else (True, False)
                if case_m > CAPACITY:  # Low latency has 4096 source slots per expert.
                    modes = (False,)
                for low in modes:
                    def op(stats=None, input_stream=shared_stream, bounds=betas, use_low=low):
                        return dg.m2_mega_moe(x, routes, gates, down, up, *routed, *shared, fused,
                                              situglu_betas=bounds,
                                              low_latency=use_low, cumulative_local_expert_recv_stats=stats,
                                              shared_input_stream=input_stream, fused_input_prepare=args.fused_inputs)
                    row = dict(m=m, low=low, seed=seed, variant=variant, betas=betas,
                               up_dtype='bf16' if args.bf16_up else 'mxfp8')
                    if args.mixed_decode:
                        row['case_m'] = case_m
                    if args.task == 'precision':
                        stats = torch.zeros_like(counts.chunk(8)[rank])
                        output = op(stats)
                        align()
                        assert torch.equal(stats, counts.chunk(8)[rank]) and output.isfinite().all().item()
                        if shared_stream is not None:
                            assert torch.equal(output, op(input_stream=None)), (rank, m, 'stream mismatch')
                        if first is not None:
                            assert torch.equal(first, output), (rank, m, 'template mismatch')
                        first = output
                        row['errors'] = check(output, ref)
                        if expanded_ref is not None:
                            row['routed_errors'] = routed_errors
                            row['expanded_errors'] = check(output, expanded_ref)
                    else:
                        row['us'] = graph_samples(op, args.repeats, args.samples)
                    if rank == 0:
                        records.append(row)
                        print('M2_PROJECTED', json.dumps(row), flush=True)
                    if args.task == 'precision':
                        assert max(row['errors']) < 5e-6, row
                        if expanded_ref is not None:
                            assert max(row['routed_errors'] + row['expanded_errors']) < 5e-6, row
                if (args.task == 'precision' and seed == 127 and case_m in (64, 128, 512) and
                        not (args.uneven or args.mixed_decode) and variant == 'both' and args.bf16_up):
                    # Exercise overrides on the same live buffer, including both
                    # single-beta fallbacks from the SiTUGLU lookup table.
                    for bounds in ((7., 10.), (10., 5.)):
                        def core(low):
                            out = torch.empty_like(latent)
                            sh = dg.fp8_fp4_mega_moe(out, *routed, fused, *shared, low_latency=low,
                                                     situglu_betas=bounds)
                            return out, sh.clone()
                        ref_core = core(True)
                        actual_core = core(False)
                        assert all(torch.equal(a, b) for a, b in zip(ref_core, actual_core)), (rank, bounds)
                        projected = torch.nn.functional.linear(ref_core[0], up)
                        expected = torch.addcmul(projected.float(), ref_core[1].float(), gates[:, 12:13]).bfloat16()
                        for use_low in (True, False):
                            assert torch.equal(op(bounds=bounds, use_low=use_low), expected), (rank, use_low, bounds)
                    assert torch.equal(op(), first)
                    if betas == (10., 10.):
                        default = dg.m2_mega_moe(x, routes, gates, down, up, *routed, *shared, fused,
                                                 low_latency=low, fused_input_prepare=args.fused_inputs,
                                                 shared_input_stream=shared_stream)
                        assert torch.equal(default, first), (rank, 'default SiTUGLU bounds')
                if (args.task == 'precision' and seed == 127 and case_m in (64, 128, 512) and
                        not (args.uneven or args.mixed_decode) and variant == 'both'):
                    # Gate values are runtime graph inputs; a replay must observe column 13.
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph):
                        captured = op()
                    gates[:, 12].fill_(0.375)
                    if shared_stream is not None or args.fused_inputs:
                        x.neg_()
                    graph.replay()
                    align()
                    eager = op(input_stream=None)
                    align()
                    assert torch.equal(captured, eager) and not torch.equal(eager, first)
                    graph.reset()
    if rank == 0:
        Path(args.output).write_text(json.dumps(records))
    align()
    if base is not None:
        base.destroy()
    fused.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('precision', 'perf'), required=True)
    parser.add_argument('--sizes', type=int, nargs='+', default=SIZES)
    parser.add_argument('--seeds', type=int, nargs='+', default=[127, 542])
    parser.add_argument('--betas', type=float, nargs=2, default=(10., 10.), metavar=('GATE', 'UP'))
    up_options = parser.add_mutually_exclusive_group()
    up_options.add_argument('--bf16-up', action='store_true', help='project the BF16 combine output directly')
    up_options.add_argument('--prepack-up', action='store_true', help='prepare fixed MXFP8 up-projection scales before capture')
    prep_options = parser.add_mutually_exclusive_group()
    prep_options.add_argument('--overlap-inputs', action='store_true', help='quantize the shared input on a second stream')
    prep_options.add_argument('--fused-inputs', action='store_true', help='prepare routed and shared MXFP8 inputs in one kernel')
    parser.add_argument('--samples', type=int, default=9)
    batches = parser.add_mutually_exclusive_group()
    batches.add_argument('--uneven', action='store_true', help='zero local tokens on rank 0, unequal batches on the other ranks')
    batches.add_argument('--mixed-decode', action='store_true', help='use 1, 2, 3, 0 tokens on ranks 0-3 and the selected size on ranks 4-7')
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--output', default='m2-projected.json')
    run(parser.parse_args())
