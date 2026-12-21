"""Regular W4 validation. Run from a checkout with PYTHONPATH pointing at the build under test.

python tests/bench_regular_w4.py --mode prepare
torchrun --standalone --nproc-per-node=8 tests/bench_regular_w4.py --mode w4a4
torchrun --standalone --nproc-per-node=8 tests/bench_regular_w4.py --mode w4a8
Use --mode legacy for the original W4A8 SwiGLU API.
"""
import argparse
import hashlib
import json
import math
import os
from statistics import median

import torch
import torch.distributed as dist
import torch_npu

import deep_gemm as dg
from test_m2_routed_moe import (EXPERTS, HIDDEN, INTERMEDIATE, TOPK, align, graph_samples,
                                inputs, quantize, weights)
from test_regular_w4_ep8 import measure, reference


def emit(**fields):
    print("W4_RESULT", json.dumps(fields, allow_nan=False), flush=True)


def timed_pair(old, new, repeats, samples):
    graphs = []
    for fn in (old, new):
        fn()
        graph = torch.npu.NPUGraph()
        # One replay contains the entire sample, avoiding a host launch per op.
        with torch.npu.graph(graph):
            for _ in range(repeats):
                fn()
        for _ in range(5):
            graph.replay()
        graphs.append(graph)
    torch.npu.synchronize()
    times = [[], []]
    for r in range(samples):
        for index in ((0, 1) if r % 2 == 0 else (1, 0)):
            begin, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            # Queue both event records before the timed workload reaches the NPU.
            dg._C.npu_sleep(5_000_000)
            begin.record()
            graphs[index].replay()
            end.record()
            end.synchronize()
            times[index].append(begin.elapsed_time(end) * 1000 / repeats)
    for graph in graphs:
        graph.reset()
    return times


def prepare_only(args):
    # The rank-local input kernel has no HCCL dependencies. Use the same layouts
    # as EP8 and verify actual fused dispatch, even on a single available device.
    for fp4 in (True, False):
        for m in args.sizes:
            if m > 1024:
                continue
            x, ids, prob = inputs(0, m, 542, masked=True)

            def allocate():
                data = x.new_empty((m, HIDDEN // 2 if fp4 else HIDDEN),
                                   dtype=torch.int8 if fp4 else torch.float8_e4m3fn)
                sf = x.new_empty((m, HIDDEN // 64), dtype=torch.int16)
                shared = torch.empty_like(x, dtype=torch.float8_e4m3fn) if fp4 else data
                return torch.empty_like(ids), torch.empty_like(prob), data, sf, shared, torch.empty_like(sf) if fp4 else sf

            split, fused = allocate(), allocate()

            def old():
                dg._C._dynamic_mx_quant_into(x, split[2], split[3], 0 if fp4 else 1)
                if fp4:
                    dg._C._dynamic_mx_quant_into(x, split[4], split[5], 1)
                split[0].copy_(ids)
                split[1].copy_(prob)

            def new():
                if not dg._C._prepare_w4_inputs(x, ids, prob, *fused):
                    raise RuntimeError("The input preparation kernel was not selected")

            def compare():
                for index, (a, b) in enumerate(zip(split, fused)):
                    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                        raise AssertionError((fp4, m, index, "byte mismatch"))

            old()
            new()
            compare()
            a, b = timed_pair(old, new, args.repeats, args.samples)
            compare()
            emit(mode="prepare", format="w4a4" if fp4 else "w4a8", m=m, bitwise=True,
                 split_us=a, fused_us=b, speedup=median(a) / median(b))


def distributed(args):
    rank, world = dist.get_rank(), dist.get_world_size()
    legacy, fp4 = args.mode == 'legacy', args.mode == 'w4a4'
    mma = 'fp4xfp4+fp4xfp4' if fp4 else 'fp8xfp4+fp8xfp4'
    activation = 'swiglu' if legacy else 'situglu'
    raw = weights(rank, True)
    gen = torch.Generator(device='npu').manual_seed(2293)
    shared = [quantize(torch.randn(n, k, generator=gen, device='npu', dtype=torch.bfloat16) * scale)
              for n, k, scale in ((2 * INTERMEDIATE, HIDDEN, 0.15), (HIDDEN, INTERMEDIATE, 0.03))]
    kwargs = {} if legacy else dict(mma_type=mma)
    routed = dg.transform_weights_for_mega_moe(*raw, **kwargs)
    local = dg.transform_weights_for_mega_moe(*shared, **kwargs)
    if not legacy:
        kwargs.update(shared_w8a8=fp4)
    buf = dg.SymmBuffer(dist.group.WORLD, EXPERTS, args.capacity, TOPK, HIDDEN, INTERMEDIATE,
                        num_shared_experts=1, **kwargs)
    try:
        for m in args.sizes:
            low = m <= (1024 if fp4 else 639)
            x, ids, prob = inputs(rank, m, 127, masked=False)
            out = torch.empty_like(x)

            def prepare():
                if not legacy and hasattr(buf, "prepare_w4_inputs"):
                    buf.prepare_w4_inputs(x, ids, prob)
                    return
                if fp4:
                    buf.prepare_fp4_fp8_inputs(x)
                elif not legacy:
                    dg._C._dynamic_mx_quant_into(x, buf.x[:m], buf.x_sf[:m], 1)
                else:
                    buf.x[:m].copy_(q[0])
                    buf.x_sf[:m].copy_(q[1])
                buf.topk_idx[:m].copy_(ids)
                buf.topk_weights[:m].copy_(prob)

            def invoke():
                if not legacy:
                    prepare()
                dg.fp8_fp4_mega_moe(out, *routed, buf, *local, activation=activation, low_latency=low)

            if legacy:
                q = quantize(x)
                prepare()
            dg._C.set_dry_run(True)
            try:
                invoke()
            finally:
                dg._C.set_dry_run(False)
            align()
            out.fill_(float('nan'))
            invoke()
            align()
            first = out.clone()
            assert torch.isfinite(out).all()
            rows = torch.linspace(0, m - 1, min(m, args.reference_rows)).round().long().npu()
            ref = reference(rank, raw, shared, x[rows], ids[rows], prob[rows], fp4, activation, (10., 10.))
            result = measure(out[rows], ref)
            assert result["ok"], (rank, m, result)
            rank_err = torch.tensor([result["rms"], result["maximum"]], dtype=torch.float32, device="npu")
            dist.all_reduce(rank_err, op=dist.ReduceOp.MAX)
            digest = hashlib.sha256(out.cpu().view(torch.uint8).numpy().tobytes()).digest()
            data = torch.tensor(list(digest), dtype=torch.int32, device='npu')
            hashes = [torch.empty_like(data) for _ in range(world)]
            dist.all_gather(hashes, data)
            if args.unroll:
                # Keep the host launch rate from limiting small EP8 kernels.
                def batch():
                    for _ in range(args.repeats):
                        invoke()

                values = [t / args.repeats for t in graph_samples(batch, 1, args.samples)]
            else:
                values = graph_samples(invoke, args.repeats, args.samples)
            assert all(math.isfinite(t) and t > 0 for t in values)
            assert torch.equal(first, out), (rank, m, "replay changed output")
            if rank == 0:
                emit(mode=args.mode, ep=world, m=m, capacity=args.capacity, low_latency=low,
                     calls_per_graph=args.repeats if args.unroll else 1,
                     reference_rows_per_rank=len(rows), max_relative_rms=rank_err[0].item(),
                     max_abs=rank_err[1].item(), median_us=median(values), samples_us=values,
                     hashes=[bytes(v.tolist()).hex() for v in hashes])
            align()
    finally:
        buf.destroy()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["prepare", "w4a4", "w4a8", "legacy"], required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 16, 64, 96, 256, 640, 1024, 1025, 4096])
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--unroll", action="store_true",
                        help="Capture all distributed repetitions in one graph per sample")
    parser.add_argument("--reference-rows", type=int, default=32)
    args = parser.parse_args()
    if not __debug__ or min(*args.sizes, args.samples, args.repeats, args.reference_rows) < 1 or max(args.sizes) > args.capacity:
        parser.error("Enable assertions and provide positive sizes within capacity")
    torch.npu.set_device(int(os.getenv("LOCAL_RANK", "0")))
    print("Loaded", dg._C.__file__, torch.__version__, torch_npu.__version__, args, flush=True)
    if args.mode == "prepare":
        prepare_only(args)
        return
    dist.init_process_group("hccl")
    try:
        distributed(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
