"""Profile Index-K on an Ascend NPU with DeepInfer on PYTHONPATH.

Run this script with --out TRACE. Export each PROF_* directory with msprof
--export=on --output=DIR from the CANN environment, then run
analyze_index_prolog_k.py TRACE RESULTS to summarize task_time CSVs.
Each case checks all cache bytes before warmup and alternates graph order by replay.
"""
import argparse
from pathlib import Path

import torch
import torch_npu
import deep_gemm
from tile_kernels import quant
from tile_kernels.transform import apply_rotary
from deepinfer.model_executor.layers.linear import ReplicatedLinear
from deepinfer.model_executor.layers.tilelang_ops.cache_common import (
    FP4_INDEX_KV_FORMAT as LAYOUT, ref_cast_from_bf16, split_kv_cache,
)
from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
    CastArgs, KVCacheOutArgs, NormArgs, RopeArgs, fused_norm_rope_cast_store_kvcache,
    fused_norm_rope_cast_store_kvcache_ref,
)
from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import _masked_cache_store


def make_calls(t, block):
    gen = torch.Generator().manual_seed(945 + t)
    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(device="npu", dtype=torch.bfloat16)

    x, w, gamma = rand(t, 512), rand(128, 512), rand(128)
    proj = ReplicatedLinear(512, 128, weight=torch.nn.Parameter(w, requires_grad=False))
    pos = torch.randperm(max(8192, t), generator=gen)[:t].to("npu", dtype=torch.int32)
    angles = torch.randn(max(8192, t), 32, generator=gen)
    table = torch.cat((angles.cos(), angles.sin()), 1).to("npu")
    pages = (t + block - 1) // block + 1
    slots = torch.randperm(pages * block, generator=gen)[:t].to("npu", dtype=torch.int32)
    def cache():
        return torch.full((pages, block, 1, 68), 0xA5, dtype=torch.uint8, device="npu")
    reference, native, model, stage = (cache() for _ in range(4))
    norm = NormArgs(gamma, 1e-6)
    rope = RopeArgs(pos, table, 64, False, offset=64)
    cast = CastArgs.from_cache_format(LAYOUT)
    ref_out = KVCacheOutArgs(reference, slots, layout=LAYOUT)
    model_out = KVCacheOutArgs(model, slots, layout=LAYOUT)
    def chain():
        fused_norm_rope_cast_store_kvcache_ref(proj(x), norm, rope, cast, ref_out)
    def production():
        fused_norm_rope_cast_store_kvcache(proj(x), norm, rope, cast, model_out)
    def fused():
        deep_gemm.index_prolog_k(x, w, gamma, pos, table, slots, native, eps=norm.eps)

    projected = proj(x)
    def rmsnorm():
        return quant.norm_forward(projected, gamma, norm.eps, with_rstd=False)[0]
    normalized = rmsnorm()
    rotated = normalized.clone()
    def rotary():
        apply_rotary(rotated.view(t, 1, 128)[..., 64:], cos_sin_cache=table,
                     positions=pos, interleaved=True, conjugate=False)
    rotary()
    def quantize():
        return ref_cast_from_bf16(rotated, LAYOUT)
    encoded = quantize()
    _, views = split_kv_cache(stage, LAYOUT)
    def store():
        # These are the two stores and the scale-packing step of store_kv_cache_ref.
        _masked_cache_store(views.quantized_data, slots, encoded.quantized_data, block)
        sf = encoded.sf_data.clone(memory_format=torch.contiguous_format).view(torch.uint8).view(t, -1)
        _masked_cache_store(views.sf_data, slots, sf, block)

    chain()
    production()
    fused()
    store()
    for dst in (native, model, stage):
        torch.testing.assert_close(dst.cpu(), reference.cpu(), rtol=0, atol=0)
    return {
        "chain": chain, "production": production, "fused": fused,
        "project": lambda: proj(x), "norm": rmsnorm, "rope": rotary,
        "quant": quantize, "store": store,
    }, lambda: rotated.copy_(normalized)


@torch.inference_mode()
def capture(args):
    from torch_npu.profiler import profile, ProfilerActivity, tensorboard_trace_handler
    torch.npu.set_device(args.device)
    for t, block in args.cases:
        calls, reset = make_calls(t, block)
        graphs = {}
        for name, call in {**calls, "reset": reset}.items():
            if name == "rope":
                reset()
            call()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                call()
            graphs[name] = graph
        order = ("chain", "project", "norm", "rope", "quant", "store", "production", "fused")
        def run_round(i):
            for name in (order if i % 2 == 0 else reversed(order)):
                if name == "rope":
                    graphs["reset"].replay()
                graphs[name].replay()
        for i in range(args.warmup):
            run_round(i)
        torch.npu.synchronize()
        root = args.out / f"t{t}-b{block}"
        root.mkdir(parents=True, exist_ok=False)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                     on_trace_ready=tensorboard_trace_handler(str(root))):
            for i in range(args.rounds):
                run_round(i)
            torch.npu.synchronize()
        print(f"captured tokens={t} block={block} rounds={args.rounds}", flush=True)
        del graphs, graph, calls, reset, call


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=lambda s: tuple(map(int, s.split(":"))), nargs="+",
                   default=[(96,64), (96,128), (2048,64), (4096,128), (1,64), (48,64),
                            (64,64), (80,64), (128,64), (17,64), (129,64)])
    p.add_argument("--rounds", type=int, default=31)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    capture(p.parse_args())
