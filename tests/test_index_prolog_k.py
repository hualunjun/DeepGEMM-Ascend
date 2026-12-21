"""Run the production golden on Ascend with the matching DeepInfer checkout on PYTHONPATH."""

import pytest
import torch
import torch_npu

import deep_gemm


def cache_pair(pages, block, gap):
    page_stride = block * 68 + gap
    shape = (pages, block, 1, 68)
    stride = (page_stride, 68, 68, 1)
    storage = torch.full((pages * page_stride + 64,), 0xA5, dtype=torch.uint8, device="npu")
    ref = storage.clone()
    return storage, storage.as_strided(shape, stride, 32), ref, ref.as_strided(shape, stride, 32)


@pytest.mark.parametrize("tokens,hidden,rotary_dim,neox,position_dtype,block,gap,nz", [
    (1,   512,  64, False, torch.int32,  8, 0, False),
    (17,  512,  64, True,  torch.int64, 32, 96, False),
    (96,  512, 128, False, torch.int64, 64, 0, True),
    (129, 576, 128, True,  torch.int32, 32, 64, False),
])
@torch.inference_mode()
def test_deepinfer_golden(tokens, hidden, rotary_dim, neox, position_dtype, block, gap, nz):
    from importlib.util import find_spec
    if find_spec("deepinfer") is None:
        pytest.skip("DeepInfer checkout required for the production golden")
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import FP4_INDEX_KV_FORMAT
    from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
        CastArgs, KVCacheOutArgs, NormArgs, RopeArgs,
        fused_norm_rope_cast_store_kvcache, fused_norm_rope_cast_store_kvcache_ref,
    )
    from deepinfer.model_executor.layers.linear import ReplicatedLinear

    rng = torch.Generator().manual_seed(123 + tokens)
    dtype = torch.bfloat16
    wk = torch.randn(128, hidden, generator=rng).to(device="npu", dtype=dtype)
    gamma = torch.randn(128, generator=rng).to(device="npu", dtype=dtype)
    eps = 1e-6
    # KProject.forward_pre_norm delegates directly to this DeepInfer layer.
    projection = ReplicatedLinear(hidden, 128, weight=torch.nn.Parameter(wk, requires_grad=False))
    x = torch.randn(tokens, hidden, generator=rng).to(device="npu", dtype=dtype)
    angles = torch.randn(23, rotary_dim // 2, generator=rng)
    trig = torch.cat((angles.cos(), angles.sin()), dim=1).to("npu")
    positions = torch.randint(23, (tokens,), generator=rng, dtype=position_dtype).to("npu")
    pages = (tokens + block - 1) // block + 2
    slots = torch.randperm(pages * block, generator=rng, dtype=torch.int32)[:tokens].clone()
    slots[4::7] = -1
    slots = slots.to("npu")
    actual, cache, expected, reference_cache = cache_pair(pages, block, gap)

    projected = projection(x)
    norm_args = NormArgs(gamma, eps)
    rope_args = RopeArgs(positions, trig, rotary_dim, neox, offset=128 - rotary_dim)
    cast_args = CastArgs.from_cache_format(FP4_INDEX_KV_FORMAT)
    # DeepInfer's unfused path uses norm_forward, apply_rotary and store_kv_cache_ref.
    fused_norm_rope_cast_store_kvcache_ref(
        projected, norm_args, rope_args, cast_args,
        KVCacheOutArgs(reference_cache, slots, layout=FP4_INDEX_KV_FORMAT),
    )
    weight = torch_npu.npu_format_cast(wk, 29) if nz else wk
    if nz:
        assert torch_npu.get_npu_format(weight) == 29
    result = deep_gemm.index_prolog_k(x, weight, gamma, positions, trig, slots, cache,
                                     eps=eps, is_neox=neox)
    assert result.data_ptr() == cache.data_ptr()
    expected_cpu = expected.cpu()
    torch.testing.assert_close(actual.cpu(), expected_cpu, rtol=0, atol=0)

    production = torch.full_like(expected, 0xA5)
    production_cache = production.as_strided(cache.shape, cache.stride(), cache.storage_offset())
    fused_norm_rope_cast_store_kvcache(
        projected, norm_args, rope_args, cast_args,
        KVCacheOutArgs(production_cache, slots, layout=FP4_INDEX_KV_FORMAT),
    )
    torch.testing.assert_close(production.cpu(), expected_cpu, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [0, 1, 129])
@torch.inference_mode()
def test_cache_bytes_at_fp4_midpoints(tokens):
    # Each positive row projects to ones, so RMSNorm with this epsilon rounds to one.
    # A negative first row makes the final rewrite to the same slot observable.
    dtype = torch.bfloat16
    x = torch.zeros(tokens, 512, dtype=dtype)
    x[:, 0] = 1
    if tokens > 1:
        x[0, 0] = -1
    weight = torch.zeros(128, 512, dtype=dtype)
    weight[:, 0] = 1
    gamma = torch.tensor(([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 4), dtype=dtype)
    gamma = torch.cat((gamma, 2 * gamma, torch.zeros_like(gamma), gamma / 2))
    trig = torch.cat((torch.ones(32), torch.zeros(32)))[None, :].to("npu")
    positions = torch.zeros(tokens, dtype=torch.int32, device="npu")
    slots = torch.full((tokens,), -1, dtype=torch.int32)
    if tokens:
        slots[0] = slots[-1] = 9
    actual, cache, expected, _ = cache_pair(3, 8, 96)
    if tokens:
        # Round to nearest even. The low nibble is the earlier channel.
        packed = [0x20, 0x42, 0x64, 0x76] * 4
        start = 32 + (8 * 68 + 96)
        value_offset = start + 64
        expected[value_offset:value_offset + 64] = torch.tensor(
            packed * 2 + [0] * 16 + packed, dtype=torch.uint8, device="npu")
        expected[start + 8 * 64 + 4:start + 8 * 64 + 8] = torch.tensor(
            [127, 128, 1, 126], dtype=torch.uint8, device="npu")
    deep_gemm.index_prolog_k(x.to("npu"), weight.to("npu"), gamma.to("npu"), positions, trig,
                             slots.to("npu"), cache, eps=1e-20)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("tokens,block,pages", [(96, 64, 2), (257, 64, 132), (8192, 128, 68), (8193, 128, 68)])
@torch.inference_mode()
def test_last_writer_across_tiles(tokens, block, pages):
    # 13 and 8205 have the same low 13 bits but belong to different cache slots.
    slots = torch.full((tokens,), -1, dtype=torch.int32)
    slots[0] = slots[tokens // 2] = slots[-1] = 13
    slots[1] = slots[-3] = 15
    slots[2] = slots[3] = 17
    slots[5] = pages * block
    if pages * block > 8205:
        slots[4] = slots[-2] = 8205
    valid = (slots >= 0) & (slots < pages * block)
    pos = torch.where(valid, 0, -40000).to(torch.int32)
    x = torch.zeros(tokens, 512, dtype=torch.bfloat16)
    x[:, 0] = 1
    x[1::2, 0] = -1
    w = torch.zeros(128, 512, dtype=torch.bfloat16)
    w[:, 0] = 1
    gamma = torch.ones(128, dtype=torch.bfloat16, device="npu")
    trig = torch.cat((torch.ones(32), torch.zeros(32)))[None, :].to("npu")
    actual, cache, expected, _ = cache_pair(pages, block, 96)
    # For +/-1, the group scale is 2^-2 and the signed E2M1 nibbles are 6 and 14.
    expected_cpu = expected.cpu()
    for row in valid.nonzero().flatten().tolist():
        page, offset = divmod(slots[row].item(), block)
        base = cache.storage_offset() + page * cache.stride(0)
        start = base + offset * 64
        expected_cpu[start:start + 64] = 0xEE if row % 2 else 0x66
        start = base + 64 * block + offset * 4
        expected_cpu[start:start + 4] = 125
    deep_gemm.index_prolog_k(x.to("npu"), w.to("npu"), gamma, pos.to("npu"), trig,
                             slots.to("npu"), cache, eps=1e-6)
    torch.testing.assert_close(actual.cpu(), expected_cpu, rtol=0, atol=0)
