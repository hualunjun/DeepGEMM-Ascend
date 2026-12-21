"""Fused Index_prolog regression tests and shared NPU benchmark inputs."""
import pytest
import torch

from test_indexer_prologue_qw import golden, make_inputs, to_device


@pytest.fixture(scope="module")
def dg():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    import deep_gemm
    return deep_gemm


def make_case(t, s, block=64, *, h=512, dr=64, neox=False, nz=False, stress=False):
    import torch_npu
    from test_index_prolog_k import cache_pair

    host = make_inputs(t)
    a = to_device(host, raw_bytes=stress and t == 17)
    a["softmax_scale"] = 128 ** -0.5
    gen = torch.Generator().manual_seed(2305 + s)

    def bf(*shape):
        return torch.randn(*shape, generator=gen).bfloat16().npu()

    wk = bf(128, h)
    angles = torch.randn(257, dr // 2, generator=gen)
    pos = torch.randint(257, (s,), generator=gen, dtype=torch.int64 if neox else torch.int32)
    pages = (s + block - 1) // block + 1
    if stress and s >= 257:
        pages = max(pages, 8205 // block + 1)
    slots = torch.randperm(pages * block, generator=gen, dtype=torch.int32)[:s].clone()
    if stress and s >= 6:
        slots[3::11] = -1
        slots[1] = pages * block
        slots[0] = slots[s // 2] = slots[-1] = 13
        if pages * block > 8205:
            slots[2] = slots[-2] = 8205  # collision with slot 13 in the suffix table
        pos[(slots < 0) | (slots >= pages * block)] = -40000
    b = dict(latent=bf(s, h), wk=torch_npu.npu_format_cast(wk, 29) if nz else wk,
             norm_weight=bf(128), positions=pos.npu(), slots=slots.npu(),
             cos_sin_cache=torch.cat((angles.cos(), angles.sin()), 1).npu(), eps=1e-6, is_neox=neox)
    return host, a, b, cache_pair(pages, block, 96 if stress else 0)


def run_and_compare(dg, a, b, caches, **outputs):
    actual, cache, expected, ref_cache = caches
    want = dg.indexer_prologue_qw(**a)
    dg.index_prolog_k(**b, index_k_cache=ref_cache)
    got = dg.index_prolog(**a, **b, index_k_cache=cache, **outputs)
    assert len(got) == 4 and got[3].data_ptr() == cache.data_ptr()
    for name, result, ref in zip(("q", "descale_q", "w"), got[:3], want, strict=True):
        if name in outputs:
            assert result.data_ptr() == outputs[name].data_ptr()
        torch.testing.assert_close(result.cpu(), ref.cpu(), rtol=0, atol=0)
    # Include both guard regions and every gap between cache pages.
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    return got


def test_interface(dg):
    assert callable(dg.index_prolog)
    assert dg.Index_prolog is dg.index_prolog


@pytest.mark.parametrize("t,s,h,dr,neox,nz", [
    (1, 0, 512, 64, False, False),
    (1, 1, 512, 64, False, False),
    (17, 17, 512, 128, True, True),
    (96, 48, 512, 64, False, False),
    (96, 96, 512, 64, False, False),
    (128, 256, 512, 64, False, False),
    (129, 129, 576, 128, True, False),
    (257, 257, 512, 64, False, False),
    (4096, 2048, 512, 64, False, False),
    (4096, 2049, 512, 64, False, False),
    (4096, 4096, 512, 64, False, False),
    (4096, 4033, 512, 128, True, True),
    (4097, 8192, 512, 64, False, False),
    (17, 8193, 512, 64, False, False),
])
@torch.inference_mode()
def test_fused(dg, t, s, h, dr, neox, nz):
    host, a, b, caches = make_case(t, s, h=h, dr=dr, neox=neox, nz=nz, stress=True)
    got = run_and_compare(dg, a, b, caches)
    if t in (1, 17, 96, 4096) and s == t:
        for result, ref in zip(got[:3], golden(host, a["softmax_scale"]), strict=True):
            torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("blocks", [23, 24, 25])
@torch.inference_mode()
def test_limited_grid(dg, blocks):
    # At 128 tokens there are 16 Q tiles and 8 W tiles. A 25th core
    # exercises repeated reuse of both K slots with a local grid of one.
    original = dg.get_num_sms()
    if original < blocks:
        pytest.skip("not enough Cube cores")
    try:
        dg.set_num_sms(blocks)
        _, a, b, caches = make_case(128, 129, stress=True)
        run_and_compare(dg, a, b, caches)
    finally:
        dg.set_num_sms(original)


@torch.inference_mode()
def test_all_slots_invalid(dg):
    _, a, b, caches = make_case(96, 96)
    b["slots"].fill_(-1)
    b["positions"].fill_(-40000)
    run_and_compare(dg, a, b, caches)
    assert (caches[0].cpu() == 0xA5).all()


@torch.inference_mode()
def test_exact_bytes_and_strided_outputs(dg):
    t = 96
    host, a, b, caches = make_case(t, t, block=8, stress=True)
    actual, cache, _, _ = caches
    # Projection and normalization give +/-1. The last row replaces row zero.
    latent = torch.zeros(t, 512, dtype=torch.bfloat16)
    latent[:, 0] = 1
    latent[1::2, 0] = -1
    wk = torch.zeros(128, 512, dtype=torch.bfloat16)
    wk[:, 0] = 1
    slots = torch.full((t,), -1, dtype=torch.int32)
    slots[0] = slots[-1] = 9
    slots[2] = 3
    b.update(latent=latent.npu(), wk=wk.npu(), norm_weight=torch.ones(128, dtype=torch.bfloat16).npu(),
             positions=torch.where(slots >= 0, 0, -40000).int().npu(), slots=slots.npu(),
             cos_sin_cache=torch.cat((torch.ones(32), torch.zeros(32)))[None].npu())
    expected = actual.cpu()
    for dest, byte in ((3, 0x66), (9, 0xEE)):
        page, offset = divmod(dest, 8)
        base = cache.storage_offset() + page * cache.stride(0)
        data, sf = base + offset * 64, base + 8 * 64 + offset * 4
        expected[data:data + 64] = byte
        expected[sf:sf + 4] = 125
    want = golden(host, a["softmax_scale"])
    backing = [torch.full((*v.shape[:-1], 2 * v.size(-1)), 59, dtype=v.dtype, device="npu") for v in want]
    out = dict(zip(("q", "descale_q", "w"), (v[..., ::2] for v in backing), strict=True))
    got = run_and_compare(dg, a, b, caches, **out)
    for buf, result, ref in zip(backing, got[:3], want, strict=True):
        assert (buf[..., 1::2].cpu() == 59).all()
        torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_rejects_invalid_inputs_before_cache_write(dg):
    _, a, b, (storage, cache, _, _) = make_case(17, 9)
    args = dict(**a, **b, index_k_cache=cache)
    for change in (dict(slots=b["slots"][:8]), dict(positions=b["positions"].float()),
                   dict(eps=0.), dict(softmax_scale=float("nan")), dict(x=a["x"][:16]),
                   dict(norm_weight=b["norm_weight"][:-1]), dict(rope_cos=a["rope_cos"][:, :32]),
                   dict(q=storage[:1]), dict(index_k_cache=cache[..., :64]),
                   dict(descale_qr=storage[:17 * 40].view(17, 20, 2))):
        with pytest.raises((RuntimeError, ValueError)):
            dg.index_prolog(**{**args, **change})
    assert (storage.cpu() == 0xA5).all()


@pytest.mark.parametrize("t,s,block", [(96, 96, 64), (4096, 2048, 64), (4096, 4096, 128)])
@torch.inference_mode()
def test_cpu_oracle_all_outputs(dg, t, s, block):
    """Check Q, scales, W and every cache byte without either standalone kernel."""
    host, a, b, caches = make_case(t, s, block, stress=True)
    storage, cache, _, _ = caches
    expected = storage.cpu()
    gen = torch.Generator().manual_seed(8243 + s)
    # A one-hot projection selects a distinct signed unit per K channel.
    # RMS is exactly 1. With eps=1e-6 each scaled value rounds back to
    # its chosen BF16 magnitude, and every group has an exact peak of 6*scale.
    latent = torch.randint(2, (s, 512), generator=gen).mul_(2).sub_(1)
    cols = torch.randperm(512, generator=gen)[:128]
    wk = torch.zeros(128, 512, dtype=torch.bfloat16)
    wk[torch.arange(128), cols] = 1
    codes = torch.arange(128) % 7 + 1
    scales = torch.tensor([126, 127, 128, 129], dtype=torch.uint8)
    mags = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])
    gamma = mags[codes] * torch.tensor([0.5, 1., 2., 4.]).repeat_interleave(32)
    table = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]).repeat_interleave(32, dim=1)
    pos = torch.randint(4, (s,), generator=gen, dtype=torch.int32)
    # Rotate signed E2M1 code magnitudes by quadrant. A pair shares a
    # scale, so this only permutes signs and codes within a group.
    signed = latent[:, cols] * codes
    even, odd = signed[:, 64::2].clone(), signed[:, 65::2].clone()
    cos, sin = table[pos.long(), 0:1].long(), table[pos.long(), 32:33].long()
    signed[:, 64::2] = even * cos - odd * sin
    signed[:, 65::2] = odd * cos + even * sin
    nibble = signed.abs().byte() | ((signed < 0).byte() << 3)
    packed = nibble[:, ::2] | (nibble[:, 1::2] << 4)
    slots = b["slots"].cpu()
    for i, slot in enumerate(slots.tolist()):
        if not 0 <= slot < cache.size(0) * block:
            pos[i] = -40000
            continue
        page, offset = divmod(slot, block)
        base = cache.storage_offset() + page * cache.stride(0)
        data, sf = base + offset * 64, base + block * 64 + offset * 4
        expected[data:data + 64] = packed[i]
        expected[sf:sf + 4] = scales
    b.update(latent=latent.bfloat16().npu(), wk=wk.npu(), norm_weight=gamma.bfloat16().npu(),
             positions=pos.npu(), cos_sin_cache=table.npu())
    got = dg.index_prolog(**a, **b, index_k_cache=cache)
    assert got[3].data_ptr() == cache.data_ptr()
    for result, ref in zip(got[:3], golden(host, a["softmax_scale"]), strict=True):
        torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)
