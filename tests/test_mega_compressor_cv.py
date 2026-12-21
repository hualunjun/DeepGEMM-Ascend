"""C2 scheduling, BF16 pooling order, and writable cache regressions.

Run next to test_mega_compressor.py. The cpu fixture uses the public CPU oracle,
while the npu fixture exercises the actual kernel with the same tensors.
"""

import pytest
import torch

from test_mega_compressor import compressor, make_cache, make_case, reference, store_reference


def test_decode_group_row_ownership():
    # Model each group's write set and compare to a sequential stream, including
    # the predecessor -1 in the old ring. Duplicate writes fail even if values match.
    for length in range(3, 9):
        owners = (length + 1) // 2
        for start in (16, 17):
            first = 1 - start % 2
            for used in range(length + 1):
                count = (start % 2 + used) // 2
                completed = first + 2 * (count - 1) + 1 if count else 0
                writes = []
                for group in range(owners):
                    if group < count:
                        t = first + 2 * group
                        if t:
                            writes.append((t - 1, None))
                        writes.append((t, (t - 1, t)))
                    writes.extend((t, None) for t in range(completed + group, length, owners))
                stream = [(t, (t - 1, t) if t < used and (start + t) % 2 else None)
                          for t in range(length)]
                assert len(writes) == length
                assert sorted(writes, key=lambda item: item[0]) == stream


def test_decode_b96_s1_full_path(compressor):
    """One shared B96S1 input, independently encoded into both cache formats."""
    device, run = compressor
    batch, hidden = 96, 5120
    gen = torch.Generator().manual_seed(9561)
    args = make_case(288, "empty", True, False, hidden)
    b = torch.arange(batch, dtype=torch.int32)
    start = 8192 + b % 2
    used = (b % 11 != 0).int()
    valid = (used == 1) & (start % 2 == 1)
    blocks = (37 * b + 5) % batch
    blocks[used == 0] = -1  # Valid padding; a zero-length request cannot dereference the block.
    slots = (53 * b + 7) % 128
    slots[valid.nonzero().flatten()[::7]] = -1
    args.update(x=torch.randint(-4, 5, (batch, 1, hidden), dtype=torch.int16, generator=gen).bfloat16() / 8,
                start_pos=start, seqused=used, state_block_table=blocks,
                state_cache=torch.randint(-4, 5, (batch, 3, 2, 512), generator=gen).float() / 8,
                positions_c=start // 2 * 2, slot_mapping_store_ca=slots,
                cos_sin_cache=args["cos_sin_cache"].repeat(257, 1))
    expected, expected_valid, expected_state = reference(args)
    assert torch.equal(expected_valid, valid)
    boundary = None
    for width in (288, 528):
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in args.items()}
        inputs["state_cache"] = inputs["state_cache"].clone()
        raw, inputs["cmp_kv_cache"] = make_cache(width, device, pages=32)
        actual = run(**inputs).cpu()
        assert actual.dtype == torch.bfloat16 and actual.shape == (batch, 512)
        torch.testing.assert_close(actual[valid], expected[valid], rtol=0.008, atol=1e-5)
        assert torch.count_nonzero(actual[~valid]) == 0
        assert torch.equal(inputs["state_cache"].cpu(), expected_state)
        if boundary is not None:
            assert torch.equal(actual.view(torch.int16), boundary)
        boundary = actual.view(torch.int16)
        expected_raw, cache = make_cache(width, "cpu", pages=32)
        store_reference(actual, valid, args, cache)
        assert torch.equal(raw.cpu(), expected_raw)


@pytest.mark.parametrize("length", [3, 4, 5, 6, 7, 8])
def test_grouped_decode_bounds(compressor, length):
    device, run = compressor
    batch, hidden = 16, 5120
    width = 288 if length % 2 else 528
    gate_first = length % 2 == 0
    args = make_case(width, "empty", gate_first, gate_first, hidden)
    gen = torch.Generator().manual_seed(980 + length)
    x = torch.randint(-4, 5, (batch, length, hidden), dtype=torch.int16, generator=gen).bfloat16() / 8
    t = torch.arange(length, dtype=torch.int32)
    x[:, :, 0] = 2 * (t % 2) - 1
    args["wgate"].zero_()
    args["wgate"][:, 0] = (torch.arange(512) % 3 - 1) * 128
    b = torch.arange(batch, dtype=torch.int32)
    start = 16 + 2 * b + b % 2
    used = torch.tensor([length, length, length-1, length-1, 1, 1, 0, 0,
                         2, 2, length//2, length//2, 1, 0, length, length], dtype=torch.int32)
    # Publish an in-range slot for padded/non-boundary rows as well: only the
    # valid C2 owners may write them. Every original positive slot is unique.
    positions = start[:, None] + t
    valid = ((t < used[:, None]) & (positions % 2 == 1)).flatten()
    slots = (37 * torch.arange(batch * length, dtype=torch.int32) + 11) % 128
    assert slots.unique().numel() == slots.numel()
    suppressed = valid.nonzero().flatten()[::5]
    slots[suppressed] = -1
    blocks = (5 * b + 3) % batch
    blocks[used == 0] = -1
    state = torch.randint(-8, 9, (batch, 3, 2, 512), generator=gen).float() / 8
    state[:, :, 0 if gate_first else 1] = 0
    args.update(x=x, start_pos=start, seqused=used,
                positions_c=(positions // 2 * 2).flatten(),
                slot_mapping_store_ca=slots, cos_sin_cache=args["cos_sin_cache"].repeat(2, 1),
                state_cache=state if gate_first else state.flatten(2),
                state_block_table=blocks if gate_first else blocks.repeat_interleave(length))
    expected, expected_valid, expected_state = reference(args)
    assert torch.equal(valid, expected_valid)
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in args.items()}
    raw, inputs["cmp_kv_cache"] = make_cache(width, device, pages=32)
    actual = run(**inputs).cpu()
    assert actual.shape == (batch * length, 512) and actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual[valid], expected[valid], rtol=0.008, atol=1e-5)
    assert torch.count_nonzero(actual[~valid]) == 0
    assert actual[suppressed].ne(0).any(dim=1).all()
    assert torch.equal(inputs["state_cache"].cpu(), expected_state)
    expected_raw, cache = make_cache(width, "cpu", pages=32)
    store_reference(actual, valid, args, cache)
    assert torch.equal(raw.cpu(), expected_raw)


@pytest.mark.parametrize("width", [288, 528])
def test_prefill_packed_fragments(compressor, width):
    device, run = compressor
    tokens, dim, hidden, start, ring = 4096, 512, 5120, 8222, 257
    args = make_case(width, "empty", False, False, hidden)
    x = torch.zeros(tokens, hidden, dtype=torch.bfloat16)
    x[::2, :3], x[1::2, 3:6] = 1, 1
    row = torch.arange(tokens, dtype=torch.int32) // 2
    x[:, 6], x[:, 7] = row % 17 - 8, row // 17 % 13 - 6
    c = torch.arange(dim)
    kv, gate = args["wkv"].zero_(), args["wgate"].zero_()
    kv[:, 0], kv[:, 3] = (c % 23 - 11) / 8, (c % 5 + 1) / 4
    kv[:, 6], kv[:, 7] = (c % 11 - 5) / 8, (c % 7 - 3) / 16

    # Plant an FMA cancellation pair in each of the four 128-channel shards.
    # Each possible expf(-1) (within two float32 ULPs of correctly rounded)
    # has a dedicated probe. One operand order must retain the product residual,
    # while the reversed score order must round the first product before adding.
    local = c % 128
    probe = local < 10
    exp_bits = torch.exp(torch.tensor(-1.)).view(torch.int32)
    weights = (exp_bits + torch.arange(-2, 3, dtype=torch.int32)).view(torch.float32)
    weight = weights[local[probe] % 5]
    reverse = local[probe] >= 5
    key = torch.full_like(weight, 1.5078125)
    cancel = -(key * weight)
    old, new = torch.where(reverse, key, cancel), torch.where(reverse, cancel, key)
    kv[probe] = 0
    for offset, target in ((0, old), (3, new)):
        remainder = target
        for j in range(3):
            part = remainder.bfloat16()
            kv[probe, offset + j] = part
            remainder = remainder - part.float()
        assert not remainder.any()
    gate[probe, 0], gate[probe, 3] = -reverse.bfloat16(), -(~reverse).bfloat16()
    gamma = torch.ones(dim, dtype=torch.bfloat16)
    gamma[probe] = 2**20
    emitted = torch.arange(tokens // 2, dtype=torch.int32)
    slots = (37 * emitted + 11) % emitted.numel()
    slots[[3, 63, 64, 1023, 1024, 2047]] = -1
    args.update(x=x, norm_weight=gamma, start_pos=torch.tensor([start], dtype=torch.int32),
                seqused=torch.tensor([tokens], dtype=torch.int32), cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32),
                cu_compressed_seqlens=torch.tensor([0, tokens // 2], dtype=torch.int32),
                positions_c=start + 2 * emitted, slot_mapping_store_ca=slots,
                cos_sin_cache=args["cos_sin_cache"].repeat((start + tokens) // 32 + 1, 1),
                state_block_table=torch.tensor([2], dtype=torch.int32), state_cache=torch.full((3, ring, 1024), -11.5))
    reference_norm, valid, expected_state = reference(args)
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in args.items()}
    page_size = 17 if width == 288 else 18
    pages = (len(emitted) + page_size - 1) // page_size
    raw, inputs["cmp_kv_cache"] = make_cache(width, device, pages, page_size)
    actual = run(**inputs).cpu()
    assert actual.dtype == torch.bfloat16 and actual.shape == (2048, dim) and valid.all()
    torch.testing.assert_close(actual[:, ~probe], reference_norm[:, ~probe], rtol=0.008, atol=1e-5)
    assert torch.equal(inputs["state_cache"].cpu(), expected_state)

    # Control channels have equal logits. The squared norm contribution of the
    # cancellation probes (< 1e-12 per row) vanishes at float32 precision.
    projected = x[:, :8].float() @ kv[:, :8].float().T
    pooled = projected.view(-1, 2, dim).mean(1).bfloat16().float()
    pooled[:, probe] = 0
    rstd = torch.rsqrt(pooled.square().mean(1) + args["norm_eps"])
    matching = []
    for i, w in enumerate(weights):
        w0, w1 = torch.where(reverse, w, 1.), torch.where(reverse, 1., w)
        # FP64 represents these bounded FP32 products and their sum exactly.
        single = (new.double() * w1.double() + (old * w0).double()).float()
        rounded = (single * (w0 + w1).reciprocal()).bfloat16().float()
        lane = local[probe] % 5 == i
        assert rounded[lane & ~reverse].ne(0).all() and rounded[lane & reverse].eq(0).all()
        wanted = (rstd[:, None] * rounded * gamma[probe].float()).bfloat16()
        if torch.isclose(actual[0, probe], wanted[0], rtol=0.008, atol=1e-5).all():
            matching.append(wanted)
    if device == "npu":
        assert len(matching) == 1, "no single expf result accounts for all four fragments and both FMA orders"
        torch.testing.assert_close(actual[:, probe], matching[0], rtol=0.008, atol=1e-5)
    expected_raw, cache = make_cache(width, "cpu", pages, page_size)
    store_reference(actual, valid, args, cache)
    assert torch.equal(raw.cpu(), expected_raw)
