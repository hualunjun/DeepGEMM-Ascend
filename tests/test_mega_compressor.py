"""CPU oracle and device checks for the fused compressor and its two writable caches."""

from itertools import accumulate

import pytest
import torch


def encode_record(row, width):
    """Encode a full BF16 D512 row into the DeepInfer main-cache byte layout."""
    if width == 528:
        groups = row.float().reshape(16, 32)
        amax = groups.abs().amax(1).clamp_min(1e-4)
        mantissa, exponent = torch.frexp(amax * (1 / 448))
        exponent = exponent - (mantissa == 0.5).int()  # ceil(log2(amax / 448))
        values = torch.ldexp(groups, -exponent[:, None]).to(torch.float8_e4m3fn)
        return torch.cat((values.view(torch.uint8).flatten(), (exponent + 127).byte()))

    assert width == 288
    groups = row.float().reshape(32, 16)
    sf = (groups.abs().amax(1) * (1 / 6)).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    scaled = groups * sf.float().reciprocal()[:, None]
    # The E2M1 levels are 0, 0.5, 1, 1.5, 2, 3, 4, 6. At a midpoint the low
    # mantissa bit of the selected code must be even. Keep the sign on zero.
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    round_up_on_tie = torch.tensor([False, True, False, True, False, True, False])
    magnitude = scaled.abs()[..., None]
    codes = ((magnitude > mids) | ((magnitude == mids) & round_up_on_tie)).sum(-1).byte()
    codes |= scaled.signbit().byte() << 3
    nibbles = codes.reshape(-1, 2)
    payload = nibbles[:, 0] | (nibbles[:, 1] << 4)
    return torch.cat((payload, sf.view(torch.uint8)))


def rotate(row, position, table, neox):
    co, si = table[position].chunk(2)
    dim = table.shape[1]
    tail = row[-dim:].float()
    a, b = tail.chunk(2) if neox else (tail[::2], tail[1::2])
    u, v = a * co - b * si, b * co + a * si
    rotated = torch.cat((u, v)) if neox else torch.stack((u, v), dim=-1).flatten()
    return torch.cat((row[:-dim], rotated.bfloat16()))


def reference(args):
    """Consume tokens sequentially, keeping the incomplete group across calls."""
    x = args['x'].reshape(-1, args['x'].shape[-1]).float()
    kv = x @ args['wkv'].float().T
    score = None if args['wgate'] is None else x @ args['wgate'].float().T
    state = args['state_cache']
    if state is not None:
        state = state.clone()
        if state.ndim == 4:
            old_score, old_kv = state.unbind(dim=2)
        else:
            old_kv, old_score = state.chunk(2, dim=-1)
    starts = args['start_pos'].tolist()
    cu = args['cu_seqlens']
    offsets = cu.tolist() if cu is not None else [b * args['x'].size(1) for b in range(len(starts) + 1)]
    cu_out = args['cu_compressed_seqlens']
    out = torch.zeros((args['positions_c'].numel(), 512), dtype=torch.bfloat16)
    valid = torch.zeros(out.size(0), dtype=torch.bool)
    for b, (start, begin, end) in enumerate(zip(starts, offsets, offsets[1:])):
        length = end - begin if args['seqused'] is None else int(args['seqused'][b])
        if length == 0:
            continue
        group_values, group_scores = [], []
        if state is not None:
            table = args['state_block_table']
            block = int(table[b if table.numel() == len(starts) else begin])
            ring = state.size(1)
            if start % args['cmp_ratio']:
                previous = (start - 1) % ring
                group_values.append(old_kv[block, previous].clone())
                group_scores.append(old_score[block, previous].clone())
        emitted = 0
        for i in range(length):
            token = begin + i
            if state is not None:
                old_kv[block, (start + i) % ring] = kv[token]
                old_score[block, (start + i) % ring] = score[token]
            group_values.append(kv[token])
            if score is not None:
                group_scores.append(score[token])
            if len(group_values) != args['cmp_ratio']:
                continue
            if args['cmp_ratio'] == 1:
                pooled = group_values[0]
            else:
                weights = torch.stack(group_scores).softmax(dim=0)
                pooled = (weights * torch.stack(group_values)).sum(dim=0)
            pooled = pooled.bfloat16().float()
            norm = pooled * torch.rsqrt(pooled.square().mean() + args['norm_eps'])
            row = token if cu_out is None else int(cu_out[b]) + emitted
            out[row] = (norm * args['norm_weight'].float()).bfloat16()
            valid[row] = True
            emitted += 1
            group_values, group_scores = [], []
    return out, valid, state


def store_reference(out, valid, args, dest):
    for row in torch.where(valid)[0].tolist():
        slot = int(args['slot_mapping_store_ca'][row])
        if slot == -1:
            continue
        value = rotate(out[row], int(args['positions_c'][row]), args['cos_sin_cache'], args['is_neox_style'])
        page, offset = divmod(slot, dest.shape[1])
        dest[page, offset, 0] = encode_record(value, dest.shape[-1])


def make_cache(width, device, pages=8, per_page=4):
    # Distinct pages have a nontrivial pitch. Check the guards through storage.
    raw = torch.full((pages, per_page * width + 64), 0xA5, dtype=torch.uint8, device=device)
    return raw, raw[:, :per_page * width].view(pages, per_page, 1, width)


def make_case(width, layout, gate_first, neox, hidden=256):
    gen = torch.Generator().manual_seed(2026)

    def values(*shape):
        # Dyadic inputs keep the FP32 projection exactly reproducible on CPU and Cube.
        return torch.randint(-4, 5, shape, generator=gen).float().mul_(0.125).bfloat16()

    ratio = 1 if layout == 'c1' else 2
    if layout == 'bsh':
        lengths, used, starts = [7, 7, 7], [7, 5, 1], [1, 4, 2]
    elif layout == 'empty':
        lengths, used, starts = [1], [1], [0]
    else:
        lengths, used, starts = [8, 0, 11], [7, 0, 10], [3, 0, 4]
    cu = [0, *accumulate(lengths)]
    prefill = layout == 'prefill'
    positions, slots, out_offsets = [], [], [0]
    writes = 0
    for start, length, n in zip(starts, lengths, used):
        for j in range(length):
            boundary = j < n and (start + j + 1) % ratio == 0
            if not boundary and prefill:
                continue
            position, slot = 0, -1
            if boundary:
                position = (start + j) // ratio * ratio
                slot = -1 if writes == 1 else (writes * 7 + 11) % 32
                writes += 1
            positions.append(position)
            slots.append(slot)
        if prefill and len(positions) == out_offsets[-1]:
            positions.append(0)
            slots.append(-1)
        out_offsets.append(len(positions))
    x = values(sum(lengths), hidden)
    bsh = layout in ('bsh', 'empty')
    if bsh:
        x = x.view(len(starts), lengths[0], hidden)
    blocks = torch.tensor([3, 0, 2][:len(starts)], dtype=torch.int32)
    state = values(4, 3, 2, 512).float()
    if not gate_first:
        state = state.view(4, 3, 1024)
    dim = 128 if neox else 64
    # Exact quarter-rotations give a byte-exact cache oracle for either RoPE pairing.
    quadrant = (torch.arange(32)[:, None] + torch.arange(dim // 2)) % 4
    cos = torch.tensor([1., 0., -1., 0.])[quadrant]
    sin = torch.tensor([0., 1., 0., -1.])[quadrant]
    return dict(
        x=x, wkv=values(512, hidden), wgate=values(512, hidden) if ratio == 2 else None,
        state_cache=state if ratio == 2 else None, norm_weight=values(512) + 1,
        start_pos=torch.tensor(starts, dtype=torch.int32),
        positions_c=torch.tensor(positions, dtype=torch.int64 if neox else torch.int32),
        slot_mapping_store_ca=torch.tensor(slots, dtype=torch.int32),
        cos_sin_cache=torch.cat((cos, sin), dim=1),
        cmp_kv_cache=make_cache(width, 'cpu')[1],
        state_block_table=(blocks.repeat_interleave(lengths[0]) if layout == 'bsh' else blocks)
        if ratio == 2 else None,
        cu_seqlens=None if bsh else torch.tensor(cu, dtype=torch.int32),
        seqused=torch.tensor(used, dtype=torch.int32),
        cu_compressed_seqlens=torch.tensor(out_offsets, dtype=torch.int32) if prefill else None,
        cmp_ratio=ratio, norm_eps=1e-6, is_neox_style=neox,
    )


def test_quantization_known_bytes():
    row = torch.zeros(512, dtype=torch.bfloat16)
    row[:16] = torch.tensor([0.25, -0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., -5., -0., 6., 0., 0., 0., 0., 0.])
    fp4 = encode_record(row, 288)
    assert fp4[:8].tolist() == [0x80, 0x22, 0x44, 0x66, 0x8E, 0x07, 0, 0]
    assert fp4[256:].tolist() == [0x38] + [1] * 31
    row.zero_()
    row[:3] = torch.tensor([448., -448., 1.])
    fp8 = encode_record(row, 528)
    assert fp8[:3].tolist() == [0x7E, 0xFE, 0x38]
    assert fp8[512:].tolist() == [127] + [105] * 15


def test_decode_and_prefill_row_mapping():
    args = make_case(528, 'prefill', True, False)
    out, valid, state = reference(args)
    assert valid.tolist() == [True] * 4 + [False] + [True] * 5
    assert torch.count_nonzero(out[4]) == 0
    assert torch.count_nonzero(out[1]) > 0 and args['slot_mapping_store_ca'][1] == -1
    assert torch.equal(state[0], args['state_cache'][0])  # Empty request.
    decoded = dict(args, cu_compressed_seqlens=None, positions_c=torch.zeros(19, dtype=torch.int32))
    token_out, token_valid, token_state = reference(decoded)
    assert torch.where(token_valid)[0].tolist() == [0, 2, 4, 6, 9, 11, 13, 15, 17]
    assert torch.equal(out[valid], token_out[token_valid]) and torch.equal(state, token_state)


def test_chunked_decode_preserves_incomplete_group():
    args = make_case(288, 'empty', True, False, hidden=128)
    args.update(x=args['x'].repeat(1, 5, 1), seqused=None,
                positions_c=torch.tensor([0, 0, 0, 2, 0], dtype=torch.int32))
    full, full_valid, full_state = reference(args)
    head, _, first_state = reference(dict(args, x=args['x'][:, :1], positions_c=args['positions_c'][:1]))
    tail, tail_valid, tail_state = reference(dict(
        args, x=args['x'][:, 1:], state_cache=first_state,
        start_pos=args['start_pos'] + 1, positions_c=args['positions_c'][1:],
    ))
    assert torch.equal(torch.cat((head, tail)), full)
    assert torch.equal(full_valid[1:], tail_valid)
    assert torch.equal(full_state, tail_state)


@pytest.mark.parametrize('width,layout,gate_first,neox,hidden', [
    (288, 'bsh', False, False, 5120),
    (528, 'prefill', True, True, 256),
    (288, 'prefill', True, False, 128),
    (528, 'c1', False, False, 256),
    (288, 'empty', True, True, 128),
])
def test_fused_compressor(width, layout, gate_first, neox, hidden):
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    import deep_gemm

    args = make_case(width, layout, gate_first, neox, hidden)
    expected, valid, expected_state = reference(args)
    device_args = {k: (v.npu() if isinstance(v, torch.Tensor) and k != 'cmp_kv_cache' else v)
                   for k, v in args.items()}
    storage, device_args['cmp_kv_cache'] = make_cache(width, 'npu')
    actual = deep_gemm.mega_compressor(**device_args).cpu()
    assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual[valid], expected[valid], rtol=0.008, atol=1e-5)
    assert torch.count_nonzero(actual[~valid]) == 0
    if expected_state is not None:
        assert torch.equal(device_args['state_cache'].cpu(), expected_state)

    # Compare every physical byte, including untouched slots and page guards.
    # Start at the actual pre-RoPE boundary to isolate the downstream byte contract.
    expected_storage, expected_cache = make_cache(width, 'cpu')
    store_reference(actual, valid, args, expected_cache)
    assert torch.equal(storage.cpu(), expected_storage)


@pytest.mark.parametrize('width', [288, 528])
def test_device_quantization_boundaries(width):
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    import deep_gemm

    # Unit projected KV makes the rounded RMSNorm output equal to gamma.
    x = torch.zeros((1, 1, 128), dtype=torch.bfloat16)
    x[..., 0] = 1
    w = torch.zeros((512, 128), dtype=torch.bfloat16)
    w[:, 0] = 1
    gamma = torch.zeros(512, dtype=torch.bfloat16)
    if width == 288:
        gamma[:12] = torch.tensor([0.25, -0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., -5., -0., 6., 0.])
    else:
        gamma[:3] = torch.tensor([448., -448., 1.])
    i32 = torch.zeros(1, dtype=torch.int32, device='npu')
    trig = torch.cat((torch.ones(1, 32), torch.zeros(1, 32)), dim=1).npu()
    raw, dest = make_cache(width, 'npu')
    out = deep_gemm.mega_compressor(
        x.npu(), w.npu(), None, None, gamma.npu(), i32, i32, i32 + 5, trig, dest, cmp_ratio=1,
    )
    assert torch.equal(out.cpu().view(torch.int16)[0], gamma.view(torch.int16))
    expected, cache = make_cache(width, 'cpu')
    cache[1, 1, 0] = encode_record(gamma, width)
    assert torch.equal(raw.cpu(), expected)


@pytest.fixture(params=['cpu', 'npu'])
def compressor(request):
    """Exercise stateful invocation fixtures through the CPU oracle and the real operator."""
    if request.param == 'cpu':
        def run(**kwargs):
            out, valid, state = reference(kwargs)
            if state is not None:
                kwargs['state_cache'].copy_(state)
            store_reference(out, valid, kwargs, kwargs['cmp_kv_cache'])
            return out
        return 'cpu', run

    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    import deep_gemm
    return 'npu', deep_gemm.mega_compressor


def test_prefill_to_decode_across_cube_tiles(compressor):
    device, run = compressor
    width, hidden, split, total = 528, 256, 129, 134
    base = make_case(width, 'empty', True, False, hidden)
    generator = torch.Generator().manual_seed(705)
    x = (torch.randint(-8, 9, (1, total, hidden), generator=generator).float() / 16).bfloat16()
    trig = base['cos_sin_cache'].repeat(5, 1)
    state_shape = base['state_cache'].shape
    state_elements = base['state_cache'][0].numel()
    state_raw = torch.full((state_shape[0], state_elements + 32), 17.25, device=device)
    state = state_raw[:, :state_elements].view(state_shape)
    state.copy_(base['state_cache'])
    raw, cache = make_cache(width, device, pages=32)
    expected_raw, expected_cache = make_cache(width, 'cpu', pages=32)
    for start, end in [(0, split), (split, total)]:
        # Compute each expected state independently from the full sequence prefix.
        oracle_args = dict(base, x=x[:, :end], seqused=None,
                           positions_c=torch.zeros(end, dtype=torch.int32))
        full_out, full_valid, expected_state = reference(oracle_args)
        prefill = start == 0
        positions = torch.arange(start, end, dtype=torch.int32)
        valid = positions % 2 == 1
        if prefill:
            positions = positions[valid]
            expected = full_out[full_valid]
            valid = torch.ones_like(positions, dtype=torch.bool)
        else:
            expected = full_out[start:end]
        # A bijection on the page pool gives every compressed key its own slot.
        slots = torch.where(valid, ((positions // 2) * 37 + 11) % 128, -1)
        positions = torch.where(valid, (positions // 2) * 2, 0)
        cp = torch.tensor([0, int(valid.sum())], dtype=torch.int32) if prefill else None
        blocks = torch.full((1 if prefill else end - start,), 3, dtype=torch.int32)
        cpu_args = dict(base, x=x[:, start:end], start_pos=torch.tensor([start], dtype=torch.int32),
                        seqused=None, positions_c=positions, slot_mapping_store_ca=slots,
                        cos_sin_cache=trig, cu_compressed_seqlens=cp, state_block_table=blocks)
        args = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in cpu_args.items()}
        args.update(state_cache=state, cmp_kv_cache=cache)
        actual = run(**args).cpu()
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=1e-5)
        assert torch.count_nonzero(actual[~valid]) == 0
        assert torch.equal(state.cpu(), expected_state)
        assert torch.all(state_raw[:, state_elements:].cpu() == 17.25)
        store_reference(actual, valid, cpu_args, expected_cache)
        assert torch.equal(raw.cpu(), expected_raw)


def test_empty_th_prefill_dummy_rows(compressor):
    device, run = compressor
    args = make_case(288, 'prefill', True, True, 128)
    args.update(x=torch.empty((0, 128), dtype=torch.bfloat16),
                cu_seqlens=torch.tensor([0, 0, 0], dtype=torch.int32), seqused=None,
                start_pos=torch.tensor([17, 4], dtype=torch.int32),
                state_block_table=torch.tensor([2, 1], dtype=torch.int32),
                cu_compressed_seqlens=torch.tensor([0, 1, 2], dtype=torch.int32),
                positions_c=torch.zeros(2, dtype=torch.int64),
                slot_mapping_store_ca=torch.full((2,), -1, dtype=torch.int32))
    args = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in args.items()}
    raw, args['cmp_kv_cache'] = make_cache(288, device)
    state_before = args['state_cache'].clone()
    actual = run(**args).cpu()
    assert actual.dtype == torch.bfloat16 and actual.shape == (2, 512)
    assert torch.count_nonzero(actual) == 0
    assert torch.equal(args['state_cache'], state_before)
    assert torch.all(raw.cpu() == 0xA5)


@pytest.fixture
def prefill_oracle_threads():
    # Each sequential reference step handles one 512-element row. Large host
    # thread pools spend more time synchronizing these steps than computing.
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize('ratio,tokens,unused,width,page_size,neox,start,ring_size', [
    pytest.param(2, 4129, 11, 288, 17, True, 8193, 3, id='odd-start-th-fp4'),
    pytest.param(1, 1051, 3, 528, 30, False, 8193, 0, id='stateless-bsh-fp8'),
    pytest.param(2, 4096, 0, 528, 34, True, 8222, 385, id='pooled-4k-th-fp8'),
])
def test_prefill_across_projection_waves(compressor, prefill_oracle_threads, ratio, tokens,
                                        unused, width, page_size, neox, start, ring_size):
    device, run = compressor
    hidden, used = 5120, tokens - unused
    base = make_case(width, 'empty' if ratio == 2 else 'c1', ring_size <= 3, neox, hidden)
    gen = torch.Generator().manual_seed(7341)
    x = torch.randint(-4, 5, (tokens, hidden), generator=gen, dtype=torch.int16).bfloat16() / 8
    if ring_size == 3:
        # Distinct logits between groups and equal logits within each new group
        # give exact 1/2 weights. The first group uses pre-existing ring logits.
        x[:, 0] = ((torch.arange(tokens) + 1) // 2) % 7 - 3
        base['wgate'].zero_()
        base['wgate'][:, 0] = (torch.arange(512) % 9 - 4).float() / 8
    elif ring_size > 3:
        # The retained suffix spans four 128-token shards and wraps inside the
        # 3-D KV|gate ring. Give the pooling weights ties, wins in either
        # direction, and moderate differences that require both tokens.
        token, channel = torch.arange(tokens), torch.arange(512)
        x[:, 0] = (2 * (token % 2) - 1) * (1 + (token // 2) % 3)
        x[:, 1] = 1 + (token // 2) % 7
        gates = torch.tensor([-64., 0., 64., -1., 1.])[channel % 5]
        base['wgate'].zero_()
        base['wgate'][:, 0] = gates
        blend = gates.abs() == 1
        base['wkv'][blend] = 0
        base['wkv'][blend, 0] = ((1 + channel[blend] % 7) / 32).bfloat16()
        base['wkv'][blend, 1] = (1 + (channel[blend] % 5) / 8).bfloat16()
        state = base['state_cache']
        base['state_cache'] = state.repeat(1, (ring_size + 2) // 3, 1)[:, :ring_size].contiguous()
    rows = (start % ratio + tokens) // ratio
    valid_rows = (start % ratio + used) // ratio
    idx = torch.arange(rows, dtype=torch.int32)
    positions = (start // ratio + idx) * ratio
    pages = (rows + page_size - 1) // page_size
    # Reverse physical pages while retaining the offset within each page.
    slots = (pages - 1 - idx // page_size) * page_size + idx % page_size
    suppressed = [1, valid_rows // 3, valid_rows - 1]
    slots[suppressed] = -1
    assert slots[slots >= 0].unique().numel() == rows - len(suppressed)
    trig = base['cos_sin_cache']
    cpu_args = dict(base, x=x if ratio == 2 else x.unsqueeze(0),
                    start_pos=torch.tensor([start], dtype=torch.int32),
                    cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32) if ratio == 2 else None,
                    seqused=torch.tensor([used], dtype=torch.int32),
                    positions_c=positions.long() if neox else positions,
                    slot_mapping_store_ca=slots,
                    cu_compressed_seqlens=torch.tensor([0, rows], dtype=torch.int32),
                    cos_sin_cache=trig.repeat(int(positions[-1]) // trig.size(0) + 1, 1))
    expected, valid, expected_state = reference(cpu_args)
    assert torch.equal(valid, idx < valid_rows)
    args = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in cpu_args.items()}
    if ring_size > 3:
        elements = ring_size * 1024
        state_raw = torch.full((4, elements + 32), 17.25, device=device)
        args['state_cache'] = state_raw[:, :elements].view_as(cpu_args['state_cache'])
        args['state_cache'].copy_(cpu_args['state_cache'])
    raw, args['cmp_kv_cache'] = make_cache(width, device, pages, page_size)
    actual = run(**args).cpu()
    assert actual.shape == (rows, 512) and actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual[valid], expected[valid], rtol=0.008, atol=1e-5)
    assert torch.all(actual[suppressed].ne(0).any(dim=1))
    assert torch.count_nonzero(actual[~valid]) == 0
    if expected_state is not None:
        assert torch.equal(args['state_cache'].cpu(), expected_state)
    if ring_size > 3:
        assert torch.all(state_raw[:, elements:].cpu() == 17.25)
    expected_raw, expected_cache = make_cache(width, 'cpu', pages, page_size)
    store_reference(actual, valid, cpu_args, expected_cache)
    assert torch.equal(raw.cpu(), expected_raw)
