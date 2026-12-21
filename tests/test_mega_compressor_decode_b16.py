"""Batch-16 Decode against the sequential CPU oracle, including storage guards."""

import pytest
import torch

from test_mega_compressor import make_cache, make_case, reference, store_reference


@pytest.mark.parametrize('width', [288, 528])
@pytest.mark.parametrize('seq,ring,gate_first,padding,offset', [
    (1, 1, False, 0, 0),  # The history slot is also the next write slot.
    (1, 8, True, 32, 0),
    (6, 6, True, 0, 0),   # The last token can overwrite the history slot.
    (6, 7, False, 32, 0),
    (6, 8, True, 0, 0),
    (6, 8, True, 0, 1),   # Misaligned state base.
    (6, 7, False, 1, 0),  # Misaligned block pitch.
])
def test_decode_b16_state_and_cache(width, seq, ring, gate_first, padding, offset):
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    import deep_gemm

    batch, hidden = 16, 5120
    gen = torch.Generator().manual_seed(1606)
    args = make_case(width, 'empty', gate_first, False, hidden)
    rows = torch.arange(batch, dtype=torch.int32)
    tokens = torch.arange(batch * seq, dtype=torch.int32)
    blocks = rows.flip(0)
    used = rows % (seq + 1) if seq == 6 else (rows // 2) % 2
    # Include full requests at both start parities as well as empty requests.
    used[-2:] = seq
    slots = tokens.flip(0)
    slots[::7] = -1
    shape = (batch, ring, 2, 512) if gate_first else (batch, ring, 1024)
    args.update(x=(torch.randint(-4, 5, (batch, seq, hidden), generator=gen) / 32).bfloat16(),
                start_pos=rows + ring - 1, seqused=used, positions_c=tokens % 32,
                slot_mapping_store_ca=slots, state_cache=torch.randn(shape, generator=gen),
                state_block_table=blocks.repeat_interleave(seq) if gate_first else blocks)
    expected, valid, expected_state = reference(args)

    device_args = {k: v.npu() if isinstance(v, torch.Tensor) and k not in ('state_cache', 'cmp_kv_cache')
                   else v for k, v in args.items()}
    # Transfer the backing allocation before making the view to preserve its offset and pitch.
    pitch = ring * 1024 + padding
    stride = (pitch, *args['state_cache'].stride()[1:])
    storage = torch.full((offset + batch * pitch + 16,), 17.25)
    storage.as_strided(shape, stride, offset).copy_(args['state_cache'])
    device_storage = storage.npu()
    device_args['state_cache'] = device_storage.as_strided(shape, stride, offset)
    pages = batch * seq // 4
    raw, device_args['cmp_kv_cache'] = make_cache(width, 'npu', pages)
    actual = deep_gemm.mega_compressor(**device_args).cpu()

    torch.testing.assert_close(actual[valid], expected[valid], rtol=0.008, atol=1e-5)
    assert torch.count_nonzero(actual[~valid]) == 0
    storage.as_strided(shape, stride, offset).copy_(expected_state)
    assert torch.equal(device_storage.cpu(), storage)
    expected_raw, cache = make_cache(width, 'cpu', pages)
    store_reference(actual, valid, args, cache)
    assert torch.equal(raw.cpu(), expected_raw)


@pytest.mark.parametrize('width', [288, 528])
def test_decode_b16_reuse_state(width):
    """Reuse the final unpaired token after wrapping a seven-slot ring."""
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    import deep_gemm

    batch, seq, hidden = 16, 6, 5120
    gen = torch.Generator().manual_seed(1607)
    args = make_case(width, 'empty', True, False, hidden)
    rows = torch.arange(batch, dtype=torch.int32)
    tokens = torch.arange(batch * seq, dtype=torch.int32)
    args.update(state_block_table=rows.flip(0), start_pos=rows + 6,
                state_cache=torch.randn(batch, 7, 2, 512, generator=gen))
    # A non-power-of-two page length and padded page pitch exercise both offsets.
    raw, pages = make_cache(width, 'npu', pages=39, per_page=5)
    expected_raw, expected_pages = make_cache(width, 'cpu', pages=39, per_page=5)
    state = args['state_cache'].npu()
    for step, used in enumerate((None, rows % (seq + 1))):
        slots = tokens.flip(0) + step * batch * seq
        slots[::5] = -1
        args.update(x=(torch.randint(-4, 5, (batch, seq, hidden), generator=gen) / 32).bfloat16(),
                    positions_c=(tokens.long() + step) % 32, seqused=used, slot_mapping_store_ca=slots)
        expected, valid, next_state = reference(args)
        device_args = {k: v.npu() if isinstance(v, torch.Tensor) else v
                       for k, v in args.items() if k not in ('state_cache', 'cmp_kv_cache')}
        actual = deep_gemm.mega_compressor(**device_args, state_cache=state, cmp_kv_cache=pages).cpu()
        torch.testing.assert_close(actual[valid], expected[valid], rtol=0.008, atol=1e-5)
        assert torch.count_nonzero(actual[~valid]) == 0
        assert torch.equal(state.cpu(), next_state)
        store_reference(actual, valid, args, expected_pages)
        assert torch.equal(raw.cpu(), expected_raw)
        args.update(state_cache=next_state, start_pos=args['start_pos'] + seq)
