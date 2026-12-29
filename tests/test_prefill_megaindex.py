"""Prefill MegaFullIndex and MegaReIndex contracts on Ascend 950."""
import pytest
import torch


def make_inputs(t):
    gen = torch.Generator().manual_seed(714 + t)

    def integers(shape, dtype):
        return torch.randint(-4, 5, shape, generator=gen, dtype=torch.int8).float().to(dtype)

    def scales(rows):
        return torch.randint(126, 129, (rows, 20, 2), generator=gen, dtype=torch.uint8)

    # Dyadic operands and quadrant rotations keep all intermediate dot products
    # exactly representable in FP32 for a byte-for-byte quantization oracle.
    quadrant = torch.randint(4, (t, 32), generator=gen).repeat_interleave(2, dim=1)
    x = integers((t + 3, 5120), torch.bfloat16)
    x[t:] = float('nan')
    return dict(
        x=x, qr=integers((t, 1280), torch.float8_e4m3fn),
        wqb=integers((4096, 1280), torch.float8_e4m3fn),
        ww=integers((32, 5120), torch.bfloat16),
        descale_qr=scales(t), descale_wqb=scales(4096),
        rope_sin=torch.tensor([0., 1., 0., -1.])[quadrant],
        rope_cos=torch.tensor([1., 0., -1., 0.])[quadrant],
    )


def quantize_q(values):
    t, heads, dim = values.shape
    groups = values.reshape(t, heads, dim // 32, 32)
    peak = groups.abs().amax(dim=-1)
    # peak = fraction * 2**exponent. Since 6 = 0.75 * 2**3,
    # this computes ceil(log2(peak / 6)) without underflowing peak / 6.
    fraction, exponent = torch.frexp(peak)
    scale_byte = (127 + exponent - 3 + (fraction > 0.75).int()).clamp_min(1)
    scale_byte = torch.where(peak == 0, 127, scale_byte).byte()
    normalized = groups / torch.exp2(scale_byte.float() - 127).unsqueeze(-1)
    magnitude = normalized.abs()
    # Odd lower codes lose midpoint ties to their even upper neighbor.
    nibbles = torch.zeros_like(normalized, dtype=torch.uint8)
    for code, threshold in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        nibbles += magnitude >= threshold if code % 2 else magnitude > threshold
    nibbles |= (normalized < 0).byte() << 3
    nibbles = nibbles.reshape_as(values)
    packed = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
    return packed, scale_byte.reshape(t, heads, dim // 64, 2)


def golden(inputs, softmax_scale):
    def decode(data, descale):
        rows = data.size(0)
        scales = torch.exp2(descale.reshape(rows, -1).float() - 127)
        return data.float() * scales.repeat_interleave(32, dim=1)

    wqb = decode(inputs['wqb'], inputs['descale_wqb'])
    ww = inputs['ww'].float()
    t = inputs['qr'].size(0)
    q = torch.empty((t, 32, 64), dtype=torch.uint8)
    descale_q = torch.empty((t, 32, 2, 2), dtype=torch.uint8)
    w = torch.empty((t, 32), dtype=torch.float32)
    # Bound FP32 score and quantization temporaries independently of the token
    # count. The immutable weight matrices are decoded only once.
    for start in range(0, t, 512):
        rows = slice(start, min(start + 512, t))
        qr = decode(inputs['qr'][rows], inputs['descale_qr'][rows])
        scores = (qr @ wqb.T).reshape(-1, 32, 128)
        tail = scores[..., 64:]
        pairs = tail.unflatten(-1, (32, 2))
        rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
        scores[..., 64:] = tail * inputs['rope_cos'][rows, None] + rotated * inputs['rope_sin'][rows, None]
        q[rows], descale_q[rows] = quantize_q(scores)
        w[rows] = (inputs['x'][rows].float() @ ww.T) * softmax_scale
    return q, descale_q, w


def test_reference_scale_boundaries():
    values = torch.zeros((1, 1, 128))
    values[0, 0, ::32] = torch.tensor([
        6., torch.nextafter(torch.tensor(6.), torch.tensor(7.)).item(),
        torch.finfo(torch.float32).tiny, 0.,
    ])
    _, scales = quantize_q(values)
    assert scales.flatten().tolist() == [127, 128, 1, 127]


def to_device(inputs, raw_bytes=False):
    import torch_npu
    device_inputs = {}
    for name, tensor in inputs.items():
        if raw_bytes and name in ('qr', 'wqb'):
            tensor = tensor.view(torch.uint8)
        tensor = tensor.npu()
        if name in ('wqb', 'ww'):
            tensor = torch_npu.npu_format_cast(tensor, 29)
        device_inputs[name] = tensor
    return device_inputs


PAD = torch.iinfo(torch.int32).max


def unpack(data, scales):
    # E2M1, even channels in the low nibble. One E8M0 byte per 32 channels.
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    pairs = torch.stack([data.byte() & 15, data.byte() >> 4], dim=-1).flatten(-2)
    values = lut[(pairs & 7).long()] * torch.where(pairs >= 8, -1., 1.)
    exponents = scales.view(torch.uint8).reshape(*values.shape[:-1], 4).float() - 127
    return values * torch.exp2(exponents).repeat_interleave(32, -1)


def cpu_indices(inputs, kv, scale, columns, k):
    q, sf, w = golden(inputs, scale)
    query, keys = unpack(q, sf), unpack(*kv)
    result = torch.full((len(columns), k), PAD, dtype=torch.int32)
    for row, ids in enumerate(columns):
        score = (query[row] @ keys[ids].T).clamp_min(0).bfloat16()
        acc = torch.zeros(len(ids), dtype=torch.bfloat16)
        for head in range(32):
            acc = (acc.float() + score[head].float() * w[row, head].bfloat16().float()).bfloat16()
        chosen = torch.argsort(acc, descending=True, stable=True)[:k].sort().values
        result[row, :chosen.numel()] = chosen.int()
    return result


def test_cpu_ties_and_padding():
    kv = (torch.zeros(32, 64, dtype=torch.int8), torch.full((32, 2), 0x7f7f, dtype=torch.int16))
    out = cpu_indices(make_inputs(3), kv, .25, [[], [7, 9], list(range(16))], 3)
    assert out.tolist() == [[PAD] * 3, [0, 1, PAD], [0, 1, 2]]


@pytest.fixture(scope="module")
def dg():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    torch.npu.set_device(torch.npu.current_device())
    import deep_gemm
    if deep_gemm.get_npu_arch() != 3510:
        pytest.skip("requires dav-3510")
    return deep_gemm


def make_case(dg, t, n, capacity, block=8, k=512, *, edge=False, scale=.00173, cpu_reference=False):
    inputs = make_inputs(t)
    gen = torch.Generator().manual_seed(n + t)
    kv = (torch.randint(-128, 128, (n, 64), dtype=torch.int8, generator=gen),
          torch.randint(125, 129, (n, 4), dtype=torch.uint8, generator=gen).view(torch.int16))
    starts = torch.zeros(t, dtype=torch.int32)
    ends = torch.full_like(starts, n)
    if edge:
        starts[:] = 3
        ends[0] = 3
        ends[1] = 9
        ends[2] = min(n, 3 + capacity * block - 1)
    # Sample sorted blocks. Keep four neighbouring queries on the same list in the benchmark.
    ids = torch.full((t, capacity), -1, dtype=torch.int32)
    columns = []
    for r in range(t):
        start, end = int(starts[r]), int(ends[r])
        blocks = (end - start + block - 1) // block
        if r % 4 == 0 or edge:
            selected = torch.randperm(blocks, generator=gen)[:capacity].sort().values + start // block
        ids[r, :selected.numel()] = selected
        if cpu_reference:
            columns.append([p for b in selected.tolist() for p in
                            range(b * block + start % block, min(end, b * block + start % block + block))])
    ref = cpu_indices(inputs, kv, scale, columns, k) if cpu_reference else None
    meta = dg.get_sparse_mqa_logits_metadata(starts.npu(), ends.npu(), n, ids.npu(), torch.int8, block)
    a = dict(**to_device(inputs, raw_bytes=t == 17), softmax_scale=scale)
    b = dict(kv=tuple(v.npu() for v in kv), metadata=meta, num_max_sparse_blocks=capacity,
             sparse_block_kv=block, topk=k)
    return a, b, ref



@pytest.mark.parametrize("t,n,c,block,k", [(5, 128, 8, 8, 13), (17, 512, 16, 16, 256), (5, 32768, 2048, 8, 512)])
def test_reindex(dg, t, n, c, block, k):
    a, b, ref = make_case(dg, t, n, c, block, k, edge=True, cpu_reference=True)
    actual = dg.index_qw_sparse_mqa_topk(**a, **b)
    torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)


def test_full_index_gathered_history(dg):
    # Two short rows and a partial final block. All tokens fit, so the
    # logical IDs, padding and candidate blocks are independent of score ties.
    t = 3
    a = to_device(make_inputs(t))
    cache = torch.zeros((1, 128, 1, 68), dtype=torch.uint8, device="npu")
    empty = torch.empty(0, dtype=torch.int32, device="npu")
    blocks = torch.empty(t, 8, dtype=torch.int32, device="npu")
    kv = (torch.ones(1024, 64, dtype=torch.int8, device="npu"),
          torch.full((1024, 2), 0x7f7f, dtype=torch.int16, device="npu"))
    ids, stored = dg.index_prolog_mqa_logits_topk(
        **a, latent=torch.empty(0, 512, dtype=torch.bfloat16, device="npu"),
        wk=torch.ones(128, 512, dtype=torch.bfloat16, device="npu"),
        norm_weight=torch.ones(128, dtype=torch.bfloat16, device="npu"),
        positions=empty, cos_sin_cache=torch.ones(32, 64, device="npu"), slots=empty,
        index_k_cache=cache, softmax_scale=1., eps=1e-6, topk=512, max_seqlen_k=1024, kv=kv,
        cu_seq_len_k_start=torch.tensor([0, 3, 9], dtype=torch.int32, device="npu"),
        cu_seq_len_k_end=torch.tensor([0, 8, 26], dtype=torch.int32, device="npu"),
        candidate_blocks=blocks, candidate_block_size=8)
    assert stored.data_ptr() == cache.data_ptr() and not cache.cpu().any()
    for row, length in enumerate([0, 5, 17]):
        count = (length + 7) // 8
        assert ids[row].cpu().tolist() == list(range(length)) + [PAD] * (512 - length)
        assert blocks[row].cpu().tolist() == list(range(count)) + [-1] * (8 - count)
