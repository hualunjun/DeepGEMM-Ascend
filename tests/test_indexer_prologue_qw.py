"""Check IndexerPrologueQw against CPU math on the original logical weights."""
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


@pytest.fixture(scope='module')
def operator():
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires an Ascend NPU')
    import deep_gemm
    return deep_gemm.indexer_prologue_qw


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


@pytest.mark.parametrize('t', [96, 4096, 1, 17, 128, 129, 257])
def test_projections(operator, t):
    inputs = make_inputs(t)
    scale = -0.125
    want = golden(inputs, scale)
    got = operator(**to_device(inputs, raw_bytes=t == 17), softmax_scale=scale)
    for actual, expected in zip(got, want, strict=True):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_fp4_midpoints_and_empty_groups(operator):
    inputs = make_inputs(1)
    # One nonzero input selects the first column of wqb. This isolates the
    # exact E2M1 tie-break from GEMM accumulation and tests all 32 heads.
    qr = torch.zeros((1, 1280))
    qr[0, 0] = 1
    inputs['qr'] = qr.to(torch.float8_e4m3fn)
    values = torch.tensor([v for x in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., 6.) for v in (x, -x)])
    wqb = torch.zeros((4096, 1280))
    column = wqb[:, 0].view(32, 128)
    column[:, :16] = values
    column[:, 64:80] = values * 4
    column[:, 96:102] = torch.tensor([3., 2., 2., -3., 6., 0.])
    inputs['wqb'] = wqb.to(torch.float8_e4m3fn)
    inputs['descale_qr'].fill_(127)
    inputs['descale_wqb'].fill_(127)
    inputs['rope_sin'].zero_()
    inputs['rope_cos'].fill_(1)
    inputs['rope_sin'][:, 32:] = 0.6
    inputs['rope_cos'][:, 32:] = 0.8
    q, descale, _ = operator(**to_device(inputs), softmax_scale=1.)
    expected = torch.zeros(64, dtype=torch.uint8)
    expected[:8] = torch.tensor([0x80, 0xA2, 0xA2, 0xC4, 0xC4, 0xE6, 0xE6, 0xF7])
    expected[32:40] = expected[:8]
    expected[48:51] = torch.tensor([0x52, 0xA5, 0x66])
    torch.testing.assert_close(q.cpu(), expected.expand(1, 32, 64), rtol=0, atol=0)
    scales = torch.tensor([127, 127, 129, 127], dtype=torch.uint8)
    torch.testing.assert_close(descale.cpu(), scales.view(1, 1, 2, 2).expand(1, 32, 2, 2), rtol=0, atol=0)


def test_preallocated_outputs(operator):
    inputs = make_inputs(3)
    want = golden(inputs, 0.5)
    storage = [torch.full((*v.shape[:-1], 2 * v.size(-1)), 59, dtype=v.dtype, device='npu') for v in want]
    destinations = [v[..., ::2] for v in storage]
    tensors = to_device(inputs)
    for names in (('q',), ('descale_q', 'w'), ('q', 'descale_q', 'w')):
        outputs = {k: v for k, v in zip(('q', 'descale_q', 'w'), destinations) if k in names}
        got = operator(**tensors, softmax_scale=0.5, **outputs)
        for i, name in enumerate(('q', 'descale_q', 'w')):
            if name in outputs:
                assert got[i] is outputs[name]
            torch.testing.assert_close(got[i].cpu(), want[i], rtol=0, atol=0)
    for backing in storage:
        assert (backing[..., 1::2].cpu() == 59).all()


def test_zero_lanes_next_to_minimum_normal(operator):
    inputs = make_inputs(1)
    qr = torch.zeros(1, 1280)
    qr[0, 0] = 1
    wqb = torch.zeros(4096, 1280)
    wqb[:6, 0] = torch.tensor([1., 0., -1., 0., 6., 0.])
    inputs['qr'] = qr.to(torch.float8_e4m3fn)
    inputs['wqb'] = wqb.to(torch.float8_e4m3fn)
    # Two scale bytes of 64 give an exact 2**-126 product.
    inputs['descale_qr'].fill_(64)
    inputs['descale_wqb'].fill_(64)
    q, sf, _ = operator(**to_device(inputs), softmax_scale=1.)
    assert sf.cpu()[0, 0, 0, 0].item() == 1
    assert q.cpu()[0, 0, :4].tolist() == [2, 10, 7, 0]


def test_rejects_invalid_inputs(operator):
    inputs = make_inputs(3)
    tensors = to_device(inputs)
    invalid = (
        {'ww': inputs['ww'].npu()},
        {'wqb': inputs['wqb'].npu()},
        {'x': tensors['x'][:2]},
        {'rope_cos': tensors['rope_cos'][:, :32]},
        {'descale_qr': tensors['descale_qr'][:, :-1].contiguous()},
        {'q': torch.empty((3, 32, 63), device='npu', dtype=torch.uint8)},
        {'w': torch.empty((3, 32), device='npu', dtype=torch.bfloat16)},
    )
    for changes in invalid:
        with pytest.raises((RuntimeError, ValueError)):
            operator(**{**tensors, **changes}, softmax_scale=1.)
