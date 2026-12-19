"""Ascend checks for the dual-output MQA source layer."""
import pytest
import torch

import deep_gemm
from test_attention import ceil_div, quantize_mqa_tensor
from test_mqa_logits_topk import check_indices, make_case


def paged_case(rows, kv, heads=32, dim=128, fp4=True, page=128, ascend_layout=False,
              request_tokens=4, contexts=None, max_context_len=None):
    # The last row of each request must contain its maximum context length.
    req = [r // request_tokens for r in range(rows)]
    ragged = contexts is not None
    contexts = [kv] * rows if contexts is None else contexts
    width = kv if max_context_len is None else max_context_len
    assert len(contexts) == rows and 0 <= min(contexts) <= max(contexts) <= width <= kv
    for start in range(0, rows, request_tokens):
        group = contexts[start:start + request_tokens]
        assert group[-1] == max(group)
    logical_pages = ceil_div(kv, page)
    num_pages = (req[-1] + 1) * logical_pages
    torch.manual_seed(47 * rows + kv)
    table = torch.randperm(num_pages, dtype=torch.int32).view(-1, logical_pages)[req].contiguous().npu()
    data_bytes, sf_bytes = dim // (2 if fp4 else 1), dim // 32
    stride = page * (data_bytes + sf_bytes)
    raw = torch.empty((num_pages, stride), device='npu', dtype=torch.uint8)
    # Bound CPU temporaries even for 32 independent 256K caches. Scales are
    # finite UE8M0 encodings. All random FP4 patterns are finite.
    for start in range(0, num_pages, 256):
        count = min(256, num_pages - start)
        x = torch.randint(256, (count, page, data_bytes), dtype=torch.uint8)
        if not fp4:
            x.masked_fill_((x & 127) == 127, 0)
        sf = torch.randint(124, 129, (count, page, sf_bytes), dtype=torch.uint8)
        if ascend_layout:
            x = x.view(count, page, -1, 32).permute(0, 2, 1, 3)
            sf = sf.view(torch.int16).reshape(count, page // 16, 16, -1).permute(0, 1, 3, 2)
            sf = sf.contiguous().view(torch.uint8)
        raw[start:start + count].copy_(torch.cat((x.reshape(count, -1), sf.reshape(count, -1)), dim=1))
    raw = raw.view(num_pages, page, 1, data_bytes + sf_bytes)
    q, sf, _ = quantize_mqa_tensor(torch.randn(rows, 1, heads, dim, dtype=torch.bfloat16), fp4)
    sf = sf.reshape(rows * heads, dim // 64).T.contiguous().npu().T
    q = (q.npu(), sf)
    weights = torch.randn((rows, heads), dtype=torch.bfloat16)
    if ragged:
        weights[-2].fill_(-1)
        weights[-1].zero_()
    lens = torch.tensor(contexts, dtype=torch.int32, device='npu').view(rows, 1)
    requests = torch.tensor(req, dtype=torch.int32, device='npu')
    meta = deep_gemm.get_paged_mqa_logits_metadata(lens, heads, requests)
    return (q, raw, weights.npu(), lens, table, meta, width, requests), lens.view(-1)


def check_outputs(tokens, blocks, scores, lengths, size):
    check_indices(tokens, scores, lengths, 512)
    assert (tokens.cpu()[:, 1:] >= tokens.cpu()[:, :-1]).all()
    for ids, row, length in zip(blocks.cpu(), scores.float().cpu(), lengths.cpu().tolist()):
        count = (length + size - 1) // size
        valid = min(count, ids.numel())
        assert (ids[valid:] == -1).all()
        if count == 0:
            continue
        idx = ids[:valid].long()
        assert idx[0] >= 0 and idx[-1] == count - 1
        assert (idx[1:] > idx[:-1]).all()
        padded = torch.full((count * size,), -torch.inf)
        padded[:length] = row[:length]
        maxima = padded.view(count, size).amax(1).clamp_max(torch.finfo(torch.bfloat16).max)
        maxima[-1] = torch.inf
        torch.testing.assert_close(maxima[idx].sort().values, maxima.topk(valid).values.flip(0), atol=0, rtol=0)


@pytest.mark.parametrize("rows,keys,size,width", [
    (17, 1031, 8, 8),
    (13, 4099, 16, 256),
    (129, 100352, 8, 2048),
    (9, 262144, 8, 4096),
])
def test_dense_candidates(rows, keys, size, width):
    torch.manual_seed(1234)
    args, lengths = make_case(rows, keys, 32, 128, 512, fp4=True, ragged=True)
    blocks = torch.full((rows, width), -7, dtype=torch.int32, device="npu")
    scores = deep_gemm.fp8_fp4_mqa_logits(*args)
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks, candidate_block_size=size)
    check_outputs(tokens, blocks, scores, lengths, size)


@pytest.mark.parametrize("page,size", [(128, 8), (64, 16)])
def test_paged_candidates(page, size):
    contexts = [0] * 6 + [0, 1, 7, 512, 513, 1025] + list(range(65531, 65537)) * 14
    args, lengths = paged_case(96, 65536, 32, 128, True, page, False, 6, contexts)
    blocks = torch.full((96, 2048), -7, dtype=torch.int32, device="npu")
    scores = deep_gemm.fp8_fp4_paged_mqa_logits(*args)
    tokens = deep_gemm.fp8_fp4_paged_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks, candidate_block_size=size)
    check_outputs(tokens, blocks, scores, lengths, size)


def test_invalid_candidate_output():
    args, _ = make_case(8, 1024, 32, 128, 512, fp4=True)
    for out in [torch.empty(8, 8, device="npu"), torch.empty(7, 8, device="npu", dtype=torch.int32),
                torch.empty(8, 9, device="npu", dtype=torch.int32), torch.empty(8, 8, device="npu", dtype=torch.int32).T]:
        with pytest.raises(RuntimeError):
            deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=out, candidate_block_size=8)


def check_deepselect(tokens, blocks, scores, lengths, size, starts=None):
    """Compare membership, not only the selected score multiset, on exactly the same logits."""
    import deep_select

    lengths_cpu = lengths.cpu()
    count = (lengths_cpu + size - 1) // size
    values = scores.cpu()
    rows, width = values.shape
    # Align rows as in DeepInfer. Values beyond end are not part of the seed or selection.
    nblocks = (width + size - 1) // size
    block_scores = torch.empty(rows, (nblocks + 511) // 512 * 512, dtype=torch.bfloat16)
    block_scores.fill_(-torch.inf)
    for i, n in enumerate(lengths_cpu.tolist()):
        if not n:
            continue
        whole = (n - 1) // size
        if whole:
            block_scores[i, :whole] = values[i, :whole * size].view(whole, size).amax(1).clamp_max(
                torch.finfo(torch.bfloat16).max)
        block_scores[i, whole] = torch.inf

    def compare(actual, logits, end, pad, offsets=None):
        expected = deep_select.topk(
            logits, actual.size(1), end=end, sorted=False, sorted_index=True, indices_type=torch.int32,
            idx_oob_fill_value=pad, output_idx_offset=offsets, return_value=False)[1]
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

    compare(tokens, scores, lengths, -1 if starts is not None else torch.iinfo(torch.int32).max, starts)
    compare(blocks, block_scores.npu(), count.npu(), -1)


@pytest.mark.parametrize("width,block_size", [(65536, 0), (65536, 8), (131072, 0), (131072, 8), (131072, 16)])
@pytest.mark.parametrize("contiguous_sf", [True, False])
def test_packed_prefill_indices(width, block_size, contiguous_sf):
    """Match DeepSelect at ties, across 16-bit carries and with empty rows inside a packed request."""
    import deep_select

    torch.manual_seed(98)
    lengths = [0, 1, 511, 512, 513, 4096, 4097, 48768, 50176, 65535, 65536, width - 1, width]
    lengths = torch.tensor(lengths * 2 + [width], dtype=torch.int32, device="npu")
    rows = lengths.numel()
    starts = torch.tensor([0, 70113, 170007], dtype=torch.int32).repeat((rows + 2) // 3)[:rows].npu()
    (q, kv, weights, *_), _ = make_case(rows, 302080, 32, 128, 512, fp4=True)
    weights[rows // 2:].zero_()
    if contiguous_sf:
        q = q[0], q[1].contiguous().view(rows, 32, 2)
        kv = kv[0], kv[1].contiguous()
    args = q, kv, weights, starts, starts + lengths, width
    scores = deep_gemm.fp8_fp4_mqa_logits(*args)
    blocks = torch.empty(rows, 2048, dtype=torch.int32, device="npu") if block_size else None
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(
        *args, topk=512, candidate_blocks=blocks, candidate_block_size=block_size, return_global_indices=True)
    if block_size:
        check_deepselect(tokens, blocks, scores, lengths, block_size, starts)
    else:
        ref = deep_select.topk(scores, 512, end=lengths, sorted=False, sorted_index=True, indices_type=torch.int32,
                               idx_oob_fill_value=-1, output_idx_offset=starts, return_value=False)[1]
        torch.testing.assert_close(tokens.cpu(), ref.cpu(), atol=0, rtol=0)


def test_invalid_global_indices():
    args, _ = make_case(8, 2048, 32, 128, 512, fp4=True)
    with pytest.raises(RuntimeError):
        deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=256, return_global_indices=True)
    with pytest.raises(RuntimeError):
        deep_gemm.fp8_fp4_mqa_logits_topk(*args[:-1], 131073, topk=512, return_global_indices=True)


@pytest.mark.parametrize("keys,size,width", [
    (100352, 8, 2048),
    (131072, 16, 1024),
    (524288, 16, 512),
])
def test_deepselect_ties(keys, size, width):
    # Both random and constant rows, including a split after just the first seed element.
    torch.manual_seed(71)
    rows = 24
    args, _ = make_case(rows, keys, 32, 128, 512, fp4=True)
    q, kv, weights = args[:3]
    starts = torch.tensor([0, 1, 511, 0, 17, 127, 3, 9, 5, 11, 1, 0] * 2, dtype=torch.int32)
    lens = torch.tensor([0, 1, 4096, 4097, 6143, 6145, 65535, 65537, keys - 129,
                         keys - 128, keys - 1, keys] * 2, dtype=torch.int32)
    weights[rows // 2:].zero_()
    args = q, kv, weights, starts.npu(), (starts + lens).npu(), keys
    blocks = torch.empty((rows, width), dtype=torch.int32, device="npu")
    scores = deep_gemm.fp8_fp4_mqa_logits(*args)
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks, candidate_block_size=size)
    check_deepselect(tokens, blocks, scores, lens.npu(), size)


@pytest.mark.parametrize("page,size", [(128, 8), (64, 16)])
def test_deepselect_paged_ties(page, size):
    contexts = [0, 4096, 4097, 65535, 65536, 65537] + [100223, 100224, 100225, 100349, 100351, 100352] * 3
    args, lengths = paged_case(len(contexts), 100352, 32, 128, True, page, False, 6, contexts)
    args[2][-6:].zero_()
    blocks = torch.empty((len(contexts), 2048), dtype=torch.int32, device="npu")
    scores = deep_gemm.fp8_fp4_paged_mqa_logits(*args)
    tokens = deep_gemm.fp8_fp4_paged_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks, candidate_block_size=size)
    check_deepselect(tokens, blocks, scores, lengths, size)


def test_deepselect_late_winners():
    # Late full tiles may tie everywhere except one strictly better score.
    # The pruning fast path must keep both the winning token and its block.
    from test_attention import quantize_mqa_tensor

    def quant(x):
        data, scales, _ = quantize_mqa_tensor(x, True)
        return data.npu(), scales.reshape(-1, 2).T.contiguous().npu().T

    rows, keys = 4, 100352
    q = quant(torch.ones(rows, 32, 128, dtype=torch.bfloat16))
    kv = torch.ones(keys, 128, dtype=torch.bfloat16)
    winners = torch.arange(65536 + 37, keys - 512, 2048)
    kv[winners] = 2
    weights = torch.ones(rows, 32, dtype=torch.bfloat16, device="npu")
    starts = torch.tensor([0, 1, 127, 511], dtype=torch.int32)
    ends = torch.full_like(starts, keys)
    args = q, quant(kv), weights, starts.npu(), ends.npu(), keys
    blocks = torch.empty(rows, 2048, dtype=torch.int32, device="npu")
    scores = deep_gemm.fp8_fp4_mqa_logits(*args)
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks, candidate_block_size=8)
    check_deepselect(tokens, blocks, scores, (ends - starts).npu(), 8)
    for start, t, b in zip(starts, tokens.cpu(), blocks.cpu()):
        assert torch.isin(winners - start, t).all()
        assert torch.isin((winners - start) // 8, b).all()


@pytest.mark.parametrize("keys,size,width", [
    (8192, 8, 1024),       # exact fit, including an all-tied full bank
    (8193, 8, 2048),
    (16384, 8, 2048),
    (16384, 16, 1024),
    (16385, 8, 2048),      # first block beyond the output capacity
    (32768, 8, 512),
    (65536, 16, 1024),
    (65537, 8, 2048),
    (131072, 8, 2048),
    (131073, 8, 2048),
])
def test_dense_candidate_dispatch(keys, size, width):
    torch.manual_seed(47)
    # Repeat a mix of boundaries across several query groups and a partial
    # group. Include zero weights to force a tie spanning all physical pages.
    ranges = [(0, 0), (1, 2), (127, 639), (5, 518), (0, 4096), (7, 4104),
              (511, keys), (0, keys), (1, keys), (0, keys - 1), (0, keys)]
    rows = len(ranges) * 2 + 1
    starts, ends = zip(*(ranges * 2 + [(0, keys)]))
    starts = torch.tensor(starts, dtype=torch.int32)
    ends = torch.tensor(ends, dtype=torch.int32)
    args, _ = make_case(rows, keys, 32, 128, 512, fp4=True)
    weights = torch.empty((rows, 64), dtype=torch.bfloat16, device="npu")[:, :32]
    weights.copy_(args[2])
    weights[len(ranges):].zero_()
    args = args[:2] + (weights, starts.npu(), ends.npu(), keys)
    blocks = torch.full((rows, width), -7, dtype=torch.int32, device="npu")
    scores = deep_gemm.fp8_fp4_mqa_logits(*args)
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks,
                                               candidate_block_size=size)
    check_deepselect(tokens, blocks, scores, (ends - starts).npu(), size)


@pytest.mark.parametrize("rows", [135, 160, 161, 268, 269])
def test_packed_candidate_tail(rows):
    """Cover the last wave below, at, and above the one-row-per-core limit."""
    torch.manual_seed(47)
    # Two 134-row requests and an optional continuation. Leave the last row
    # on a separate, unaligned request to exercise the cross-request boundary.
    starts = torch.arange(rows, dtype=torch.int32) // 134 * 70001
    starts[-1] = 140002
    lengths = 8193 + torch.arange(rows, dtype=torch.int32) % 134
    lengths[0] = 0
    lengths[-2] = 511
    args, _ = make_case(rows, 150000, 32, 128, 512, fp4=True)
    q, kv, weights = args[:3]
    args = ((q[0], q[1].contiguous().view(rows, 32, 2)), (kv[0], kv[1].contiguous()),
            weights, starts.npu(), (starts + lengths).npu(), 131072)
    scores = deep_gemm.fp8_fp4_mqa_logits(*args)
    blocks = torch.full((rows, 512), -77, dtype=torch.int32, device="npu")
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(
        *args, topk=512, candidate_blocks=blocks, candidate_block_size=8, return_global_indices=True)
    check_deepselect(tokens, blocks, scores, lengths.npu(), 8, starts.npu())


@pytest.mark.parametrize("size,width", [(8, 2056), (16, 1032), (8, 4096)])
def test_cached_candidate_page_order(size, width):
    """Check all cached page counts, tie priorities and a partial vector of block IDs."""
    torch.manual_seed(147)
    keys = 16384
    # Include the warmup boundary and both sides of each subsequent 2K page.
    lengths = [0, 1, 511, 512, 513]
    for page in range(2, 9):
        lengths.extend(page * 2048 + d for d in (-129, -128, -1, 0, 1, 127) if page * 2048 + d <= keys)
    # Cross a complete scheduling wave and leave one partial group.
    lengths = torch.tensor(lengths * 4 + [keys], dtype=torch.int32)
    rows = lengths.numel()
    start = torch.minimum(torch.arange(rows, dtype=torch.int32) % 17, keys - lengths)
    (q, kv, weights, *_), _ = make_case(rows, keys, 32, 128, 512, fp4=True)
    weights[rows // 2:].zero_()
    args = q, kv, weights, start.npu(), (start + lengths).npu(), keys
    blocks = torch.full((rows, width), -77, device="npu", dtype=torch.int32)
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks,
                                               candidate_block_size=size)
    scores = deep_gemm.fp8_fp4_mqa_logits(*args)
    check_deepselect(tokens, blocks, scores, lengths.npu(), size)
