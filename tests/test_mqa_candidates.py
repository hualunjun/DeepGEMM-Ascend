"""Ascend checks for the dual-output MQA source layer."""
import pytest
import torch

import deep_gemm
from bench_paged_mqa_logits_topk import make_case as paged_case
from test_mqa_logits_topk import check_indices, make_case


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


@pytest.mark.parametrize("fp4", [True, False], ids=["e2m1", "e4m3fn"])
@pytest.mark.parametrize("rows,keys,size,width", [
    (17, 1031, 8, 8),
    (13, 4099, 16, 256),
    (128, 16384, 8, 2048),
    (129, 100352, 8, 2048),
    (19, 131088, 16, 1024),
    (9, 262144, 8, 4096),
])
def test_dense_candidates(rows, keys, size, width, fp4):
    torch.manual_seed(1234)
    args, lengths = make_case(rows, keys, 32, 128, 512, fp4=fp4, ragged=True)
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


@pytest.mark.parametrize("fp4", [True, False])
def test_dense_qk_encoding(fp4):
    args, lengths = make_case(17, 1031, 32, 128, 512, fp4=fp4, ragged=True)
    q, kv = args[:2]
    dtype = torch.int8 if fp4 else torch.float8_e4m3fn
    assert q[0].dtype == kv[0].dtype == dtype
    assert q[0].size(-1) == kv[0].size(-1) == (64 if fp4 else 128)
    # The contiguous SF path must agree with the original MN-major logits.
    ref = deep_gemm.fp8_fp4_mqa_logits(*args)
    row_major = (q[0], q[1].contiguous()), (kv[0], kv[1].contiguous()), *args[2:]
    assert ref.dtype == torch.bfloat16 and ref.shape == (17, args[-1])
    single = deep_gemm.fp8_fp4_mqa_logits_topk(*row_major, 512)
    check_indices(single, ref, lengths, 512)
    blocks = torch.empty((17, 16), dtype=torch.int32, device="npu")
    ids = deep_gemm.fp8_fp4_mqa_logits_topk(*row_major, 512, blocks, 8)
    check_outputs(ids, blocks, ref, lengths, 8)
    assert torch.equal(single.cpu(), ids.cpu())
    # Re-enter the logits kernel after both selection paths. Padding is unspecified.
    again = deep_gemm.fp8_fp4_mqa_logits(*row_major)
    assert again.stride() == ref.stride()
    valid = torch.arange(args[-1])[None, :] < lengths.cpu()[:, None]
    assert torch.equal(again.cpu()[valid], ref.cpu()[valid])
    # A byte view of K has identical strides but lacks its numeric encoding.
    bad_kv = (kv[0].view(torch.uint8), kv[1])
    with pytest.raises(RuntimeError):
        deep_gemm.fp8_fp4_mqa_logits_topk(q, bad_kv, *args[2:], 512, blocks, 8)


def test_invalid_candidate_output():
    args, _ = make_case(8, 1024, 32, 128, 512, fp4=True)
    for out in [torch.empty(8, 8, device="npu"), torch.empty(7, 8, device="npu", dtype=torch.int32),
                torch.empty(8, 9, device="npu", dtype=torch.int32), torch.empty(8, 8, device="npu", dtype=torch.int32).T]:
        with pytest.raises(RuntimeError):
            deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=out, candidate_block_size=8)


def check_local_ties(tokens, blocks, scores, lengths, size):
    """Keep the first local positions at the cutoff and every better score."""
    check_outputs(tokens, blocks, scores, lengths, size)

    def first(values, width):
        bits = values.contiguous().view(torch.int16).int() & 65535
        keys = torch.where(bits >= 32768, bits, bits ^ 32767)
        return keys.argsort(stable=True)[:width].sort().values.int()

    for t, b, row, n in zip(tokens.cpu(), blocks.cpu(), scores.cpu(), lengths.cpu().tolist()):
        if not n:
            continue
        row = row[:n]
        assert torch.equal(t[:min(n, t.numel())], first(row, t.numel()))
        maxima = torch.nn.functional.pad(row, (0, -n % size), value=-torch.inf).view(-1, size).amax(1)
        maxima.clamp_max_(torch.finfo(row.dtype).max)
        maxima[-1] = torch.inf
        assert torch.equal(b[:min(maxima.numel(), b.numel())], first(maxima, b.numel()))


def check_deepselect(tokens, blocks, scores, lengths, size):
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

    def compare(actual, logits, end, pad):
        expected = deep_select.topk(
            logits, actual.size(1), end=end, sorted=False, sorted_index=True, indices_type=torch.int32,
            idx_oob_fill_value=pad, return_value=False)[1]
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

    compare(tokens, scores, lengths, torch.iinfo(torch.int32).max)
    compare(blocks, block_scores.npu(), count.npu(), -1)


@pytest.mark.parametrize("keys,size,width", [
    (100352, 8, 2048),
    (131072, 16, 1024),
    (524288, 16, 512),
])
def test_dense_leftmost_ties(keys, size, width):
    # Random and constant rows with unaligned starts and cross-page ties.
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
    check_local_ties(tokens, blocks, scores, lens.npu(), size)


@pytest.mark.parametrize("fp4", [True, False])
@pytest.mark.parametrize("keys", [16384, 131088])
def test_dense_all_equal(keys, fp4):
    args, _ = make_case(3, keys, 32, 128, 512, fp4=fp4)
    q, kv, weights = args[:3]
    weights.zero_()
    starts = torch.tensor([0, 1, 17], device="npu", dtype=torch.int32)
    ends = torch.full_like(starts, keys)
    blocks = torch.empty(3, 2048, dtype=torch.int32, device="npu")
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(q, kv, weights, starts, ends, keys, 512, blocks, 8)
    assert (tokens.cpu() == torch.arange(512)).all()
    for b, start in zip(blocks.cpu(), starts.cpu().tolist()):
        count = (keys - start + 7) // 8
        expected = list(range(min(count, 2048) - 1)) + [count - 1]
        assert b.tolist() == expected + [-1] * (2048 - len(expected))


@pytest.mark.parametrize("page,size", [(128, 8), (64, 16)])
def test_deepselect_paged_ties(page, size):
    contexts = [0, 4096, 4097, 65535, 65536, 65537] + [100223, 100224, 100225, 100349, 100351, 100352] * 3
    args, lengths = paged_case(len(contexts), 100352, 32, 128, True, page, False, 6, contexts)
    args[2][-6:].zero_()
    blocks = torch.empty((len(contexts), 2048), dtype=torch.int32, device="npu")
    scores = deep_gemm.fp8_fp4_paged_mqa_logits(*args)
    tokens = deep_gemm.fp8_fp4_paged_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks, candidate_block_size=size)
    check_deepselect(tokens, blocks, scores, lengths, size)


def test_dense_late_winners():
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
    check_local_ties(tokens, blocks, scores, (ends - starts).npu(), 8)
    for start, t, b in zip(starts, tokens.cpu(), blocks.cpu()):
        assert torch.isin(winners - start, t).all()
        assert torch.isin((winners - start) // 8, b).all()
