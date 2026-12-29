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
    fused_blocks = torch.empty_like(blocks)
    compact = torch.full((96,), -1, device="npu", dtype=torch.int32)
    fused_tokens = deep_gemm.fp8_fp4_paged_mqa_logits_topk(
        *args, topk=512, candidate_blocks=fused_blocks, candidate_block_size=size, candidate_lens=compact)
    torch.testing.assert_close(fused_tokens.cpu(), tokens.cpu())
    torch.testing.assert_close(fused_blocks.cpu(), blocks.cpu())
    ids = blocks.cpu()
    counts = (lengths.cpu().reshape(-1, 1) - ids * size).clamp(0, size)
    expected = counts.masked_fill(ids < 0, 0).sum(1, dtype=torch.int32)
    torch.testing.assert_close(compact.cpu(), expected)



def test_invalid_candidate_output():
    args, _ = make_case(8, 1024, 32, 128, 512, fp4=True)
    for out in [torch.empty(8, 8, device="npu"), torch.empty(7, 8, device="npu", dtype=torch.int32),
                torch.empty(8, 9, device="npu", dtype=torch.int32), torch.empty(8, 8, device="npu", dtype=torch.int32).T]:
        with pytest.raises(RuntimeError):
            deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=out, candidate_block_size=8)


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
