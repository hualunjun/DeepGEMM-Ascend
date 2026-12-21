"""Exact device parity for Index_prolog feeding the updated physical pages to MQA."""
import pytest
import torch

from test_index_prolog import dg, make_case
from test_index_prolog_k import cache_pair

PAD = torch.iinfo(torch.int32).max


def inputs(dg, t, s, length, page, group, k, *, edge=False, ties=False, candidate=0,
           h=512, neox=False, nz=False, dr=64):
    _, a, b, _ = make_case(t, s, page, h=h, dr=dr, neox=neox, nz=nz)
    if ties:
        a['x'].zero_()
    gen = torch.Generator().manual_seed(735)
    columns = (length + page - 1) // page
    requests = torch.arange(t, dtype=torch.int32) // group
    groups = (t + group - 1) // group
    pages = groups * columns + 1
    mapping = torch.randperm(pages - 1, dtype=torch.int32, generator=gen).view(groups, columns)
    table = torch.full((t, columns + 3 * edge), -1, dtype=torch.int32)
    table[:, :columns] = mapping[requests.long()]
    lengths = [length] * t
    if edge:
        sizes = [0, 0, 0, 0, 1, page - 1, page, page + 1, k - 1, k, k + 1, length]
        lengths = [min(length, sizes[i % len(sizes)]) for i in range(t)]
        lengths[-1] = length
    lens = torch.tensor(lengths, dtype=torch.int32).view(t, 1).npu()
    ids = requests.npu()
    meta = dg.get_paged_mqa_logits_metadata(lens, 32, ids)
    storage, cache, expected, ref = cache_pair(pages, page, 96 if edge else 0)
    raw = torch.randint(256, (pages, page * 68), dtype=torch.uint8, generator=gen)
    raw[:, page * 64:].random_(124, 129, generator=gen)
    cache.copy_(raw.view_as(cache).npu())
    expected.copy_(storage)

    # Update the tail of every request, scattering adjacent keys across different physical pages.
    rows = torch.arange(s, dtype=torch.int64)
    if length:
        j = (length - 1 - rows // groups) % length
        slots = (mapping[rows % groups, j // page] * page + j % page).int()
    else:
        slots = (rows % page).int()
    if edge and s >= 4:
        slots[0], slots[1], slots[-1] = -1, pages * page, slots[2].item()
        pos = b['positions'].cpu()
        pos[:2] = -40000
        b['positions'] = pos.npu()
    b['slots'] = slots.npu()
    prolog = dict(**a, **b)
    paged = dict(context_lens=lens, block_table=table.npu()[:, :columns], indices=ids,
                 schedule_meta=meta, max_context_len=length, topk=k)
    args = dict(**prolog, **paged, index_k_cache=cache)
    ref_blocks = None
    if candidate:
        ref_blocks = torch.full((t, 8), -9, device='npu', dtype=torch.int32)
        args.update(candidate_blocks=torch.full_like(ref_blocks, -7), candidate_block_size=candidate)

    def chain():
        q, sf, w, _ = dg.index_prolog(**prolog, index_k_cache=ref)
        query = q.view(torch.int8).unsqueeze(1), sf.view(t * 32, 4).view(torch.int16)
        return dg.fp8_fp4_paged_mqa_logits_topk(query, ref, w.bfloat16(), **paged,
                                                candidate_blocks=ref_blocks, candidate_block_size=candidate)

    def fused():
        return dg.index_prolog_paged_mqa_logits_topk(**args)

    return chain, fused, storage, expected, args, lengths, ref_blocks


def check(case):
    chain, fused, storage, expected, args, lengths, ref_blocks = case
    result, cache = fused()
    want = chain()
    assert cache.data_ptr() == args['index_k_cache'].data_ptr()
    assert result.dtype == torch.int32 and result.shape == (len(lengths), args['topk'])
    torch.testing.assert_close(storage.cpu(), expected.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(result.cpu(), want.cpu(), rtol=0, atol=0)
    if ref_blocks is not None:
        torch.testing.assert_close(args['candidate_blocks'].cpu(), ref_blocks.cpu(), rtol=0, atol=0)
    return result.cpu()


@pytest.mark.parametrize('t,s,n,page,group,k,opts', [
    (1, 1, 65, 64, 1, 1, {}),
    (17, 0, 1031, 64, 4, 31, dict(edge=True)),
    (17, 17, 1025, 128, 4, 511, dict(edge=True, neox=True, dr=128, nz=True)),
    (96, 96, 4096, 64, 6, 512, dict(edge=True)),
    (128, 128, 8192, 128, 4, 512, {}),
    (128, 128, 8193, 128, 4, 512, dict(edge=True)),
    (96, 96, 65539, 64, 6, 512, dict(edge=True)),
    (129, 129, 8201, 64, 5, 513, dict(h=576, edge=True)),
    (17, 0, 8321, 128, 2, 4096, dict(edge=True)),
    (4096, 2048, 1031, 128, 128, 512, {}),
    (4096, 4096, 1024, 128, 128, 512, {}),
    (96, 96, 257, 64, 6, 512, dict(candidate=8, edge=True)),
    (96, 96, 1031, 64, 6, 512, dict(candidate=8, edge=True)),
    (128, 128, 8195, 128, 4, 512, dict(candidate=16, edge=True)),
])
def test_parity(dg, t, s, n, page, group, k, opts):
    check(inputs(dg, t, s, n, page, group, k, **opts))


@pytest.mark.parametrize('n,k,ties', [(0, 7, False), (128, 129, False), (1027, 33, True)])
def test_known_indices(dg, n, k, ties):
    case = inputs(dg, 17, 17, n, 64, 4, k, edge=True, ties=ties)
    del case[4]['schedule_meta']
    got = check(case)
    for row, length in zip(got, case[5], strict=True):
        count = min(k, length)
        assert row[:count].tolist() == list(range(count))
        assert (row[count:] == PAD).all()


def test_cpu_paged_ranking(dg):
    from test_index_qw_sparse_mqa_topk import cpu_indices
    from test_indexer_prologue_qw import make_inputs

    case = inputs(dg, 3, 0, 133, 64, 1, 7)
    actual = check(case)
    args = case[4]
    raw = args['index_k_cache'].cpu().flatten(1)
    kv = (raw[:, :64*64].reshape(-1, 64).view(torch.int8),
          raw[:, 64*64:].reshape(-1, 4).view(torch.int16))
    columns = [[row[j // 64] * 64 + j % 64 for j in range(133)]
               for row in args['block_table'].cpu().tolist()]
    expected = cpu_indices(make_inputs(3), kv, args['softmax_scale'], columns, 7)
    assert torch.equal(actual, expected)


def test_reads_new_keys(dg):
    case = inputs(dg, 96, 96, 1025, 64, 6, 512)
    # Zero pre-existing keys. The newest keys are the only source of nonzero scores.
    cache = case[4]['index_k_cache']
    cache.view(cache.size(0), -1)[:, :64 * 64].zero_()
    case[3].copy_(case[2])
    got = check(case)
    assert ((got >= 1025 - 6) & (got < 1025)).any()
    case[4]['latent'].neg_()
    assert not torch.equal(got, check(case))


def test_invalid_inputs(dg):
    args = inputs(dg, 17, 17, 1025, 64, 4, 512)[4]
    cache = args['index_k_cache']
    before = cache.clone()
    for bad in [dict(topk=0), dict(topk=4097), dict(sorted_index=False), dict(use_ascend_kv_layout=True),
                dict(context_lens=args['context_lens'].flatten()), dict(block_table=args['block_table'][:, :-1]),
                dict(schedule_meta=args['schedule_meta'][:-1]), dict(indices=args['indices'].long()),
                dict(index_k_cache=cache[:, :32]), dict(candidate_block_size=8),
                dict(candidate_blocks=cache.view(torch.int32).flatten()[:17*8].view(17, 8), candidate_block_size=8),
                dict(indices=cache.view(torch.int32).flatten()[:17])]:
        with pytest.raises(RuntimeError):
            dg.index_prolog_paged_mqa_logits_topk(**{**args, **bad})
    assert torch.equal(before.cpu(), cache.cpu())
