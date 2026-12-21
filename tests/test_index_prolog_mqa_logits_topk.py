"""Dense, nonpaged Index_prolog + MQA logits + TopK device parity."""
import pytest
import torch

from test_index_prolog import dg, make_case

PAD = torch.iinfo(torch.int32).max


def history(n, seed=735):
    # Signed E2M1 nibbles and small, finite UE8M0 scales.
    gen = torch.Generator().manual_seed(seed)
    data = torch.randint(0, 256, (n, 64), dtype=torch.uint8, generator=gen)
    sf = torch.randint(124, 129, (n, 4), dtype=torch.uint8, generator=gen)
    return torch.cat([data.flatten(), sf.flatten()]).view(1, n, 1, 68).npu()


def unpack(cache):
    n = cache.shape[1]
    flat = cache.view(-1)
    return (flat[:64*n].view(n, 64).view(torch.int8),
            flat[64*n:].view(n, 4).view(torch.int16))


def inputs(dg, t, s, n, k, *, edge=False, ties=False, candidate=0, external=False,
           column_major=False, h=512, neox=False, nz=False, dr=64, ranges=None):
    _, a, b, caches = make_case(t, s, h=h, dr=dr, neox=neox, nz=nz, stress=edge and external)
    if ties:
        a['x'].zero_()
    if external:
        actual, cache, expected, ref = caches
        data, sf = unpack(history(n))
        kv = (data, sf.T.contiguous().T if column_major else sf)
    else:
        actual = cache = history(n)
        expected = ref = actual.clone()
        kv = None
        slots = torch.arange(s, dtype=torch.int32) % n
        if edge and s >= 4:
            slots[0], slots[1], slots[-1] = -1, n, slots[2].item()
            pos = b['positions'].cpu()
            pos[:2] = -40000
            b['positions'] = pos.npu()
        b['slots'] = slots.npu()
    if ranges is None:
        if edge:
            # Whole empty groups, unaligned starts and tails, and boundary ties.
            lengths = [0] * 4 + [1, k - 1, k, k + 1, 511, 512, 513, n, n - 13]
            ranges = []
            for i in range(t):
                lo = (i * 7) % min(n, 33)
                ranges.append((lo, min(n, lo + lengths[i % len(lengths)])))
            ranges[-1] = (0, n)
        else:
            ranges = [(0, n)] * t
    starts, ends = (torch.tensor(values, dtype=torch.int32).npu() for values in zip(*ranges))
    width = max(1, max(hi - lo for lo, hi in ranges))
    prolog = dict(**a, **b)
    dense = dict(cu_seq_len_k_start=starts, cu_seq_len_k_end=ends, max_seqlen_k=width, topk=k)
    args = dict(**prolog, **dense, index_k_cache=cache, kv=kv)
    ref_blocks = None
    if candidate:
        ref_blocks = torch.full((t, 8), -9, device='npu', dtype=torch.int32)
        args.update(candidate_blocks=torch.full_like(ref_blocks, -7), candidate_block_size=candidate)
    ref_kv = kv if external else unpack(ref)

    def chain():
        q, sf, w, _ = dg.index_prolog(**prolog, index_k_cache=ref)
        query = q.view(torch.int8), sf.view(t, 32, 4).view(torch.int16)
        return dg.fp8_fp4_mqa_logits_topk(query, ref_kv, w.bfloat16(), **dense,
                                          candidate_blocks=ref_blocks, candidate_block_size=candidate)

    def fused():
        return dg.index_prolog_mqa_logits_topk(**args)

    return chain, fused, actual, expected, args, ranges, ref_blocks


def check(case):
    chain, fused, actual, expected, args, ranges, ref_blocks = case
    result, cache = fused()
    want = chain()
    assert cache.data_ptr() == args['index_k_cache'].data_ptr()
    assert result.dtype == torch.int32 and result.shape == (len(ranges), args['topk'])
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    got = result.cpu()
    torch.testing.assert_close(got, want.cpu(), rtol=0, atol=0)
    if ref_blocks is not None:
        torch.testing.assert_close(args['candidate_blocks'].cpu(), ref_blocks.cpu(), rtol=0, atol=0)
    lengths = torch.tensor([hi - lo for lo, hi in ranges]).unsqueeze(1)
    valid = torch.arange(args['topk']) < lengths
    assert ((got >= 0) & (got < lengths))[valid].all()
    assert (got[~valid] == PAD).all()
    assert (got[:, 1:] > got[:, :-1])[valid[:, 1:]].all()
    return got


@pytest.mark.parametrize('t,s,n,k,opts', [
    (1, 1, 65, 1, {}),
    (17, 0, 513, 31, dict(edge=True)),
    (17, 17, 1027, 33, dict(neox=True, nz=True, dr=128, edge=True)),
    (96, 96, 4096, 512, dict(edge=True)),
    (128, 128, 4096, 512, dict(edge=True)),
    (128, 128, 8192, 512, dict(external=True, edge=True)),
    (128, 128, 4096, 512, dict(external=True, column_major=True)),
    (129, 129, 8201, 513, dict(h=576, edge=True)),
    (96, 96, 32769, 4096, dict(edge=True)),
    (128, 128, 16384, 512, {}),
    (256, 128, 16384, 512, dict(edge=True)),
    (128, 128, 65539, 512, dict(edge=True)),
    (4096, 2048, 4096, 512, {}),
    (4096, 4096, 4096, 512, {}),
    (96, 96, 257, 512, dict(candidate=8, edge=True)),
    (96, 96, 1031, 512, dict(candidate=8, edge=True)),
    (128, 128, 8195, 512, dict(candidate=16, edge=True, external=True, column_major=True)),
])
def test_parity(dg, t, s, n, k, opts):
    check(inputs(dg, t, s, n, k, **opts))


@pytest.mark.parametrize('n,k,ties', [(128, 129, False), (1027, 33, True)])
def test_known_indices(dg, n, k, ties):
    case = inputs(dg, 17, 17, n, k, edge=True, ties=ties)
    for row, (lo, hi) in zip(check(case), case[5], strict=True):
        count = min(k, hi - lo)
        assert row[:count].tolist() == list(range(count))


def test_cpu_relative_ranking(dg):
    from test_index_qw_sparse_mqa_topk import cpu_indices
    from test_indexer_prologue_qw import make_inputs

    ranges = [(3, 64), (17, 66), (51, 53)]
    case = inputs(dg, 3, 0, 73, 7, ranges=ranges)
    kv = tuple(x.cpu() for x in unpack(case[2]))
    want = cpu_indices(make_inputs(3), kv, case[4]['softmax_scale'], [list(range(*r)) for r in ranges], 7)
    assert torch.equal(check(case), want)


@pytest.mark.parametrize('external', [False, True])
def test_key_source(dg, external):
    case = inputs(dg, 96, 96, 1025, 512, external=external)
    before = check(case)
    cache = case[2].cpu().clone()
    case[4]['latent'].neg_()
    after = check(case)
    assert not torch.equal(cache, case[2].cpu())
    assert torch.equal(before, after) == external


def test_reject_before_write(dg):
    args = inputs(dg, 17, 17, 1024, 512)[4]
    cache = args['index_k_cache']
    before = cache.clone()
    data, sf = unpack(history(1024))
    for bad in [dict(topk=0), dict(topk=4097), dict(max_seqlen_k=0),
                dict(cu_seq_len_k_start=args['cu_seq_len_k_start'].long()),
                dict(cu_seq_len_k_end=args['cu_seq_len_k_end'][:-1]),
                dict(index_k_cache=cache.view(2, 512, 1, 68)),
                dict(kv=unpack(cache)), dict(kv=(data, sf[:-1])), dict(kv=(data.byte(), sf)),
                dict(candidate_block_size=8), dict(cu_seq_len_k_start=cache.view(torch.int32).flatten()[:17]),
                dict(candidate_blocks=cache.view(torch.int32).flatten()[:17*8].view(17, 8), candidate_block_size=8)]:
        with pytest.raises((RuntimeError, ValueError)):
            dg.index_prolog_mqa_logits_topk(**{**args, **bad})
    assert torch.equal(before.cpu(), cache.cpu())
