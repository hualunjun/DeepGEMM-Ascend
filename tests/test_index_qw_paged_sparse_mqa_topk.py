"""Paged QW + sparse TopK tests and deterministic Decode inputs."""
import pytest
import torch

from test_indexer_prologue_qw import make_inputs, to_device
from test_index_qw_sparse_mqa_topk import PAD, cpu_indices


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


def make_case(dg, t, n, group, capacity, page=128, block=8, k=512, *, edge=False, padded=False, oracle=False):
    from test_attention import make_sparse_kv_block_indices

    inputs = make_inputs(t)
    scale = .00173
    gen = torch.Generator().manual_seed(t * 17 + n)
    contexts = [n] * t
    if edge:
        contexts[:4] = [0, 1, block + 1, page - 3]
    req = [i // group for i in range(t)]
    logical = (n + page - 1) // page
    pages = (req[-1] + 1) * logical
    table = torch.randperm(pages, generator=gen, dtype=torch.int32).reshape(-1, logical)[req]
    ids, counts = make_sparse_kv_block_indices(contexts, req, block, capacity, n, overlap=.8)
    if edge:
        ids[-1, counts[-1] - 1] = (n - 1) // block

    # Pages contain a contiguous DATA plane followed by SF, optionally separated by a gap.
    pitch = page * 68 + (256 if padded else 0)
    buf = torch.empty((pages, pitch), dtype=torch.uint8, device="npu")
    for start in range(0, pages, 1024):
        rows = min(pages - start, 1024)
        data = torch.randint(0, 256, (rows, page * 64), dtype=torch.uint8, generator=gen)
        sf = torch.randint(124, 129, (rows, page * 4), dtype=torch.uint8, generator=gen)
        buf[start:start + rows, :page * 68].copy_(torch.cat([data, sf], dim=1))
    raw = buf.as_strided((pages, page, 1, 68), (pitch, 68, 68, 1))
    lens = torch.tensor(contexts, dtype=torch.int32, device="npu")
    requests = torch.tensor(req, dtype=torch.int32, device="npu")
    table_device = table.npu()

    def prepare():
        return dg.get_paged_sparse_mqa_logits_metadata(lens, table_device, requests, page, ids, torch.int8, block)

    expected = None
    if oracle:
        assert pages <= 1024
        columns = []
        for i, row in enumerate(ids.cpu().tolist()):
            logical_ids = (p for b in row[:counts[i]] for p in range(b * block, min(contexts[i], (b + 1) * block)))
            columns.append([int(table[i, p // page]) * page + p % page for p in logical_ids])
        kv = data.view(torch.int8).reshape(-1, 64), sf.view(torch.int16).reshape(-1, 2)
        expected = cpu_indices(inputs, kv, scale, columns, k)
    a = dict(**to_device(inputs, raw_bytes=t == 17), softmax_scale=scale)
    b = dict(kv_cache=raw, num_max_sparse_blocks=capacity, sparse_block_kv=block, topk=k)
    return a, b, prepare, expected


def split(dg, a, b, meta):
    q, sf, w = dg.indexer_prologue_qw(**a)
    packed = q.view(torch.int8).unsqueeze(1), sf.view(torch.int16).reshape(q.size(0), 1, 32, 2)
    return dg.fp8_fp4_paged_sparse_mqa_logits_topk(packed, weights=w.bfloat16(), metadata=meta, **b)


def fused(dg, a, b, meta):
    return dg.index_qw_paged_sparse_mqa_topk(**a, **b, metadata=meta)


def compare(actual, expected):
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)


@pytest.mark.parametrize("t,n,group,c,page,block,k", [
    (1, 65536, 1, 2048, 128, 8, 512),
    (5, 259, 2, 16, 64, 8, 17),
    (17, 1025, 4, 16, 64, 16, 1),
    (96, 8192, 6, 256, 128, 8, 512),
    (96, 65536, 6, 2048, 128, 8, 512),
    (96, 65536, 1, 2048, 128, 8, 512),
    (129, 16385, 3, 512, 128, 8, 511),
    (257, 32768, 6, 1024, 128, 8, 4096),
    (4096, 2048, 32, 128, 128, 8, 512),  # full wave, eight-head Q stores
])
def test_first_reuse(dg, t, n, group, c, page, block, k):
    edge = t in (5, 17, 129)
    a, b, prepare, cpu = make_case(dg, t, n, group, c, page, block, k,
                                   edge=edge, padded=page == 64, oracle=t == 5)
    m, r = prepare(), prepare()
    ref = split(dg, a, b, r)
    first = fused(dg, a, b, m)
    compare(first, ref)
    if cpu is not None:
        compare(first, cpu)
    if edge:
        assert (first.cpu()[0] == PAD).all()
    assert not m._paged_sparse_mqa_state[1]
    # Change both the projection and raw KV. REUSE must ignore raw KV and retain its snapshot.
    a = dict(a, qr=a["qr"].roll(1, 0) if a["qr"].dtype == torch.uint8 else a["qr"], softmax_scale=-.017)
    cold = dict(b, kv_cache=torch.zeros_like(b["kv_cache"]))
    compare(fused(dg, a, cold, m), split(dg, a, b, r))
    # Interchange entries after FIRST. All tied scores must favor the lower compact positions.
    a = dict(a, softmax_scale=0.)
    tied = fused(dg, a, b, r)
    compare(tied, split(dg, a, b, m))
    assert tied.cpu()[-1, 0].item() == 0


def test_all_fit_materializes_snapshot(dg):
    a, b, prepare, _ = make_case(dg, 17, 1031, 4, 32, k=257, edge=True)
    m, r = prepare(), prepare()
    compare(fused(dg, a, b, m), split(dg, a, b, r))
    compare(fused(dg, a, b, m), split(dg, a, b, r))
    b["topk"] = 31
    compare(split(dg, a, b, m), fused(dg, a, b, r))
    compare(fused(dg, a, dict(b, kv_cache=torch.zeros_like(b["kv_cache"])), m), split(dg, a, b, r))


def test_state_and_validation(dg):
    from deep_gemm.testing.par_compile import dry_run

    a, b, prepare, _ = make_case(dg, 5, 1024, 2, 32, k=37)
    m = prepare()
    original = m._paged_sparse_mqa_state
    with dry_run():
        out = fused(dg, a, b, m)
        assert out.shape == (5, 37) and out.dtype == torch.int32 and out.stride() == (40, 1)
    assert m._paged_sparse_mqa_state == original
    with pytest.raises(TypeError):
        fused(dg, a, b, m.clone())
    for change in (dict(topk=0), dict(topk=4097), dict(num_max_sparse_blocks=64), dict(sparse_block_kv=16),
                   dict(kv_cache=b["kv_cache"][..., :-1]), dict(sorted_index=False), dict(softmax_scale=float("nan"))):
        with pytest.raises((ValueError, RuntimeError)):
            dg.index_qw_paged_sparse_mqa_topk(**{**a, **b, **change}, metadata=m)
        assert m._paged_sparse_mqa_state == original
    compare(fused(dg, a, b, m), split(dg, a, b, prepare()))
