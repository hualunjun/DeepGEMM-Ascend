"""Shared-prefix accuracy and latency probe. Requires a free 950DT and DeepSelect."""
import json
import statistics
import time

import torch
import torch_npu  # noqa: F401
from deep_select.interface import topk

import deep_gemm as dg
from test_attention import quantize_mqa_tensor


class Replay:
    def __init__(self, fn, iters=20):
        self.iters = iters
        for _ in range(5):
            self.out = fn()
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            for _ in range(iters):
                self.out = fn()
        self.graph.replay()
        torch.npu.synchronize()

    def time_us(self):
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(4):
            self.graph.replay()
        torch.npu.synchronize()
        return (time.perf_counter_ns() - start) / 1e3 / self.iters / 4


def make_cache(batch, pages):
    # The first 512 pages have identical contents in every request. Only the
    # first 511 are eligible for physical page sharing in this experiment.
    raw = []
    for _ in range(batch):
        kv, ks, _ = quantize_mqa_tensor(torch.randn(pages, 64, 128, dtype=torch.bfloat16), True)
        raw.append(torch.cat([x.view(torch.uint8).reshape(pages, -1) for x in (kv, ks)], 1))
    clones = torch.stack(raw)
    clones[:, :512] = clones[0:1, :512].clone()
    # Preserve the physical page stride of the model cache, including its gap.
    storage = torch.empty((batch * pages + 1, 114048), dtype=torch.uint8, device='npu')
    cache = storage[:, :4352].view(-1, 64, 1, 68)
    cache[1:].copy_(clones.view(-1, 64, 1, 68).npu())
    assert torch.equal(cache[1:].cpu(), clones.view(-1, 64, 1, 68))
    return cache


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(2026)
    batch, seq, pages = 16, 6, 514
    rows = batch * seq
    q, scale, _ = quantize_mqa_tensor(torch.randn(rows, 1, 32, 128, dtype=torch.bfloat16), True)
    query = (q.npu(), scale.view(-1, 2).t().contiguous().npu().t())
    weights = torch.randn(rows, 32, dtype=torch.bfloat16).npu()
    ids = torch.arange(batch, dtype=torch.int32).repeat_interleave(seq).npu()
    cache = make_cache(batch, pages)
    row = torch.arange(rows, dtype=torch.int32)
    lengths = (32768 + 78 + (row // seq) % 13 + (row % seq + 1) // 2).view(-1, 1)
    lens = lengths.npu()
    table = torch.zeros(rows, 1024, dtype=torch.int32, device='npu')
    meta = dg.get_paged_mqa_logits_metadata(lens, 32, ids)
    args = (query, cache, weights, lens, table, meta, 65536, ids)

    def plain():
        return dg.fp8_fp4_paged_mqa_logits(*args, use_ascend_kv_layout=False)

    def chain():
        return topk(plain(), 512, sorted=False, end=lens.flatten(), indices_type=torch.int32,
                    sorted_index=True, idx_oob_fill_value=-1, return_value=False)[1]

    def fused():
        return dg.fp8_fp4_paged_mqa_logits_topk(*args, topk=512, use_ascend_kv_layout=False)

    def update(shares):
        physical = torch.arange(1, batch * pages + 1).view(batch, pages)
        for i in range(batch):
            physical[i, :511] = physical[i // shares * shares, :511].clone()
        values = torch.zeros(rows, 1024, dtype=torch.int32)
        values[:, :pages] = physical.repeat_interleave(seq, dim=0).int()
        table.copy_(values)

    update(1)
    ref = fused().cpu().long()
    tests = [Replay(fn) for fn in (plain, chain, fused)]
    for shares in (1, 16, 8, 4, 16, 1):
        update(shares)
        for test in tests:
            test.graph.replay()
        logits = tests[0].out.cpu()
        a, b = [t.out.cpu().long() for t in tests[1:]]
        assert torch.equal(ref, b)
        for out in (a, b):
            assert (out[:, 1:] > out[:, :-1]).all() and (out >= 0).all() and (out < lengths).all()
        assert torch.equal(logits.gather(1, a).float().sort().values, logits.gather(1, b).float().sort().values)
        overlap = min(len(set(i) & set(j)) for i, j in zip(a.tolist(), b.tolist())) / 512
        assert overlap > 0.95
        times = [[], [], []]
        for rnd in range(7):
            for offset in range(3):
                i = (offset + rnd) % 3
                times[i].append(round(tests[i].time_us(), 3))
        print('DATA', json.dumps(dict(shares=shares, min_overlap=overlap, identical=True,
                                      us=[statistics.median(t) for t in times], rounds=times)), flush=True)

    for n in (8192, 8193, 8703, 16385, 32768, 32853, 65535, 65536):
        lengths = torch.tensor([[n - (5 - i % 6) // 2] for i in range(rows)], dtype=torch.int32)
        lens = lengths.npu()
        meta = dg.get_paged_mqa_logits_metadata(lens, 32, ids)
        tb = torch.arange(1, 1025, dtype=torch.int32).expand(rows, -1).clone()
        tb[:, 1:] = tb[:, 1:].flip(1)
        for ties in (False, True):
            w = torch.zeros_like(weights) if ties else weights
            args = (query, cache, w, lens, tb.npu(), meta, 65536, ids)
            actual = fused().cpu().long()
            if ties:
                assert (actual == torch.arange(512)).all(), n
            else:
                scores = plain().cpu().float()
                scores[torch.arange(65536)[None, :] >= lengths] = -torch.inf
                stable = scores.argsort(stable=True, descending=True)[:, :512].sort().values
                assert torch.equal(stable, actual), n
        print('STABLE', n, flush=True)


if __name__ == '__main__':
    main()
