"""Exercise full four-row groups, including groups mixing direct and regular rows."""
from argparse import ArgumentParser
from itertools import product

K = 512
PAD = 2**31 - 1


def groups(rows):
    assert rows % 4 == 0
    n = rows // 4
    yield 'empty', [(0, 0), (7, 7), (512, 512), (2048, 2048)] * n
    yield 'short', [(7, 8), (1, 512), (513, 1025), (1024, 1536)] * n
    yield 'mixed', sum(([(3, 3), (5, 17), (11, 523), (41, 554 + i)] if i % 2
                        else [(0, 511), (23, 23), (1, 4), (8, 520)] for i in range(n)), [])
    for lane in range(4):
        block = [(1, 18), (57, 57), (513, 1025), (535, 538)]
        block[lane] = (17 + lane, 2048 - lane)
        yield f'long{lane}', block * n
    for chunk in (0, 7, 8, 31):
        yield f'prefill{chunk}', [(0, (chunk * rows + r + 1) // 2) for r in range(rows)]


def direct(block, kv):
    counts = []
    for start, end in block:
        count = max(0, min(kv, end) - start)
        if count > K:
            return None
        counts.append(count)
    out = {}
    for sub in range(2):
        for r in range(2 * sub, 2 * sub + 2):
            assert r not in out
            out[r] = list(range(counts[r])) + [PAD] * (K - counts[r])
    return out


def test_route():
    for block in product([(0, 0), (7, 9), (513, 1024), (513, 1025), (17, 530),
                          (5, 2048), (1536, 2061), (2133, 2300)], repeat=4):
        out = direct(block, 2048)
        expected = [range(a, min(b, 2048)) for a, b in block]
        assert (out is None) == any(len(cols) > K for cols in expected)
        if out is not None:
            for r, cols in enumerate(expected):
                assert out[r] == [p - cols.start for p in cols] + [PAD] * (K - len(cols))


def test_prefill():
    totals = []
    for chunk in range(32):
        bounds = [(0, (chunk * 128 + r + 1) // 2) for r in range(128)]
        totals.append(sum(direct(bounds[i:i+4], 2048) is not None for i in range(0, 128, 4)))
    assert totals == [32] * 8 + [0] * 24


def device():
    import torch
    import deep_gemm
    from test_mqa_logits_topk import check_indices, make_case

    torch.manual_seed(1214)
    rows = 4 * deep_gemm.get_num_sms()
    initial, _ = make_case(rows, 2048, 32, 128, K, fp4=True)
    for name, bounds in groups(rows):
        starts, ends = zip(*bounds)
        starts = torch.tensor(starts, dtype=torch.int32)
        ends = torch.tensor(ends, dtype=torch.int32).clamp_max(2048)
        lengths = ends - starts
        values = initial[:3] + (starts.npu(), ends.npu(), max(1, int(lengths.max())))
        # The all-short cases have an exact index oracle and need no logit calculation.
        scores = deep_gemm.fp8_fp4_mqa_logits(*values) if int(lengths.max()) > K else None
        first = deep_gemm.fp8_fp4_mqa_logits_topk(*values, K)
        again = deep_gemm.fp8_fp4_mqa_logits_topk(*values, K)
        first_cpu = first.cpu()
        assert torch.equal(first_cpu, again.cpu()), name
        assert first_cpu.shape == (rows, K) and first_cpu.dtype == torch.int32
        assert (first_cpu[:, 1:] >= first_cpu[:, :-1]).all(), name
        if scores is not None:
            check_indices(first, scores, lengths.npu(), K)
        valid = lengths <= K
        indices = torch.arange(K, dtype=torch.int32)[None, :]
        expect = torch.where(indices < lengths[valid, None], indices, PAD)
        assert torch.equal(first_cpu[valid], expect), name
        print('PASS', name, flush=True)


def check_device():
    import torch
    import deep_gemm
    from test_mqa_logits_topk import check_indices, make_case

    torch.manual_seed(1214)
    wave = 4 * deep_gemm.get_num_sms()
    # Include adjacent generic and long-row routes. The public API allows unordered
    # results there, so check ascending positions only for the compact wave.
    for rows, keys, k in ((wave, 2048, K), (wave, 8192, K), (wave, 8193, K),
                          (wave - 1, 2048, K), (wave + 1, 2048, K), (wave, 2048, 127)):
        args, lengths = make_case(rows, keys, 32, 128, k, fp4=True, ragged=True)
        # make_case zeros the last row's weights. Ensure the tie spans several KV splits.
        args[3][-1] = 0
        args[4][-1] = keys
        lengths[-1] = keys
        scores = deep_gemm.fp8_fp4_mqa_logits(*args)
        actual = deep_gemm.fp8_fp4_mqa_logits_topk(*args, k)
        check_indices(actual, scores, lengths, k)
        if rows == wave and keys <= 8192 and k == K:
            # A projection can provide a view into a wider matrix. The AIV
            # gathers rows two strides apart, even if the view is padded.
            weights = args[2]
            wide = weights.new_zeros((rows, 64))
            wide[:, :32].copy_(weights)
            strided = args[:2] + (wide[:, :32],) + args[3:]
            assert torch.equal(actual, deep_gemm.fp8_fp4_mqa_logits_topk(*strided, k))
            host = actual.cpu()
            assert (host[:, 1:] >= host[:, :-1]).all()
            assert (host[0] == PAD).all()
            assert host[-1].tolist() == list(range(k))
        print(f"PASS Q={rows} KV={keys} K={k}", flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--npu', action='store_true')
    args = parser.parse_args()
    test_route()
    test_prefill()
    print('PASS CPU 4096 groups and 32 launches', flush=True)
    if args.npu:
        device()
        check_device()
