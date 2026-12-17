"""Validate dense MQA + index-only TopK. Run directly with --bench for paired timings."""

import argparse
from math import isfinite
from statistics import median

import torch

import deep_gemm
from test_attention import quantize_mqa_tensor


PAD = torch.iinfo(torch.int32).max


def make_case(rows, keys, heads, dim, k, fp4=False, ragged=False):
    def quant(shape):
        x = torch.randn(shape, device="cpu", dtype=torch.bfloat16)
        data, scales, _ = quantize_mqa_tensor(x, fp4)
        # Prepare the kernel's native MN-major scale layout outside the timed region.
        scales = scales.reshape(-1, dim // 64).T.contiguous().npu().T
        return data.npu(), scales

    q, kv = quant((rows, heads, dim)), quant((keys, dim))
    weights = torch.randn((rows, heads), device="cpu", dtype=torch.bfloat16)
    starts, ends = [0] * rows, [keys] * rows
    if ragged:
        # Empty, shorter-than-k, exact-k, unaligned start/end, and a multi-tile tail.
        ranges = [(1, 1), (3, min(keys, k + 2)), (7, min(keys, k + 7)),
                  (5, keys - 1), (0, keys), (9, keys - 3)]
        for row in range(rows):
            starts[row], ends[row] = ranges[row % len(ranges)]
        weights[-1].fill_(0)  # Equal scores across the cutoff.
        weights[-2].fill_(-1)  # All contributions are nonpositive.
    starts = torch.tensor(starts, device="npu", dtype=torch.int32)
    ends = torch.tensor(ends, device="npu", dtype=torch.int32)
    lengths = ends - starts
    max_len = max(1, int(lengths.max().item()))
    args = q, kv, weights.npu(), starts, ends, max_len
    return args, lengths


def check_indices(indices, logits, lengths, k, rows=None):
    assert indices.dtype == torch.int32 and indices.shape == (logits.size(0), k)
    assert indices.device == logits.device
    if rows is not None:
        indices, logits, lengths = indices[rows], logits[rows], lengths[rows]
    indices, logits = indices.cpu().long(), logits.cpu().float()
    for row, valid in enumerate(lengths.cpu().tolist()):
        count = min(k, valid)
        actual = indices[row, :count]
        assert (indices[row, count:] == PAD).all(), f"wrong padding at row {row}"
        assert ((actual >= 0) & (actual < valid)).all(), f"invalid relative index at row {row}"
        assert actual.unique().numel() == count, f"duplicate index at row {row}"
        expected = logits[row, :valid].topk(count).values
        selected = logits[row, actual].sort(descending=True).values
        # Exact BF16 values allow any choice of tied indices at the boundary.
        torch.testing.assert_close(selected, expected, rtol=0, atol=0)


def run_correctness(smoke=False):
    cases = [
        (7, 1031, 32, 128, 17, False),
        (9, 1025, 12, 64, 1, True),
        (17, 8193, 64, 128, 512, False),
        (8, 131091, 8, 64, 4096, True),
        (129, 32768, 32, 128, 512, False),  # Long-row online selection on the 32-core target.
        (1025, 1031, 32, 128, 17, False),  # Multi-row path, ragged ranges and final partial block.
    ]
    for rows, keys, heads, dim, k, fp4 in (cases[:1] if smoke else cases):
        args, lengths = make_case(rows, keys, heads, dim, k, fp4, ragged=True)
        logits = deep_gemm.fp8_fp4_mqa_logits(*args)
        actual = deep_gemm.fp8_fp4_mqa_logits_topk(*args, k)
        check_indices(actual, logits, lengths, k)
        print(f"PASS rows={rows} keys={keys} heads={heads} dim={dim} k={k} fp4={fp4}", flush=True)


def test_mqa_logits_topk():
    torch.manual_seed(7)
    run_correctness()


def measure_us(function, iterations):
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(iterations):
        function()
    end.record()
    end.synchronize()
    us = start.elapsed_time(end) * 1000 / iterations
    assert isfinite(us) and us > 0
    return us


def benchmark(shape, warmup, rounds, iterations, fp4=False):
    import deep_select

    rows, keys, heads, dim, k = shape
    args, lengths = make_case(rows, keys, heads, dim, k, fp4=fp4)

    def unfused():
        logits = deep_gemm.fp8_fp4_mqa_logits(*args)
        return deep_select.topk(logits, k, indices_type=torch.int32, end=lengths,
                                sorted_index=False, return_value=False)[1]

    def fused():
        return deep_gemm.fp8_fp4_mqa_logits_topk(*args, k)

    logits = deep_gemm.fp8_fp4_mqa_logits(*args)
    samples = slice(None, None, max(1, rows // 32))
    for call in (unfused, fused):
        check_indices(call(), logits, lengths, k, samples)
    del logits
    for _ in range(warmup):
        unfused()
        fused()
    torch.npu.synchronize()
    timings = {unfused: [], fused: []}
    for r in range(rounds):
        for call in ((unfused, fused) if r % 2 == 0 else (fused, unfused)):
            timings[call].append(measure_us(call, iterations))
    baseline, candidate = map(lambda call: median(timings[call]), (unfused, fused))
    ratio = baseline / candidate
    print(f"rows={rows} keys={keys} heads={heads} dim={dim} k={k} "
          f"dtype={'fp4' if fp4 else 'fp8'} unfused_us={baseline:.3f} fused_us={candidate:.3f} speedup={ratio:.3f}x "
          f"target_1.5x={'PASS' if ratio >= 1.5 else 'MISS'}", flush=True)
    return ratio


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run one functional case")
    parser.add_argument("--bench", action="store_true", help="run DeepSelect comparisons and timings")
    parser.add_argument("--fp4", action="store_true", help="benchmark FP4 inputs (default FP8)")
    parser.add_argument("--shape", type=int, nargs=5, metavar=("Q", "KV", "H", "D", "K"),
                        action="append", help="benchmark shape; may be repeated")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=10)
    options = parser.parse_args()
    if min(options.rounds, options.iterations) < 1 or options.warmup < 0:
        parser.error("rounds and iterations must be positive and warmup must be nonnegative")
    torch.manual_seed(7)
    run_correctness(options.smoke)
    if options.bench:
        cases = options.shape or [(4096, 32768, 32, 128, 512),
                                  (1, 4096, 32, 128, 512),
                                  (128, 8192, 32, 128, 512),
                                  (4096, 8192, 32, 128, 512)]
        results = [benchmark(case, options.warmup, options.rounds, options.iterations, options.fp4) for case in cases]
        raise SystemExit(0 if min(results) >= 1.5 else 1)
