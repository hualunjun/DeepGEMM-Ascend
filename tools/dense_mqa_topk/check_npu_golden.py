"""Check the fused entry against the independent unfused NPU Golden."""
import argparse
import csv
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import deep_gemm
from npu_golden import TOKEN_PAD, npu_golden
from test_attention import quantize_mqa_tensor


def check_selection(actual, expected, scores, count, pad, last_required=False):
    """Check range, uniqueness, ordering, padding and exact BF16 values including ties."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.int32
    a, b, n = actual.cpu(), expected.cpu(), count.cpu()
    k = a.shape[1]
    valid = torch.arange(k)[None, :] < n[:, None]
    for x in (a, b):
        assert (x[~valid] == pad).all()
        assert ((x >= 0) | ~valid).all() and ((x < n[:, None]) | ~valid).all()
        assert ((x[:, 1:] > x[:, :-1]) | ~valid[:, 1:]).all()
        if last_required:
            pos = n.clamp(min=1, max=k).long() - 1
            assert ((n == 0) | (x[torch.arange(len(x)), pos] == n - 1)).all()

    def values(x):
        idx = x.masked_fill(~valid, 0).long().to(scores.device)
        return scores.gather(1, idx).cpu().masked_fill_(~valid, -torch.inf).float().sort(1).values

    assert torch.equal(values(a), values(b)), "Selected BF16 scores differ"
    # A different tied ID is allowed. Count set differences, not shifted sort positions.
    x = a.masked_fill(~valid, TOKEN_PAD)
    y = b.masked_fill(~valid, TOKEN_PAD)
    moved = (valid & (y.gather(1, torch.searchsorted(y, x).clamp_max(k - 1)) != x)).sum(1)
    return int(valid.sum()), int((moved > 0).sum()), int(moved.sum()), int(moved.max())


def inputs(m, n, fp4, layout="row", *, flat=False):
    torch.random.default_generator.manual_seed(13 * m + n)

    def quant(shape):
        data, sf, _ = quantize_mqa_tensor(torch.randn(shape, dtype=torch.bfloat16), fp4)
        if layout == "mn":
            sf = sf.reshape(-1, 2).T.contiguous().npu().T.unsqueeze(-1)
        else:
            sf = sf.contiguous().npu()
        return data.npu(), sf.view(torch.float8_e8m0fnu)

    q, kv = quant((m, 32, 128)), quant((n, 128))
    weights = torch.randn((m, 32), dtype=torch.bfloat16).npu()
    if flat:
        weights.zero_()
    ends = (torch.arange(m, dtype=torch.int32) + n - m).clamp_min(0)
    ends[-1] = n
    return q, kv, weights, torch.zeros_like(ends).npu(), ends.npu(), n


def compare(args, baseline=None):
    ref = npu_golden(*args, candidate_topk=2048)
    api = deep_gemm.fp8_fp4_mqa_logits_topk
    single = api(*args, 512)
    blocks = torch.empty((len(single), 2048), device=single.device, dtype=torch.int32)
    dual = api(*args, 512, blocks, 8)
    assert torch.equal(single.cpu(), dual.cpu())
    if baseline is not None:
        baseline(args, single, dual, blocks)
    t = check_selection(single, ref.tokens, ref.scores, ref.lengths, TOKEN_PAD)
    b = check_selection(blocks, ref.blocks, ref.block_scores, ref.block_counts, -1, True)
    return [*t, *b]


def run(cases, output, layout, baseline=None):
    with Path(output).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("dtype S1 S2 token_ids changed_token_rows different_tokens max_token_diff block_ids changed_block_rows different_blocks max_block_diff".split())
        for m, n, fp4 in cases:
            row = ["FP4" if fp4 else "FP8", m, n, *compare(inputs(m, n, fp4, layout), baseline)]
            writer.writerow(row)
            f.flush()
            print("PASS", *row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--layout", choices=["row", "mn"], default="row")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--output", default="accuracy.csv")
    opts = parser.parse_args()
    torch.npu.set_device(opts.device)
    torch.set_num_threads(4)
    grid = [(512 << i, 512 << j, fp4) for i in range(5) for j in range(9) for fp4 in (True, False)]
    smoke = [(135, 19968, fp4) for fp4 in (True, False)]
    run(grid if opts.grid else smoke, opts.output, opts.layout)
