"""Build an unfused Dense MQA + TopK NPU Golden and compare both fused outputs.

Run directly for two smoke cases, or pass --grid for 45 shapes in FP4 and FP8.
Only npu_golden() and its helpers compute the reference. They never call the fused API.
"""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

import deep_gemm
import deep_select

TOKEN_PAD = torch.iinfo(torch.int32).max


@dataclass
class Golden:
    tokens: torch.Tensor
    blocks: torch.Tensor | None
    scores: torch.Tensor
    lengths: torch.Tensor
    block_scores: torch.Tensor | None
    block_counts: torch.Tensor | None


def _packed(pair):
    """Translate E8M0 to the original logits ABI without changing any exponent bits."""
    x, sf = pair
    if sf.dtype == torch.int16:
        return x, sf
    if sf.dtype != torch.float8_e8m0fnu:
        raise TypeError("Expected E8M0 or packed int16 MX scales")
    rows = x.shape[0] * (x.shape[1] if x.ndim == 3 else 1)
    dim = x.shape[-1] * (2 if x.dtype == torch.int8 else 1)
    if sf.shape == (rows, dim // 64, 2):
        return x, sf.view(torch.int16).squeeze(-1)
    if sf.shape not in ((rows, dim // 32), (*x.shape[:-1], dim // 32)):
        raise ValueError("Expected one E8M0 exponent per 32 channels")
    return x, sf.view(torch.int16)


def _select(scores, k, ends, pad):
    # Narrow inputs still need k output slots. The per-row bound excludes padding.
    # DeepSelect requires a 32-byte row stride, including odd candidate counts.
    if scores.shape[1] < k or scores.stride(0) * scores.element_size() % 32:
        width = (max(scores.shape[1], k) + 15) // 16 * 16
        scores = F.pad(scores, (0, width - scores.shape[1]), value=-torch.inf)
    return deep_select.topk(
        scores, k, sorted=False, sorted_index=True, end=ends, indices_type=torch.int32,
        idx_oob_fill_value=pad, return_value=False,
    )[1]


@torch.no_grad()
def npu_golden(q, kv, weights, ks, ke, max_seqlen_k, topk=512,
               candidate_topk=0, block_size=8):
    """Use original logits + DeepSelect. Outputs index [ks,ke) from zero for each row."""
    if not 0 < topk <= 4096 or not 0 <= candidate_topk <= 4096:
        raise ValueError("Bad TopK width")
    if candidate_topk and (block_size not in (8, 16) or candidate_topk % 8):
        raise ValueError("Use block size 8/16 and a multiple of 8 candidate slots")
    lengths = ke - ks
    if (ks < 0).any().item() or (ke > kv[0].shape[0]).any().item() or (
        (lengths < 0) | (lengths > max_seqlen_k)
    ).any().item():
        raise ValueError("Invalid per-row bounds")
    scores = deep_gemm.fp8_fp4_mqa_logits(_packed(q), _packed(kv), weights, ks, ke, max_seqlen_k)
    tokens = _select(scores, topk, lengths, TOKEN_PAD)
    if not candidate_topk:
        return Golden(tokens, None, scores, lengths, None, None)

    # Max over every valid position in each block, independent of token TopK.
    # The unused logits tail is unspecified. Mask it before reducing partial blocks.
    count = (lengths + block_size - 1) // block_size
    width = (max_seqlen_k + block_size - 1) // block_size
    maxima = scores.new_empty((len(scores), width))
    pos = torch.arange(max_seqlen_k, device=scores.device, dtype=torch.int32)[None, :]
    for start in range(0, len(scores), 256):
        sl = slice(start, start + 256)
        part = scores[sl].masked_fill(pos >= lengths[sl, None], -torch.inf)
        if max_seqlen_k % block_size:
            part = F.pad(part, (0, width * block_size - max_seqlen_k), value=-torch.inf)
        maxima[sl] = part.reshape(len(part), width, block_size).amax(-1)

    # Enforce inclusion of the last nonempty block. Zero-length rows have end=0.
    # Keep the unmodified maxima for comparing the actual selected score multisets.
    ranked = maxima.clamp_max(torch.finfo(torch.bfloat16).max)
    ranked.scatter_(1, (count - 1).clamp_min(0).long()[:, None], torch.inf)
    blocks = _select(ranked, candidate_topk, count, -1)
    return Golden(tokens, blocks, scores, lengths, maxima, count)


def check_selection(actual, expected, scores, count, pad, last_required=False):
    """Check range, uniqueness, ordering, padding and exact BF16 values including ties."""
    if not __debug__:
        raise RuntimeError("Precision checks require Python assertions. Run without -O.")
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


@torch.no_grad()
def compare(args):
    """Run the unfused path once and verify both fused modes against that reference."""
    ref = npu_golden(*args, topk=512, candidate_topk=2048, block_size=8)

    # Fused token-only path.
    single = deep_gemm.fp8_fp4_mqa_logits_topk(*args, 512)
    tokens = check_selection(single, ref.tokens, ref.scores, ref.lengths, TOKEN_PAD)

    # Fused token + candidate-block path, using exactly the same input tensors.
    blocks = torch.empty_like(ref.blocks)
    dual = deep_gemm.fp8_fp4_mqa_logits_topk(*args, 512, blocks, 8)
    dual_tokens = check_selection(dual, ref.tokens, ref.scores, ref.lengths, TOKEN_PAD)
    candidates = check_selection(blocks, ref.blocks, ref.block_scores, ref.block_counts, -1, True)
    if not torch.equal(single.cpu(), dual.cpu()):
        print("Tied token IDs differ between fused modes. Dual vs Golden", dual_tokens)
    return [*tokens, *candidates]


def _quantize(x, fp4):
    """Prepare reproducible MX inputs on CPU. Each group of 32 shares an E8M0 scale."""
    groups = x.float().reshape(*x.shape[:-1], -1, 32)
    ratio = groups.abs().amax(-1).clamp_min(1e-4) / (6.0 if fp4 else 448.0)
    bits = ratio.view(torch.int32)
    exponent = (((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()).clamp(1, 254)
    scale = (exponent << 23).view(torch.float32)
    scaled = (groups / scale[..., None]).reshape_as(x)
    if fp4:
        # E2M1 magnitude, sign, then pack two consecutive values low nibble first.
        magnitude = scaled.abs()
        code = torch.zeros_like(scaled, dtype=torch.uint8)
        for boundary in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
            code += (magnitude > boundary).to(torch.uint8)
        code |= ((scaled < 0) & (code != 0)).to(torch.uint8) << 3
        data = (code[..., ::2] | (code[..., 1::2] << 4)).contiguous().view(torch.int8)
    else:
        data = scaled.to(torch.float8_e4m3fn)
    # Keep exponent pairs together even when transposing the scale layout.
    return data, exponent.to(torch.uint8).contiguous().view(torch.int16)


def inputs(m, n, fp4, layout="row", *, flat=False):
    torch.random.default_generator.manual_seed(13 * m + n)

    def quant(shape):
        data, sf = _quantize(torch.randn(shape, dtype=torch.bfloat16), fp4)
        if layout == "mn":
            sf = sf.reshape(-1, 2).T.contiguous().npu().T.unsqueeze(-1)
        else:
            sf = sf.contiguous().npu()
        return data.npu(), sf.view(torch.float8_e8m0fnu)

    q, kv = quant((m, 32, 128)), quant((n, 128))
    weights = torch.randn((m, 32), dtype=torch.bfloat16).npu()
    if flat:
        weights.zero_()
    # RightDownCausal with explicit first and last visibility bounds.
    ends = (torch.arange(m, dtype=torch.int32) + n - m).clamp_min(0)
    ends[-1] = n
    return q, kv, weights, torch.zeros_like(ends).npu(), ends.npu(), n


def run(cases, output, layout):
    with Path(output).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow((
            "dtype S1 S2 token_ids changed_token_rows different_tokens max_token_diff "
            "block_ids changed_block_rows different_blocks max_block_diff"
        ).split())
        for m, n, fp4 in cases:
            row = ["FP4" if fp4 else "FP8", m, n, *compare(inputs(m, n, fp4, layout))]
            writer.writerow(row)
            f.flush()
            print("PASS", *row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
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
