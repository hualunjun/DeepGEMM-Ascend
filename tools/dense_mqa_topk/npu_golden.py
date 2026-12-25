"""Unfused NPU reference for relative Dense MQA + TopK, with optional block output."""
from dataclasses import dataclass

import deep_gemm
import deep_select
import torch
import torch.nn.functional as F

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
