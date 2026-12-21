"""PyTorch CPU golden for local MXFP4 MQA Top512 with optional block output."""
import argparse
from pathlib import Path

import torch

PAD = torch.iinfo(torch.int32).max
TOPK = 512
PAGE = 2048


def pack(x):
    """Encode groups of 32 values as signed E2M1 with shared E8M0 scales."""
    groups = x.float().reshape(*x.shape[:-1], -1, 32)
    exp = (groups.abs().amax(-1).clamp_min(1e-4) / 6).log2().ceil()
    scaled = groups / exp.exp2().unsqueeze(-1)
    bins = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    mag = torch.bucketize(scaled.abs(), bins)
    sign = (scaled < 0) & (mag != 0)
    codes = (mag | (sign.long() << 3)).byte().reshape_as(x)
    data = codes[..., ::2] | (codes[..., 1::2] << 4)
    sf = (exp + 127).short()
    return data.view(torch.int8), sf[..., ::2] | (sf[..., 1::2] << 8)


def unpack(data, sf):
    """Decode the actual bytes handed to the device, including signed int16 scales."""
    raw = data.byte()
    codes = torch.stack((raw & 15, raw >> 4), -1).flatten(-2).long()
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    values = levels[codes & 7] * (1 - 2 * (codes >> 3))
    exps = torch.stack((sf & 255, (sf >> 8) & 255), -1).flatten(-2)
    scales = (exps.float() - 127).exp2().repeat_interleave(32, dim=-1)
    return values * scales.reshape_as(values)


def make_case(args):
    rng = torch.Generator().manual_seed(args.seed)
    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.bfloat16)

    q, q_sf = pack(rand(args.s1, 32, 128))
    weights = rand(args.s1, 32)
    kv, kv_sf = pack(rand(args.start + args.s2, 128))
    if args.ties:
        weights.zero_()
    lengths = (torch.arange(args.s1, dtype=torch.int32) + args.s2 - args.s1).clamp_min(0)
    lengths[-1] = args.s2
    starts = torch.full_like(lengths, args.start)
    return dict(q=q, q_sf=q_sf, kv=kv, kv_sf=kv_sf, weights=weights, starts=starts,
                ends=starts + lengths, max_seqlen_k=args.s2, block_size=args.size, width=args.width)


def score_rows(case):
    """Yield only valid FP32 scores, with column zero at each row's KV start."""
    q = unpack(case['q'], case['q_sf'])
    k = unpack(case['kv'], case['kv_sf'])
    for i, (start, end) in enumerate(zip(case['starts'].tolist(), case['ends'].tolist(), strict=True)):
        if not 0 <= start <= end <= len(k) or end - start > case['max_seqlen_k']:
            raise ValueError(f'invalid KV range at row {i}')
        dots = q[i] @ k[start:end].T
        yield (dots.relu() * case['weights'][i, :, None].float()).sum(0)


def visit_order(bits, k):
    """Reproduce DeepSelect's BF16 page order using integer arithmetic."""
    n = bits.numel()
    order = torch.arange(n)
    warmup = 2 if k <= 512 else 3 if k <= 1024 else 4
    if n <= PAGE * warmup:
        return order
    seed = (int(bits[0]) | (int(bits[1]) << 16)) ^ n
    a, b = seed & 65535, seed >> 16
    d = (n + PAGE - 1) // PAGE - 2
    pages = [((b - a - i * 65537) * 65521 + b) % d for i in range(d)]
    tail = (n - PAGE + 127) // 128 * 128
    parts = [order[p * PAGE:(p + 1) * PAGE] for p in pages]
    parts.insert(warmup - 1, order[tail:])
    parts.append(order[d * PAGE:tail])
    return torch.cat(parts)


def select(scores, k, pad, *, paged_ties=True):
    """Rank BF16 bit keys stably. Return ascending local indices, then padding."""
    n = scores.numel()
    out = torch.full((k,), pad, dtype=torch.int32)
    if n <= k:
        out[:n] = torch.arange(n)
        return out
    bits = scores.contiguous().view(torch.int16).int() & 65535
    keys = torch.where(bits >= 32768, bits, bits ^ 32767)
    order = visit_order(bits, k) if paged_ties else torch.arange(n)
    winners = keys[order].argsort(stable=True)[:k]
    return order[winners].sort().values.int()


def reference_row(scores, width, size):
    """Return ordinary tokens, dual-output tokens and candidate block IDs."""
    plain = select(scores, TOPK, PAD, paged_ties=False)
    tokens = select(scores, TOPK, PAD)
    blocks = scores.new_empty((scores.numel() + size - 1) // size)
    if blocks.numel():
        end = (blocks.numel() - 1) * size
        if end:
            maxima = scores[:end].reshape(-1, size).amax(1)
            blocks[:-1] = maxima.clamp_max(torch.finfo(scores.dtype).max)
        blocks[-1] = torch.inf
    return plain, tokens, select(blocks, width, -1)


def check_scores(ids, scores, pad):
    """Check the selected score multiset independently of the tie policy."""
    count = min(ids.numel(), scores.numel())
    valid = ids[:count].long()
    assert ids.dtype == torch.int32 and (ids[count:] == pad).all()
    assert ((valid >= 0) & (valid < scores.numel())).all()
    assert (valid[1:] > valid[:-1]).all()
    got = scores[valid].float().sort(descending=True).values
    torch.testing.assert_close(got, scores.float().topk(count).values, atol=0, rtol=0)


def cpu_golden(case):
    rows = []
    size = case['block_size']
    for scores in score_rows(case):
        row = scores.bfloat16()
        assert torch.isfinite(row).all()
        plain, tokens, blocks = reference_row(row, case['width'], size)
        check_scores(plain, row, PAD)
        check_scores(tokens, row, PAD)
        padded = torch.nn.functional.pad(row.float(), (0, -row.numel() % size), value=-torch.inf)
        maxima = padded.reshape(-1, size).amax(1)
        if maxima.numel():
            maxima[-1] = torch.inf
        check_scores(blocks, maxima, -1)
        rows.append((plain, tokens, blocks))
    return tuple(torch.stack(col) for col in zip(*rows))


def arguments(device, argv=None):
    parser = argparse.ArgumentParser(description=f'MXFP4 MQA Top512 {device} golden')
    parser.add_argument('--s1', type=int, default=17)
    parser.add_argument('--s2', type=int, default=8192)
    parser.add_argument('--size', type=int, choices=[8, 16], default=8)
    parser.add_argument('--width', type=int, default=2048)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--seed', type=int, default=47)
    parser.add_argument('--ties', action='store_true', help='set all head weights to zero')
    parser.add_argument('--save', type=Path)
    if device == 'npu':
        parser.add_argument('--reference-only', action='store_true', help='skip the fused operators')
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error('run without -O so that all checks are enabled')
    if min(args.s1, args.s2) < 1 or not 8 <= args.width <= 4096 or args.width % 8:
        parser.error('positive S1/S2 and a width divisible by 8 in [8, 4096] are required')
    if args.start < 0 or args.start + args.s2 > PAD or args.s2 > 32768 * args.size:
        parser.error('invalid packed KV bounds or too many candidate blocks')
    return args


def save(args, case, source, plain, tokens, blocks):
    if args.save:
        torch.save(dict(**case, start=args.start, source=source, token_only=plain,
                        tokens=tokens, blocks=blocks), args.save)


def main(argv=None):
    args = arguments('cpu', argv)
    case = make_case(args)
    save(args, case, 'cpu', *cpu_golden(case))
    print(f'PASS cpu {args.s1}x{args.s2} block={args.size} width={args.width}')


if __name__ == '__main__':
    main()
