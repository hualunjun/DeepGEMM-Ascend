"""Dense MXFP4 MQA Top512 reference. CPU by default. See docs/mqa_topk_v2/golden.md."""
import argparse
from pathlib import Path

import torch


PAD = torch.iinfo(torch.int32).max
PAGE = 2048


def mxfp4(x):
    """Quantize on CPU, returning packed E2M1, packed E8M0 and decoded FP32."""
    groups = x.float().reshape(*x.shape[:-1], -1, 32)
    exponent = (groups.abs().amax(-1).clamp_min(1e-4) / 6).log2().ceil()
    scale = exponent.exp2().unsqueeze(-1)
    scaled = groups / scale
    bins = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    mag = torch.bucketize(scaled.abs(), bins)
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    decoded = (scaled.sign() * levels[mag] * scale).reshape_as(x)
    codes = (mag | (((scaled < 0) & (mag != 0)).long() << 3)).byte().reshape_as(x)
    data = codes[..., ::2] | (codes[..., 1::2] << 4)
    sf = (exponent + 127).short()
    return data.view(torch.int8), sf[..., ::2] | (sf[..., 1::2] << 8), decoded


def select(scores, k, pad):
    """Stable full sort in DeepSelect visit order, then ascending local indices."""
    n = scores.numel()
    out = torch.full((k,), pad, dtype=torch.int32)
    if n <= k:
        out[:n] = torch.arange(n)
        return out
    bits = scores.contiguous().view(torch.int16).int() & 65535
    keys = torch.where(bits >= 32768, bits, bits ^ 32767)
    order = torch.arange(n)
    warmup = 2 if k <= 512 else 3 if k <= 1024 else 4
    if n > PAGE * warmup:
        seed = (int(bits[0]) | (int(bits[1]) << 16)) ^ n
        a, b = seed & 65535, seed >> 16
        d = (n + PAGE - 1) // PAGE - 2
        pages = [((b - a - i * 65537) * 65521 + b) % d for i in range(d)]
        tail = (n - PAGE + 127) // 128 * 128
        parts = [order[p * PAGE:(p + 1) * PAGE] for p in pages]
        parts.insert(warmup - 1, order[tail:])
        parts.append(order[d * PAGE:tail])
        order = torch.cat(parts)
    winners = keys[order].argsort(stable=True)[:k]
    return order[winners].sort().values.int()


def golden(scores, width, size):
    """One valid prefix, with no padding in scores."""
    tokens = select(scores, 512, PAD)
    blocks = scores.new_empty((scores.numel() + size - 1) // size)
    if blocks.numel():
        end = (blocks.numel() - 1) * size
        if end:
            blocks[:-1] = scores[:end].view(-1, size).amax(1).clamp_max(torch.finfo(scores.dtype).max)
        blocks[-1] = torch.inf
    return tokens, select(blocks, width, -1)


def check_scores(ids, scores, pad):
    count = min(ids.numel(), scores.numel())
    valid = ids[:count].long()
    assert (ids[count:] == pad).all()
    assert ((valid >= 0) & (valid < scores.numel())).all()
    assert (valid[1:] > valid[:-1]).all()
    torch.testing.assert_close(scores[valid].float().sort(descending=True).values,
                               scores.float().topk(count).values, atol=0, rtol=0)


def on_device(q, kv, weights, lengths, args):
    import torch_npu  # noqa: F401
    import deep_gemm

    def pack(x):
        return x[0].npu(), x[1].reshape(-1, 2).T.contiguous().npu().T

    starts = torch.full_like(lengths, args.start)
    inputs = (pack(q), pack(kv), weights.npu(), starts.npu(), (lengths + starts).npu(), args.s2)
    blocks = torch.full((args.s1, args.width), -7, dtype=torch.int32, device='npu')
    logits = deep_gemm.fp8_fp4_mqa_logits(*inputs)
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(*inputs, 512, return_global_indices=True)
    dual = deep_gemm.fp8_fp4_mqa_logits_topk(*inputs, 512, candidate_blocks=blocks,
                                             candidate_block_size=args.size, return_global_indices=True)
    return logits.cpu(), tokens.cpu(), dual.cpu(), blocks.cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'npu'], default='cpu')
    parser.add_argument('--s1', type=int, default=17)
    parser.add_argument('--s2', type=int, default=8192)
    parser.add_argument('--size', type=int, default=8, choices=[8, 16])
    parser.add_argument('--width', type=int, default=2048)
    parser.add_argument('--start', type=int, default=0, help='offset in the packed KV buffer')
    parser.add_argument('--seed', type=int, default=47)
    parser.add_argument('--ties', action='store_true', help='set all head weights to zero')
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    if min(args.s1, args.s2) < 1 or not 8 <= args.width <= 4096 or args.width % 8:
        parser.error('positive S1/S2 and a multiple of 8 in [8, 4096] for width are required')
    if args.start < 0 or args.start + args.s2 > 2147483647 or args.s2 > 32768 * args.size:
        parser.error('invalid start or sequence length')
    if args.s2 > 131088:
        parser.error('global index mode requires s2 <= 131088')
    if __debug__ is False:
        parser.error('run without -O to enable every check')
    torch.manual_seed(args.seed)
    q = mxfp4(torch.randn(args.s1, 32, 128, dtype=torch.bfloat16))
    w = torch.randn(args.s1, 32, dtype=torch.bfloat16)
    kv = mxfp4(torch.randn(args.start + args.s2, 128, dtype=torch.bfloat16))
    if args.ties:
        w.zero_()
    lengths = (torch.arange(args.s1, dtype=torch.int32) + args.s2 - args.s1).clamp_min(0)
    lengths[-1] = args.s2
    device = on_device(q, kv, w, lengths, args) if args.device == 'npu' else None
    error = norm = 0.
    expected = []
    for i, n in enumerate(lengths.tolist()):
        scores = ((q[2][i] @ kv[2][args.start:args.start+n].T).relu() * w[i, :, None].float()).sum(0)
        row = scores.bfloat16() if device is None else device[0][i, :n]
        assert row.dtype == torch.bfloat16 and torch.isfinite(row).all()
        error += (scores - row.float()).square().sum().item()
        norm += (scores.square() + row.float().square()).sum().item()
        tokens, blocks = golden(row, args.width, args.size)
        check_scores(tokens, row, PAD)
        if n:
            padded = torch.nn.functional.pad(row.float(), (0, -n % args.size), value=-torch.inf)
            maxima = padded.view(-1, args.size).amax(1)
            maxima[-1] = torch.inf
            check_scores(blocks, maxima, -1)
        else:
            assert (blocks == -1).all()
        tokens = torch.where(tokens == PAD, -1, tokens + args.start)
        if device is not None:
            token_ids = device[1][i]
            local = torch.where(token_ids == -1, PAD, token_ids - args.start)
            check_scores(local, row, PAD)
            for name, actual, ref in [('tokens', device[2][i], tokens), ('blocks', device[3][i], blocks)]:
                torch.testing.assert_close(actual, ref, rtol=0, atol=0, msg=f'row {i} {name} mismatch')
        expected.append((tokens, blocks))
    diff = error / norm if norm else 0.
    assert diff < 5e-4, diff
    if args.save:
        tokens, blocks = map(torch.stack, zip(*expected))
        torch.save(dict(q=q[0], q_sf=q[1], kv=kv[0], kv_sf=kv[1], weights=w, start=args.start, ends=args.start + lengths,
                        tokens=tokens, blocks=blocks, block_size=args.size, source=args.device), args.save)
    print(f'PASS {args.device} {args.s1}x{args.s2} block={args.size} width={args.width} diff={diff:.3g}')


if __name__ == '__main__':
    main()
