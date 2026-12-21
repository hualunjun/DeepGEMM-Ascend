"""Dense MXFP4 MQA golden using QBMM and basic NPU tensor operations."""
import torch

import golden_mqa_topk_cpu as cpu


def mx_inputs(data, scales):
    x = data.reshape(-1, 64).view(torch.uint8).npu()
    sf = scales.contiguous().view(torch.uint8).reshape(-1, 2, 2).npu()
    return x, sf


def qbmm_scores(q, sq, k, sk, weights):
    """One shared K matrix. Round each head's multiply-add once to BF16."""
    import torch_npu

    dots = torch_npu.npu_quant_matmul(
        q, k.T, sk.transpose(0, 1), pertoken_scale=sq,
        x1_dtype=torch_npu.float4_e2m1fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2,
        scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32], output_dtype=torch.bfloat16,
    )
    positive = dots.relu().reshape(len(weights), 32, -1)
    scores = torch.zeros_like(positive[:, 0])
    for h in range(32):
        scores = torch.addcmul(scores, positive[:, h], weights[:, h, None])
    return scores


def page_ranks(bits, lengths, cols, k):
    """Give each local column an integer priority in the BF16 selector's visit order."""
    page = cpu.PAGE
    warm = 2 if k <= 512 else 3 if k <= 1024 else 4
    if bits.size(1) <= warm * page:
        return cols
    pages = (bits.size(1) + page - 1) // page
    d = ((lengths + page - 1) // page - 2).clamp_min(1)
    lo = (bits[:, :1] & 65535) ^ (lengths & 65535)
    hi = (bits[:, 1:2] & 65535) ^ (lengths // 65536)
    slot = torch.arange(pages, dtype=torch.int32, device=bits.device)[None, :].expand(len(bits), -1)
    # Keep unused slots fixed so scatter has exactly one writer per page.
    physical = (((hi - lo - slot * 65537) % d) * 65521 + hi) % d
    physical = torch.where(slot < d, physical, slot)
    inverse = torch.empty_like(slot).scatter_(1, physical.long(), slot)
    visit = inverse.gather(1, (cols // page).long().expand(len(bits), -1))
    visit = visit + (visit >= warm - 1).int()
    tail = ((lengths - page + 127) // 128) * 128
    order = visit * page + cols % page
    order = torch.where(cols >= tail, (warm - 1) * page + cols - tail, order)
    return torch.where(lengths > warm * page, order, cols)


def select(scores, lengths, k, pad, *, page_ties):
    """Resolve cutoff ties explicitly, then sort the selected local positions."""
    n = max(scores.size(1), k)
    span = ((n + cpu.PAGE - 1) // cpu.PAGE) * cpu.PAGE
    cols = torch.arange(n, dtype=torch.int32, device=scores.device)[None, :]
    valid = cols < lengths
    padded = torch.nn.functional.pad(scores, (0, n - scores.size(1)), value=-torch.inf)
    bits = padded.contiguous().view(torch.int16).int()
    rank = torch.where(bits < 0, -32769 - bits, bits).float()
    rank.masked_fill_(~valid, -65536.)
    pivot = rank.topk(k, dim=1).values[:, -1:]
    tie = page_ranks(bits, lengths, cols, k) if page_ties else cols
    # Strict winners precede cutoff ties. Losers and padding come last.
    priority = torch.where(rank > pivot, cols, span + tie)
    priority.masked_fill_(~valid | (rank < pivot), 2 * span)
    cutoff = priority.float().topk(k, dim=1, largest=False).values[:, -1:]
    keep = (priority <= cutoff) & (priority < 2 * span)
    positions = torch.where(keep, cols, span).float()
    ids = positions.topk(k, dim=1, largest=False).values.int()
    return ids.masked_fill_(ids == span, pad)


def outputs(scores, lengths, size, width):
    plain = select(scores, lengths, cpu.TOPK, cpu.PAD, page_ties=False)
    tokens = select(scores, lengths, cpu.TOPK, cpu.PAD, page_ties=True)
    padded = torch.nn.functional.pad(scores, (0, -scores.size(1) % size), value=-torch.inf)
    maxima = padded.reshape(len(scores), -1, size).amax(2).clamp_max(torch.finfo(scores.dtype).max)
    count = (lengths + size - 1) // size
    block_ids = torch.arange(maxima.size(1), dtype=torch.int32, device=scores.device)[None, :]
    maxima = torch.where(block_ids == count - 1, torch.inf, maxima)
    blocks = select(maxima, count, width, -1, page_ties=True)
    return plain, tokens, blocks


def npu_basic_golden(case):
    """Only inputs and metadata originate on the host. All scoring and selection run on NPU."""
    import torch_npu  # noqa: F401

    starts, ends = case['starts'], case['ends']
    bound = case['max_seqlen_k']
    packed = len(case['kv'])
    if not packed or (starts < 0).any() or (ends > packed).any() or (ends < starts).any() or (ends - starts > bound).any():
        raise ValueError('invalid packed KV range')
    base = min(int(starts.min()), packed - 1)
    stop = max(base + 1, int(ends.max()))
    q, sq = mx_inputs(case['q'], case['q_sf'])
    k, sk = mx_inputs(case['kv'][base:stop], case['kv_sf'][base:stop])
    weights = case['weights'].npu()
    begin = starts.npu()[:, None]
    lens = ends.npu()[:, None] - begin
    cols = torch.arange(bound, dtype=torch.int32, device=q.device)[None, :]
    logits = torch.empty((len(weights), bound), dtype=torch.bfloat16, device=q.device)
    chunks = []
    for i in range(0, len(weights), 32):
        sl = slice(i, i + 32)
        heads = slice(i * 32, (i + 32) * 32)
        # Packed FP4 QBMM needs a zero-offset Q buffer on CANN 9.2.1.
        raw = qbmm_scores(q[heads].clone(), sq[heads], k, sk, weights[sl])
        physical = begin[sl] - base + cols
        indices = torch.where(cols < lens[sl], physical, 0).long()
        scores = raw.gather(1, indices).masked_fill_(cols >= lens[sl], -torch.inf)
        logits[sl] = scores
        chunks.append(outputs(scores, lens[sl], case['block_size'], case['width']))
    return logits, tuple(torch.cat(parts) for parts in zip(*chunks))


def verify(case, logits, expected):
    """Import the operators under test only after computing the independent golden."""
    import golden_mqa_topk_npu as baseline

    inputs = baseline.device_inputs(case)
    reference = baseline.dg.fp8_fp4_mqa_logits(*inputs)
    cols = torch.arange(logits.size(1), device=logits.device, dtype=torch.int32)[None, :]
    lengths = (inputs[4] - inputs[3])[:, None]
    for i in range(0, len(logits), 32):
        sl = slice(i, i + 32)
        target = reference[sl].masked_fill(cols >= lengths[sl], -torch.inf)
        torch.testing.assert_close(logits[sl].view(torch.int16), target.view(torch.int16), rtol=0, atol=0)
    actual = baseline.fused_outputs(inputs, case['block_size'], case['width'])
    baseline.compare(actual, expected, 'fused vs basic NPU')


def main(argv=None):
    args = cpu.arguments('npu', argv)
    case = cpu.make_case(args)
    logits, expected = npu_basic_golden(case)
    if not args.reference_only:
        verify(case, logits, expected)
    cpu.save(args, case, 'npu_basic', *(x.cpu() for x in expected))
    print(f'PASS npu_basic {args.s1}x{args.s2} block={args.size} width={args.width} '
          f'fused={not args.reference_only}')


if __name__ == '__main__':
    main()
