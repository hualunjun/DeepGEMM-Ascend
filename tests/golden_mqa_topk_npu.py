"""Unfused NPU golden for local MXFP4 MQA Top512 and candidate blocks."""
import torch
import torch_npu  # noqa: F401
import deep_gemm as dg

import golden_mqa_topk_cpu as cpu


def device_inputs(case):
    def pack(name):
        sf = case[name + '_sf'].reshape(-1, 2)
        return case[name].npu(), sf.T.contiguous().npu().T

    return (pack('q'), pack('kv'), case['weights'].npu(), case['starts'].npu(),
            case['ends'].npu(), case['max_seqlen_k'])


def plain_topk(row, valid, cols):
    """Use the physical column order at the cutoff, including ties across pages."""
    raw = row.contiguous().view(torch.int16).int()
    rank = torch.where(raw < 0, -32769 - raw, raw).float()
    rank.masked_fill_(~valid, -65536.)
    pivot = rank.topk(cpu.TOPK, dim=1).values[:, -1:]
    better, equal = rank > pivot, rank == pivot
    quota = cpu.TOPK - better.float().sum(1, keepdim=True)
    keep = valid & (better | (equal & (equal.float().cumsum(1) <= quota)))
    sentinel = row.size(1)
    positions = torch.where(keep, cols, sentinel).float()
    ids = positions.topk(cpu.TOPK, dim=1, largest=False).values.int()
    return ids.masked_fill_(ids == sentinel, cpu.PAD)


def select(scores, lengths, k, pad):
    """Use the independent Ascend BF16 selector for both dual outputs."""
    import deep_select

    return deep_select.topk(scores, k, end=lengths, sorted=False, sorted_index=True,
                            indices_type=torch.int32, idx_oob_fill_value=pad, return_value=False)[1]


def device_topk(logits, lengths, size, width):
    """Mask the invalid suffix before reducing blocks. Keep aligned DeepSelect rows."""
    bound = logits.size(1)
    stride = (bound + 511) // 512 * 512
    cols = torch.arange(stride, dtype=torch.int32, device=logits.device)[None, :]
    valid = cols < lengths[:, None]
    row = torch.nn.functional.pad(logits, (0, stride - bound), value=-torch.inf)
    row = row.masked_fill(~valid, -torch.inf)
    plain = plain_topk(row, valid, cols)
    tokens = select(row, lengths, cpu.TOPK, cpu.PAD)
    count = (lengths + size - 1) // size
    blocks = row.reshape(len(row), -1, size).amax(2).clamp_max(torch.finfo(row.dtype).max)
    last = (count - 1).clamp_min(0).long()[:, None]
    blocks.scatter_(1, last, torch.inf)
    blocks = torch.nn.functional.pad(blocks, (0, -blocks.size(1) % 512), value=-torch.inf)
    return plain, tokens, select(blocks, count, width, -1)


def npu_golden(inputs, size, width):
    """No fused TopK calls. Bound temporary storage by processing at most 32 rows."""
    logits = dg.fp8_fp4_mqa_logits(*inputs)
    lengths = inputs[4] - inputs[3]
    chunks = []
    for i in range(0, len(logits), 32):
        sl = slice(i, i + 32)
        chunks.append(device_topk(logits[sl], lengths[sl], size, width))
    return logits, tuple(torch.cat(parts) for parts in zip(*chunks))


def fused_outputs(inputs, size, width):
    """Both operators under test, deliberately outside the reference calculation."""
    blocks = torch.full((len(inputs[2]), width), -7, device=inputs[2].device, dtype=torch.int32)
    op = dg.fp8_fp4_mqa_logits_topk
    plain = op(*inputs, cpu.TOPK, return_global_indices=False)
    tokens = op(*inputs, cpu.TOPK, candidate_blocks=blocks, candidate_block_size=size,
                return_global_indices=False)
    return plain, tokens, blocks


def compare(actual, expected, label):
    for name, got, want in zip(('token_only', 'tokens', 'blocks'), actual, expected, strict=True):
        torch.testing.assert_close(got.cpu(), want.cpu(), rtol=0, atol=0,
                                   msg=lambda text: f'{label} {name}\n{text}')


def check_logits(case, logits):
    """Compare valid scores and derive exact expected IDs from the same BF16 bits."""
    error = norm = 0.
    rows = []
    for i, scores in enumerate(cpu.score_rows(case)):
        row = logits[i, :scores.numel()]
        assert row.dtype == torch.bfloat16 and torch.isfinite(row).all()
        error += (scores - row.float()).square().sum().item()
        norm += (scores.square() + row.float().square()).sum().item()
        rows.append(cpu.reference_row(row, case['width'], case['block_size']))
    diff = error / norm if norm else 0.
    assert diff < 5e-4, diff
    return diff, tuple(torch.stack(col) for col in zip(*rows))


def main(argv=None, *, cpu_select=False):
    args = cpu.arguments('npu', argv)
    case = cpu.make_case(args)
    inputs = device_inputs(case)
    if cpu_select:
        logits = dg.fp8_fp4_mqa_logits(*inputs)
        diff, expected = check_logits(case, logits.cpu())
    else:
        logits, expected = npu_golden(inputs, args.size, args.width)
        diff, independent = check_logits(case, logits.cpu())
        compare(expected, independent, 'unfused NPU vs CPU selection')
    if not args.reference_only:
        actual = fused_outputs(inputs, args.size, args.width)
        compare(actual, expected, 'fused vs golden')
    cpu.save(args, case, 'npu', *(x.cpu() for x in expected))
    print(f'PASS npu {args.s1}x{args.s2} block={args.size} width={args.width} diff={diff:.3g} '
          f'selector={"cpu" if cpu_select else "npu"} fused={not args.reference_only}')


if __name__ == '__main__':
    main()
