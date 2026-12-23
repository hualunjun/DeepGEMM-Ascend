"""Unfused NPU golden for local MXFP4 MQA Top512 and candidate blocks."""
import torch
import torch_npu  # noqa: F401
import deep_gemm as dg

import golden_mqa_topk_cpu as cpu
from golden_mqa_topk_npu_basic import outputs


def device_inputs(case):
    def pack(name):
        sf = case[name + '_sf'].reshape(-1, 2)
        return case[name].npu(), sf.T.contiguous().npu().T

    return (pack('q'), pack('kv'), case['weights'].npu(), case['starts'].npu(),
            case['ends'].npu(), case['max_seqlen_k'])


def device_topk(logits, lengths, size, width):
    """Remove undefined suffixes before sharing the stable QBMM selector."""
    cols = torch.arange(logits.size(1), dtype=torch.int32, device=logits.device)[None, :]
    scores = logits.masked_fill(cols >= lengths.reshape(-1, 1), -torch.inf)
    return outputs(scores, lengths, size, width)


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
