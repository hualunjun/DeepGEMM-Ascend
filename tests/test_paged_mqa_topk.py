"""Exercise FP4 paged TopK against the unfused BF16 logits on Ascend."""
import torch

import deep_gemm
from bench_paged_mqa_logits_topk import check_result, make_case


def check_decode(contexts, request_tokens, *, shared_pages=0, ties=False, ks=(512,)):
    args, lengths = make_case(len(contexts), max(contexts), page=64,
                              request_tokens=request_tokens, contexts=contexts)
    if shared_pages:
        table = args[4]
        table[:, :shared_pages] = table[:1, :shared_pages].clone()
    if ties:
        args[2].zero_()
    logits = deep_gemm.fp8_fp4_paged_mqa_logits(*args)
    for k in ks:
        result = deep_gemm.fp8_fp4_paged_mqa_logits_topk(*args, topk=k)
        indices = check_result(result, logits, lengths, k)
        # make_case also zeros the last row's weights for ragged contexts.
        for row in (range(len(contexts)) if ties else [-1]):
            count = min(k, contexts[row])
            assert torch.equal(indices[row, :count], torch.arange(count, dtype=torch.int32))


def test_streaming_paged_topk():
    # The two unaligned K values exercise the existing general dispatch.
    check_decode([0, 1, 511, 512, 513, 4099], 1, ks=(511, 512, 513))
    check_decode([1, 511, 512, 513, 8191, 8192] * 16, 6)
    # Long split-KV, including half tiles and a short final request.
    check_decode([0, 511, 512, 513, 8193, 32771] * 8, 6)
    check_decode([1, 513, 8193, 16385, 32768, 65536, 65537] * 6 + [65537] * 6, 7, ties=True)
    # Whole-row scheduling. Shared pages rotate the split scan across cores.
    check_decode([32769] * 96, 1)
    check_decode([32767, 32768, 32769, 32770, 32771, 32772] * 16, 6, shared_pages=511)
    check_decode([8193] * 96, 1, shared_pages=128, ties=True)


if __name__ == '__main__':
    test_streaming_paged_topk()
