"""Global-index regression using the supplied 01-MQA-TopK npu_golden.py.

Place the archive's tools/dense_mqa_topk on PYTHONPATH. The reference uses
unfused NPU logits and DeepSelect, never the fused implementation.
"""
import json

import torch
import deep_gemm as dg
from npu_golden import inputs, npu_golden, check_selection, TOKEN_PAD


def check(rows, bound, layout, flat=False, offset=70003):
    q, kv, weights, _, _, _ = inputs(rows, bound + offset, True, layout, flat=flat)
    starts = torch.tensor(([0, offset, offset, offset, 1, 511, offset] *
                           ((rows + 6) // 7))[:rows], dtype=torch.int32, device='npu')
    lengths = torch.tensor(([bound, bound, 0, 1, 511, 512, 513] *
                            ((rows + 6) // 7))[:rows], dtype=torch.int32, device='npu')
    lengths.clamp_(max=bound)
    if offset == 0:
        starts.zero_()
    args = q, kv, weights, starts, starts + lengths, bound
    for block in (8, 16):
        ref = npu_golden(*args, topk=512, candidate_topk=2048, block_size=block)
        for dual in (False, True):
            if not dual and block == 16:
                continue
            blocks = torch.empty_like(ref.blocks) if dual else None
            ids = dg.fp8_fp4_mqa_logits_topk(*args, 512, blocks, block if dual else 0,
                                            return_global_indices=True)
            valid = torch.arange(512, device='npu')[None] < lengths[:, None]
            assert (ids[~valid] == -1).all()
            assert (((ids >= starts[:, None]) & (ids < (starts + lengths)[:, None])) | ~valid).all()
            local = torch.where(valid, ids - starts[:, None], TOKEN_PAD)
            token_stats = check_selection(local, ref.tokens, ref.scores, ref.lengths, TOKEN_PAD)
            block_stats = None
            if dual:
                block_stats = check_selection(blocks, ref.blocks, ref.block_scores,
                                              ref.block_counts, -1, True)
            # Report baseline index-set differences separately from score accuracy.
            baseline_blocks = torch.empty_like(ref.blocks) if dual else None
            baseline = dg.fp8_fp4_mqa_logits_topk(*args, 512, baseline_blocks, block if dual else 0)
            # Writeback-only contract: preserve this kernel's own selection;
            # DeepSelect tied indices may still differ (scores must match).
            expected = torch.where(baseline == TOKEN_PAD, -1, baseline + starts[:, None])
            assert torch.equal(ids, expected), 'global mode changed local selection'
            if dual:
                assert torch.equal(blocks, baseline_blocks), 'candidate blocks changed'
            old_stats = check_selection(local, baseline, ref.scores, ref.lengths, TOKEN_PAD)
            old_block_stats = None
            if dual:
                old_block_stats = check_selection(blocks, baseline_blocks, ref.block_scores,
                                                  ref.block_counts, -1, True)
            print('GLOBAL_PASS', json.dumps(dict(rows=rows, bound=bound, layout=layout,
                  flat=flat, dual=dual, block=block, golden_token_stats=token_stats,
                  golden_block_stats=block_stats, relative_token_stats=old_stats,
                  relative_block_stats=old_block_stats)), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    assert dg._C.mqa_topk_global_indices_max_seqlen_k == 131088
    assert dg._C.mqa_topk_global_indices_preserves_selection
    for layout in ('row', 'mn'):
        for bound in (65536, 65544, 131072, 131073, 131088):
            check(7, bound, layout)
        check(7, 131088, layout, flat=True)
    for rows in (135, 268, 269):
        check(rows, 131088, 'row')
    for bound in (512, 8192, 16384):
        check(4 * dg.get_num_sms(), bound, 'row', flat=True, offset=0)
