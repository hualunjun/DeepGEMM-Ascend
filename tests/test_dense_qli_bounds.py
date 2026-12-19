"""Device regression for dense MXFP4 Top512 and sequence-local candidate blocks."""
import torch
import torch_npu  # noqa: F401
import deep_gemm as dg


def _check_top(ids, scores, width, pad):
    count = min(scores.numel(), width)
    assert ids.shape == (width,)
    assert (ids[count:] == pad).all()
    if count == 0:
        return
    keep = ids[:count].long()
    assert 0 <= keep[0] and keep[-1] < scores.numel()
    assert (keep[1:] > keep[:-1]).all()
    assert torch.equal(scores[keep].sort().values, scores.topk(count).values.flip(0))


def _case(bound, block, rows, contiguous, global_ids=False):
    torch.manual_seed(207 + block)
    # Force spans with large offsets, a short tail, ties, empty rows and a ragged final block.
    starts = torch.tensor([0, 70003, 70003, 0, 0, 70003, 0] * ((rows + 6) // 7), dtype=torch.int32)[:rows]
    if bound <= 16384:
        starts.zero_()
    lens = torch.tensor([bound, bound, 0, 1, 511, bound - 1, 513] * ((rows + 6) // 7), dtype=torch.int32)[:rows]
    ends = starts + lens
    packed = (int(ends.max()) + 15) // 16 * 16

    def inputs(shape):
        data = torch.randint(-128, 128, (*shape, 64), dtype=torch.int8).npu()
        # Nonconstant scales distinguish the two possible memory layouts.
        sf = torch.randint(124, 129, (*shape, 4), dtype=torch.uint8).view(torch.int16).reshape(-1, 2)
        return data, sf.npu() if contiguous else sf.T.contiguous().npu().T

    w = torch.randn((rows, 32), dtype=torch.bfloat16)
    w[0].zero_()
    args = (inputs((rows, 32)), inputs((packed,)), w.npu(), starts.npu(), ends.npu(), bound)
    scores = dg.fp8_fp4_mqa_logits(*args).cpu().float()
    kwargs = {}
    if block:
        blocks = torch.full((rows, 2048), -7, device='npu', dtype=torch.int32)
        kwargs.update(candidate_blocks=blocks, candidate_block_size=block)
    ids = dg.fp8_fp4_mqa_logits_topk(*args, topk=512, return_global_indices=global_ids, **kwargs).cpu()
    if block:
        blocks = blocks.cpu()
    for i, length in enumerate(lens.tolist()):
        row = scores[i, :length]
        local = ids[i].clone()
        if global_ids:
            local[:min(length, 512)] -= starts[i]
        _check_top(local, row, 512, -1 if global_ids else torch.iinfo(torch.int32).max)
        if block:
            count = (length + block - 1) // block
            padded = torch.full((count * block,), -torch.inf)
            padded[:length] = row
            maxima = padded.view(count, block).amax(1)
            if count:
                maxima[-1] = torch.inf
            _check_top(blocks[i], maxima, 2048, -1)
    print("PASS", bound, block, rows, contiguous, global_ids, flush=True)


def test_relative_dense_bounds():
    for case in [(131088, 8, 135, True), (131088, 16, 13, False), (131073, 8, 17, True),
                 (131089, 8, 7, True), (131072, 8, 7, True), (65536, 8, 7, True),
                 (16384, 8, 7, False), (8192, 8, 7, True), (65544, 0, 135, True)]:
        _case(*case)


def test_global_dense_bounds():
    assert dg._C.mqa_topk_global_max_seqlen_k == 131088
    for case in [(131088, 8, 135, True), (131088, 16, 13, False), (65544, 0, 135, True),
                 (65536, 0, 7, False), (131088, 0, 7, True)]:
        _case(*case, global_ids=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_relative_dense_bounds()
    test_global_dense_bounds()
