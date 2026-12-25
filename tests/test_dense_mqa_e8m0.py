"""Dense Scale ABI, including FullQ's per-head and explicit paired views."""
import pytest
import torch

import deep_gemm
from test_mqa_logits_topk import make_case


@pytest.mark.parametrize("fp4", [False, True])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("rows,keys,dim", [(17, 1031, 64), (135, 19968, 128)])
def test_e8m0_scale_views(fp4, paired, rows, keys, dim):
    assert deep_gemm._C.mqa_topk_supports_dense_e8m0_scales
    args, _ = make_case(rows, keys, 32, dim, 512, fp4=fp4, ragged=True)
    dtype = torch.float8_e8m0fnu

    def typed(pair):
        x, sf = pair
        if paired:
            typed_sf = sf.unsqueeze(-1).view(dtype)
        else:
            sf = sf.reshape(*x.shape[:-1], dim // 64).contiguous()
            # A singleton last dimension need not have stride 1.
            typed_sf = sf.reshape(-1).view(dtype).view(*x.shape[:-1], dim // 32)
        assert typed_sf.data_ptr() == sf.data_ptr()
        return x, typed_sf

    def call(q, kv, dual):
        blocks = torch.empty((rows, 2048), dtype=torch.int32, device=q[0].device) if dual else None
        ids = deep_gemm.fp8_fp4_mqa_logits_topk(q, kv, *args[2:], 512, blocks, 8 if dual else 0)
        return [ids.cpu()] + ([blocks.cpu()] if dual else [])

    for dual in ([False, True] if dim == 128 else [False]):
        baseline = call(args[0], args[1], dual)
        actual = call(typed(args[0]), typed(args[1]), dual)
        assert all(torch.equal(a, b) for a, b in zip(baseline, actual))


def test_dense_scale_invalid_inputs():
    args, _ = make_case(17, 1031, 32, 128, 512, fp4=True)
    q, kv = args[:2]
    sf = q[1].contiguous().view(torch.float8_e8m0fnu)
    offset = torch.empty(sf.numel() + 1, device=sf.device, dtype=torch.uint8)
    odd = offset[1:].view(sf.shape).view(torch.float8_e8m0fnu)
    for bad in [sf.view(torch.int8), sf[:, :2], odd]:
        with pytest.raises(RuntimeError):
            deep_gemm.fp8_fp4_mqa_logits_topk((q[0], bad), *args[1:], 512)
    with pytest.raises(RuntimeError):
        deep_gemm.fp8_fp4_mqa_logits_topk(q, (kv[0], kv[1].view(torch.bfloat16)), *args[2:], 512)
