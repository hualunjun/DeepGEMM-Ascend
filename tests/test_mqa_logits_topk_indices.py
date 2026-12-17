"""Exercise tile-local offsets, 16-bit carries, and short-row padding on Ascend."""
import torch
import deep_gemm
from test_attention import quantize_mqa_tensor
from test_mqa_logits_topk import PAD, check_indices


def test_mqa_topk_index_width():
    heads, dim, k = 32, 128, 512
    torch.npu.set_device(torch.npu.current_device())
    rows = 4 * deep_gemm.get_num_sms() + 1

    def quant(x):
        data, scales, _ = quantize_mqa_tensor(x, False)
        return data.npu(), scales.reshape(-1, dim // 64).T.contiguous().npu().T

    q = quant(torch.ones(rows, heads, dim, dtype=torch.bfloat16))
    weights = torch.ones(rows, heads, dtype=torch.bfloat16, device="npu")
    for keys in (65536, 131073, 262144):
        data = torch.ones(keys, dim, dtype=torch.bfloat16)
        # Exactly K maxima. The expected window crosses the 16-bit boundary when keys equals 131073.
        data[-k:].fill_(3)
        kv = quant(data)
        begin = torch.zeros(rows, dtype=torch.int32)
        begin[1::4] = 1
        begin[2::4] = 511
        begin[3::4] = 7
        end = torch.full_like(begin, keys)
        end[-1] = begin[-1]
        end[-2] = begin[-2] + 3
        args = q, kv, weights, begin.npu(), end.npu(), keys
        logits = deep_gemm.fp8_fp4_mqa_logits(*args)
        out = deep_gemm.fp8_fp4_mqa_logits_topk(*args, k)
        check_indices(out, logits, (end - begin).npu(), k)
        expected = torch.arange(keys - k, keys, dtype=torch.int32) - begin[:-2, None]
        torch.testing.assert_close(out[:-2].cpu().sort(dim=1).values, expected)
        assert (out[-1].cpu() == PAD).all()
        print(f"verified exact high-index window for {keys} keys", flush=True)


if __name__ == "__main__":
    test_mqa_topk_index_width()
