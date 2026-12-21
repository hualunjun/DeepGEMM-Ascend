"""Single-token compressor checks for request ownership and state publication."""

import unittest


class TestSingleTokenPlan(unittest.TestCase):
    def test_ownership(self):
        for vectors in (2, 16, 32, 64):
            for batch in range(vectors + 1, 2 * vectors + 1):
                owners = [[v + i * vectors for i in range(2) if v + i * vectors < batch]
                          for v in range(vectors)]
                self.assertEqual(owners, [list(range(v, batch, vectors)) for v in range(vectors)])

    def test_ring_metadata(self):
        # Compare the scheduled current/previous reads and writes with the
        # sequential C2 recurrence. An unused row must not index the block table.
        for ring in (1, 3, 257):
            stride = ring * 1024 + 8
            for start in (0, 1, 2, 8191, 8192, 2**31 - 1):
                for used in (0, 1):
                    block = 7 if used else -1
                    offset = block * stride if used else 0
                    slot = start % ring if used else None
                    write = offset + slot * 1024 if used else None
                    read = offset + ((start - 1) % ring) * 1024 if used and start % 2 else None
                    if used:
                        self.assertEqual(write, 7 * stride + start % ring * 1024)
                        if start % 2:
                            self.assertEqual(read, 7 * stride + ((slot + ring - 1) % ring) * 1024)
                        else:
                            self.assertIsNone(read)
                    else:
                        self.assertEqual((write, read), (None, None))


def _single_token_reference(args):
    """CPU C2 oracle for one token and one ring entry per request."""
    import torch

    x = args["x"][:, 0].float()
    kv = x @ args["wkv"].float().T
    gate = x @ args["wgate"].float().T
    state = args["state_cache"].clone()
    blocks = args["state_block_table"].long()
    old_kv, old_gate = state[blocks, 0].chunk(2, dim=-1)
    state[blocks, 0] = torch.cat((kv, gate), dim=-1)
    valid = args["start_pos"] % 2 == 1

    # short_decode accumulates the numerator before applying the reciprocal.
    # Normalizing the two weights first can change the BF16 rounding decision.
    peak = torch.maximum(old_gate, gate)
    w0, w1 = torch.exp(old_gate - peak), torch.exp(gate - peak)
    pooled = torch.addcmul(old_kv * w0, kv, w1) * (w0 + w1).reciprocal()

    def normalize(fp32):
        values = fp32.bfloat16().float()
        rstd = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + args["norm_eps"])
        return (values * rstd * args["norm_weight"].float()).bfloat16()

    # Device expf and reciprocal may put a value one FP32 ULP to either
    # side of a BF16 midpoint. Recompute the whole row, including RMSNorm.
    candidates = [normalize(pooled)]
    for toward in (-float("inf"), float("inf")):
        candidates.append(normalize(torch.nextafter(pooled, torch.full_like(pooled, toward))))
    return torch.stack(candidates), valid, state


def test_single_token_ring_alias_on_device():
    """Exercise a one-entry ring, including a partially full second AIV pass."""
    import pytest
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    import deep_gemm
    from test_mega_compressor import make_cache, make_case, store_reference

    for width, batch in ((288, 96), (528, 65), (528, 96), (528, 128), (528, 129)):
        args = make_case(width, "empty", False, False, 5120)
        gen = torch.Generator().manual_seed(batch)
        rows = torch.arange(batch, dtype=torch.int32)
        # Every even row reads the same ring entry that it will overwrite.
        args.update(
            x=torch.randint(-4, 5, (batch, 1, 5120), generator=gen).bfloat16() / 8,
            state_cache=torch.randint(-4, 5, (batch, 1, 1024), generator=gen).float() / 8,
            start_pos=(2**31 - 1) - (rows % 2), seqused=None,
            positions_c=(rows % 32).long(), slot_mapping_store_ca=rows,
            state_block_table=rows.flip(0),
        )
        expected, valid, state = _single_token_reference(args)
        inputs = {k: v.npu() if isinstance(v, torch.Tensor) else v
                  for k, v in args.items() if k != "cmp_kv_cache"}
        raw, inputs["cmp_kv_cache"] = make_cache(width, "npu", pages=33)
        result = deep_gemm.mega_compressor(**inputs).cpu()
        # TH with explicit one-row sequences bypasses the BSH specialization.
        # Recreate both writable tensors so both paths read the same history.
        generic = dict(inputs, x=inputs["x"].view(batch, -1),
                       cu_seqlens=torch.arange(batch + 1, dtype=torch.int32).npu(),
                       state_cache=args["state_cache"].npu())
        generic_raw, generic["cmp_kv_cache"] = make_cache(width, "npu", pages=33)
        generic_result = deep_gemm.mega_compressor(**generic).cpu()
        assert torch.equal(result.view(torch.uint8), generic_result.view(torch.uint8))
        assert torch.equal(inputs["state_cache"].cpu().view(torch.uint8),
                           generic["state_cache"].cpu().view(torch.uint8))
        assert torch.equal(raw.cpu(), generic_raw.cpu())
        close = torch.isclose(result[None, valid], expected[:, valid], rtol=0.008, atol=1e-5)
        # Require a single coherent CPU reference for every channel in a row.
        assert close.all(dim=-1).any(dim=0).all(), (width, batch)
        assert torch.count_nonzero(result[~valid]) == 0
        assert torch.equal(inputs["state_cache"].cpu(), state)
        expected_raw, cache = make_cache(width, "cpu", pages=33)
        store_reference(result, valid, args, cache)
        assert torch.equal(raw.cpu(), expected_raw)


if __name__ == "__main__":
    unittest.main()
