"""CPU selector checks and opt-in NPU integration for the QBMM golden."""
import os
import unittest

import torch

import golden_mqa_topk_cpu as cpu
import golden_mqa_topk_npu_basic as basic


def check_rows(rows, lengths, size, width, device):
    # Only valid prefixes participate, including the partial final block.
    x = rows.to(device)
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)[:, None]
    cols = torch.arange(x.size(1), device=device, dtype=torch.int32)
    actual = basic.outputs(x.masked_fill(cols >= lens, -torch.inf), lens, size, width)
    refs = [cpu.reference_row(row[:n], width, size) for row, n in zip(rows, lengths, strict=True)]
    for got, want in zip(actual, zip(*refs), strict=True):
        torch.testing.assert_close(got.cpu(), torch.stack(want), atol=0, rtol=0)


class BasicSelectorTests(unittest.TestCase):
    def test_page_boundaries(self):
        for k, lengths in [(512, [4096, 4097, 6145, 65537, 131088]),
                           (768, [6144, 6145, 8193, 65535]),
                           (2048, [8192, 8193, 16381, 32768])]:
            rng = torch.Generator().manual_seed(k)
            rows = torch.randint(-2, 3, (len(lengths), max(lengths)), generator=rng).bfloat16()
            lens = torch.tensor(lengths, dtype=torch.int32)[:, None]
            got = basic.select(rows, lens, k, -1, page_ties=True)
            want = torch.stack([cpu.select(r[:n], k, -1) for r, n in zip(rows, lengths, strict=True)])
            torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_empty_short_and_negative(self):
        rows = -torch.arange(513).repeat(7, 1).bfloat16()
        check_rows(rows, [0, 1, 8, 9, 511, 512, 513], 8, 8, 'cpu')

    def test_signed_zero_and_ties(self):
        rows = torch.zeros(3, 8194, dtype=torch.bfloat16)
        rows[0, ::2] = -0.
        check_rows(rows, [8194, 8193, 4097], 16, 16, 'cpu')


@unittest.skipUnless(os.getenv('MQA_BASIC_TEST_NPU') == '1', 'set MQA_BASIC_TEST_NPU=1 on Ascend')
class BasicDeviceTests(unittest.TestCase):
    def test_cross_batch_offsets(self):
        args = cpu.arguments('npu', '--s1 65 --s2 8192 --start 70003 --width 8'.split())
        case = cpu.make_case(args)
        case['starts'] -= torch.arange(65, dtype=torch.int32) % 17
        case['ends'] = case['starts'] + torch.arange(8128, 8193, dtype=torch.int32)
        case['ends'][0] = case['starts'][0]
        logits, expected = basic.npu_basic_golden(case)
        basic.verify(case, logits, expected)

    def test_tied_last_block(self):
        import torch_npu  # noqa: F401

        rows = torch.zeros(32, 131072, dtype=torch.bfloat16)
        check_rows(rows, list(range(131037, 131069)), 8, 2048, 'npu')


if __name__ == '__main__':
    unittest.main()
