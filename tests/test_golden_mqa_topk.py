"""Independent CPU checks for the packed inputs, mask, tie order and output contract."""
import unittest

import torch

import golden_mqa_topk_cpu as g


class GoldenTests(unittest.TestCase):
    def test_packed_nibbles_and_negative_scale_word(self):
        x = torch.zeros(1, 128)
        x[0, :8] = torch.tensor([.5, -1, 1.5, -2, 3, -4, 6, 0])
        x[0, 32] = 12
        data, sf = g.pack(x)
        self.assertEqual(data[0, :4].byte().tolist(), [0xA1, 0xC3, 0xE5, 0x07])
        self.assertEqual(int(sf[0, 0]) & 65535, 0x807F)
        self.assertTrue(torch.equal(g.unpack(data, sf), x))

    def test_relu_before_weight_and_local_offsets(self):
        q = torch.zeros(2, 32, 128)
        q[:, 0, 0], q[:, 1, 0] = 1, -1
        k = torch.zeros(4, 128)
        k[:, 0] = torch.tensor([6, -2, 1, 3])
        w = torch.zeros(2, 32, dtype=torch.bfloat16)
        w[:, 0], w[:, 1] = 2, -3
        qp, qs = g.pack(q)
        kp, ks = g.pack(k)
        case = dict(q=qp, q_sf=qs, kv=kp, kv_sf=ks, weights=w, max_seqlen_k=3,
                    starts=torch.tensor([1, 2]), ends=torch.tensor([4, 3]))
        self.assertEqual([r.tolist() for r in g.score_rows(case)], [[-6, 2, 6], [2]])
        case['ends'][0] = 5
        with self.assertRaises(ValueError):
            list(g.score_rows(case))

    def test_causal_endpoints_and_empty_rows(self):
        args = g.arguments('cpu', '--s1 5 --s2 3 --start 11 --width 8'.split())
        case = g.make_case(args)
        self.assertEqual(case['ends'].tolist(), [11, 11, 11, 12, 14])
        plain, tokens, blocks = g.cpu_golden(case)
        self.assertTrue(torch.equal(plain, tokens))
        self.assertTrue((tokens[:3] == g.PAD).all())
        self.assertTrue((blocks[:3] == -1).all())
        self.assertEqual(tokens[-1, :4].tolist(), [0, 1, 2, g.PAD])
        self.assertEqual(blocks[-1].tolist(), [0] + [-1] * 7)

    def test_final_block_is_mandatory_even_when_full(self):
        for size in (8, 16):
            for tail in (1, size):
                row = -torch.arange(8 * size + tail, dtype=torch.bfloat16)
                _, _, blocks = g.reference_row(row, 8, size)
                self.assertEqual(blocks.tolist(), [0, 1, 2, 3, 4, 5, 6, 8])

    def test_leftmost_ties_across_pages(self):
        row = torch.zeros(131072, dtype=torch.bfloat16)
        plain, tokens, blocks = g.reference_row(row, 2048, 8)
        self.assertEqual(plain.tolist(), list(range(512)))
        self.assertTrue(torch.equal(tokens, plain))
        self.assertEqual(blocks.tolist(), list(range(2047)) + [16383])

    def test_late_winner_beats_early_ties(self):
        row = torch.zeros(100352, dtype=torch.bfloat16)
        row[80003] = 1
        _, tokens, blocks = g.reference_row(row, 2048, 8)
        self.assertEqual(tokens.tolist(), list(range(511)) + [80003])
        self.assertEqual(blocks.tolist(), list(range(2046)) + [10000, 12543])

    def test_invalid_indices_fail(self):
        row = torch.tensor([2., 5., 3.])
        for bad in ([0, 1], [1, 1], [2, 1], [1, 3], [0, 1, 2, -1]):
            with self.assertRaises(AssertionError):
                g.check_scores(torch.tensor(bad, dtype=torch.int32), row, g.PAD)


if __name__ == '__main__':
    unittest.main()
