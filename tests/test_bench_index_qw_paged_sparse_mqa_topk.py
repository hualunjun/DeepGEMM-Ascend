"""CPU checks for paired FIRST and REUSE duration accounting."""
from decimal import Decimal
import unittest

from bench_index_qw_paged_sparse_mqa_topk import summarize


class TestDurations(unittest.TestCase):
    def setUp(self):
        self.info = dict(repeats=3, shapes=[dict(t=96, kv=65536, group=6)])
        self.events = []
        for i in range(3):
            for phase, extra in (("first", 10), ("reuse", 0)):
                split = [("qw", [1, 2, 7][i]), ("cast", 1), ("sparse_" + phase, [11, 12, 3][i] + extra)]
                fused = [("fused_" + phase, 8 + extra)]
                for name, duration in (fused + split if i % 2 else split + fused):
                    self.events.append((len(self.events), name, Decimal(duration)))

    def test_paired_sum(self):
        first, reuse = summarize(self.info, self.events)
        self.assertEqual(first["split_us"], 23)
        self.assertEqual(reuse["split_us"], 13)
        self.assertEqual(first["gain_us"], 5)
        self.assertEqual(reuse["wins"], 3)

    def test_wrong_phase_or_missing_task(self):
        with self.assertRaises(ValueError):
            summarize(self.info, self.events[:-1])
        self.events[3], self.events[7] = self.events[7], self.events[3]
        with self.assertRaises(ValueError):
            summarize(self.info, self.events)


if __name__ == "__main__":
    unittest.main()
