"""Exercise the timing protocol without importing Torch or initializing an NPU."""
import csv
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

from bench_index_prolog import read_samples, summarize


class TestIndexPrologTiming(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        qw = "_ZN9deep_gemm4ipqw24indexer_prologue_qw_impl"
        k = "_ZN9deep_gemm7index_k6kernel"
        fused = "_ZN9deep_gemm12index_prolog6kernel"
        # Pair sums have median 15. Adding component medians would give 12.
        self.trace = [(qw, 4), (k, 11), (fused, 10),
                      (fused, 11), (qw, 12), (k, 4),
                      (qw, 6), (k, 6), (fused, 9)]

    def parse(self, trace):
        with (self.root / "op_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["Device_id", "Stream ID", "Op Name", "Task Start Time(us)", "Task Duration(us)"])
            for i, (name, us) in reversed(list(enumerate(trace))):
                writer.writerow([0, 61, name, 20 * i, us])
        return read_samples(self.root, 3)

    def test_paired_median_and_target(self):
        samples = self.parse(self.trace)
        self.assertEqual([s["split"] for s in samples], [15, 16, 12])
        result = summarize(samples)
        self.assertEqual(result["speedup"], 1.5)
        self.assertTrue(result["passed"])
        samples[0]["fused"] += Decimal("0.001")
        self.assertFalse(summarize(samples)["passed"])

    def test_incomplete_or_wrong_kernels(self):
        for events in (self.trace[:-1], self.trace[::-1], self.trace + [("copy", 1)],
                       [(self.trace[0][0], "NaN")] + self.trace[1:]):
            with self.assertRaises(ValueError):
                self.parse(events)


if __name__ == "__main__":
    unittest.main()
