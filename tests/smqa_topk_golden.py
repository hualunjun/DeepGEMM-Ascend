"""Pure Python row oracle. Run without arguments for tests, or pass one JSON row."""
import json
import math
import sys
import unittest

PAD = 2**31 - 1


def score_row(q, kv, weights, blocks, start, end, block_size=8):
    """Logical dequantized Q[H,D], KV[N,D] and absolute candidate blocks."""
    if not (0 <= start <= end <= len(kv) and block_size in (8, 16)):
        raise ValueError("Invalid KV interval or block size")
    if not q or not q[0] or len(weights) != len(q) or any(len(h) != len(q[0]) for h in q):
        raise ValueError("Invalid head shapes")
    keys, scores = [], []
    last = -1
    for b in blocks:
        if b == -1:
            last = math.inf
            continue
        base = b * block_size + start % block_size
        if b <= last or base < start or base >= end:
            raise ValueError("Expected increasing valid blocks followed by -1 padding")
        last = b
        for i in range(base, min(base + block_size, end)):
            if len(kv[i]) != len(q[0]):
                raise ValueError("Invalid KV dimension")
            dots = [math.fsum(x*y for x, y in zip(head, kv[i])) for head in q]
            scores.append(math.fsum(w*max(0., d) for w, d in zip(weights, dots)))
            keys.append(i)
    return scores, keys


def select(scores, k):
    """Accept precomputed valid BF16 logits as Python numbers for device checks."""
    if not 1 <= k <= 4096 or any(math.isnan(s) for s in scores):
        raise ValueError("Invalid K or NaN")
    best = sorted(range(len(scores)), key=lambda i: (-scores[i], -math.copysign(1, scores[i])))[:k]
    return sorted(best) + [PAD] * (k - len(best))


def verify(scores, k, actual, reference=None):
    """Check exact score multiset and strict >95% overlap with a compact reference."""
    best = select(scores, k)
    n = min(k, len(scores))
    ref = best if reference is None else reference
    for row in (actual, ref):
        valid = row[:n]
        if (len(row) != k or row[n:] != [PAD]*(k-n) or
                any(type(i) is not int or not 0 <= i < len(scores) for i in valid) or
                sorted(set(valid)) != valid):
            raise ValueError("Invalid compact indices, order or padding")
        if sorted(scores[i] for i in valid) != sorted(scores[i] for i in best[:n]):
            raise ValueError("Incorrect score boundary")
    hits = len(set(actual[:n]).intersection(ref[:n]))
    if n and hits * 100 <= 95 * n:
        raise ValueError("Overlap at or below 95%")
    return hits / n if n else 1.


def golden(k, **inputs):
    scores, keys = score_row(**inputs)
    cols = select(scores, k)
    return dict(compact=cols, global_indices=[keys[i] if i != PAD else -1 for i in cols],
                values=[scores[i] if i != PAD else None for i in cols])


class GoldenTests(unittest.TestCase):
    def test_offset_gap_tail(self):
        out = golden(3, q=[[1], [-1]], kv=[[i-15] for i in range(29)], weights=[2, -1],
                     blocks=[1, 3, -1], start=11, end=29)
        self.assertEqual(out, dict(compact=[7, 8, 9], global_indices=[18, 27, 28], values=[6, 24, 26]))

    def test_short_and_empty(self):
        self.assertEqual(select([], 2), [PAD, PAD])
        self.assertEqual(verify([1], 2, [0, PAD]), 1)
        self.assertEqual(select([-0., 0.], 1), [1])
        with self.assertRaises(ValueError):
            verify([1], 2, [0, -1])

    def test_boundary(self):
        self.assertEqual(verify([2, 1, 1], 2, [0, 2], [0, 2]), 1)
        for row in ([1, 2], [0, 0], [1, 0], [0, 3]):
            with self.assertRaises(ValueError):
                verify([2, 1, 1], 2, row)

    def test_overlap(self):
        self.assertEqual(verify([1]*538, 512, list(range(25, 537))), 487/512)
        with self.assertRaises(ValueError):
            verify([1]*538, 512, list(range(26, 538)))


if __name__ == '__main__':
    if len(sys.argv) == 2 and not sys.argv[1].startswith('-'):
        with open(sys.argv[1]) as f:
            print(json.dumps(golden(**json.load(f)), allow_nan=False))
    else:
        unittest.main()
