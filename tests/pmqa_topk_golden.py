"""CPU reference for one paged Decode row. Run tests, or pass a JSON file."""
import json
import math
import sys
import unittest

PAD = 2**31 - 1


def score_row(q, pages, weights, block_table, length):
    """Use dequantized Q[H,D] and physical KV pages [N,P,D] in logical order."""
    if not q or not q[0] or len(weights) != len(q) or any(len(h) != len(q[0]) for h in q):
        raise ValueError("Inconsistent head dimensions")
    if type(length) is not int or length < 0:
        raise ValueError("Invalid context length")
    if not length:
        return []
    if not pages or not pages[0] or length > len(block_table) * len(pages[0]):
        raise ValueError("Page table too short")
    size = len(pages[0])
    scores = []
    for col in range(length):
        page, offset = divmod(col, size)
        physical = block_table[page]
        if type(physical) is not int or not 0 <= physical < len(pages) or len(pages[physical]) != size:
            raise ValueError("Invalid physical page")
        key = pages[physical][offset]
        if len(key) != len(q[0]):
            raise ValueError("Inconsistent KV dimension")
        dots = (math.fsum(a * b for a, b in zip(head, key)) for head in q)
        scores.append(math.fsum(max(dot, 0.0) * weight for dot, weight in zip(dots, weights)))
    return scores


def select(scores, k):
    """Use only valid columns. Equal BF16 keys prefer earlier logical columns."""
    if type(k) is not int or not 1 <= k <= 4096 or any(math.isnan(s) for s in scores):
        raise ValueError("Invalid K or NaN score")
    # The kernel's sortable BF16 encoding ranks +0 above -0.
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], -math.copysign(1, scores[i])))
    valid = sorted(order[:k])
    return valid + [PAD] * (k - len(valid))


def verify(scores, k, actual, reference=None):
    """Check exact score multisets plus strict >95% overlap, excluding padding."""
    expected = select(scores, k)
    n = min(k, len(scores))
    ref = expected if reference is None else reference
    target = sorted(scores[i] for i in expected[:n])
    for row in (actual, ref):
        valid = row[:n]
        if (len(row) != k or row[n:] != [PAD] * (k - n) or
                any(type(i) is not int or not 0 <= i < len(scores) for i in valid) or
                valid != sorted(set(valid))):
            raise ValueError("Bad padding, index range, uniqueness or order")
        if sorted(scores[i] for i in valid) != target:
            raise ValueError("Wrong score boundary")
    common = len(set(actual[:n]).intersection(ref[:n]))
    if n and 100 * common <= 95 * n:
        raise ValueError("Overlap at or below 95%")
    return common / n if n else 1.0


def golden(k, actual=None, reference=None, scores=None, **inputs):
    """Pass precomputed BF16 scores for bit-exact selection or dequantized inputs."""
    if scores is None:
        scores = score_row(**inputs)
    elif inputs:
        raise ValueError("Supply either scores or dequantized page inputs")
    result = {"logical_indices": select(scores, k)}
    if actual is not None:
        result["overlap"] = verify(scores, k, actual, reference)
    elif reference is not None:
        raise ValueError("Supply actual indices for comparison")
    return result


class GoldenTests(unittest.TestCase):
    def test_page_order_weights_and_tail(self):
        pages = [[[2], [100]], [[-4], [1]], [[9], [-7]]]
        scores = score_row([[1], [-1]], pages, [2, -1], [1, 2, 0], 5)
        self.assertEqual(scores, [-4, 2, 18, -7, 4])
        self.assertEqual(select(scores, 2), [2, 4])

    def test_shared_pages_across_16bit_boundary(self):
        scores = score_row([[1]], [[[0]] * 64, [[1]] * 64], [1], [0] * 1024 + [1], 65537)
        self.assertEqual(select(scores, 2), [0, 65536])

    def test_padding_and_ties(self):
        self.assertEqual(select([], 2), [PAD, PAD])
        self.assertEqual(verify([1], 2, [0, PAD]), 1.0)
        self.assertEqual(select([-0.0, 0.0], 1), [1])
        self.assertEqual(select([3.0] * 1025, 512), list(range(512)))

    def test_strict_overlap(self):
        self.assertAlmostEqual(verify([1] * 22, 21, list(range(1, 22))), 20 / 21)
        with self.assertRaises(ValueError):
            verify([1] * 21, 20, list(range(1, 21)))

    def test_invalid(self):
        for row in ([0, 0], [0, 3], [1, 0], [1, 2]):
            with self.assertRaises(ValueError):
                verify([2, 1, 1], 2, row)
        with self.assertRaises(ValueError):
            verify([1], 2, [0, -1])
        with self.assertRaises(ValueError):
            score_row([[1]], [[[0]]], [1], [-1], 1)


if __name__ == "__main__":
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        with open(sys.argv[1], encoding="utf-8") as f:
            print(json.dumps(golden(**json.load(f))))
    else:
        unittest.main()
