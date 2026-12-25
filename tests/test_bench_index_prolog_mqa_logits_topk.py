"""Unit tests for the paired timing rule. No accelerator needed."""
import csv

import pytest

from bench_index_prolog_mqa_logits_topk import report


def events(root, trace):
    with (root / "op_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Device_id", "Stream ID", "Op Name", "Task Start Time(us)", "Task Duration(us)"])
        for i, (op, duration) in reversed(list(enumerate(trace))):
            writer.writerow([0, 1, op, 100*i, duration])


def test_task_pairing(tmp_path):
    prolog = "index_prolog::kernel"
    dense = "mqa_logits_topk_impl"
    fused = "index_prolog::dense_kernel"
    cast = ("Cast", 1)
    transpose = ("Transpose", 2)
    # The median paired sum is 12, whilst adding the two medians gives 10.
    trace = [(prolog, 5), cast, transpose, transpose, (dense, 7), (fused, 10),
             (fused, 10), (prolog, 4), cast, transpose, transpose, (dense, 5),
             (prolog, 11), cast, transpose, transpose, (dense, 4), (fused, 11)]
    events(tmp_path, trace)
    result = report(tmp_path, 3)
    assert result['passed'] and result['speedup'] == 1.2
    assert result['q_pack_us'] == result['kv_pack_us'] == 2
    assert result['with_conversions'] == 1.7
    for bad in (trace[1:], trace[::-1], trace + [cast], trace[:2] + trace[3:], [('Copy', 1)] + trace[1:],
                [(prolog, 'NaN')] + trace[1:]):
        events(tmp_path, bad)
        with pytest.raises(ValueError):
            report(tmp_path, 3)
