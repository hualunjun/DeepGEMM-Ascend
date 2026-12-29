"""Offline checks for the non-paged SMQA profiler. No device runtime required."""

import csv
from types import SimpleNamespace

import pytest

from profile_sparse_mqa_logits_topk import analyze


@pytest.mark.parametrize("symbol", [
    "sparse_mqa_logits_topk",
    "_ZN9deep_gemm22sparse_mqa_logits_topkILb1ELj32ELj8ELj0ELb1ELb1ELb1EEE",
    "sparse_mqa_logits_topk_unaligned",
    "sparse_mqa_logits_topk_all_indices",
    "_ZN9deep_gemm26ylx_sparse_mqa_logits_implILb1ELj32ELj8ELj2816ELb1ELb0ELb1EEE",
    "sparse_mqa_logits_implILb1ELj32ELj8ELj4096EE",
    "sparse_mqa_all_indices",
])
def test_fused_symbol_is_not_deepselect(tmp_path, symbol):
    trace = tmp_path / "kernel_details.csv"
    opts = SimpleNamespace(kv=[8192], q=128, rounds=2, csv=tmp_path / "paired.csv")
    chain = [("_ZN9deep_gemm22sparse_mqa_logits_implILb1ELj32ELj8ELj0EEE", 18), ("topk_select_kernel", 6)]
    fused = [(symbol, 12)]
    with trace.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Start Time(us)", "Duration(us)"])
        for i, (name, duration) in enumerate(chain + fused + fused + chain):
            writer.writerow([name, 100 * i, duration])
    analyze(trace, opts)
    with opts.csv.open(newline="") as f:
        (row,) = csv.DictReader(f)
    assert float(row["baseline_us"]) == 24
    assert float(row["fused_us"]) == 12
    assert float(row["speedup"]) == 2
