"""Verify 64-step kernel sequences and sum durations from bench_mqa_topk_chain.py."""
import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def summarize(name):
    stages = ["sf", "sf", "mqa", "eq", "add", "fill"] if name == "base" else ["mqa"]
    with (HERE / (name + ".chain.csv")).open() as f:
        tasks = list(csv.DictReader(f))
    assert len(tasks) == 3 * 64 * 4 * len(stages)
    rows = []
    it = iter(tasks)
    for run in range(3):
        sums = dict.fromkeys(("dense_mqa", "source_mqa", "sf", "eq", "add", "fill"), 0.0)
        for step in range(64):
            for layer in range(4):
                for stage in stages:
                    t = next(it)
                    assert tuple(int(t[k]) for k in ("run", "step", "layer")) == (run, step, layer)
                    assert t["stage"] == stage and float(t["us"]) > 0
                    key = ("source_mqa" if layer == 3 else "dense_mqa") if stage == "mqa" else stage
                    sums[key] += float(t["us"])
        total = sum(sums.values())
        rows.append(dict(version=name, run=run, kernels=256*len(stages),
                         **{k + "_ms": round(v/1000, 6) for k, v in sums.items()},
                         total_ms=round(total/1000, 6), per_step_us=round(total/64, 5)))
    return rows


if __name__ == "__main__":
    old, new = summarize("base"), summarize("port")
    a, b = [median(r["total_ms"] for r in group) for group in (old, new)]
    print(f"64-step kernel sum: {a:.6f} -> {b:.6f} ms, reduction {100*(1-b/a):.3f}%")
    with (HERE / "chain_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=old[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(old + new)
