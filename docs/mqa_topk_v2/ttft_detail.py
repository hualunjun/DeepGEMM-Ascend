"""Recalculate the published TTFT pairs from duration-only samples, using the standard library."""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def records(filename):
    with (ROOT / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def percentile(values, percent):
    pos = (len(values) - 1) * percent / 100
    idx = int(pos)
    return values[idx] + (values[idx + 1] - values[idx]) * (pos - idx)


def calculate():
    windows = defaultdict(dict)
    for row in records("ttft-samples-ns.csv"):
        key = row["run"], row["window"]
        rank = int(row["rank"])
        values = [int(row[f"q{i}"]) / 1e6 for i in range(128)]
        require(rank not in windows[key] and min(values) > 0, (key, rank))
        require([i for i, t in enumerate(values) if t > 10_000] == [0, 1, 2, 3], (key, rank, "tail"))
        windows[key][rank] = values

    paired = {}
    for row in records("timing.csv"):
        boot, name = row["run"], row["window"]
        batches = windows.pop((boot, name))
        require(set(batches) == set(range(8)), (boot, name))
        values = sorted(t for batch in batches.values() for t in batch)
        metrics = {"mean": mean(values)}
        metrics.update({f"p{p}": percentile(values, p) for p in (50, 95, 99)})
        for metric, field in (("mean", "ttft_ms"), ("p50", "p50_ms"), ("p99", "p99_ms")):
            require(isclose(metrics[metric], float(row[field]), abs_tol=1e-8), (boot, name, metric))
        if name != "formal":
            paired[boot, int(name[6:8])] = row["variant"], metrics
    require(not windows and len(paired) == 24, "unexpected window count")

    groups = defaultdict(list)
    expected = {(r["boot"], int(r["pair"]), r["metric"]): r for r in records("ttft-pairs.csv")}
    require(len(expected) == 48, "expected 12 pairs with 4 metrics each")
    for row in records("paired.csv"):
        boot, pair, base = row["boot"], int(row["pair"]), row["base"]
        sides = dict(paired.pop((boot, i)) for i in (2 * pair - 2, 2 * pair - 1))
        require("".join(sides) == row["order"], (boot, pair, "order"))
        for metric, new in sides["R"].items():
            old = sides[base][metric]
            ref = expected.pop((boot, pair, metric))
            require(ref["base"] == base and ref["order"] == row["order"], (boot, pair))
            fields = dict(base_ms=old, R_ms=new, delta_ms=new - old, change_pct=(new / old - 1) * 100)
            for field, result in fields.items():
                require(isclose(result, float(ref[field]), abs_tol=1e-8), (boot, pair, metric, field))
            groups[base, metric].append((old, new))
    require(not paired and not expected, "unmatched pairs")
    print("base metric base_ms R_ms delta_ms change_pct wins")
    for (base, metric), pairs in sorted(groups.items()):
        old, new = (mean(col) for col in zip(*pairs))
        wins = sum(b < a for a, b in pairs)
        print(base, metric, f"{old:.2f} {new:.2f} {new-old:+.2f} {(new/old-1)*100:+.3f}% {wins}/{len(pairs)}")


if __name__ == "__main__":
    calculate()
