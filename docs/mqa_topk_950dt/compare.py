"""Verify measurements and recompute all time deltas in mqa_topk_prefill.md."""
import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(stem):
    rows = {}
    with (HERE / (stem + ".csv")).open() as f:
        for row in csv.DictReader(f):
            key = row["case"], int(row["q"]), int(row["packed_k"]), row["mode"]
            times = [float(v) for v in row["run_us"].split()]
            assert key not in rows and len(times) == 3 and min(times) > 0
            assert abs(median(times) - float(row["median_us"])) < 1e-5
            rows[key] = row
    return rows


def combine(old, new, old_without, new_without):
    assert old.keys() == new.keys() and len(old) == 62
    assert old_without.keys() == new_without.keys() and len(old_without) == 43
    with (HERE / "dense_reference.csv").open() as f:
        reference = {(int(r["q"]), int(r["packed_k"])): r["deepselect_token_sha256"]
                     for r in csv.DictReader(f)}
    assert len(reference) == 11
    output = []
    for key, left in old.items():
        kind, q, k, mode = key
        right = new[key]
        assert left["steps"] == right["steps"]
        assert left["global_ids"] == "0" and int(right["global_ids"]) == int(kind != "single")
        if mode == "dual":
            assert left["block_sha256"] and left["block_sha256"] == right["block_sha256"]
        if kind != "dense":
            assert left["token_sha256"] == right["token_sha256"]
        else:
            # Legacy local token-only fallback and DeepSelect break BF16 ties differently.
            assert right["token_sha256"] == reference.pop((q, k))
        a, b = [float(r["median_us"]) for r in (left, right)]
        row = dict(case=kind, q=q, packed_k=k, mode=mode, steps=int(left["steps"]),
                   old_us=a, new_us=b, saved_us=round(a-b, 5), reduction_pct=round(100*(1-b/a), 3),
                   old_without_us="", new_without_us="", old_block_delta_us="", new_block_delta_us="")
        probe = kind, q, k, "ablated"
        if mode == "dual" and probe in old_without:
            for tag, full, ablated in [("old", left, old_without[probe]), ("new", right, new_without[probe])]:
                assert ablated["token_sha256"] == full["token_sha256"] and not ablated["block_sha256"]
                assert ablated["global_ids"] == full["global_ids"]
                x = float(ablated["median_us"])
                row[tag+"_without_us"] = x
                row[tag+"_block_delta_us"] = round(float(full["median_us"])-x, 5)
        output.append(row)
    assert sum(r["old_without_us"] != "" for r in output) == 43
    assert not reference
    return output


def weighted(data, name):
    assert sum(r["steps"] for r in data) == 64
    return sum(r["steps"] * r[name] for r in data) / 64


def print_summary(data):
    dense = [r for r in data if r["case"] == "dense"]
    source = [r for r in data if r["case"] == "source"]
    grid = [r for r in data if r["case"] == "single" and r["mode"] == "dual"]
    assert len(dense) == len(source) == 11 and len(grid) == 32
    print("Grid wins", sum(r["saved_us"] > 0 for r in grid), "/", len(grid))
    for q in (135, 268, 269):
        group = [r for r in source if r["q"] == q]
        n = sum(r["steps"] for r in group)
        values = [sum(r["steps"] * r[field] for r in group) / n
                  for field in ("old_us", "new_us", "old_block_delta_us", "new_block_delta_us")]
        print(f"source {q} x {n}  old, new, old delta, new delta (us)", *(round(x, 3) for x in values))
    for version in ("old", "new"):
        d = weighted(dense, version+"_us")
        s = weighted(source, version+"_us")
        delta = weighted(source, version+"_block_delta_us")
        print(f"{version}  dense {d:.3f} us  source {s:.3f} us  source block delta {delta:.3f} us  "
              f"3*dense+source {3*d+s:.3f} us  64 steps {64*(3*d+s)/1000:.3f} ms")


if __name__ == "__main__":
    rows = combine(*(read(name) for name in ("base", "port", "base_wo", "port_wo")))
    print_summary(rows)
    with (HERE / "comparison.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
