"""Summarize Cube/SIMT overlap per physical MIX group in one npusim instruction database."""
import argparse
import csv
import sqlite3
import sys
from pathlib import Path


def append_span(spans, start, end):
    if spans and start <= spans[-1][1]:
        spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
    else:
        spans.append((start, end))


def intersection_ticks(a, b):
    total = i = j = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def summarize(conn):
    frequency, = conn.execute(
        "SELECT KernelInfoVal FROM KernelInfo WHERE KernelInfoAttr = 'frequency_ghz'").fetchone()
    ticks_per_us = 1000 * float(frequency)
    bounds = dict((core, (start, end)) for core, start, end in conn.execute("""
        SELECT ExecInstrCoreId, MIN(ExecInstrTickStart), MAX(ExecInstrTickEnd)
        FROM ExecutedInstructions GROUP BY ExecInstrCoreId"""))
    if not bounds:
        raise ValueError("No executed instructions in the recording")
    cube = {core: [] for core in bounds}
    vector = {core: [] for core in bounds}
    rows = conn.execute("""
        SELECT ExecInstrCoreId, CoreTypeName, ExecInstrTickStart, ExecInstrTickEnd
        FROM ExecutedInstructions JOIN CoreTypes USING (CoreTypeId) JOIN InstrTypes USING (InstrTypeId)
        WHERE ExecInstrTickEnd > ExecInstrTickStart AND
          ((CoreTypeName = 'AIC' AND InstrTypeName = 'CUBE' AND ExecInstrName = 'MMAD') OR
           (CoreTypeName IN ('AIV0', 'AIV1') AND InstrTypeName = 'RVECEX' AND
            (ExecInstrName GLOB 'SIMT_*' OR ExecInstrName GLOB 'RV_*')))
        ORDER BY ExecInstrTickStart""")
    for core, engine, start, end in rows:
        append_span((cube if engine == "AIC" else vector)[core], start, end)
    if not any(cube.values()) or not any(vector.values()):
        raise ValueError("Expected both MMAD and SIMT execution instructions in the recording")

    def measure(label, cores):
        start = min(bounds[c][0] for c in cores)
        end = max(bounds[c][1] for c in cores)
        mad = sum(right - left for c in cores for left, right in cube[c])
        alu = sum(right - left for c in cores for left, right in vector[c])
        both = sum(intersection_ticks(cube[c], vector[c]) for c in cores)
        last_mad = max((cube[c][-1][1] for c in cores if cube[c]), default=None)
        last_alu = max((vector[c][-1][1] for c in cores if vector[c]), default=None)
        tail = None if last_mad is None or last_alu is None else max(0, last_alu - last_mad)
        return dict(group=label, sampled_groups=len(cores), instruction_span_us=(end-start)/ticks_per_us,
                    mad_core_us=mad/ticks_per_us, simt_core_us=alu/ticks_per_us,
                    overlap_core_us=both/ticks_per_us, mad_covered_pct=100*both/mad if mad else None,
                    simt_covered_pct=100*both/alu if alu else None,
                    exposed_simt_tail_us=tail/ticks_per_us if tail is not None else None)

    for core in sorted(bounds):
        yield measure(core, [core])
    yield measure("sampled_total", list(bounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="npusim SQLite database containing ExecutedInstructions")
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        rows = list(summarize(conn))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()