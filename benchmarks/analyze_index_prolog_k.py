"""Summarize the hardware task_time CSVs exported by msprof for the Index-K graph benchmark."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET
from statistics import median

STAGES = ("project", "norm", "rope", "quant", "store")
PATHS = ("chain", "production", "fused", *STAGES, "reset")


def identify(tasks):
    names = [r["kernel_name"] for r in tasks]
    project = "bf16_gemm_impl" in names[0]
    if project:
        if len(names) == 1:
            return "project"
        if len(names) == 2 and "fused_norm_rope_cast_store_kvcache" in names[1]:
            return "production"
        if any("norm_forward" in n for n in names) and any("per_token_cast" in n for n in names):
            return "chain"
    if len(names) == 1:
        if "index_k6kernel" in names[0]:
            return "fused"
        if "norm_forward" in names[0]:
            return "norm"
        if "_rope_kernel" in names[0]:
            return "rope"
        if "per_token_cast" in names[0]:
            return "quant"
        if tasks[0]["kernel_type"] == "MEMCPY_ASYNC" or names[0].startswith("TensorMove_"):
            return "reset"
    if len(names) > 1 and any("IndexPut" in n for n in names):
        return "store"
    raise ValueError(f"Unrecognized graph: {[n[:65] for n in names]}")


def samples(path, rounds):
    streams = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["kernel_type"] not in {"MODEL_EXECUTE", "MODEL_WAIT_COMPLETE"}:
                streams[row["stream_id"]].append(row)
    observed = {}
    for stream, rows in streams.items():
        tasks, batches = [], []
        for r in sorted(rows, key=lambda e: Decimal(e["task_start(us)"].strip())):
            if r["kernel_type"] == "NOTIFY RECORD":
                if not tasks:
                    raise ValueError(f"Empty graph on stream {stream}")
                batches.append(tasks)
                tasks = []
            else:
                if not (r["kernel_type"].startswith("KERNEL") or r["kernel_type"] == "MEMCPY_ASYNC"):
                    raise ValueError(f"Unexpected device task: {r['kernel_type']}")
                tasks.append(r)
        if tasks or len(batches) != rounds:
            raise ValueError(f"Incomplete graph on stream {stream}: {len(batches)} replays, {len(tasks)} trailing tasks")
        name = identify(batches[0])
        if name in observed:
            raise ValueError(f"Duplicate graph for {name}")
        signature = [(r["kernel_type"],r["kernel_name"]) for r in batches[0]]
        times = []
        for batch in batches:
            if [(r["kernel_type"],r["kernel_name"]) for r in batch] != signature:
                raise ValueError(f"Task sequence changed in {name}")
            span = Decimal(batch[-1]["task_stop(us)"].strip()) - Decimal(batch[0]["task_start(us)"].strip())
            active = sum(Decimal(r["task_time(us)"]) for r in batch)
            if span <= 0 or active <= 0:
                raise ValueError(f"Invalid durations in {name}")
            times.append((span, active, len(batch)))
        observed[name] = times
    if set(observed) != set(PATHS):
        raise ValueError(f"Missing or unknown graphs: {set(PATHS) ^ set(observed)}")
    return observed


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report(root, out, rounds):
    summary, raw = [], []
    for directory in root.iterdir():
        m = re.fullmatch(r"t([0-9]+)-b([0-9]+)", directory.name)
        if not m:
            continue
        t, block = map(int, m.groups())
        files = list(directory.rglob("task_time_*.csv"))
        if len(files) != 1:
            raise ValueError(f"{directory}: expected one exported hardware task_time CSV, got {len(files)}")
        data = samples(files[0], rounds)
        spans = {k: median(v[0] for v in values) for k,values in data.items()}
        for name in ("chain", "production", "fused", *STAGES):
            for i,(span, active, count) in enumerate(data[name], 1):
                raw.append(dict(tokens=t, page_size=block, path=name, replay=i, span_us=span, task_sum_us=active, device_tasks=count))
        fused = spans["fused"]
        summary.append(dict(tokens=t, page_size=block, replays=rounds,
                            small_chain_us=spans["chain"], small_stages_sum_us=sum(spans[s] for s in STAGES),
                            fused_us=fused, speedup_vs_small_chain=round(spans["chain"]/fused,4),
                            deepinfer_model_path_us=spans["production"], speedup_vs_model_path=round(spans["production"]/fused,4),
                            **{s+"_us":spans[s] for s in STAGES},
                            small_chain_task_sum_us=median(v[1] for v in data["chain"])))
    if not summary:
        raise ValueError("No cases were found")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"index_prolog_k_950dt_device.csv", sorted(summary, key=lambda row:(row["tokens"],row["page_size"])))
    write_csv(out/"index_prolog_k_950dt_samples.csv", sorted(raw, key=lambda row:(row["tokens"],row["page_size"],row["path"],row["replay"])))


def records(path):
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with zipfile.ZipFile(path) as archive:
        strings = [''.join(t.text or '' for t in item.iter(ns+'t'))
                   for item in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        root = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        header = {}
        for row in root.iter(ns+'row'):
            cells = {}
            for cell in row.findall(ns+'c'):
                col = re.sub(r'[0-9]+', '', cell.attrib['r'])
                value = cell.findtext(ns+'v', '')
                if value:
                    cells[col] = strings[int(value)] if cell.get('t') == 's' else value
            if not header:
                header = cells
            else:
                yield int(row.attrib['r']), {header[k]: v for k, v in cells.items() if k in header}


def extract(path, phase):
    records_list = list(records(path))
    # The supplied profiles each contain one full main-model shape and a later compact path.
    model_tokens = 96 if phase == 'Decode' else 4096
    if not any(f'{model_tokens},1056' in r.get('Input Shapes', '') for _, r in records_list):
        raise ValueError(f'Unexpected main-model dimensions in {path}')
    ratio = None
    for i,(number,row) in enumerate(records_list):
        name = row['Name']
        if re.search(r'bf16_gemm_impl.*?ELj0ELj1056ELj5120E',name):
            ratio = 2
        if re.search(r'bf16_gemm_impl.*?ELj0ELj512ELj5120E',name):
            ratio = 1
        if not re.search(r'bf16_gemm_impl.*?ELj0ELj128ELj512E',name):
            continue
        next_num, transform = records_list[i+1]
        assert transform['Name'] == '_fused_norm_rope_cast_store_kvcache_kernel'
        assert ratio in (1,2) and row.get('Stream ID') == transform.get('Stream ID')
        start = Decimal(row['Start Time(us)'].strip())
        second = Decimal(transform['Start Time(us)'].strip())
        project_us = Decimal(row['Duration(us)'])
        transform_us = Decimal(transform['Duration(us)'])
        yield dict(phase=phase, workbook=path.name, projection_row=number, transform_row=next_num,
                   ratio=ratio, model_tokens=model_tokens,
                   inferred_index_k_rows=model_tokens if phase=='Decode' else model_tokens//ratio,
                   projection_us=round(project_us,3), transform_us=round(transform_us,3),
                   task_sum_us=round(project_us+transform_us,3), gap_us=round(second-start-project_us,3),
                   chain_span_us=round(second-start+transform_us,3))


def match_model_profiles(directory, out):
    with (out / "index_prolog_k_950dt_device.csv").open() as f:
        timings = {(int(r["tokens"]), int(r["page_size"])): Decimal(r["fused_us"]) for r in csv.DictReader(f)}
    rows = []
    for phase, filename in (("Decode", "kernel_details-DeepInfer-D.xlsx"), ("Prefill", "kernel_details-P-deepseek.xlsx")):
        for row in extract(directory / filename, phase):
            block = 128 // row["ratio"]
            fused = timings[row["inferred_index_k_rows"], block]
            row.update(bench_page_size=block, fused_bench_us=fused, model_span_over_fused=round(row["chain_span_us"] / fused, 4))
            rows.append(row)
    write_csv(out / "index_prolog_k_deepinfer_model.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--model-dir", type=Path, help="directory with the supplied Decode and Prefill workbooks")
    args = parser.parse_args()
    report(args.root, args.out, args.rounds)

    if args.model_dir:
        match_model_profiles(args.model_dir, args.out)
