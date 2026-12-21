"""Attribute device tasks in a DeepInfer V4.1 Flash model profile to the indexer Q/W stages."""
import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
import re
from statistics import median
from xml.etree import ElementTree
from zipfile import ZipFile


GEMM = re.compile(r'(fp8|bf16)_gemm_implILNS_5MajorE0ELS1_0ELj0ELj(\d+)ELj(\d+)E')
TRANSFORM = '_fused_norm_rope_cast_store_kvcache_kernel'
WORKBOOKS = {'decode': 'kernel_details-DeepInfer-D.xlsx', 'prefill': 'kernel_details-P-deepseek.xlsx'}
KERNEL_NAMES = {
    'w_projection': 'bf16_gemm_impl',
    'w_slice': 'aclnnInplaceCopy_SliceAiCore_Slice',
    'w_cast_bf16': 'aclnnInplaceCopy_CastAiCore_Cast',
    'joint_qb': 'fp8_gemm_impl',
    'index_q_rope_fp4': TRANSFORM,
}


def gemm(row):
    match = GEMM.search(row['Name'])
    return match.groups() if match else None


def is_logits(row):
    return re.search(r'(?:paged_)?(?:sparse_)?mqa_logits_implI', row['Name']) is not None


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def find_index_q(window):
    # MQA.forward quantizes Q before invoking the optional index-K projection.
    k_proj = [i for i, r in enumerate(window) if gemm(r) == ('bf16', '128', '512')]
    if len(k_proj) == 1 and k_proj[0] > 0 and window[k_proj[0] - 1]['Name'] == TRANSFORM:
        return window[k_proj[0] - 1]
    transforms = [r for r in window if r['Name'] == TRANSFORM]
    if not k_proj and len(transforms) == 1:
        return transforms[0]
    raise ValueError('Ambiguous index Q transform between the joint Q-B GEMM and MQA logits')


def joint_q_index(window):
    q_indices = [i for i, r in enumerate(window) if gemm(r) == ('fp8', '36864', '1280')]
    if len(q_indices) != 1:
        raise ValueError(f'Expected one joint Q-B GEMM after W at {window[0]["Start Time(us)"]}')
    return q_indices[0]


def extract_layer(window, tokens):
    w = window[0]
    q = joint_q_index(window)
    width = gemm(w)[1]
    stages = [('w_projection', w)]
    if width == '1056':
        sliced, cast = window[1:3]
        shape = f'{tokens},32'
        if (sliced['Name'] != 'aclnnInplaceCopy_SliceAiCore_Slice'
                or sliced['Input Shapes'].strip('"').split(';')[0] != f'{tokens},1056'
                or sliced['Output Shapes'].strip('"') != shape
                or cast['Name'] != 'aclnnInplaceCopy_CastAiCore_Cast'
                or cast['Input Shapes'].strip('"') != shape or cast['Output Shapes'].strip('"') != shape
                or cast['Input Data Types'] != 'FLOAT' or cast['Output Data Types'] != 'DT_BF16'):
            raise ValueError(f'Unexpected slice/cast of joint W at {w["Start Time(us)"]}')
        stages.extend([('w_slice', sliced), ('w_cast_bf16', cast)])
    elif any(r['Name'] in ('aclnnInplaceCopy_SliceAiCore_Slice', 'aclnnInplaceCopy_CastAiCore_Cast')
             for r in window[1:q]):
        raise ValueError(f'Unrecognized W32 slice/cast before Q at {window[q]["Start Time(us)"]}')
    stages.extend([('joint_qb', window[q]), ('index_q_rope_fp4', find_index_q(window[q + 1:]))])
    return width, stages


def layer_windows(tasks):
    streams = defaultdict(list)
    for r in tasks:
        streams[r['Device_id'], r.get('Stream ID', '')].append(r)
    for stream, rows in streams.items():
        rows.sort(key=lambda r: Decimal(r['Start Time(us)'].strip()))
        start = None
        for i, row in enumerate(rows):
            kind = gemm(row)
            if kind in (('bf16', '32', '5120'), ('bf16', '1056', '5120')):
                if start is not None:
                    raise ValueError('A second W task appeared before the first index layer finished')
                start = i
            elif kind == ('fp8', '36864', '1280') and start is None:
                raise ValueError('Joint Q-B task without a preceding W projection')
            elif start is not None and is_logits(row):
                yield stream, rows[start:i]
                start = None
        if start is not None:
            raise ValueError(f'Incomplete Q/W sequence at the end of stream {stream}')


def layer_samples(window, phase, t):
    width, stages = extract_layer(window, t)
    for stage, task in stages:
        duration = Decimal(task['Duration(us)'].strip())
        if not duration.is_finite() or duration <= 0:
            raise ValueError(f'Invalid device duration at {task["Start Time(us)"]}')
        sample = dict(phase=phase, t=t, w_width=width, stage=stage,
                      w_start_us=window[0]['Start Time(us)'].strip(), device=task['Device_id'],
                      stream=task.get('Stream ID', ''), task_id=task.get('Task ID', ''),
                      start_us=task['Start Time(us)'].strip(), duration_us=duration, name=task['Name'])
        if 'excel_row' in task:
            sample['excel_row'] = task['excel_row']
        yield sample


def read_model_profile(directory, phase):
    markers = read_csv(directory / 'operator_details.csv')
    batches = {int(m[1]) for r in markers if (m := re.fullmatch(r'deepinfer:launch_forward_N\d+_B(\d+)', r['Name']))}
    if len(batches) != 1:
        raise ValueError(f'Expected one main-model token count in {directory}, found {batches}')
    tokens = batches.pop()
    windows = layer_windows(read_csv(directory / 'kernel_details.csv'))
    samples = [sample for _, window in windows for sample in layer_samples(window, phase, tokens)]
    if not samples:
        raise ValueError(f'No supported index layers found in {directory}')
    return tokens, samples


def workbook_tasks(path):
    # These profiler exports each have one worksheet and no formula-based task data.
    with ZipFile(path) as z:
        sheets = [n for n in z.namelist() if re.fullmatch(r'xl/worksheets/sheet\d+\.xml', n)]
        if len(sheets) != 1:
            raise ValueError(f'Expected one kernel-details worksheet in {path}')
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            strings = [''.join(t.text or '' for t in s.findall('.//{*}t'))
                       for s in ElementTree.fromstring(z.read('xl/sharedStrings.xml'))]
        sheet = ElementTree.fromstring(z.read(sheets[0]))
    headers = {}
    for row in sheet.findall('.//{*}sheetData/{*}row'):
        cells = {}
        for cell in row.findall('{*}c'):
            col = re.match(r'[A-Z]+', cell.attrib['r'])[0]
            value = cell.findtext('{*}v', '')
            if cell.get('t') == 's':
                value = strings[int(value)]
            elif cell.get('t') == 'inlineStr':
                value = ''.join(t.text or '' for t in cell.findall('.//{*}t'))
            cells[col] = value
        if row.attrib['r'] == '1':
            headers = cells
        else:
            task = {headers[col]: val for col, val in cells.items() if col in headers}
            if task.get('Name'):
                # Excel stores these decimal microseconds as binary doubles.
                task['Duration(us)'] = str(float(task['Duration(us)']))
                task['excel_row'] = row.attrib['r']
                yield task


def workbook_samples(path, phase):
    previous = {}
    for stream, window in layer_windows(workbook_tasks(path)):
        projection_names = (window[0]['Name'], window[joint_q_index(window)]['Name'])
        evidence = []
        for r in window:
            # W slice/cast or candidate-block fill/add: first output dimension is T.
            name, shape = r['Name'], r['Output Shapes'].strip('"')
            if name in ('aclnnInplaceCopy_SliceAiCore_Slice', 'aclnnInplaceCopy_CastAiCore_Cast'):
                match = re.fullmatch(r'(\d+),32', shape)
            elif name in ('aclnnInplaceFillScalar_FillAiCore_Fill', 'aclnnAdd_AddAiCore_Add'):
                match = re.fullmatch(r'(\d+),2048', shape)
            else:
                continue
            if match:
                evidence.append((int(match[1]), r['excel_row']))
        if evidence:
            if len({t for t, _ in evidence}) != 1:
                raise ValueError(f'Conflicting token counts at workbook rows {evidence}')
            t, anchor = evidence[0]
            basis = 'shape'
        elif stream in previous and previous[stream][0] == projection_names:
            # The preceding index layer used the same W and Q-B specializations.
            _, t, anchor = previous[stream]
            basis = 'inferred_from_preceding_shape'
        else:
            raise ValueError(f'No token-count evidence for W at workbook row {window[0]["excel_row"]}')
        previous[stream] = projection_names, t, anchor
        for sample in layer_samples(window, phase, t):
            yield dict(sample, workbook=path.name, t_basis=basis, t_anchor_row=anchor)


def report_model_profiles(root, tokens, out):
    all_samples = []
    data = root / 'data' if (root / 'data').is_dir() else root
    if any((data / name).is_file() for name in WORKBOOKS.values()):
        for phase, name in WORKBOOKS.items():
            if (data / name).is_file():
                all_samples.extend(r for r in workbook_samples(data / name, phase) if r['t'] in tokens)
    else:
        for phase in ('prefill', 'decode'):
            directory = root / f'{phase}_csv'
            if directory.is_dir():
                t, samples = read_model_profile(directory, phase)
                if t in tokens:
                    all_samples.extend(samples)
    observed = {row['t'] for row in all_samples}
    if missing := set(tokens) - observed:
        raise ValueError(f'No DeepInfer model capture for T={sorted(missing)} in {root}')
    groups = defaultdict(list)
    for row in all_samples:
        groups[row['phase'], row['t'], row['w_width'], row['stage']].append(row['duration_us'])
    out = Path(out)
    with (out / 'deepinfer-small-tasks.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_samples[0]))
        writer.writeheader()
        writer.writerows(all_samples)
    with (out / 'deepinfer-small-medians.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['phase', 't', 'w_width', 'stage', 'kernel', 'calls', 'median_us'])
        for (phase, t, width, stage), values in groups.items():
            duration = median(values)
            kernel = KERNEL_NAMES[stage]
            writer.writerow([phase, t, width, stage, kernel, len(values), duration])
            print(f'T={t} DeepInfer {phase} W{width} {stage} ({kernel}): {len(values)} tasks, median={duration} us')
