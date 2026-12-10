"""Attribute device tasks in a DeepInfer V4.1 Flash model profile to the indexer Q/W stages."""
import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
import re
from statistics import median


GEMM = re.compile(r'(fp8|bf16)_gemm_implILNS_5MajorE0ELS1_0ELj0ELj(\d+)ELj(\d+)E')
TRANSFORM = '_fused_norm_rope_cast_store_kvcache_kernel'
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


def extract_layer(window, tokens):
    w = window[0]
    q_indices = [i for i, r in enumerate(window) if gemm(r) == ('fp8', '36864', '1280')]
    if len(q_indices) != 1:
        raise ValueError(f'Expected one joint Q-B GEMM after W task {w["Task ID"]}')
    q = q_indices[0]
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
            raise ValueError(f'Unexpected slice/cast of joint W, task {w["Task ID"]}')
        stages.extend([('w_slice', sliced), ('w_cast_bf16', cast)])
    elif any(r['Name'] in ('aclnnInplaceCopy_SliceAiCore_Slice', 'aclnnInplaceCopy_CastAiCore_Cast')
             for r in window[1:q]):
        raise ValueError(f'Unrecognized W32 slice/cast before task {window[q]["Task ID"]}')
    stages.extend([('joint_qb', window[q]), ('index_q_rope_fp4', find_index_q(window[q + 1:]))])
    return width, stages


def read_model_profile(directory, phase):
    markers = read_csv(directory / 'operator_details.csv')
    batches = {int(m[1]) for r in markers if (m := re.fullmatch(r'deepinfer:launch_forward_N\d+_B(\d+)', r['Name']))}
    if len(batches) != 1:
        raise ValueError(f'Expected one main-model token count in {directory}, found {batches}')
    tokens = batches.pop()
    streams = defaultdict(list)
    for r in read_csv(directory / 'kernel_details.csv'):
        streams[r['Device_id'], r['Stream ID']].append(r)
    samples = []
    for (device, stream), rows in streams.items():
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
                width, stages = extract_layer(rows[start:i], tokens)
                for stage, task in stages:
                    duration = Decimal(task['Duration(us)'].strip())
                    if not duration.is_finite() or duration <= 0:
                        raise ValueError(f'Invalid device duration in {directory}')
                    samples.append(dict(phase=phase, t=tokens, w_width=width, stage=stage,
                                        w_start_us=rows[start]['Start Time(us)'].strip(),
                                        device=device, stream=stream, task_id=task['Task ID'],
                                        start_us=task['Start Time(us)'].strip(),
                                        duration_us=duration, name=task['Name']))
                start = None
        if start is not None:
            raise ValueError(f'Incomplete Q/W sequence at the end of stream {stream}')
    if not samples:
        raise ValueError(f'No supported index layers found in {directory}')
    return tokens, samples


def report_model_profiles(root, tokens, out):
    all_samples = []
    observed = set()
    for phase in ('prefill', 'decode'):
        directory = root / f'{phase}_csv'
        if not directory.is_dir():
            continue
        t, samples = read_model_profile(directory, phase)
        if t in tokens:
            observed.add(t)
            all_samples.extend(samples)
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
