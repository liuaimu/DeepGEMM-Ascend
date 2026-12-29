"""Measure complete V4.1 S6 decode rounds in DeepInfer kernel_details.csv.

The unit of analysis is one device rank. No extrapolation to TPS or HBM
bandwidth. Python stdlib only. Pass all rank files to compute MoE duration
spread by ordinal step and layer (requires the same capture window).
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import re
from statistics import mean


@dataclass(frozen=True)
class Event:
    name: str
    start: int
    dur: int
    mac: float
    mte2: float
    scalar: float

    @property
    def end(self):
        return self.start + self.dur


# Exact Ascend 209 template parameter order in mega_moe.hpp. Decode the
# compiler's Itanium non-type arguments, not the directory or the op label.
_MOE = re.compile(
    r"_ZN9deep_gemm8mega_moe13mega_moe_implI"
    + r"Lj([0-9]+)E" * 7 + r"Lb([01])ELj([0-9]+)Eu6__bf16"
    + r"Lb([01])E" * 12 + r"EEv.*"
)
_GEOMETRY = ("ranks", "physical_experts", "shared_experts", "capacity", "topk",
             "hidden", "intermediate", "low_latency", "progress")
_FEATURES = ("rms_norm", "linear1_fp4", "linear2_fp4", "shared_w8a8", "direct_routed_fp4",
             "overlap_shared_dispatch", "short_routed_k", "routed_w8a8", "situglu", "m2_projected",
             "balance_decode_rows", "peer_return")


def parse_moe(name):
    match = _MOE.fullmatch(name)
    if not match:
        raise ValueError(f"unrecognized 209 MegaMoE specialization: {name}")
    values = [int(s) for s in match.groups()]
    flags = dict(zip(_FEATURES, map(bool, values[9:])))
    return dict(zip(_GEOMETRY, values[:9]), output="bf16", **flags)


def require_209(name, draft):
    experts, k = (160, 3) if draft else (416, 6)
    expected = dict(zip(_GEOMETRY, (8, experts, 1, 4096, k, 5120, 2304, 1, 1604)))
    enabled = {"linear1_fp4", "linear2_fp4", "shared_w8a8", "direct_routed_fp4"}
    expected.update({key: key in enabled for key in _FEATURES})
    parsed = parse_moe(name)
    errors = [f"{key}={parsed[key]} expected {val}" for key, val in expected.items() if parsed[key] != val]
    if errors:
        raise ValueError(("Draft" if draft else "Target") + " 209 W4A4 mismatch: " + ", ".join(errors))
    return parsed


def read(path):
    def ns(x):
        return int(Decimal(x.strip()) * 1000)

    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        events = [Event(r["Name"], ns(r["Start Time(us)"]), ns(r["Duration(us)"]),
                        float(r["aic_mac_ratio"]), float(r["aic_mte2_ratio"]),
                        float(r["aiv_scalar_ratio"])) for r in rows]
    return sorted(events, key=lambda e: e.start)


def metrics(events):
    end = events[0].start
    gaps = []
    for i, e in enumerate(events):
        if e.start > end:
            gaps.append((e.start - end, e.name))
        end = max(end, e.end)
    span = end - events[0].start
    idle = sum(t for t, _ in gaps)
    return dict(span=span, busy=span - idle, idle=idle,
                overlap=sum(e.dur for e in events) - span + idle)


def group(name):
    for text, label in [
        ("mega_moe_impl", "moe"), ("DynamicMxQuant", "mx_quant"),
        ("sparse_attn_fwd", "sparse_attention"), ("wv_o_proj", "output_projection"),
        ("GateStage", "mhc_gate"), ("mega_mhc", "mhc"),
        ("32768ELj1280", "query_up"), ("1792ELj5120", "query_down_kv"),
        ("mqa", "mqa"), ("index", "index"), ("compressor", "compressor"),
        ("engram", "engram"), ("25600ELj6144", "engram"),
    ]:
        if text in name:
            return label
    return "other"


def windows(events):
    # Start before the five metadata launches. A partial leading decode has a
    # valid LM head and MTP store but no start and must be discarded.
    start = None
    for i, e in enumerate(events):
        if e.name == "_compute_seqlens_k_zos_kernel":
            start = i
        elif e.name == "_store_mtp_info_kernel" and start is not None:
            yield events[start:i+1]
            start = None


def find(events, text, start=0):
    for i in range(start, len(events)):
        if text in events[i].name:
            return i
    raise ValueError(f"missing decode marker {text}")


def analyze(path, *, check_w4a4=False):
    events = read(path)
    rounds = list(windows(events))
    if not rounds:
        raise ValueError(f"{path}: no complete S6 decode round")
    samples = defaultdict(list)
    groups, calls = Counter(), Counter()
    ops = []
    checked = {}
    for step in rounds:
        target_start = find(step, "_gather_kernel")
        target_end = find(step, "TensorMove", target_start) + 1
        head = find(step, "129280ELj5120", target_end)
        draft = find(step, "_get_fused_dflash_get_input_kernel", head)
        target = step[target_start:target_end]
        moe = [e for e in target if "mega_moe_impl" in e.name]
        draft_moe = [e for e in step[draft:] if "mega_moe_impl" in e.name]
        if len(moe) != 40 or len(draft_moe) != 3 or sum("mega_moe_impl" in e.name for e in step) != 43:
            raise ValueError("expected 40 Target and 3 Draft MoE calls per complete round")
        if check_w4a4:
            for is_draft, kernels in ((False, moe), (True, draft_moe)):
                for symbol in {e.name for e in kernels}:
                    if (is_draft, symbol) not in checked:
                        checked[is_draft, symbol] = require_209(symbol, is_draft)
        samples["draft_moe"].append(sum(e.dur for e in draft_moe))
        ops.append(moe)
        for k, v in metrics(target).items():
            samples["target_" + k].append(v)
        for k, v in metrics(step).items():
            samples["round_" + k].append(v)
        samples["idle_before_lm"].append(step[head].start - max(e.end for e in step[:head]))
        samples["idle_before_draft"].append(step[draft].start - max(e.end for e in step[:draft]))
        samples["lm_verify"].append(step[draft-1].end - step[head].start)
        samples["draft_to_store"].append(step[-1].end - step[draft].start)
        for e in target:
            groups[group(e.name)] += e.dur
            calls[group(e.name)] += 1
    n = len(rounds)
    moes = [e for layer in ops for e in layer]
    res = dict(
        rows=len(events), complete=n, complete_rows=[len(step) for step in rounds],
        excluded=len(events) - sum(map(len, rounds)),
        all_kernel_sum_us=sum(e.dur for e in events) / 1000,
        all_window_us={k: v/1000 for k, v in metrics(events).items()},
        mean_us={k: round(mean(v)/1000, 4) for k, v in samples.items()},
        per_step_us=[round(v/1000, 3) for v in samples["round_span"]],
        target_groups={k: dict(calls=calls[k]/n, us=round(v/n/1000, 4)) for k, v in groups.most_common()},
        moe_counters={k: round(sum(getattr(e, k)*e.dur for e in moes)/sum(e.dur for e in moes), 5)
                      for k in ("mac", "mte2", "scalar")},
        layer_moe_us=[round(mean(e.dur for e in layer)/1000, 4) for layer in zip(*ops)],
    )
    if check_w4a4:
        counts = Counter(e.name for e in events if "mega_moe_impl" in e.name)
        if set(counts) != {name for _, name in checked}:
            raise ValueError("unexpected additional MegaMoE symbol in partial windows")
        res["checked_209_w4a4"] = [
            dict(phase="draft" if is_draft else "target", symbol=name, raw_calls=counts[name],
                 complete_calls=n * (3 if is_draft else 40), parameters=params)
            for (is_draft, name), params in checked.items()
        ]
    return res, [e.dur for e in moes]


def compare(paths, *, check_w4a4=False):
    results = [analyze(p, check_w4a4=check_w4a4) for p in paths]
    out = {"ranks": [r for r, _ in results]}
    if len(results) > 1:
        if len({len(t) for _, t in results}) != 1:
            raise ValueError("ranks have different capture lengths")
        spread = sorted((max(g) - min(g))/1000 for g in zip(*(t for _, t in results)))
        j = 0.95 * (len(spread) - 1)
        out["moe_spread_us"] = dict(mean=round(mean(spread), 4), max=max(spread),
            p95=round(spread[int(j)] + (j % 1)*(spread[int(j)+1]-spread[int(j)]), 4))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--require-209-w4a4", action="store_true",
                    help="verify both original 209 MegaMoE W4A4 template signatures in every complete round")
    args = ap.parse_args()
    data = json.dumps(compare(args.csv, check_w4a4=args.require_209_w4a4), indent=2)
    if args.out:
        args.out.write_text(data + "\n", encoding="utf8")
    else:
        print(data)
