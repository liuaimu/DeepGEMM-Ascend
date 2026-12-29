"""Compile the new V4.1 MIX entry and audit a model-only profiler range."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

# The profiler may keep either the Itanium symbol or a demangled spelling.
ENTRY = re.compile(r"dsv41_flash_omok(?:ILi(\d+)E|<\s*(\d+)\s*>)")
ESCAPED = (
    "mega_moe_impl", "mega_mhc_kernel", "gemm_impl", "sparse_attn_fwd_kernel",
    "v41f_wv_o_proj_kernel", "DynamicMxQuant", "fused_sample_kernel",
    "confidence_head_fused", "get_fused_dflash_input", "paged_mqa_logits",
    "mega_compressor_impl", "indexer_prologue_qw", "index_prolog_k",
)


def audit(path: Path, batch: int, expected_rounds: int) -> None:
    """The CSV must contain only the selected steady-state decode range."""
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        for event in csv.DictReader(f):
            name = event["Name"].strip()
            match = ENTRY.search(name)
            if match:
                actual = int(match[1] or match[2])
                if actual != batch or int(event["Block Num"]) != 32:
                    raise ValueError(f"{path}: wrong batch or block count for {name}")
                count += 1
            elif "dsv41_flash_omok" in name or any(k in name for k in ESCAPED):
                raise ValueError(f"{path}: unexpected model launch {name}")
    if count != expected_rounds:
        raise ValueError(f"{path}: found {count} OMOK entries, expected {expected_rounds}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[16, 32, 48])
    parser.add_argument("--audit", type=Path, nargs=8, help="One model-only kernel_details.csv per rank")
    parser.add_argument("--rounds", type=int)
    args = parser.parse_args()
    if args.audit:
        if len(args.batch) != 1 or not args.rounds or args.rounds < 1 or len({p.resolve() for p in args.audit}) != 8:
            parser.error("audit requires one batch, a positive --rounds and eight distinct files")
        for path in args.audit:
            audit(path, args.batch[0], args.rounds)
        print(f"Verified {args.rounds} launches per rank for B={args.batch[0]}")
        return
    import torch_npu  # noqa: F401
    from deep_gemm.omok import compile_only

    for batch in args.batch:
        compile_only(batch)
        print(f"Compiled dsv41_flash_omok<{batch}> (no device execution)")


if __name__ == "__main__":
    main()
