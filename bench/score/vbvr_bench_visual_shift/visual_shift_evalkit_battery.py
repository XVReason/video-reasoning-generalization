"""Run the Blender EvalKit validation battery and write its report.

Example:
    python visual_shift_evalkit_battery.py \\
        --bench data/XVReason-VisualShift/vbvr_bench_visual_shift \\
        --abstract-root data/VBVR-Bench-Data \\
        --out results/battery --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from visual_shift_evalkit.dataset import BlenderBench  # noqa: E402
from visual_shift_evalkit.validate import run_battery, summarise, write_report  # noqa: E402


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bench", required=True, help="vbvr_bench_visual_shift/ of Zane-QIU/XVReason-VisualShift")
    ap.add_argument(
        "--state-root", default=None, help="<family>/<sample>/input.json recovered states"
    )
    ap.add_argument("--abstract-root", default=None, help="abstract VBVR-Bench tree")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--extra", nargs="*", default=[], help="optional control groups (camera)")
    ap.add_argument("--only", nargs="*", default=None, help="score only these controls")
    ap.add_argument(
        "--summary-only", action="store_true", help="only re-summarise an existing rows file"
    )
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows_path = os.path.join(args.out, "battery_rows.jsonl")
    bench = BlenderBench(args.bench, state_root=args.state_root, abstract_root=args.abstract_root)
    if args.summary_only:
        rows = [json.loads(line) for line in open(rows_path, "r", encoding="utf-8") if line.strip()]
    else:
        rows = run_battery(
            bench,
            args.families,
            args.samples,
            workers=args.workers,
            out_path=rows_path,
            seed=args.seed,
            extra=args.extra,
            only=args.only,
        )
    summary = summarise(rows)
    with open(os.path.join(args.out, "battery_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    write_report(summary, os.path.join(args.out, "battery_report.md"))
    print(
        json.dumps({"n_families": summary["n_families"], "verdicts": summary["verdicts"]}, indent=1)
    )
    print("control means over families:")
    for k, v in summary["control_means_over_families"].items():
        print(f"  {k:14s} {v:.3f}")


if __name__ == "__main__":
    main()
