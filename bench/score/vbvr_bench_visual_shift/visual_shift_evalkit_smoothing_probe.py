"""Probe: does stronger Lab pre-smoothing absorb blur/noise without blunting the negatives?

Every frame is lightly blurred before it is converted to Lab (``video.to_lab``,
3x3 Gaussian by default) so codec ringing and render noise do not register as
change. A blur or noise nuisance on a thin answer mark still costs a correct clip
more than the battery's 0.10 tolerance in ~15 families. This probe re-runs part of
the battery with a larger pre-smoothing kernel and reports, per setting, the same
per-family checks, so the gain on the nuisances can be weighed against any loss on
the subtle (half-width) displacement and the gross negatives. The 3x3 baseline is
the full battery run with the same code.

Example:
    python visual_shift_evalkit_smoothing_probe.py \\
        --bench data/XVReason-VisualShift/vbvr_bench_visual_shift \\
        --out results/smoothing-probe --blur 5 7 --families G-168 O-85
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from visual_shift_evalkit import video  # noqa: E402
from visual_shift_evalkit.dataset import BlenderBench  # noqa: E402
from visual_shift_evalkit.validate import run_battery, summarise, write_report  # noqa: E402

CONTROLS = [
    "identity",
    "reencode",
    "exposure",
    "blur",
    "noise",
    "partial_25",
    "partial_50",
    "shifted_half",
    "shifted_two",
    "wrong_splice",
    "frozen",
    "reversed",
]


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bench", required=True)
    ap.add_argument("--state-root", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--blur", nargs="+", type=int, default=[5, 7], help="odd kernel sizes")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    # workers are forked after the default is patched, so they inherit the setting
    multiprocessing.set_start_method("fork", force=True)
    bench = BlenderBench(args.bench, state_root=args.state_root)
    for k in args.blur:
        video.to_lab.__defaults__ = (k,)
        out = os.path.join(args.out, f"lab_blur_{k}")
        os.makedirs(out, exist_ok=True)
        rows_path = os.path.join(out, "battery_rows.jsonl")
        for attempt in range(3):
            rows = run_battery(
                bench, args.families, workers=args.workers, out_path=rows_path, only=CONTROLS
            )
            if not any(r.get("error") for r in rows):
                break
            print(f"[probe] blur {k}: attempt {attempt + 1} left errors, resuming", flush=True)
        summary = summarise(rows)
        summary["lab_blur"] = k
        with open(os.path.join(out, "battery_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        write_report(summary, os.path.join(out, "battery_report.md"))
        print(f"[probe] blur {k}: {summary['verdicts']}", flush=True)


if __name__ == "__main__":
    main()
