"""Condense the battery and cross-check summaries into the tables used in the write-up.

Example:
    uv run python scripts/eval/natural_evalkit_report.py \\
        --battery outputs/natural-eval/battery-v1/battery_summary.json \\
        --crosscheck outputs/natural-eval/crosscheck-v1/crosscheck_summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Dict, List

import numpy as np

CONTROLS = [
    "identity",
    "reencode",
    "exposure",
    "blur",
    "noise",
    "speed_fast",
    "speed_slow",
    "hold_end",
    "partial_25",
    "partial_50",
    "partial_75",
    "still_answer",
    "shifted_half",
    "shifted_two",
    "wrong_splice",
    "wrong_instance",
    "shuffled",
    "reversed",
    "frozen",
]


def _fmt(v: object) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.2f}"


def battery_tables(summary: Dict[str, object]) -> List[str]:
    """Verdict counts, failed-check histogram, control means and per-verdict family lists."""
    fams: Dict[str, Dict[str, object]] = summary["families"]  # type: ignore[assignment]
    out: List[str] = []
    out.append("verdicts: " + ", ".join(f"{k} {v}" for k, v in sorted(summary["verdicts"].items())))
    fc: Counter = Counter()
    for f in fams.values():
        fc.update(f["failed_checks"])
    out.append("failed checks: " + ", ".join(f"{k} {v}" for k, v in fc.most_common()))
    out.append("unmeasurable items: " + ", ".join(summary.get("unmeasurable_items", [])))
    env = summary.get("environment", {})
    out.append("environment: " + ", ".join(f"{k} {v}" for k, v in env.items()))
    out.append("")
    out.append("| control | mean over families | median | min family |")
    out.append("|---|---|---|---|")
    for c in CONTROLS:
        vals = {fam: f["means"][c] for fam, f in fams.items() if c in f["means"]}
        if not vals:
            continue
        arr = np.array(list(vals.values()))
        lo = min(vals, key=vals.get)
        out.append(f"| {c} | {arr.mean():.3f} | {np.median(arr):.3f} | {lo} {vals[lo]:.2f} |")
    out.append("")
    for verdict in ("VALIDATED", "WEAK", "BLIND", "BROKEN"):
        names = [fam for fam, f in fams.items() if f["verdict"] == verdict]
        if names:
            out.append(f"{verdict} ({len(names)}): " + ", ".join(names))
    out.append("")
    out.append(
        "| family | split | evaluator | n | ceiling | nuisance min "
        "| worst gating negative | wrong_instance | AUROC | verdict | failed |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for fam, f in fams.items():
        ev = str(f.get("evaluator", "")).replace("Natural", "").replace("Evaluator", "")
        worst = f"{f.get('gross_max_control')} {_fmt(f.get('gross_max'))}"
        out.append(
            f"| {fam} | {str(f.get('split', '')).replace('_Domain', '')} | {ev} | {f['n_items']} "
            f"| {_fmt(f['ceiling'])} | {_fmt(f.get('nuisance_min'))} | {worst} "
            f"| {_fmt(f.get('wrong_instance'))} | {_fmt(f['auroc'])} | {f['verdict']} "
            f"| {','.join(f['failed_checks'])} |"
        )
    return out


def crosscheck_tables(summary: Dict[str, object]) -> List[str]:
    """Instrument-vs-instrument control means and agreement statistics."""
    out: List[str] = []
    out.append(
        f"families compared {summary['n_families']}; Spearman over controls: "
        f"median {summary['spearman_median']:.2f}, mean {summary['spearman_mean']:.2f}"
    )
    out.append("")
    out.append("| control | abstract EvalKit | natural EvalKit |")
    out.append("|---|---|---|")
    a = summary["abstract_control_means"]
    n = summary["natural_control_means"]
    for c in CONTROLS:
        if c in a or c in n:
            out.append(f"| {c} | {_fmt(a.get(c))} | {_fmt(n.get(c))} |")
    fams = summary["families"]
    drops_a = [
        f["abstract_gross_drop"] for f in fams.values() if not np.isnan(f["abstract_gross_drop"])
    ]
    drops_n = [
        f["natural_gross_drop"] for f in fams.values() if not np.isnan(f["natural_gross_drop"])
    ]
    out.append("")
    out.append(
        f"gross-negative drop (ceiling minus the highest gross negative): abstract median "
        f"{np.median(drops_a):.2f}, natural median {np.median(drops_n):.2f}; families where the "
        f"abstract rule drops less than 0.2: {sum(1 for d in drops_a if d < 0.2)}, natural: "
        f"{sum(1 for d in drops_n if d < 0.2)}"
    )
    rhos = {fam: f["spearman"] for fam, f in fams.items() if not np.isnan(f["spearman"])}
    low = sorted(rhos, key=rhos.get)[:10]
    out.append("lowest agreement: " + ", ".join(f"{fam} {rhos[fam]:.2f}" for fam in low))
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--battery", required=True)
    ap.add_argument("--crosscheck", default=None)
    ap.add_argument("--out", default=None, help="write the Markdown here as well as printing it")
    args = ap.parse_args()
    lines = ["## Battery", ""]
    lines += battery_tables(json.load(open(args.battery, "r", encoding="utf-8")))
    if args.crosscheck:
        lines += ["", "## Cross-check", ""]
        lines += crosscheck_tables(json.load(open(args.crosscheck, "r", encoding="utf-8")))
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
