"""Cross-check: run the authors' EvalKit on the abstract twins under the same controls.

Every VBVR-Natural clip is an item-matched twin of an abstract VBVR-Bench clip.
Applying the same edits (frozen, reversed, shuffled, partial, displaced answer,
wrong instance, nuisances) to the abstract clip and scoring it with the
authors' rule gives the response profile the original instrument has. If the
natural evaluator orders the controls the same way on the natural twin, it is
judging the same thing. The script writes, per family, both profiles and their
rank agreement.

Example:
    uv run python scripts/eval/natural_evalkit_crosscheck.py \\
        --evalkit /path/to/VBVR-EvalKit --abstract-root outputs/bench500/vbvr-bench \\
        --natural-rows outputs/natural-eval/battery-v1/battery_rows.jsonl \\
        --out outputs/natural-eval/crosscheck --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from natural_evalkit.controls import CONTROL_ORDER, make_controls  # noqa: E402
from natural_evalkit.dataset import SPLIT_DIRS, NaturalBench  # noqa: E402
from natural_evalkit.measures import build_reference  # noqa: E402
from natural_evalkit.specs import FAMILY_SPECS, split_of  # noqa: E402
from natural_evalkit.video import read_frames  # noqa: E402


def _write_video(frames: Sequence[np.ndarray], path: str, fps: float) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def _fps(path: str) -> float:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    cap.release()
    return float(fps)


def crosscheck_item(
    evalkit: str,
    abstract_root: str,
    task_name: str,
    family: str,
    sample: str,
    sibling: Optional[str],
    seed: int,
) -> List[Dict[str, object]]:
    """Score the abstract twin's controls with the authors' evaluator (worker process)."""
    cv2.setNumThreads(1)
    sys.path.insert(0, evalkit)
    from vbvr_bench.evaluators import get_evaluator  # type: ignore

    split_dir = SPLIT_DIRS[split_of(family)]
    item_dir = os.path.join(abstract_root, split_dir, task_name, sample)
    gt_video = os.path.join(item_dir, "ground_truth.mp4")
    frames = read_frames(gt_video)
    if not frames:
        return [
            {
                "family": family,
                "sample": sample,
                "control": "identity",
                "error": "unreadable abstract gt",
            }
        ]
    other = (
        read_frames(os.path.join(abstract_root, split_dir, task_name, sibling, "ground_truth.mp4"))
        if sibling
        else None
    )
    ref = build_reference(frames)
    controls = make_controls(frames, ref, other, seed=seed)
    evaluator = get_evaluator(task_name, "cpu")
    fps = _fps(gt_video)
    rows: List[Dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="xchk_") as tmp:
        for ctl in controls:
            path = os.path.join(tmp, f"{ctl.name}.mp4")
            _write_video(ctl.frames, path, fps)
            info = {
                "video_path": path,
                "task_name": task_name,
                "gt_video_path": gt_video,
                "gt_first_frame": os.path.join(item_dir, "first_frame.png"),
                "gt_final_frame": os.path.join(item_dir, "final_frame.png"),
                "no_ssim_fallback": True,
            }
            result = evaluator.evaluate(info, task_specific_only=True)
            rows.append(
                {
                    "family": family,
                    "sample": sample,
                    "task_name": task_name,
                    "control": ctl.name,
                    "kind": ctl.kind,
                    "params": ctl.params,
                    "score": float(result.get("score", 0.0)),
                    "error": result.get("error"),
                    "details": result.get("details", {}).get("task_specific_details"),
                }
            )
    return rows


def _spearman(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def summarise(
    abstract_rows: Sequence[Dict[str, object]], natural_rows: Sequence[Dict[str, object]]
) -> Dict[str, object]:
    """Per-family control profiles of both instruments and their agreement."""

    def profile(rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
        acc: Dict[str, Dict[str, List[float]]] = {}
        for r in rows:
            if r.get("error"):
                continue
            params = r.get("params") or {}
            if str(r["control"]).startswith("wrong_") and params.get("valid") is False:
                continue
            acc.setdefault(str(r["family"]), {}).setdefault(str(r["control"]), []).append(
                float(r["score"])
            )
        return {f: {c: float(np.mean(v)) for c, v in cs.items()} for f, cs in acc.items()}

    pa = profile(abstract_rows)
    pn = profile(natural_rows)
    fams: Dict[str, object] = {}
    for fam in sorted(set(pa) & set(pn), key=lambda f: (f[0], int(f.split("-")[1]))):
        common = [c for c in CONTROL_ORDER if c in pa[fam] and c in pn[fam]]
        a = [pa[fam][c] for c in common]
        n = [pn[fam][c] for c in common]
        rho = _spearman(a, n)
        # does the abstract rule itself separate its own gross negatives?
        neg = [
            c
            for c in (
                "frozen",
                "reversed",
                "shuffled",
                "wrong_instance",
                "wrong_splice",
                "shifted_two",
            )
            if c in pa[fam]
        ]
        abstract_ceiling = pa[fam].get("identity", float("nan"))
        abstract_drop = abstract_ceiling - max(pa[fam][c] for c in neg) if neg else float("nan")
        natural_ceiling = pn[fam].get("identity", float("nan"))
        natural_drop = (
            natural_ceiling - max(pn[fam][c] for c in neg if c in pn[fam]) if neg else float("nan")
        )
        fams[fam] = {
            "controls": common,
            "abstract": {c: pa[fam][c] for c in common},
            "natural": {c: pn[fam][c] for c in common},
            "spearman": rho,
            "abstract_ceiling": abstract_ceiling,
            "abstract_gross_drop": abstract_drop,
            "natural_ceiling": natural_ceiling,
            "natural_gross_drop": natural_drop,
        }
    rhos = [f["spearman"] for f in fams.values() if not np.isnan(f["spearman"])]
    abstract_means = {
        c: float(np.mean([pa[f][c] for f in fams if c in pa[f]]))
        for c in CONTROL_ORDER
        if any(c in pa[f] for f in fams)
    }
    natural_means = {
        c: float(np.mean([pn[f][c] for f in fams if c in pn[f]]))
        for c in CONTROL_ORDER
        if any(c in pn[f] for f in fams)
    }
    return {
        "n_families": len(fams),
        "spearman_median": float(np.median(rhos)) if rhos else float("nan"),
        "spearman_mean": float(np.mean(rhos)) if rhos else float("nan"),
        "abstract_control_means": abstract_means,
        "natural_control_means": natural_means,
        "families": fams,
    }


def write_report(summary: Dict[str, object], path: str) -> None:
    """Markdown report of the two instruments' control profiles."""
    cols = CONTROL_ORDER
    lines = ["# Abstract EvalKit vs natural EvalKit on the same controls", ""]
    lines.append(
        f"Families compared: {summary['n_families']}. Spearman rank agreement over controls: "
        f"median {summary['spearman_median']:.2f}, mean {summary['spearman_mean']:.2f}."
    )
    lines.append("")
    lines.append("| instrument | " + " | ".join(cols) + " |")
    lines.append("|---|" + "---|" * len(cols))
    for label, key in (
        ("abstract EvalKit", "abstract_control_means"),
        ("natural EvalKit", "natural_control_means"),
    ):
        means = summary[key]
        lines.append(
            f"| {label} | " + " | ".join(f"{means.get(c, float('nan')):.2f}" for c in cols) + " |"
        )
    lines.append("")
    lines.append(
        "| family | rho | abstract ceiling | abstract gross drop "
        "| natural ceiling | natural gross drop |"
    )
    lines.append("|---|---|---|---|---|---|")
    for fam, f in summary["families"].items():
        lines.append(
            f"| {fam} | {f['spearman']:.2f} | {f['abstract_ceiling']:.2f} "
            f"| {f['abstract_gross_drop']:.2f} | {f['natural_ceiling']:.2f} "
            f"| {f['natural_gross_drop']:.2f} |"
        )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--evalkit", required=True, help="VBVR-EvalKit checkout (run_evaluation.py lives here)"
    )
    ap.add_argument("--abstract-root", required=True)
    ap.add_argument("--bench", required=True, help="natural snapshot (for the family/sample list)")
    ap.add_argument(
        "--natural-rows", required=True, help="battery_rows.jsonl of the natural battery"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows_path = os.path.join(args.out, "abstract_rows.jsonl")
    bench = NaturalBench(args.bench, abstract_root=args.abstract_root)
    natural_rows = [
        json.loads(line) for line in open(args.natural_rows, "r", encoding="utf-8") if line.strip()
    ]
    sibling_of = {
        (r["family"], r["sample"]): r.get("sibling")
        for r in natural_rows
        if r.get("control") == "wrong_instance"
    }
    rows: List[Dict[str, object]] = []
    done = set()
    if os.path.exists(rows_path):
        for line in open(rows_path, "r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows.append(r)
                done.add((r["family"], r["sample"]))
    if not args.summary_only:
        items = bench.items(args.families)
        if args.samples:
            items = [it for it in items if it.sample in set(args.samples)]
        todo = [
            it
            for it in items
            if (it.family, it.sample) not in done and it.task_name and it.family in FAMILY_SPECS
        ]
        with (
            open(rows_path, "a", encoding="utf-8") as sink,
            ProcessPoolExecutor(max_workers=args.workers) as pool,
        ):
            futures = {
                pool.submit(
                    crosscheck_item,
                    args.evalkit,
                    args.abstract_root,
                    it.task_name,
                    it.family,
                    it.sample,
                    sibling_of.get((it.family, it.sample)),
                    args.seed,
                ): it
                for it in todo
            }
            for n, fut in enumerate(as_completed(futures), 1):
                it = futures[fut]
                try:
                    item_rows = fut.result()
                except Exception as exc:  # noqa: BLE001
                    item_rows = [
                        {
                            "family": it.family,
                            "sample": it.sample,
                            "control": "identity",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    ]
                rows.extend(item_rows)
                for r in item_rows:
                    sink.write(json.dumps(r, default=str) + "\n")
                sink.flush()
                if n % 10 == 0 or n == len(todo):
                    print(f"[crosscheck] {n}/{len(todo)} items", flush=True)
    # carry the natural battery's validity flag for wrong-instance rows onto the abstract rows
    valid = {
        (r["family"], r["sample"]): (r.get("params") or {}).get("valid", True)
        for r in natural_rows
        if r.get("control") == "wrong_instance"
    }
    for r in rows:
        if str(r.get("control", "")).startswith("wrong_"):
            r.setdefault("params", {})
            r["params"]["valid"] = valid.get((r["family"], r["sample"]), True)
    summary = summarise(rows, natural_rows)
    with open(os.path.join(args.out, "crosscheck_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    write_report(summary, os.path.join(args.out, "crosscheck_report.md"))
    print(
        json.dumps(
            {k: summary[k] for k in ("n_families", "spearman_median", "spearman_mean")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
