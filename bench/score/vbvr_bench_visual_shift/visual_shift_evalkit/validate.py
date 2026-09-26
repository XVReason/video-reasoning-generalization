"""Run the control battery over VBVR-Bench visual shift and grade each family's evaluator.

For every item the battery derives ~19 control clips from the item's own
ground truth (:mod:`controls`), scores each with the family's evaluator, and
records the score and its components. The per-family summary then answers the
questions an instrument must answer before it is trusted:

* ceiling: does the ground truth itself score near 1?
* nuisance: do codec, exposure, blur, noise, pace and a held ending leave the
  score alone?
* gross negatives: do frozen, reversed, shuffled, wrong-instance and
  displaced-answer clips lose (at least) the family's final-state weight?
* subtle negative: does a half-object-width displacement register?
* partial credit: do clips stopped at 25 / 50 / 75 % of the answer score in
  that order, below the ceiling?
* separation: AUROC of positives (identity + nuisance) against gross negatives.

Verdicts: ``VALIDATED`` (all checks pass), ``WEAK`` (separates but fails a
check), ``BLIND`` (does not separate), ``BROKEN`` (cannot even score the ground
truth).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .controls import (
    CAMERA_NUISANCES,
    CONTROL_ORDER,
    NUISANCES,
    PROCESS_NEGATIVES,
    SUBTLE_NEGATIVES,
    make_controls,
)
from .dataset import BlenderBench, BlenderItem
from .evaluators import evaluator_kind, get_evaluator, prime_reference
from .measures import Reference, build_reference, progress_in
from .specs import family_weights, split_of
from .video import align_luminance, read_frames, to_lab, to_work

CEILING_MIN = 0.85
NUISANCE_TOL = 0.10
AUROC_MIN = 0.90
AUROC_WEAK = 0.75
GROSS_LOSS = 0.7
"""Fraction of the family's final-state weight a gross negative must lose."""
SUBTLE_MIN_DROP = 0.03
"""Smallest drop a half-object-width displacement must produce to count as registered."""
PARTIAL_TOL = 0.05
"""Tolerance on the partial-answer ordering (five items per family are noisy)."""
WIDE_ZONE_FRAC = 0.5
"""Above this share of the frame, the answer footprint is too wide for displacement controls."""
GATING_NEGATIVES = ["frozen", "reversed", "wrong_splice", "shifted_two"]
"""Gross negatives that gate the verdict. ``wrong_instance`` (a different scene from its
first frame on) is reported but does not gate: its first frame already violates the
conditioning, and the task rule, like the EvalKit's, does not score the conditioning."""


def environment() -> Dict[str, str]:
    """Library versions that pin the numbers (video decoding differs across ffmpeg builds)."""
    import platform

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }


DEGENERATE_SIBLING = 0.8
"""A sibling whose own last frame already reads this 'arrived' in the item's arrival zone
shares the item's answer, so it cannot serve as a wrong-instance control."""


def _last_frame(path: str) -> Optional[np.ndarray]:
    """Decode only a video's last frame (seek, then read to the end of the stream)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total > 2:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 2))
    last = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        last = frame
    cap.release()
    return last


def _sibling(
    bench: BlenderBench, item: BlenderItem, ref: Reference
) -> Tuple[Optional[BlenderItem], float]:
    """The same-family sample whose final state differs most from this item's.

    Returns the sibling and how 'arrived' its last frame reads in the item's
    arrival zone (0 = looks like the item's start, 1 = looks like the item's
    answer). Two samples of a family can share an answer by chance (O-53's
    samples 0 and 1 end at the same hour-hand angle), and such a pair is not a
    negative control.
    """
    best: Optional[BlenderItem] = None
    best_arrival = 2.0
    for other in bench.items([item.family]):
        if other.sample == item.sample:
            continue
        last = _last_frame(other.video_path)
        if last is None:
            continue
        lab = to_lab(to_work(last))
        if ref.static_stats is not None:
            lab = align_luminance(lab, mask=ref.static_mask, ref_stats=ref.static_stats[-1])
        else:
            lab = align_luminance(lab, ref.last_lab, ref.static_mask)
        arrival = progress_in(
            lab, ref.first_lab, ref.last_lab, ref.arrival_zone, weight=ref.gt_change
        )
        if arrival < best_arrival:
            best, best_arrival = other, arrival
    return best, best_arrival


def battery_for_item(
    bench_args: Dict[str, str],
    family: str,
    sample: str,
    seed: int = 20260924,
    extra: Sequence[str] = (),
    only: Optional[Sequence[str]] = None,
) -> List[Dict[str, object]]:
    """Score every control of one item. Runs in a worker process.

    ``extra`` and ``only`` are passed to :func:`make_controls` (optional control
    groups, and a name filter for a partial battery).
    """
    cv2.setNumThreads(1)  # one OpenCV thread per worker: eight workers already fill the cores
    bench = BlenderBench(**bench_args)
    item = bench.get(family, sample)
    gt = read_frames(item.video_path)
    if not gt:
        return [
            {
                "family": family,
                "sample": sample,
                "control": "identity",
                "kind": "positive",
                "error": "unreadable gt",
            }
        ]
    ref = build_reference(gt, dynamic=item.is_dynamic())
    needs_sibling = only is None or any(str(c).startswith("wrong_") for c in only)
    sibling, sibling_arrival = _sibling(bench, item, ref) if needs_sibling else (None, 2.0)
    other = read_frames(sibling.video_path) if sibling else None
    controls = make_controls(gt, ref, other, seed=seed, extra=extra, only=only)
    for ctl in controls:
        if ctl.name.startswith("wrong_"):
            ctl.params["sibling_arrival"] = float(sibling_arrival)
            ctl.params["valid"] = bool(sibling_arrival < DEGENERATE_SIBLING)
    evaluator = get_evaluator(family)
    info = item.eval_info()
    # the evaluator would otherwise build the same reference a second time
    dyn = info.get("dynamic")
    prime_reference(str(info["gt_video_path"]), None if dyn is None else bool(dyn), ref)
    rows: List[Dict[str, object]] = []
    for ctl in controls:
        result = evaluator.score_frames(ctl.frames, gt, info)
        details = result.get("details", {}).get("task_specific_details", {})
        comps = details.get("components") or details.get("criteria") or {}
        meas = details.get("measurements", {})
        rows.append(
            {
                "family": family,
                "sample": sample,
                "split": split_of(family),
                "evaluator": evaluator_kind(family),
                "control": ctl.name,
                "kind": ctl.kind,
                "expected": ctl.expected,
                "params": ctl.params,
                "score": float(result.get("score", 0.0)),
                "error": result.get("error"),
                "components": {k: float(v) for k, v in comps.items()},
                "final_state": float(meas.get("final_state", -1)),
                "process": float(meas.get("process", -1)),
                "preservation": float(meas.get("preservation", -1)),
                "unexpected": float(meas.get("unexpected", -1)),
                "sibling": sibling.sample if sibling else None,
                "gt_change_area": int(ref.field.area),
                "n_templates": len(ref.templates),
                "dynamic": bool(ref.dynamic),
                "measurable": bool(ref.measurable),
                "zone_frac": float(ref.zone.mean()),
            }
        )
    return rows


def run_battery(
    bench: BlenderBench,
    families: Optional[Iterable[str]] = None,
    samples: Optional[Iterable[str]] = None,
    workers: int = 4,
    out_path: Optional[str] = None,
    seed: int = 20260924,
    extra: Sequence[str] = (),
    only: Optional[Sequence[str]] = None,
) -> List[Dict[str, object]]:
    """Run the battery over the selected items and return all rows (also written as JSONL)."""
    items = bench.items(families)
    if samples is not None:
        wanted = set(samples)
        items = [it for it in items if it.sample in wanted]
    bench_args = {
        "root": bench.root,
        "state_root": bench.state_root,
        "abstract_root": bench.abstract_root,
    }
    rows: List[Dict[str, object]] = []
    done: set = set()
    if out_path and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    if row.get("error"):
                        continue  # a crashed item is redone, not carried forward
                    rows.append(row)
                    done.add((row["family"], row["sample"]))
    todo = [it for it in items if (it.family, it.sample) not in done]
    sink = open(out_path, "a", encoding="utf-8") if out_path else None
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    battery_for_item, bench_args, it.family, it.sample, seed, tuple(extra), only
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
                            "kind": "positive",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    ]
                rows.extend(item_rows)
                if sink:
                    for row in item_rows:
                        sink.write(json.dumps(row) + "\n")
                    sink.flush()
                if n % 10 == 0 or n == len(todo):
                    print(f"[battery] {n}/{len(todo)} items", flush=True)
    finally:
        if sink:
            sink.close()
    return rows


def auroc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """Area under the ROC curve by the rank statistic (ties count half)."""
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for p in positives:
        for q in negatives:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def summarise(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Per-family grades from the battery rows."""
    by_fam: Dict[str, Dict[str, List[float]]] = {}
    errors: Dict[str, int] = {}
    degenerate: Dict[str, int] = {}
    invalid_shift: Dict[str, int] = {}
    invalid_nuisance: Dict[str, int] = {}
    partial_gt: Dict[str, Dict[str, List[float]]] = {}
    unmeasurable: Dict[str, set] = {}
    zone_fracs: Dict[str, List[float]] = {}
    meta: Dict[str, Dict[str, object]] = {}
    for row in rows:
        fam = str(row["family"])
        if row.get("error"):
            errors[fam] = errors.get(fam, 0) + 1
            continue
        if row.get("measurable") is False:
            # the ground truth itself shows no answer at the working resolution: the
            # item cannot grade an evaluator and is reported, not scored
            unmeasurable.setdefault(fam, set()).add(str(row["sample"]))
            continue
        params = row.get("params") or {}
        if str(row["control"]).startswith("wrong_") and params.get("valid") is False:
            degenerate[fam] = degenerate.get(fam, 0) + 1
            continue
        if str(row["control"]).startswith("shifted_") and params.get("valid") is False:
            # the displacement could not move the answer off itself inside the frame
            invalid_shift[fam] = invalid_shift.get(fam, 0) + 1
            continue
        if str(row["control"]) in NUISANCES and params.get("valid") is False:
            # the edit itself erased the answer (answer_retained < RETAINED_MIN)
            invalid_nuisance[fam] = invalid_nuisance.get(fam, 0) + 1
            continue
        by_fam.setdefault(fam, {}).setdefault(str(row["control"]), []).append(float(row["score"]))
        if str(row["control"]).startswith("partial_") and "gt_progress" in params:
            partial_gt.setdefault(fam, {}).setdefault(str(row["control"]), []).append(
                float(params["gt_progress"])
            )
        if row["control"] == "identity" and row.get("zone_frac") is not None:
            zone_fracs.setdefault(fam, []).append(float(row["zone_frac"]))
        meta.setdefault(
            fam,
            {
                "evaluator": row.get("evaluator"),
                "split": row.get("split"),
                "dynamic": row.get("dynamic"),
            },
        )
    families: Dict[str, object] = {}
    for fam, ctl_scores in by_fam.items():
        w = family_weights(fam)
        w_final = w["final_state"]
        means = {c: float(np.mean(v)) for c, v in ctl_scores.items()}
        ceiling = means.get("identity", 0.0)
        nuis = {c: means[c] for c in NUISANCES if c in means}
        cam = {c: means[c] for c in CAMERA_NUISANCES if c in means}
        # when the answer's footprint covers most of the frame, a displaced patch cannot
        # leave it, so the displacement controls do not apply to that family
        zone_frac = float(np.mean(zone_fracs.get(fam, [0.0])))
        shift_applies = zone_frac <= WIDE_ZONE_FRAC
        gating = [c for c in GATING_NEGATIVES if shift_applies or not c.startswith("shifted")]
        gross = {c: means[c] for c in gating if c in means}
        subtle = {c: means[c] for c in SUBTLE_NEGATIVES if c in means and shift_applies}
        pos_scores = [s for c in ["identity", *NUISANCES] for s in ctl_scores.get(c, [])]
        neg_scores = [s for c in gating for s in ctl_scores.get(c, [])]
        area = auroc(pos_scores, neg_scores)
        shifted_two = means.get("shifted_two") if shift_applies else None
        shifted_half = subtle.get("shifted_half")
        gtp = {c: float(np.mean(v)) for c, v in partial_gt.get(fam, {}).items()}
        partial_applies = not (
            len(gtp) == 3
            and (
                gtp["partial_25"] > gtp["partial_50"] + PARTIAL_TOL
                or gtp["partial_50"] > gtp["partial_75"] + PARTIAL_TOL
            )
        )
        w_process = w["process"]
        proc_neg = {c: means[c] for c in PROCESS_NEGATIVES if c in means}
        # a shuffled clip often still ends on the answer (the change happens early and
        # holds), so it is judged on the process credit, and only where there is some
        process_ok = (
            w_process < 0.1
            or not proc_neg
            or max(proc_neg.values()) <= ceiling - 0.5 * w_process + 0.02
        )
        checks = {
            "ceiling": ceiling >= CEILING_MIN,
            "nuisance": bool(nuis) and min(nuis.values()) >= ceiling - NUISANCE_TOL,
            # a gross negative must lose (most of) the final-state credit; process
            # credit may legitimately survive, as it does in the EvalKit's own rules
            "gross_negatives": bool(gross)
            and max(gross.values()) <= ceiling - GROSS_LOSS * w_final,
            # a half-width displacement must register, and less than a two-width one
            # (not applicable when no valid displacement could be built for the family)
            "subtle_negative": (
                not shift_applies
                or (shifted_half is None and shifted_two is None)
                or (
                    shifted_half is not None
                    and shifted_half <= ceiling - SUBTLE_MIN_DROP
                    and (shifted_two is None or shifted_half >= shifted_two - 0.02)
                )
            ),
            "process_negative": process_ok,
            # (not applicable when the GT's own progress at the three cuts is not in order)
            "partial_monotone": not partial_applies
            or (
                all(c in means for c in ("partial_25", "partial_50", "partial_75"))
                and means["partial_25"] <= means["partial_50"] + PARTIAL_TOL
                and means["partial_50"] <= means["partial_75"] + PARTIAL_TOL
                and means["partial_75"] <= ceiling + PARTIAL_TOL
                and means["partial_25"] <= ceiling - 0.2 * w_final
            ),
            "auroc": area >= AUROC_MIN,
        }
        worst_gross = max(gross, key=gross.get) if gross else None
        if ceiling < CEILING_MIN:
            verdict = "BROKEN"
        elif all(checks.values()):
            verdict = "VALIDATED"
        elif area >= AUROC_WEAK:
            verdict = "WEAK"
        else:
            verdict = "BLIND"
        families[fam] = {
            **meta.get(fam, {}),
            "weights": w,
            "n_items": len(ctl_scores.get("identity", [])),
            "ceiling": ceiling,
            "means": {c: means[c] for c in [*CONTROL_ORDER, *CAMERA_NUISANCES] if c in means},
            "camera_min": min(cam.values()) if cam else None,
            "camera_worst": min(cam, key=cam.get) if cam else None,
            "nuisance_min": min(nuis.values()) if nuis else None,
            "gross_max": max(gross.values()) if gross else None,
            "gross_max_control": worst_gross,
            "wrong_instance": means.get("wrong_instance"),
            "zone_frac": zone_frac,
            "shift_controls_apply": shift_applies,
            "subtle": subtle.get("shifted_half"),
            "auroc": area,
            "checks": checks,
            "failed_checks": [k for k, v in checks.items() if not v],
            "verdict": verdict,
            "errors": errors.get(fam, 0),
            "degenerate_wrong_instance_rows": degenerate.get(fam, 0),
            "invalid_shift_rows": invalid_shift.get(fam, 0),
            "invalid_nuisance_rows": invalid_nuisance.get(fam, 0),
            "partial_controls_apply": partial_applies,
            "gt_progress_at_partial_cuts": gtp,
            "unmeasurable_samples": sorted(unmeasurable.get(fam, set())),
        }
    verdict_counts: Dict[str, int] = {}
    for f in families.values():
        verdict_counts[str(f["verdict"])] = verdict_counts.get(str(f["verdict"]), 0) + 1
    control_means: Dict[str, float] = {}
    for c in [*CONTROL_ORDER, *CAMERA_NUISANCES]:
        vals = [f["means"][c] for f in families.values() if c in f["means"]]
        if vals:
            control_means[c] = float(np.mean(vals))
    return {
        "n_families": len(families),
        "verdicts": verdict_counts,
        "unmeasurable_items": sorted(f"{f}/{s}" for f, ss in unmeasurable.items() for s in ss),
        "environment": environment(),
        "control_means_over_families": control_means,
        "families": dict(
            sorted(families.items(), key=lambda kv: (kv[0][0], int(kv[0].split("-")[1])))
        ),
    }


def write_report(summary: Dict[str, object], path: str) -> None:
    """Write a Markdown table of the per-family grades."""
    fams = summary["families"]
    cols = [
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
    cm = summary["control_means_over_families"]
    cols += [c for c in CAMERA_NUISANCES if c in cm]
    short = {
        "identity": "id",
        "reencode": "jpg",
        "exposure": "exp",
        "blur": "blur",
        "noise": "noise",
        "speed_fast": "fast",
        "speed_slow": "slow",
        "hold_end": "hold",
        "partial_25": "p25",
        "partial_50": "p50",
        "partial_75": "p75",
        "still_answer": "still",
        "shifted_half": "sh½",
        "shifted_two": "sh2",
        "wrong_splice": "wspl",
        "wrong_instance": "winst",
        "shuffled": "shuf",
        "reversed": "rev",
        "frozen": "froz",
        "camera_drift": "drift",
        "camera_zoom": "zoom",
        "camera_shake": "shake",
        "flicker": "flick",
    }
    lines = ["# Blender EvalKit validation battery", ""]
    lines.append(
        f"Families graded: {summary['n_families']}. Verdicts: "
        + ", ".join(f"{k} {v}" for k, v in sorted(summary["verdicts"].items()))
        + "."
    )
    lines.append("")
    lines.append("Mean score per control, averaged over families:")
    lines.append("")
    lines.append("| " + " | ".join(short[c] for c in cols) + " |")
    lines.append("|" + "---|" * len(cols))
    lines.append("| " + " | ".join(f"{cm.get(c, float('nan')):.2f}" for c in cols) + " |")
    lines.append("")
    lines.append(
        "| family | split | evaluator | n | AUROC | verdict | failed | "
        + " | ".join(short[c] for c in cols)
        + " |"
    )
    lines.append("|---|---|---|---|---|---|---|" + "---|" * len(cols))
    for fam, f in fams.items():
        means = f["means"]
        cells = " | ".join(f"{means[c]:.2f}" if c in means else "-" for c in cols)
        ev = str(f.get("evaluator", "")).replace("Blender", "").replace("Evaluator", "")
        split = str(f.get("split", "")).replace("_Domain", "")
        failed = ",".join(f["failed_checks"])
        lines.append(
            f"| {fam} | {split} | {ev} | {f['n_items']} | {f['auroc']:.2f} | {f['verdict']} "
            f"| {failed} | {cells} |"
        )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
