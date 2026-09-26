"""Score a directory of generated videos against VBVR-Bench visual shift (the ``run_evaluation.py`` twin).

Accepted layouts for ``model_path``:

* EvalKit style: ``<model_path>/{In-Domain_50,Out-of-Domain_50}/<task_dir>/<idx:05d>.mp4``
* Blender style: ``<model_path>/<family>/<sample>.mp4`` or
  ``<model_path>/<family>/<sample>/video.mp4`` or
  ``<model_path>/videos/<family>/<sample>/<variant>/video.mp4``

The summary reports ``mean_score`` per split and overall as a flat per-sample
mean, like the EvalKit, and adds a family-clustered bootstrap interval because
the family is the unit of noise on this benchmark.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import numpy as np

from .dataset import BlenderBench, BlenderItem
from .evaluators import evaluator_kind, get_evaluator
from .specs import split_of

SPLIT_FOLDERS = {"In-Domain_50": "In_Domain", "Out-of-Domain_50": "Out_of_Domain"}


def collect_videos(model_path: str) -> List[Dict[str, str]]:
    """Find generated videos and resolve their family and sample id."""
    found: List[Dict[str, str]] = []
    entries = set(os.listdir(model_path))
    if entries & set(SPLIT_FOLDERS):
        for folder in SPLIT_FOLDERS:
            base = os.path.join(model_path, folder)
            if not os.path.isdir(base):
                continue
            for task in sorted(os.listdir(base)):
                task_dir = os.path.join(base, task)
                if not os.path.isdir(task_dir):
                    continue
                fam = task.split("_", 1)[0]
                for name in sorted(os.listdir(task_dir)):
                    if re.fullmatch(r"\d{5}\.mp4", name):
                        found.append(
                            {
                                "family": fam,
                                "sample": name[:-4],
                                "video_path": os.path.join(task_dir, name),
                            }
                        )
        return found
    base = os.path.join(model_path, "videos") if "videos" in entries else model_path
    for fam in sorted(os.listdir(base)):
        fam_dir = os.path.join(base, fam)
        if not os.path.isdir(fam_dir) or not re.fullmatch(r"[GO]-\d+", fam):
            continue
        for name in sorted(os.listdir(fam_dir)):
            path = os.path.join(fam_dir, name)
            if re.fullmatch(r"\d{5}\.mp4", name):
                found.append({"family": fam, "sample": name[:-4], "video_path": path})
            elif os.path.isdir(path) and re.fullmatch(r"\d{5}", name):
                direct = os.path.join(path, "video.mp4")
                if os.path.exists(direct):
                    found.append({"family": fam, "sample": name, "video_path": direct})
                    continue
                for variant in sorted(os.listdir(path)):
                    vpath = os.path.join(path, variant, "video.mp4")
                    if os.path.exists(vpath):
                        found.append({"family": fam, "sample": name, "video_path": vpath})
                        break
    return found


def clustered_bootstrap(
    scores_by_family: Dict[str, Sequence[float]], n_boot: int = 2000, seed: int = 0
) -> Dict[str, float]:
    """Family-clustered bootstrap of the flat per-sample mean.

    Families are resampled with replacement, all of a family's samples travel
    together, and the flat mean is recomputed each draw.
    """
    fams = [f for f in scores_by_family if len(scores_by_family[f])]
    if not fams:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "se": 0.0}
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(scores_by_family[f], dtype=float) for f in fams]
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(fams), size=len(fams))
        chosen = np.concatenate([arrays[i] for i in pick])
        means.append(float(chosen.mean()))
    means_arr = np.asarray(means)
    flat = float(np.concatenate(arrays).mean())
    return {
        "mean": flat,
        "ci_low": float(np.percentile(means_arr, 2.5)),
        "ci_high": float(np.percentile(means_arr, 97.5)),
        "se": float(means_arr.std(ddof=1)),
    }


def evaluate_videos(
    videos: Sequence[Dict[str, str]],
    bench: BlenderBench,
    model_name: str = "model",
    model_path: str = "",
    progress: bool = True,
) -> Dict[str, object]:
    """Score a list of ``{family, sample, video_path}`` records against the bench."""
    results: Dict[str, object] = {
        "model_name": model_name,
        "model_path": model_path,
        "bench_root": bench.root,
        "timestamp": datetime.now().isoformat(),
        "evaluator": "visual_shift_evalkit",
        "samples": [],
        "summary": {},
    }
    by_split: Dict[str, Dict[str, List[float]]] = {
        "In_Domain": {},
        "Out_of_Domain": {},
        "overall": {},
    }
    iterator = videos
    if progress:
        try:
            from tqdm import tqdm  # type: ignore

            iterator = tqdm(videos, desc=f"blender-eval {model_name}")
        except ImportError:  # pragma: no cover
            iterator = videos
    for rec in iterator:
        fam, sid = rec["family"], rec["sample"]
        try:
            item: Optional[BlenderItem] = bench.get(fam, sid)
        except KeyError:
            item = None
        sample = {
            "video_path": rec["video_path"],
            "family": fam,
            "sample": sid,
            "task_name": item.task_name if item else None,
            "split": split_of(fam),
            "evaluator": evaluator_kind(fam) if fam in bench.families() else None,
            "score": 0.0,
            "dimensions": {},
            "error": None,
        }
        if item is None:
            sample["error"] = "item not in bench"
        else:
            info = item.eval_info()
            info["video_path"] = rec["video_path"]
            result = get_evaluator(fam).evaluate(info, task_specific_only=True)
            sample["score"] = float(result.get("score", 0.0))
            sample["dimensions"] = result.get("dimensions", {})
            sample["error"] = result.get("error")
            sample["details"] = result.get("details", {})
            meas = (sample["details"].get("task_specific_details") or {}).get("measurements") or {}
            sample["unmeasurable"] = (meas.get("details") or {}).get("measurable") is False
        results["samples"].append(sample)
        if sample.get("unmeasurable"):
            continue  # the ground truth shows no answer: reported, not averaged
        for key in (sample["split"], "overall"):
            by_split[key].setdefault(fam, []).append(sample["score"])
    summary: Dict[str, object] = {}
    for split, fam_scores in by_split.items():
        flat = [s for scores in fam_scores.values() for s in scores]
        summary[split] = {
            "mean_score": float(np.mean(flat)) if flat else 0.0,
            "num_samples": len(flat),
            "by_task": {f: float(np.mean(s)) for f, s in sorted(fam_scores.items())},
            "clustered_bootstrap": clustered_bootstrap(fam_scores),
        }
    summary["unmeasurable"] = [
        f"{s['family']}/{s['sample']}" for s in results["samples"] if s.get("unmeasurable")
    ]
    results["summary"] = summary
    return results


def evaluate_model(
    model_name: str, model_path: str, bench: BlenderBench, output_dir: str
) -> Dict[str, object]:
    """Score every generated video under ``model_path`` and write the results JSON."""
    videos = collect_videos(model_path)
    results = evaluate_videos(videos, bench, model_name=model_name, model_path=model_path)
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, f"{model_name}_blender_results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    results["output_file"] = out
    return results


def print_summary(results: Dict[str, object]) -> None:
    """Print the split means in the EvalKit's console format."""
    s = results["summary"]
    for split, label in (
        ("In_Domain", "In-Domain"),
        ("Out_of_Domain", "Out-of-Domain"),
        ("overall", "Overall"),
    ):
        row = s[split]
        ci = row["clustered_bootstrap"]
        print(
            f"  {label + ':':<15} {row['mean_score']:.4f}  ({row['num_samples']} samples; "
            f"family-clustered 95% CI {ci['ci_low']:.4f}-{ci['ci_high']:.4f})"
        )
