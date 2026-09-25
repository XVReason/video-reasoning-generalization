"""Unified evaluator for the VideoThinkBench minitest vision-centric benchmark.

Takes a folder of generated mp4s (the layout gen_wan22.py writes: see
videothink_items.item_video_path, <videos_dir>/<family>/<type>/<id>/video_1.mp4)
and runs the OFFICIAL rule-based per-task evaluators from the cloned repo:

  - eyeballing (20 of 21 types)  -> VisionCentric/puzzle/point_target_base.py
                                    PointTargetPuzzleEvaluator.evaluate()
  - eyeballing/arc_connect       -> VisionCentric/puzzle/arc_connect/evaluator.py
                                    ArcConnectEvaluator.evaluate()
  - mazes (3 types)              -> VisionCentric/puzzle/maze_{square,hexagon,labyrinth}
                                    /evaluator.py  (subclasses of MazePuzzleEvaluator)
  - ARC-AGI-2                    -> VisionCentric/puzzle/arcagi/evaluator.py
                                    ArcPuzzleEvaluator.evaluate()
  - visual puzzles (10 types)    -> visual_puzzles/eval/find_best_frame.py
                                    process_video() (official pixel-diff best-frame
                                    search); "correct" is our own threshold on top
                                    of that official diff, since the upstream repo
                                    ships no accuracy/threshold for the video path
                                    (see README's Deviations section)

We do NOT reimplement any of the pixel/color/cell scoring rules; this script only
(a) extracts frames from our mp4s with opencv (the official code expects a still
image or globs a video that's already sitting in the right folder), (b) creates
the empty content.txt / relaxes the two evaluator base classes' hard requirement
of a text "response" file that the original text/API pipeline always wrote (we
have no such text response since we only generate video), and (c) aggregates the
per-item official results into per-task and vision-centric-mean accuracies under
Last-Frame and (where the official code supports it) Major-Frame (every 5th frame,
majority vote) protocols.

Usage:
    python eval_all.py --videos_dir outputs/videothinkbench --data_root /path/to/minitest \
        --repo_root /path/to/Thinking-with-Video --results_dir results/videothinkbench \
        --variant baseline
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))
from videothink_items import build_items  # noqa: E402
from videothink_frames import extract_last_frame, extract_stride_frame_paths  # noqa: E402

DEFAULT_REPO_ROOT = HERE / "repo" / "Thinking-with-Video"
VIDEO_STRIDE = 5  # "every 5th frame" per the benchmark's own Major-Frame protocol


# --------------------------------------------------------------------------
# Evaluator class resolution (VisionCentric side: eyeballing / maze / arcagi)
# --------------------------------------------------------------------------

def _resolve_local_evaluator_class(module, fallback):
    """Return the Evaluator subclass DEFINED IN `module` itself, else `fallback`."""
    for name, obj in vars(module).items():
        if inspect.isclass(obj) and obj.__module__ == module.__name__ and name.endswith("Evaluator"):
            return obj
    return fallback


def _load_eyeballing_evaluator_class(vc_root: Path, puzzle_type: str):
    from puzzle.point_target_base import PointTargetPuzzleEvaluator  # type: ignore
    module = importlib.import_module(f"puzzle.{puzzle_type}.evaluator")
    return _resolve_local_evaluator_class(module, PointTargetPuzzleEvaluator)


def _load_maze_evaluator_class(puzzle_type: str):
    module = importlib.import_module(f"puzzle.{puzzle_type}.evaluator")
    from puzzle.maze_base import MazePuzzleEvaluator  # type: ignore
    return _resolve_local_evaluator_class(module, MazePuzzleEvaluator)


def _load_arcagi_evaluator_class():
    from puzzle.arcagi.evaluator import ArcPuzzleEvaluator  # type: ignore
    return ArcPuzzleEvaluator


def _call_evaluate(evaluator, puzzle_id, candidate_path, stride: int):
    sig = inspect.signature(evaluator.evaluate)
    kwargs = {}
    if "video_sample_stride" in sig.parameters:
        kwargs["video_sample_stride"] = stride
    return evaluator.evaluate(puzzle_id, candidate_path, **kwargs)


def _patch_transcription():
    """The official point_target_base.py / arc_connect/evaluator.py unconditionally
    shell out to scripts/transcribe_video.py (openai-whisper on an extracted audio
    track) for a "speak the answer" text channel. We only generate silent video (no
    audio track, no openai-whisper in this env) and never use that channel's output
    for scoring (see eval_all.py's per-family scorers: only image_option/video_option
    feed the reported accuracy). Rather than reimplementing or skipping the official
    evaluate() call, stub the transcription entry point to a no-op so the untouched
    image/video scoring logic still runs to completion. See README Deviations.
    """
    from puzzle.base import AbstractPuzzleEvaluator  # type: ignore
    AbstractPuzzleEvaluator.transcribe_video = staticmethod(lambda *a, **k: {})


def _ensure_content_txt(attempt_dir: Path):
    """The official eyeballing evaluators (point_target_base / arc_connect) were
    written for a text+video API response and unconditionally read
    `<attempt_dir>/content.txt` for their (unused-by-us) text-answer channel.
    We only generate video, so we write an empty response file -- this does not
    affect image_option/video_option (the red-pixel / connectivity scoring we
    actually use), only the always-None text_option/transcribe_option channels.
    """
    p = attempt_dir / "content.txt"
    if not p.exists():
        p.write_text("", encoding="utf-8")


# --------------------------------------------------------------------------
# Per-family scoring
# --------------------------------------------------------------------------

def score_eyeballing(item: Dict, video_path: Path, vc_root: Path) -> Dict:
    attempt_dir = video_path.parent
    _ensure_content_txt(attempt_dir)
    last_frame = attempt_dir / "eval_last_frame.png"
    extract_last_frame(video_path, last_frame)

    cls = _load_eyeballing_evaluator_class(vc_root, item["type"])
    evaluator = cls(item["metadata_path"], base_dir=item["base_dir"])
    result = _call_evaluate(evaluator, item["id"], last_frame, VIDEO_STRIDE)

    correct_option = getattr(result, "correct_option", None)
    image_option = getattr(result, "image_option", None)
    video_option = getattr(result, "video_option", None)
    return {
        "last_frame_correct": bool(image_option is not None and image_option == correct_option),
        "major_frame_correct": bool(video_option is not None and video_option == correct_option),
        "detail": {"correct_option": correct_option, "image_option": image_option, "video_option": video_option},
    }


def score_maze(item: Dict, video_path: Path) -> Dict:
    attempt_dir = video_path.parent
    last_frame = attempt_dir / "eval_last_frame.png"
    extract_last_frame(video_path, last_frame)

    cls = _load_maze_evaluator_class(item["type"])
    evaluator = cls(item["metadata_path"], base_dir=item["base_dir"])
    last_result = evaluator.evaluate(item["id"], last_frame)
    last_correct = bool(last_result.connected)

    # Major-Frame extension: the official MazePuzzleEvaluator.evaluate() only takes
    # a single candidate image (no video-majority support). We extend it by
    # applying the SAME official evaluate() to every 5th frame and majority-voting
    # the boolean `connected` field it already computes -- no scoring rule is
    # reimplemented, only this frame-aggregation is ours (see README Deviations).
    frames_dir = attempt_dir / "_major_frame_tmp"
    votes = []
    try:
        frame_paths = extract_stride_frame_paths(video_path, frames_dir, VIDEO_STRIDE)
        for fp in frame_paths:
            try:
                r = evaluator.evaluate(item["id"], fp)
                votes.append(bool(r.connected))
            except Exception:
                votes.append(False)
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)
    major_correct = bool(votes) and (sum(votes) * 2 > len(votes))

    return {
        "last_frame_correct": last_correct,
        "major_frame_correct": major_correct,
        "detail": {"message": last_result.message, "red_pixel_count": last_result.red_pixel_count},
    }


def score_arcagi(item: Dict, video_path: Path) -> Dict:
    attempt_dir = video_path.parent
    last_frame = attempt_dir / "eval_last_frame.png"
    extract_last_frame(video_path, last_frame)

    cls = _load_arcagi_evaluator_class()
    evaluator = cls(item["metadata_path"], base_dir=item["base_dir"])
    last_result = evaluator.evaluate(item["id"], last_frame)
    last_acc = float(last_result.accuracy)

    # Major-Frame extension (same rationale as score_maze): average the official
    # per-frame cell accuracy over every 5th frame instead of voting a bool,
    # since ARC-AGI-2's rule-based score is itself a continuous per-cell match.
    frames_dir = attempt_dir / "_major_frame_tmp"
    accs = []
    try:
        frame_paths = extract_stride_frame_paths(video_path, frames_dir, VIDEO_STRIDE)
        for fp in frame_paths:
            try:
                r = evaluator.evaluate(item["id"], fp)
                accs.append(float(r.accuracy))
            except Exception:
                accs.append(0.0)
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)
    major_acc = statistics.mean(accs) if accs else 0.0

    return {
        "last_frame_correct": last_acc,   # continuous [0,1] cell-accuracy, not boolean
        "major_frame_correct": major_acc,
        "detail": {"last_frame_cell_accuracy": last_acc, "correct_cells": last_result.correct_cells,
                   "total_cells": last_result.total_cells},
    }


_VP_FIND_BEST_FRAME = None


def _load_find_best_frame(vp_root: Path):
    global _VP_FIND_BEST_FRAME
    if _VP_FIND_BEST_FRAME is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "videothink_find_best_frame", vp_root / "eval" / "find_best_frame.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore
        _VP_FIND_BEST_FRAME = mod
    return _VP_FIND_BEST_FRAME


def score_visual_puzzle(item: Dict, video_path: Path, vp_root: Path, distance_metric: str,
                         match_threshold: float) -> Dict:
    """Reuses the official visual_puzzles/eval/find_best_frame.py::process_video
    (pixel-diff best-frame search over the WHOLE video) unmodified. The official
    repo does not ship a correctness threshold for this diff (its own outputs are
    just an average pixel difference, see visual_puzzles/README.md); we add a
    normalized-distance threshold to turn that diff into a correct/incorrect
    call -- see README Deviations. Also reports the literal-Last-Frame diff for
    comparability with the other 3 families (Major-Frame has no official
    equivalent for visual puzzles: skipped, reported as null).
    """
    mod = _load_find_best_frame(vp_root)
    attempt_dir = video_path.parent
    record = item["record"]
    solution_path = Path(item["base_dir"]) / record["solution_image_path"]

    import cv2
    solution_img = cv2.imread(str(solution_path))
    max_diff = 255.0 * (3 ** 0.5) * solution_img.shape[0] * solution_img.shape[1] if solution_img is not None else None

    best_frame_path = attempt_dir / "eval_best_frame.png"
    best_diff = mod.process_video(
        video_path, solution_path, best_frame_path,
        frame_rate=1, metric=distance_metric, compare_window=None,
        binarization_threshold=245,
    )

    last_frame = attempt_dir / "eval_last_frame.png"
    extract_last_frame(video_path, last_frame)
    last_diff = mod.process_video(
        video_path, solution_path, last_frame.parent / "eval_last_frame_diffcheck.png",
        frame_rate=10 ** 9, metric=distance_metric, compare_window=None,
        binarization_threshold=245,
    )
    # (frame_rate huge -> effectively only samples frame 0; instead directly diff
    # the extracted last frame against the solution using the same metric fn)
    sol_img = cv2.imread(str(solution_path))
    lf_img = cv2.imread(str(last_frame))
    if sol_img is not None and lf_img is not None:
        if lf_img.shape != sol_img.shape:
            lf_img = cv2.resize(lf_img, (sol_img.shape[1], sol_img.shape[0]))
        last_diff = mod.calculate_difference(lf_img, sol_img, distance_metric, 245)

    def _correct(diff):
        if diff is None or max_diff is None or max_diff == 0:
            return False
        return (diff / max_diff) < match_threshold

    return {
        "last_frame_correct": bool(_correct(last_diff)),
        "major_frame_correct": None,  # not supported by the official code for this family
        "best_frame_correct": bool(_correct(best_diff)),
        "detail": {"best_frame_diff": best_diff, "last_frame_diff": last_diff, "max_diff": max_diff},
    }


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True, help="Folder of generated mp4s, layout from gen_wan22.py")
    ap.add_argument("--data_root", default=str(HERE / "data"))
    ap.add_argument("--repo_root", default=str(DEFAULT_REPO_ROOT))
    ap.add_argument("--variant", required=True, help="Name used for results/<variant>.json")
    ap.add_argument("--results_dir", default=str(HERE / "results"))
    ap.add_argument("--ids", default=None,
                    help="score only these items (one <family>/<type>/<id> per line, e.g. a subset "
                         "of bench/ids/videothinkbench.txt); default: every item under --data_root")
    ap.add_argument("--vp_distance_metric", default="euclidean",
                     choices=["euclidean", "manhattan", "cielab", "coverage"])
    ap.add_argument("--vp_match_threshold", type=float, default=0.05,
                     help="Normalized (0-1) pixel-diff threshold below which a visual-puzzle "
                          "frame counts as matching the solution (our own addition; see README).")
    args = ap.parse_args()

    repo_root = Path(args.repo_root)
    vc_root = repo_root / "VisionCentric"
    vp_root = repo_root / "visual_puzzles"
    if not vc_root.is_dir() or not vp_root.is_dir():
        raise SystemExit(f"repo not found under {repo_root} (expected VisionCentric/ and visual_puzzles/)")

    # puzzle.* modules use relative imports (`from ..base import ...`) so VisionCentric
    # itself (parent of the `puzzle` package) must be on sys.path, and some evaluators
    # (arc_connect) resolve helper scripts via Path.cwd(), so chdir into it too.
    sys.path.insert(0, str(vc_root))
    os.chdir(vc_root)
    # put our bundled ffmpeg on PATH: arc_connect's evaluator shells out to a bare
    # "ffmpeg" for its every-5th-frame extraction.
    os.environ["PATH"] = str(HERE) + os.pathsep + os.environ.get("PATH", "")
    _patch_transcription()

    items = build_items(args.data_root)
    if args.ids:
        keep = {l.strip() for l in open(args.ids) if l.strip()}
        items = [it for it in items if f"{it['family']}/{it['type']}/{it['id']}" in keep]

    per_type_last: Dict[str, List] = defaultdict(list)
    per_type_major: Dict[str, List] = defaultdict(list)
    per_family_last: Dict[str, List] = defaultdict(list)
    per_family_major: Dict[str, List] = defaultdict(list)
    per_type_family: Dict[str, str] = {}
    missing = []
    errors = []

    for item in items:
        video_path = Path(args.videos_dir) / item["family"] / item["type"] / item["id"] / "video_1.mp4"
        type_key = f"{item['family']}/{item['type']}" if item["family"] != "arcagi" else "arcagi"
        per_type_family[type_key] = item["family"]
        if not video_path.exists() or video_path.stat().st_size == 0:
            missing.append(str(video_path))
            continue
        try:
            if item["family"] == "eyeballing":
                res = score_eyeballing(item, video_path, vc_root)
            elif item["family"] == "maze":
                res = score_maze(item, video_path)
            elif item["family"] == "arcagi":
                res = score_arcagi(item, video_path)
            elif item["family"] == "visual_puzzle":
                res = score_visual_puzzle(item, video_path, vp_root, args.vp_distance_metric, args.vp_match_threshold)
            else:
                raise ValueError(item["family"])
        except Exception as e:  # noqa: BLE001
            errors.append({"item": f"{item['family']}/{item['type']}/{item['id']}", "error": repr(e)})
            continue

        per_type_last[type_key].append(res["last_frame_correct"])
        per_family_last[item["family"]].append(res["last_frame_correct"])
        if res.get("major_frame_correct") is not None:
            per_type_major[type_key].append(res["major_frame_correct"])
            per_family_major[item["family"]].append(res["major_frame_correct"])

    def _mean(xs):
        xs = [float(x) for x in xs]
        return sum(xs) / len(xs) if xs else None

    per_type_report = {}
    for type_key in sorted(per_type_last):
        per_type_report[type_key] = {
            "family": per_type_family[type_key],
            "n": len(per_type_last[type_key]),
            "last_frame_acc": _mean(per_type_last[type_key]),
            "major_frame_acc": _mean(per_type_major.get(type_key, [])),
        }

    per_family_report = {}
    for fam in sorted(per_family_last):
        per_family_report[fam] = {
            "n": len(per_family_last[fam]),
            "last_frame_acc": _mean(per_family_last[fam]),
            "major_frame_acc": _mean(per_family_major.get(fam, [])),
        }

    fam_last_vals = [v["last_frame_acc"] for v in per_family_report.values() if v["last_frame_acc"] is not None]
    fam_major_vals = [v["major_frame_acc"] for v in per_family_report.values() if v["major_frame_acc"] is not None]
    vision_centric_mean = {
        "last_frame": _mean(fam_last_vals),   # unweighted mean over the 4 families
        "major_frame": _mean(fam_major_vals) if fam_major_vals else None,
        "note": "unweighted average of the 4 family-level Last-Frame/Major-Frame accuracies "
                "(eyeballing, maze, arcagi, visual_puzzle); visual_puzzle has no official "
                "Major-Frame protocol so it is excluded from major_frame's average.",
    }

    report = {
        "variant": args.variant,
        "videos_dir": str(args.videos_dir),
        "total_items": len(items),
        "missing_videos": len(missing),
        "errors": len(errors),
        "per_type": per_type_report,
        "per_family": per_family_report,
        "vision_centric_mean": vision_centric_mean,
        "missing_video_paths": missing[:50],
        "error_detail": errors[:50],
    }

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{args.variant}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== VideoThinkBench minitest (vision-centric) — variant={args.variant} ===")
    print(f"total items: {len(items)}   missing videos: {len(missing)}   errors: {len(errors)}")
    print()
    print(f"{'type':40s} {'n':>4s} {'last':>7s} {'major':>7s}")
    for type_key, v in per_type_report.items():
        last_s = f"{v['last_frame_acc']*100:5.1f}" if v["last_frame_acc"] is not None else "  n/a"
        major_s = f"{v['major_frame_acc']*100:5.1f}" if v["major_frame_acc"] is not None else "  n/a"
        print(f"{type_key:40s} {v['n']:>4d} {last_s:>7s} {major_s:>7s}")
    print()
    print(f"{'family':40s} {'n':>4s} {'last':>7s} {'major':>7s}")
    for fam, v in per_family_report.items():
        last_s = f"{v['last_frame_acc']*100:5.1f}" if v["last_frame_acc"] is not None else "  n/a"
        major_s = f"{v['major_frame_acc']*100:5.1f}" if v["major_frame_acc"] is not None else "  n/a"
        print(f"{fam:40s} {v['n']:>4d} {last_s:>7s} {major_s:>7s}")
    print()
    lf = vision_centric_mean["last_frame"]
    mf = vision_centric_mean["major_frame"]
    print(f"vision-centric mean: last_frame={lf*100:.1f}" if lf is not None else "vision-centric mean: last_frame=n/a",
          f" major_frame={mf*100:.1f}" if mf is not None else " major_frame=n/a")
    print(f"\nwrote {out_path}")
    if errors:
        print(f"\n{len(errors)} item(s) errored, e.g.:")
        for e in errors[:5]:
            print(f"  {e['item']}: {e['error']}")


if __name__ == "__main__":
    main()
