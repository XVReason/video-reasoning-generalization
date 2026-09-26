"""Natural-domain evaluators with the VBVR-EvalKit's calling contract.

``evaluator.evaluate(eval_info, task_specific_only=True)`` returns
``{"score", "dimensions", "details"}`` exactly as the EvalKit's
``BaseEvaluator`` does, and every subclass implements
``_evaluate_task_specific(video_frames, gt_frames, gt_first_frame,
gt_final_frame, eval_info)`` with the same signature. What changes is inside:
the ground-truth natural clip is turned into a :class:`Reference` and the
generated clip is measured against it.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple, Type

import numpy as np

from .measures import CURVE_POINTS, Reference, Track, build_reference, measure
from .specs import FAMILY_SPECS, family_weights
from .video import MAX_FRAMES, load_image, read_frames, resample_indices

_REFERENCE_CACHE: "OrderedDict[str, Reference]" = OrderedDict()
_REFERENCE_CACHE_SIZE = 8
"""Items are scored one after another (battery controls, runner videos), so a few suffice;
each reference holds ~20 MB, and 64 of them per worker would not fit a 22-worker Job."""


def cached_reference(
    gt_video_path: str, gt_frames: Sequence[np.ndarray], dynamic: Optional[bool]
) -> Reference:
    """Build (or fetch) the reference for a ground-truth clip, keyed by its path."""
    key = f"{gt_video_path}|{dynamic}"
    ref = _REFERENCE_CACHE.get(key)
    if ref is None:
        ref = build_reference(gt_frames, dynamic=dynamic)
        _REFERENCE_CACHE[key] = ref
        if len(_REFERENCE_CACHE) > _REFERENCE_CACHE_SIZE:
            _REFERENCE_CACHE.popitem(last=False)
    return ref


def prime_reference(gt_video_path: str, dynamic: Optional[bool], ref: Reference) -> None:
    """Put an already-built reference in the cache (the battery builds one per item)."""
    _REFERENCE_CACHE[f"{gt_video_path}|{dynamic}"] = ref
    while len(_REFERENCE_CACHE) > _REFERENCE_CACHE_SIZE:
        _REFERENCE_CACHE.popitem(last=False)


def clear_reference_cache() -> None:
    """Drop every cached reference (used by tests and long batch runs)."""
    _REFERENCE_CACHE.clear()


class NaturalBaseEvaluator(ABC):
    """Base class mirroring the EvalKit's ``BaseEvaluator`` for natural clips."""

    def __init__(self, family: str, device: str = "cpu") -> None:
        self.family = family
        self.device = device
        self.task_name = family
        self.weights = family_weights(family)
        self._last_task_details: Dict[str, object] = {}

    def evaluate(self, eval_info: Dict[str, object], **kwargs: object) -> Dict[str, object]:
        """Score one generated video (EvalKit contract).

        Args:
            eval_info: Must hold ``video_path`` and ``gt_video_path``; may hold
                ``gt_first_frame``/``gt_final_frame`` image paths, ``dynamic``
                and ``state_path``.
            **kwargs: ``task_specific_only`` is accepted for compatibility; the
                natural evaluators always return the task-specific score.
        """
        result: Dict[str, object] = {"score": 0.0, "dimensions": {}, "details": {}}
        try:
            video_frames = read_frames(str(eval_info["video_path"]), MAX_FRAMES)
            gt_frames = read_frames(str(eval_info.get("gt_video_path") or ""), MAX_FRAMES)
            gt_first = load_image(str(eval_info.get("gt_first_frame") or ""))
            gt_final = load_image(str(eval_info.get("gt_final_frame") or ""))
            if gt_first is None and gt_frames:
                gt_first = gt_frames[0]
            if gt_final is None and gt_frames:
                gt_final = gt_frames[-1]
            result["details"]["video_frame_count"] = len(video_frames)
            result["details"]["gt_frame_count"] = len(gt_frames)
            if not video_frames:
                result["error"] = "no frames decoded from generated video"
                return result
            if not gt_frames:
                result["error"] = "no frames decoded from ground-truth video"
                return result
            score = self._evaluate_task_specific(
                video_frames, gt_frames, gt_first, gt_final, eval_info
            )
            score = float(max(0.0, min(1.0, score)))
            result["score"] = score
            result["dimensions"] = {"task_specific": score}
            result["details"]["task_specific_details"] = self._last_task_details
            result["details"]["task_specific_only"] = True
        except Exception as exc:  # noqa: BLE001 - mirror the EvalKit: never raise from scoring
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["score"] = 0.0
        return result

    def score_frames(
        self,
        video_frames: List[np.ndarray],
        gt_frames: List[np.ndarray],
        eval_info: Dict[str, object],
    ) -> Dict[str, object]:
        """Score already-decoded frames (used by the validation battery).

        Same result shape as :meth:`evaluate`; the ground truth's first and
        last frames stand in for the PNGs.
        """
        result: Dict[str, object] = {"score": 0.0, "dimensions": {}, "details": {}}
        try:
            self._last_task_details = {}
            score = self._evaluate_task_specific(
                list(video_frames), list(gt_frames), gt_frames[0], gt_frames[-1], eval_info
            )
            score = float(max(0.0, min(1.0, score)))
            result["score"] = score
            result["dimensions"] = {"task_specific": score}
            result["details"]["task_specific_details"] = self._last_task_details
        except Exception as exc:  # noqa: BLE001
            result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    @abstractmethod
    def _evaluate_task_specific(
        self,
        video_frames: List[np.ndarray],
        gt_frames: List[np.ndarray],
        gt_first_frame: Optional[np.ndarray],
        gt_final_frame: Optional[np.ndarray],
        eval_info: Dict[str, object],
    ) -> float:
        """Family-specific scoring; must set ``self._last_task_details``."""

    def reference(self, gt_frames: Sequence[np.ndarray], eval_info: Dict[str, object]) -> Reference:
        """The cached reference for this item's ground truth."""
        dynamic = eval_info.get("dynamic")
        return cached_reference(
            str(eval_info.get("gt_video_path") or id(gt_frames)),
            gt_frames,
            None if dynamic is None else bool(dynamic),
        )

    def combine(self, components: Dict[str, float]) -> float:
        """Weighted sum of the natural components with this family's EvalKit weights."""
        return float(sum(self.weights[k] * float(components.get(k, 0.0)) for k in self.weights))


class GenericNaturalEvaluator(NaturalBaseEvaluator):
    """The default: change-field measurements weighted by the family's EvalKit criteria."""

    def _evaluate_task_specific(
        self,
        video_frames: List[np.ndarray],
        gt_frames: List[np.ndarray],
        gt_first_frame: Optional[np.ndarray],
        gt_final_frame: Optional[np.ndarray],
        eval_info: Dict[str, object],
    ) -> float:
        ref = self.reference(gt_frames, eval_info)
        m = measure(video_frames, ref)
        components = {
            "final_state": m.final_state,
            "process": m.process,
            "preservation": m.preservation,
            "no_extra": m.no_extra,
        }
        self._last_task_details = {
            "components": components,
            "weights": self.weights,
            "measurements": m.to_dict(),
        }
        return self.combine(components)


def _defined(track: Track) -> int:
    return sum(1 for p in track if p is not None)


def _path_length(track: Track) -> float:
    pts = [p for p in track if p is not None]
    if len(pts) < 2:
        return 0.0
    return float(sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])))


def _smooth_track(track: Track, window: int = 3) -> List[Tuple[float, float]]:
    pts = [p for p in track if p is not None]
    if len(pts) < window:
        return pts
    arr = np.array(pts, dtype=float)
    kernel = np.ones(window) / window
    xs = np.convolve(arr[:, 0], kernel, mode="valid")
    ys = np.convolve(arr[:, 1], kernel, mode="valid")
    return [(float(x), float(y)) for x, y in zip(xs, ys)]


def count_reversals(track: Track, min_step: float) -> int:
    """Direction reversals along a track (the EvalKit's bounce rule, scale-aware).

    A reversal is counted when the sign of the per-axis displacement flips with
    both displacements larger than ``min_step`` pixels, on a lightly smoothed
    track, so codec jitter does not read as a bounce.
    """
    pts = _smooth_track(track)
    if len(pts) < 3:
        return 0
    bounces = 0
    last_dx: Optional[float] = None
    last_dy: Optional[float] = None
    for a, b in zip(pts[:-1], pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        if abs(dx) >= min_step:
            if last_dx is not None and last_dx * dx < 0:
                bounces += 1
            last_dx = dx
        if abs(dy) >= min_step:
            if last_dy is not None and last_dy * dy < 0:
                bounces += 1
            last_dy = dy
    return bounces


def motion_smoothness(track: Track) -> float:
    """The EvalKit's coefficient-of-variation smoothness score on a track."""
    pts = [p for p in track if p is not None]
    if len(pts) < 3:
        return 1.0
    v = [float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(pts[:-1], pts[1:])]
    mean_v = float(np.mean(v))
    if mean_v < 1:
        return 0.5
    return max(0.0, 1.0 - float(np.std(v)) / mean_v / 2.0)


def waypoint_order_score(gen: Track, ref: Track, radius: float, n_waypoints: int = 12) -> float:
    """Fraction of the reference's waypoints the candidate visits in order.

    Waypoints are evenly spaced along the reference's defined track. The
    candidate must pass within ``radius`` pixels of each, in sequence; a skipped
    waypoint ends the count (the trajectory rule from the Omni error-reduction
    work: replicate the abstract path in order, not the pixels).
    """
    ref_pts = [p for p in ref if p is not None]
    gen_pts = [p for p in gen if p is not None]
    if len(ref_pts) < 2:
        return 1.0
    if not gen_pts:
        return 0.0
    idx = resample_indices(len(ref_pts), min(n_waypoints, len(ref_pts)))
    waypoints = [ref_pts[i] for i in idx]
    hit = 0
    cursor = 0
    for wp in waypoints:
        found = False
        for j in range(cursor, len(gen_pts)):
            if np.hypot(gen_pts[j][0] - wp[0], gen_pts[j][1] - wp[1]) <= radius:
                cursor = j
                found = True
                break
        if not found:
            break
        hit += 1
    return hit / len(waypoints)


def axis_alignment(track: Track, min_step: float) -> float:
    """Fraction of a track's steps that are axis-aligned (up/down/left/right moves)."""
    pts = [p for p in track if p is not None]
    if len(pts) < 2:
        return 1.0
    steps = 0
    aligned = 0
    for a, b in zip(pts[:-1], pts[1:]):
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        if max(dx, dy) < min_step:
            continue
        steps += 1
        if min(dx, dy) / max(dx, dy) < 0.35:
            aligned += 1
    return aligned / steps if steps else 1.0


def endpoint_score(gen: Track, ref: Track, scale: float) -> float:
    """``max(0, 1 - d/scale)`` between the two tracks' last defined points (EvalKit form)."""
    g = [p for p in gen if p is not None]
    r = [p for p in ref if p is not None]
    if not r:
        return 1.0
    if not g:
        return 0.0
    d = float(np.hypot(g[-1][0] - r[-1][0], g[-1][1] - r[-1][1]))
    return max(0.0, 1.0 - d / scale)


class NaturalBallBounceEvaluator(NaturalBaseEvaluator):
    """O-15: bounce count, final position, path length and smoothness on the tracked ball.

    Mirrors ``BallBounceEvaluator`` (weights 0.30 / 0.35 / 0.25 / 0.10) with the
    ball located by motion instead of by darkness or Hough circles.
    """

    TASK_WEIGHTS = {"bounce_count": 0.30, "physics": 0.35, "trajectory": 0.25, "smoothness": 0.10}

    def _evaluate_task_specific(
        self,
        video_frames: List[np.ndarray],
        gt_frames: List[np.ndarray],
        gt_first_frame: Optional[np.ndarray],
        gt_final_frame: Optional[np.ndarray],
        eval_info: Dict[str, object],
    ) -> float:
        ref = self.reference(gt_frames, eval_info)
        size = ref.size
        m = measure(video_frames, ref)
        gen_motion, gen_disp = m.tracks
        min_step = 0.01 * size
        gt_b = count_reversals(ref.displaced, min_step)
        gen_b = count_reversals(gen_disp, min_step)
        scores: Dict[str, float] = {}
        if gt_b > 0:
            scores["bounce_count"] = max(0.0, 1.0 - abs(gen_b - gt_b) / gt_b)
        else:
            scores["bounce_count"] = 1.0 if gen_b == 0 else 0.5
        # EvalKit: 1 - dist / 100 px on a ~512 frame; keep the same fraction of the frame.
        endpoint = endpoint_score(gen_disp, ref.displaced, scale=0.2 * size)
        scores["physics"] = (
            endpoint * (1.0 - m.unexpected) if any(p is not None for p in gen_disp) else 0.2
        )
        gt_len = _path_length(ref.displaced)
        gen_len = _path_length(gen_disp)
        scores["trajectory"] = (
            min(1.0, gen_len / gt_len) if gt_len > 0 else (1.0 if gen_len == 0 else 0.5)
        )
        scores["smoothness"] = motion_smoothness(gen_disp)
        self._last_task_details = {
            "criteria": scores,
            "bounces": {"gen": gen_b, "gt": gt_b},
            "path_length": {"gen": gen_len, "gt": gt_len},
            "measurements": m.to_dict(),
        }
        return float(sum(scores[k] * self.TASK_WEIGHTS[k] for k in self.TASK_WEIGHTS))


class NaturalRouteEvaluator(NaturalBaseEvaluator):
    """Grid, maze and graph navigation: the agent must visit the route's waypoints in order.

    Covers the families whose EvalKit rule tracks one agent along a path
    (G-13, G-15, G-16, G-18, G-31, G-41, G-45, G-47, O-39). Final-state
    criteria become endpoint accuracy plus the change-field final state;
    process criteria become waypoint order and path-length ratio.
    """

    def _evaluate_task_specific(
        self,
        video_frames: List[np.ndarray],
        gt_frames: List[np.ndarray],
        gt_first_frame: Optional[np.ndarray],
        gt_final_frame: Optional[np.ndarray],
        eval_info: Dict[str, object],
    ) -> float:
        ref = self.reference(gt_frames, eval_info)
        size = ref.size
        m = measure(video_frames, ref)
        gen_motion, gen_disp = m.tracks
        # an agent that hops cell to cell and holds is defined in few consecutive-frame
        # differences; its displaced-object track (position once it has left the start)
        # is denser, so use whichever view of the ground truth carries more of the route
        ref_track, gen_track = ref.track, gen_motion
        if _defined(ref.track) < max(3, 0.2 * len(ref.track)) and _defined(
            ref.displaced
        ) > _defined(ref.track):
            ref_track, gen_track = ref.displaced, gen_disp
        radius = 0.06 * size
        order = waypoint_order_score(gen_track, ref_track, radius)
        w_order = ROUTE_ORDER_WEIGHT.get(self.family, 0.5)
        aligned = axis_alignment(gen_track, 0.02 * size) if self.family in GRID_FAMILIES else 1.0
        endpoint = endpoint_score(gen_track, ref_track, scale=0.2 * size)
        gt_len = _path_length(ref_track)
        gen_len = _path_length(gen_track)
        if gt_len > 0 and gen_len > 0:
            length_ratio = min(gen_len, gt_len) / max(gen_len, gt_len)
        elif gt_len == 0:
            length_ratio = 1.0 if gen_len == 0 else 0.5
        else:
            length_ratio = 0.0
        components = {
            "final_state": 0.5 * m.final_state + 0.5 * endpoint * (1.0 - m.unexpected),
            # the EvalKit's path criteria: path length ratio (optimality) and the
            # route actually followed (legality / block visits / wall avoidance)
            "process": (w_order * order + (1.0 - w_order) * length_ratio) * (0.85 + 0.15 * aligned),
            "preservation": m.preservation,
            "no_extra": m.no_extra,
        }
        self._last_task_details = {
            "components": components,
            "weights": self.weights,
            "route": {
                "waypoint_order": order,
                "order_weight": w_order,
                "axis_alignment": aligned,
                "endpoint": endpoint,
                "length_ratio": length_ratio,
                "gen_path_length": gen_len,
                "gt_path_length": gt_len,
            },
            "measurements": m.to_dict(),
        }
        return self.combine(components)


ROUTE_FAMILIES = {"G-13", "G-15", "G-16", "G-18", "G-31", "G-41", "G-45", "G-47", "O-39"}

ROUTE_ORDER_WEIGHT = {
    # the route itself is the answer: waypoints in sequence, blocks or keys visited, the
    # single corridor through a maze, the edges of a directed graph, the highest-cost cells
    "G-13": 0.6,
    "G-16": 0.6,
    "G-31": 0.6,
    "G-41": 0.6,
    "G-45": 0.6,
    "G-47": 0.6,
    "O-39": 0.6,
    # any shortest / obstacle-free path is a valid answer: the EvalKit scores path length
    "G-18": 0.2,
    "G-15": 0.2,
}
"""Share of the process credit carried by following the reference route in order."""

GRID_FAMILIES = {"G-13", "G-15", "G-16", "G-18", "G-41", "G-45", "G-47", "O-39"}
"""Families whose legal moves are axis-aligned cell hops (the EvalKit's 'movement' rule)."""

FAMILY_EVALUATORS: Dict[str, Type[NaturalBaseEvaluator]] = {"O-15": NaturalBallBounceEvaluator}
FAMILY_EVALUATORS.update({fam: NaturalRouteEvaluator for fam in ROUTE_FAMILIES})


def get_evaluator(family: str, device: str = "cpu") -> NaturalBaseEvaluator:
    """Instantiate the evaluator registered for a family (generic when none is)."""
    if family not in FAMILY_SPECS:
        raise KeyError(f"no EvalKit criteria known for family {family!r}")
    cls = FAMILY_EVALUATORS.get(family, GenericNaturalEvaluator)
    return cls(family, device=device)


def evaluator_kind(family: str) -> str:
    """Name of the evaluator class a family is routed to."""
    return FAMILY_EVALUATORS.get(family, GenericNaturalEvaluator).__name__


def task_family(task_name: str) -> str:
    """Family id from an EvalKit task directory name (``"O-15_ball_bounces..." -> "O-15"``)."""
    return os.path.basename(task_name).split("_", 1)[0]


__all__ = [
    "CURVE_POINTS",
    "FAMILY_EVALUATORS",
    "GenericNaturalEvaluator",
    "NaturalBallBounceEvaluator",
    "NaturalBaseEvaluator",
    "NaturalRouteEvaluator",
    "clear_reference_cache",
    "evaluator_kind",
    "get_evaluator",
    "task_family",
]
