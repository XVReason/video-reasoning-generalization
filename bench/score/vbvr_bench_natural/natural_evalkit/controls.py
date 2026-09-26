"""Control clips for validating the natural evaluators.

Every control is derived from an item's own natural ground-truth clip (and, for
the wrong-instance controls, from a sibling sample of the same family), so the
evaluator is tested on exactly the imagery it will meet. Three kinds:

* **positive / nuisance** clips keep the answer and must not lose score:
  re-encoding, exposure, blur, noise, a different pace, a held ending;
* **negative** clips break the answer and must lose score: frozen, reversed,
  frame-shuffled, the wrong instance (whole clip, or spliced after the correct
  first frame), the right answer shown at once with no process, and the answer
  displaced by half or two object widths;
* **partial** clips stop after 25 / 50 / 75 % of the answer has happened (by
  the ground truth's own progress curve, not by time) and must score in order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .change import GT_THRESHOLD, components_of
from .measures import (
    Reference,
    arrival_components,
    gt_progress_at,
    partial_cut_frame,
    progress_time,
)
from .video import WORK_SIZE, to_lab, to_work

Frames = List[np.ndarray]


@dataclass
class Control:
    """One derived clip with the outcome the evaluator is expected to produce.

    The frames are built on demand by ``make`` and never cached, so a battery
    of ~19 controls holds one clip in memory at a time rather than all of them
    (a 100-frame 1024² clip is ~300 MB; the first cluster run was killed for
    memory when every control was materialised up front).
    """

    name: str
    kind: str
    make: Callable[[], Frames]
    expected: str
    params: Dict[str, object] = field(default_factory=dict)

    @property
    def frames(self) -> Frames:
        """Build this control's frames (a fresh list each call)."""
        return self.make()

    def meta(self) -> Dict[str, object]:
        """Serialisable description (without the frames)."""
        return {
            "name": self.name,
            "kind": self.kind,
            "expected": self.expected,
            "params": self.params,
        }


def _resample(frames: Frames, factor: float) -> Frames:
    n = max(2, int(round(len(frames) * factor)))
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in idx]


def _jpeg(frames: Frames, quality: int) -> Frames:
    out: Frames = []
    for f in frames:
        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, quality])
        out.append(cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else f.copy())
    return out


def _exposure(frames: Frames, gain: float, bias: float) -> Frames:
    return [np.clip(f.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8) for f in frames]


def _blur(frames: Frames, sigma: float) -> Frames:
    return [cv2.GaussianBlur(f, (0, 0), sigma) for f in frames]


def _noise(frames: Frames, sigma: float, rng: np.random.Generator) -> Frames:
    out: Frames = []
    for f in frames:
        n = rng.normal(0.0, sigma, size=f.shape).astype(np.float32)
        out.append(np.clip(f.astype(np.float32) + n, 0, 255).astype(np.uint8))
    return out


def _warp(frame: np.ndarray, dx: float, dy: float, scale: float = 1.0) -> np.ndarray:
    """Translate (pixels) and zoom (about the centre) one frame, reflecting at the border."""
    h, w = frame.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
    m[0, 2] += dx
    m[1, 2] += dy
    return cv2.warpAffine(frame, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _drift(frames: Frames, frac_x: float, frac_y: float) -> Frames:
    """Camera pans steadily, reaching ``frac`` of the frame side by the last frame."""
    n, side = len(frames), frames[0].shape[1]
    return [
        _warp(f, frac_x * side * t / max(1, n - 1), frac_y * side * t / max(1, n - 1))
        for t, f in enumerate(frames)
    ]


def _zoom(frames: Frames, amount: float) -> Frames:
    """Camera dollies in steadily, reaching ``1 + amount`` magnification by the last frame."""
    n = len(frames)
    return [_warp(f, 0.0, 0.0, 1.0 + amount * t / max(1, n - 1)) for t, f in enumerate(frames)]


def _shake(frames: Frames, frac: float, rng: np.random.Generator) -> Frames:
    """Independent per-frame jitter of ``frac`` of the frame side (first frame untouched)."""
    side = frames[0].shape[1]
    jit = rng.normal(0.0, frac * side, size=(len(frames), 2))
    jit[0] = 0.0
    return [_warp(f, float(j[0]), float(j[1])) for f, j in zip(frames, jit)]


def _flicker(frames: Frames, sigma: float, rng: np.random.Generator) -> Frames:
    """Per-frame global gain drawn around 1 (first frame untouched)."""
    gains = 1.0 + rng.normal(0.0, sigma, size=len(frames))
    gains[0] = 1.0
    return [
        np.clip(f.astype(np.float32) * float(g), 0, 255).astype(np.uint8)
        for f, g in zip(frames, gains)
    ]


RETAINED_MIN = 0.8
"""A photometric nuisance is only a nuisance if the answer survives it: an edit that keeps
less than this share of the GT's own change is reported, not graded. Fixed before looking at
outcomes (2026-09-25), by the same rule as the displacement controls (a control that cannot
do what it claims does not grade the evaluator)."""


def answer_retained(
    first_bgr: np.ndarray, last_bgr: np.ndarray, edit: Callable[[Frames], Frames]
) -> float:
    """Share of the GT's own answer that survives a photometric edit, on the GT alone.

    The edit is applied to the GT's first and last frames; the edited first-to-last change
    is projected, per pixel and in Lab, onto the original change and weighted by it (the
    answer's pixels count, the unchanging surround does not). 1 when the answer is intact,
    lower when the edit erases it: x1.15+8 clips and desaturates a faint coloured mark on
    a bright surface (G-161's red shift falls from +16 to +11 in a*). Measured on the GT, so
    it does not depend on the evaluator under test.
    """
    f0, f1 = to_lab(to_work(first_bgr)), to_lab(to_work(last_bgr))
    e0 = to_lab(to_work(edit([first_bgr])[0]))
    e1 = to_lab(to_work(edit([last_bgr])[0]))
    dg, de = f1 - f0, e1 - e0
    g2 = (dg * dg).sum(-1)
    core = np.sqrt(g2) > GT_THRESHOLD
    if not core.any():
        return 1.0
    a = np.clip((de * dg).sum(-1)[core] / np.maximum(g2[core], 1.0), 0.0, 1.0)
    w = np.sqrt(g2[core])
    return float((w * a).sum() / w.sum())


def _hold(frames: Frames, fraction: float) -> Frames:
    k = max(1, int(round(len(frames) * fraction)))
    return list(frames) + [frames[-1]] * k


def _partial(frames: Frames, ref: Reference, level: float) -> Tuple[Frames, int]:
    """Stop the clip after ``level`` of the answer and hold the last shown frame.

    For a family that moves things the answer accrues along the path, so the
    cut is by time. For a family whose answer appears or transforms in place,
    the cut is where the ground truth's own arrival-zone progress first reaches
    the level, so a marker that appears at frame 10 of 25 is cut before, at and
    after its appearance rather than at arbitrary times.
    """
    k = partial_cut_frame(ref, level, len(frames))
    return list(frames[: k + 1]) + [frames[k]] * (len(frames) - k - 1), k


SHIFT_CAP_FRAC = {0.5: 0.0625, 2.0: 0.25}
"""Cap on the displacement, as a fraction of the frame side, per ``widths`` setting. Without
it a wide answer (G-21's 446-px component) asked for a ~900-px move, its patch could not
stay in the frame and only a stray corner patch moved: the control showed the right answer."""

MIN_MOVED_FRAC = 0.8
"""A displacement control is valid only if it moves this share of the answer's change."""

MAX_LANDING_OVERLAP = 0.3
"""A two-width control is valid only if the moved answer lands mostly off the correct one."""


def _unit_direction(ref: Reference, comp_bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """Start-to-arrival direction (x to the right when nothing leaves a start zone)."""
    x0, y0, x1, y1 = comp_bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    start_comps = components_of(ref.start_zone)
    vx, vy = (
        (cx - start_comps[0].centroid[0], cy - start_comps[0].centroid[1])
        if start_comps
        else (1.0, 0.0)
    )
    norm = float(np.hypot(vx, vy))
    if norm < 1e-3:
        return 1.0, 0.0
    return vx / norm, vy / norm


def _shift_plan(
    frame_shape: Tuple[int, ...], n_frames: int, ref: Reference, widths: float
) -> Optional[Dict[str, object]]:
    """Geometry of a displaced-answer control, or ``None`` when nothing can be moved.

    Every arrival component (up to eight, largest first) is moved by the same vector:
    ``widths`` times the largest component's width, capped at :data:`SHIFT_CAP_FRAC` of
    the frame side, from the frame at which the ground truth's answer has arrived.
    Directions are tried in order (onward along start-to-arrival, back, and the two
    perpendiculars); the first that keeps :data:`MIN_MOVED_FRAC` of the answer's change
    inside the frame (and, for the two-width control, lands at most
    :data:`MAX_LANDING_OVERLAP` of it on the correct answer) is used. A plan that meets
    neither is still returned with ``valid=False``: it is scored and reported but does
    not grade the evaluator, because a negative control that leaves the answer in place
    is not a negative.
    """
    comps = arrival_components(ref)
    if not comps:
        return None
    x0, y0, x1, y1 = comps[0].bbox
    width = max(x1 - x0, y1 - y0, 8)
    mag = min(widths * width, SHIFT_CAP_FRAC.get(widths, 0.25) * WORK_SIZE)
    ux, uy = _unit_direction(ref, comps[0].bbox)
    field = ref.arrival_zone & ref.field.mask
    total = float(sum(c.area for c in comps)) or 1.0
    h, w = frame_shape[:2]
    sx, sy = w / WORK_SIZE, h / WORK_SIZE
    pad = int(round(0.02 * WORK_SIZE))
    gross = widths >= 1.0
    best: Optional[Dict[str, object]] = None
    for name, (vx, vy) in (
        ("onward", (ux, uy)),
        ("back", (-ux, -uy)),
        ("left", (uy, -ux)),
        ("right", (-uy, ux)),
    ):
        dx, dy = int(round(vx * mag)), int(round(vy * mag))
        if dx == 0 and dy == 0:
            continue
        DX, DY = int(round(dx * sx)), int(round(dy * sy))
        patches: List[Tuple[int, int, int, int]] = []
        boxes: List[List[int]] = []
        src = np.zeros_like(field)
        dst = np.zeros_like(field)
        moved = 0.0
        for comp in comps[:8]:
            bx0, by0, bx1, by1 = comp.bbox
            bx0, by0 = max(0, bx0 - pad), max(0, by0 - pad)
            bx1, by1 = min(WORK_SIZE, bx1 + pad), min(WORK_SIZE, by1 + pad)
            X0, Y0, X1, Y1 = int(bx0 * sx), int(by0 * sy), int(bx1 * sx), int(by1 * sy)
            if X0 + DX < 0 or Y0 + DY < 0 or X1 + DX > w or Y1 + DY > h:
                continue
            patches.append((X0, Y0, X1, Y1))
            boxes.append([bx0, by0, bx1, by1])
            src[by0:by1, bx0:bx1] = True
            dst[max(0, by0 + dy) : by1 + dy, max(0, bx0 + dx) : bx1 + dx] = True
            moved += comp.area
        if not patches:
            continue
        moved_frac = moved / total
        # share of the moved answer that lands back on the correct answer (its own
        # footprint included: a move shorter than the answer is wide leaves it in place)
        landing = float((field & dst).sum()) / max(1.0, float((field & src).sum()))
        valid = moved_frac >= MIN_MOVED_FRAC and (not gross or landing <= MAX_LANDING_OVERLAP)
        plan = {
            "widths": widths,
            "object_width_px": int(width),
            "shift_px_work": [dx, dy],
            "direction": name,
            "moved_frac": float(moved_frac),
            "landing_overlap": float(landing),
            "valid": bool(valid),
            "bbox_work": boxes,
            "n_patches": len(patches),
            "_patches": patches,
            "_shift": (DX, DY),
        }
        if valid:
            best = plan
            break
        if best is None or moved_frac - landing > float(best["moved_frac"]) - float(
            best["landing_overlap"]
        ):
            best = plan
    if best is None:
        return None
    best["from_frame"] = int(round(progress_time(ref, 0.9) * (n_frames - 1)))
    return best


def _apply_shift(frames: Frames, plan: Dict[str, object]) -> Frames:
    """Cut the arrived patches, fill the holes from the first frame, paste them displaced."""
    patches = plan["_patches"]  # type: ignore[assignment]
    DX, DY = plan["_shift"]  # type: ignore[misc]
    k = int(plan["from_frame"])  # type: ignore[arg-type]
    out: Frames = []
    for i, f in enumerate(frames):
        if i < k:
            out.append(f)
            continue
        g = f.copy()
        cut = [f[Y0:Y1, X0:X1].copy() for (X0, Y0, X1, Y1) in patches]
        for X0, Y0, X1, Y1 in patches:
            g[Y0:Y1, X0:X1] = frames[0][Y0:Y1, X0:X1]
        for (X0, Y0, X1, Y1), patch in zip(patches, cut):
            g[Y0 + DY : Y1 + DY, X0 + DX : X1 + DX] = patch
        out.append(g)
    return out


def make_controls(
    gt_frames: Sequence[np.ndarray],
    ref: Reference,
    other_frames: Optional[Sequence[np.ndarray]] = None,
    seed: int = 20260924,
    extra: Sequence[str] = (),
    only: Optional[Sequence[str]] = None,
) -> List[Control]:
    """Build the full battery for one item.

    Args:
        gt_frames: The item's natural ground-truth frames (native resolution).
        ref: The reference built from those frames.
        other_frames: A sibling sample's ground-truth frames, for the
            wrong-instance controls (skipped when ``None``).
        seed: Random seed for the noise and shuffle controls.
        extra: Optional control groups beyond the standard battery; ``"camera"``
            adds the generation-style camera nuisances (:data:`CAMERA_NUISANCES`).
        only: If given, keep only the controls with these names.
    """
    rng = np.random.default_rng(seed)
    frames = list(gt_frames)
    n = len(frames)
    noise_seed = int(rng.integers(0, 2**31 - 1))
    perm = rng.permutation(n)
    exposure_retained = answer_retained(frames[0], frames[-1], lambda f: _exposure(f, 1.15, 8.0))
    controls: List[Control] = [
        Control("identity", "positive", lambda: list(frames), "ceiling"),
        Control("reencode", "nuisance", lambda: _jpeg(frames, 45), "hold", {"jpeg_quality": 45}),
        Control(
            "exposure",
            "nuisance",
            lambda: _exposure(frames, 1.15, 8.0),
            "hold",
            {
                "gain": 1.15,
                "bias": 8,
                "answer_retained": exposure_retained,
                "valid": bool(exposure_retained >= RETAINED_MIN),
            },
        ),
        Control("blur", "nuisance", lambda: _blur(frames, 1.5), "hold", {"sigma_px": 1.5}),
        Control(
            "noise",
            "nuisance",
            lambda: _noise(frames, 6.0, np.random.default_rng(noise_seed)),
            "hold",
            {"sigma": 6.0, "seed": noise_seed},
        ),
        Control("speed_fast", "nuisance", lambda: _resample(frames, 0.8), "hold", {"factor": 0.8}),
        Control(
            "speed_slow", "nuisance", lambda: _resample(frames, 1.25), "hold", {"factor": 1.25}
        ),
        Control("hold_end", "nuisance", lambda: _hold(frames, 0.2), "hold", {"fraction": 0.2}),
        Control("frozen", "negative", lambda: [frames[0]] * n, "drop"),
        Control("reversed", "negative", lambda: frames[::-1], "drop"),
        Control(
            "still_answer",
            "diagnostic",
            lambda: [frames[0]] + [frames[-1]] * (n - 1),
            "process_only",
        ),
        Control("shuffled", "negative", lambda: [frames[i] for i in perm], "drop", {"seed": seed}),
    ]
    for level in (0.25, 0.5, 0.75):
        _, k = _partial(frames, ref, level)
        controls.append(
            Control(
                f"partial_{int(level * 100):02d}",
                "partial",
                lambda level=level: _partial(frames, ref, level)[0],
                "monotone",
                # the GT's own progress at the cut: a task whose answer is not reached
                # monotonically (a sliding puzzle moves tiles away and back) cannot
                # expect partial clips cut by time to score in order
                {"cut_frame": k, "level": level, "gt_progress": gt_progress_at(ref, k, n)},
            )
        )
    for widths, name, expected in (
        (0.5, "shifted_half", "drop_subtle"),
        (2.0, "shifted_two", "drop"),
    ):
        plan = _shift_plan(frames[0].shape, n, ref, widths)
        if plan is not None:
            params = {k: v for k, v in plan.items() if not k.startswith("_")}
            controls.append(
                Control(
                    name, "negative", lambda plan=plan: _apply_shift(frames, plan), expected, params
                )
            )
    if other_frames is not None and len(other_frames) > 1:
        other = list(other_frames)
        idx = np.linspace(1, len(other) - 1, max(1, n - 1)).round().astype(int)
        controls.append(Control("wrong_instance", "negative", lambda: list(other), "drop"))
        controls.append(
            Control(
                "wrong_splice", "negative", lambda: [frames[0]] + [other[i] for i in idx], "drop"
            )
        )
    if "camera" in extra:
        # what an image-to-video generator does to a correct answer: the camera creeps,
        # dollies, jitters and the exposure flickers, while the task plays out unchanged
        cam_seed = int(rng.integers(0, 2**31 - 1))
        controls += [
            Control(
                "camera_drift",
                "nuisance_camera",
                lambda: _drift(frames, 0.015, 0.009),
                "hold",
                {"frac_x": 0.015, "frac_y": 0.009},
            ),
            Control(
                "camera_zoom",
                "nuisance_camera",
                lambda: _zoom(frames, 0.03),
                "hold",
                {"amount": 0.03},
            ),
            Control(
                "camera_shake",
                "nuisance_camera",
                lambda: _shake(frames, 0.004, np.random.default_rng(cam_seed)),
                "hold",
                {"frac": 0.004, "seed": cam_seed},
            ),
            Control(
                "flicker",
                "nuisance_camera",
                lambda: _flicker(frames, 0.04, np.random.default_rng(cam_seed + 1)),
                "hold",
                {"sigma": 0.04, "seed": cam_seed + 1},
            ),
        ]
    if only is not None:
        keep = set(only)
        controls = [c for c in controls if c.name in keep]
    return controls


CONTROL_ORDER = [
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
"""Display order of the controls in reports."""

GROSS_NEGATIVES = ["frozen", "reversed", "wrong_instance", "wrong_splice", "shifted_two"]
"""Controls whose last frame is not the answer: the final-state credit must go."""
PROCESS_NEGATIVES = ["shuffled"]
"""Controls whose last frame may still be the answer but whose process is wrong."""
SUBTLE_NEGATIVES = ["shifted_half"]
NUISANCES = ["reencode", "exposure", "blur", "noise", "speed_fast", "speed_slow", "hold_end"]
CAMERA_NUISANCES = ["camera_drift", "camera_zoom", "camera_shake", "flicker"]
"""Generation-style nuisances (``extra=("camera",)``): reported, not yet gating."""
