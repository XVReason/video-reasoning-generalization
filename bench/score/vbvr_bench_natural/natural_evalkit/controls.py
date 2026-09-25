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

from .change import components_of
from .measures import Reference, arrival_components, partial_cut_frame, progress_time
from .video import WORK_SIZE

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


def _shift_vector(
    ref: Reference, comp_bbox: Tuple[int, int, int, int], widths: float
) -> Tuple[int, int, int]:
    """Displacement (dx, dy) in working pixels and the object width used."""
    x0, y0, x1, y1 = comp_bbox
    width = max(x1 - x0, y1 - y0, 8)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    start_comps = components_of(ref.start_zone)
    if start_comps:
        sx, sy = start_comps[0].centroid
        vx, vy = cx - sx, cy - sy
    else:
        vx, vy = 1.0, 0.0
    norm = float(np.hypot(vx, vy))
    if norm < 1e-3:
        vx, vy, norm = 1.0, 0.0, 1.0
    ux, uy = vx / norm, vy / norm
    mag = widths * width
    dx, dy = ux * mag, uy * mag
    # keep the displaced patch inside the frame: flip direction if needed
    if not (0 <= x0 + dx and x1 + dx <= WORK_SIZE and 0 <= y0 + dy and y1 + dy <= WORK_SIZE):
        dx, dy = -dx, -dy
    if not (0 <= x0 + dx and x1 + dx <= WORK_SIZE and 0 <= y0 + dy and y1 + dy <= WORK_SIZE):
        dx, dy = ux * mag * 0.5, uy * mag * 0.5
    return int(round(dx)), int(round(dy)), int(width)


def _shift_plan(
    frame_shape: Tuple[int, ...], n_frames: int, ref: Reference, widths: float
) -> Optional[Dict[str, object]]:
    """Geometry of a displaced-answer control, or ``None`` when it cannot be built.

    Every arrival component (up to eight, largest first) is moved by ``widths``
    times the largest component's width along the start-to-arrival direction
    (flipped or halved if the largest patch would leave the frame), from the
    frame at which the ground truth's answer has arrived. Components whose
    displaced patch would leave the frame stay where they are.
    """
    comps = arrival_components(ref)
    if not comps:
        return None
    dx, dy, width = _shift_vector(ref, comps[0].bbox, widths)
    if dx == 0 and dy == 0:
        return None
    h, w = frame_shape[:2]
    sx, sy = w / WORK_SIZE, h / WORK_SIZE
    pad = int(round(0.02 * WORK_SIZE))
    DX, DY = int(round(dx * sx)), int(round(dy * sy))
    patches: List[Tuple[int, int, int, int]] = []
    boxes: List[List[int]] = []
    for comp in comps[:8]:
        x0, y0, x1, y1 = comp.bbox
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(WORK_SIZE, x1 + pad), min(WORK_SIZE, y1 + pad)
        X0, Y0, X1, Y1 = int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)
        if X0 + DX < 0 or Y0 + DY < 0 or X1 + DX > w or Y1 + DY > h:
            continue
        patches.append((X0, Y0, X1, Y1))
        boxes.append([x0, y0, x1, y1])
    if not patches:
        return None
    k = int(round(progress_time(ref, 0.9) * (n_frames - 1)))
    return {
        "widths": widths,
        "object_width_px": int(width),
        "shift_px_work": [dx, dy],
        "from_frame": k,
        "bbox_work": boxes,
        "n_patches": len(patches),
        "_patches": patches,
        "_shift": (DX, DY),
    }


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
) -> List[Control]:
    """Build the full battery for one item.

    Args:
        gt_frames: The item's natural ground-truth frames (native resolution).
        ref: The reference built from those frames.
        other_frames: A sibling sample's ground-truth frames, for the
            wrong-instance controls (skipped when ``None``).
        seed: Random seed for the noise and shuffle controls.
    """
    rng = np.random.default_rng(seed)
    frames = list(gt_frames)
    n = len(frames)
    noise_seed = int(rng.integers(0, 2**31 - 1))
    perm = rng.permutation(n)
    controls: List[Control] = [
        Control("identity", "positive", lambda: list(frames), "ceiling"),
        Control("reencode", "nuisance", lambda: _jpeg(frames, 45), "hold", {"jpeg_quality": 45}),
        Control(
            "exposure",
            "nuisance",
            lambda: _exposure(frames, 1.15, 8.0),
            "hold",
            {"gain": 1.15, "bias": 8},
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
                {"cut_frame": k, "level": level},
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
