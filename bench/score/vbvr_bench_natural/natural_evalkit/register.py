"""Geometric registration of a generated frame onto the ground truth's camera.

The natural ground truth is rendered from a fixed camera, so every change it shows
is the task. A generated clip is not: an image-to-video model creeps, dollies and
jitters the camera, and a pixel-wise comparison reads that as change everywhere
(the battery's camera controls cost a correct clip ~0.4). Each generated frame is
therefore mapped onto the ground truth's first frame by a similarity transform
(rotation, uniform scale, translation).

The fit tracks corner points of the ground truth's static region (the part the task
leaves alone) into the frame with pyramidal Lucas-Kanade flow, keeps the points whose
backward track returns to where they started, and fits the transform with RANSAC,
which discards whatever the task moves across them. Both images are normalised to
zero mean and unit spread first, so exposure drift and flicker do not bias the flow.
Tracking suits the small motions a generator's camera makes and works on smooth
surfaces where descriptor matching finds too few corners.

Pixels the warp brings in from outside the generated frame are filled from the
ground truth's *first* frame: they carry no evidence, and first-frame content reads
as "nothing happened here" rather than handing out the answer. An exact copy of a
ground-truth frame tracks with zero flow, registers to the identity and is returned
untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

MAX_POINTS = 600
MIN_POINTS = 12
FB_TOLERANCE_PX = 1.0
"""A point is kept only if its backward track lands this close to where it started."""
RANSAC_PX = 1.5
MAX_SHIFT_FRAC = 0.10
"""A fitted centre shift beyond this share of the frame side is a failed fit, not a camera."""
SCALE_RANGE = (0.9, 1.1)
MAX_ROTATION_DEG = 5.0
IDENTITY_PX = 0.25
"""A transform that moves no pixel by more than this is treated as the identity."""
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)


@dataclass
class Anchor:
    """What a frame is registered against: the GT first frame's static-region corners."""

    gray: np.ndarray
    points: np.ndarray
    fill_bgr: np.ndarray


def _normalised_gray(bgr: np.ndarray) -> np.ndarray:
    """Grayscale with zero mean and unit spread, mapped to uint8 (exposure-invariant)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = (g - float(g.mean())) / (float(g.std()) + 1e-3)
    return np.clip(g * 40.0 + 128.0, 0, 255).astype(np.uint8)


def build_anchor(first_bgr: np.ndarray, static_mask: np.ndarray) -> Optional[Anchor]:
    """Corners to track, or ``None`` when the static region is too small or featureless."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.erode(static_mask.astype(np.uint8) * 255, kernel)
    if int((mask > 0).sum()) < 0.1 * mask.size:
        return None
    gray = _normalised_gray(first_bgr)
    pts = cv2.goodFeaturesToTrack(
        gray, maxCorners=MAX_POINTS, qualityLevel=0.003, minDistance=8, mask=mask, blockSize=7
    )
    if pts is None or len(pts) < MIN_POINTS:
        return None
    return Anchor(gray=gray, points=pts.astype(np.float32), fill_bgr=first_bgr)


def _plausible(m: np.ndarray, size: int, info: Dict[str, float]) -> bool:
    """A camera move, not a failed fit: bounded scale, rotation and centre shift."""
    scale = float(np.hypot(m[0, 0], m[1, 0]))
    rot = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    centre = np.array([size / 2.0, size / 2.0, 1.0])
    shift = float(np.hypot(*(m @ centre - centre[:2])))
    info.update(scale=scale, rotation_deg=rot, shift_px=shift)
    return (
        SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]
        and abs(rot) <= MAX_ROTATION_DEG
        and shift <= MAX_SHIFT_FRAC * size
    )


def _max_displacement(m: np.ndarray, size: int) -> float:
    corners = np.array([[0, 0, 1], [size, 0, 1], [0, size, 1], [size, size, 1]], dtype=np.float64)
    return float(np.abs(corners @ m.T - corners[:, :2]).max())


def estimate(
    frame_bgr: np.ndarray, anchor: Anchor
) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
    """Similarity transform taking ``frame_bgr`` onto the anchor frame (``None`` if unsure)."""
    size = frame_bgr.shape[0]
    info: Dict[str, float] = {"tracked": 0.0, "inliers": 0.0}
    gray = _normalised_gray(frame_bgr)
    p0 = anchor.points
    p1, st, _ = cv2.calcOpticalFlowPyrLK(anchor.gray, gray, p0, None, **LK_PARAMS)
    if p1 is None:
        return None, info
    back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, anchor.gray, p1, None, **LK_PARAMS)
    fb = np.linalg.norm((back - p0).reshape(-1, 2), axis=1)
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < FB_TOLERANCE_PX)
    info["tracked"] = float(good.sum())
    if good.sum() < MIN_POINTS:
        return None, info
    src, dst = p1[good].reshape(-1, 2), p0[good].reshape(-1, 2)
    cv2.setRNGSeed(0)
    m, inl = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_PX,
        maxIters=2000,
        confidence=0.995,
    )
    if m is None or inl is None:
        return None, info
    n_in = int(inl.sum())
    info["inliers"] = float(n_in)
    if n_in < max(MIN_POINTS, 0.3 * good.sum()):
        return None, info
    return (m if _plausible(m, size, info) else None), info


def register(
    frame_bgr: np.ndarray, anchor: Optional[Anchor]
) -> Tuple[np.ndarray, Dict[str, float]]:
    """``frame_bgr`` resampled onto the ground truth's camera, and the fit's evidence.

    Returns the frame untouched when there is no anchor, the fit is unreliable, or
    the fitted transform is (numerically) the identity.
    """
    if anchor is None:
        return frame_bgr, {"registered": 0.0}
    m, info = estimate(frame_bgr, anchor)
    if m is None:
        info["registered"] = 0.0
        return frame_bgr, info
    h, w = frame_bgr.shape[:2]
    info["max_displacement_px"] = _max_displacement(m, w)
    if info["max_displacement_px"] <= IDENTITY_PX:
        info["registered"] = 0.0
        return frame_bgr, info
    warped = cv2.warpAffine(frame_bgr, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    valid = cv2.warpAffine(
        np.full((h, w), 255, np.uint8), m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0
    )
    # the warp blends the frame's edge with the black border: treat that seam as a hole too
    hole = cv2.erode(valid, np.ones((5, 5), np.uint8)) < 255
    if hole.any():
        warped[hole] = anchor.fill_bgr[hole]
    info["registered"] = 1.0
    return warped, info
