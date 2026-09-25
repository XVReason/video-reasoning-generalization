"""Change-field detection: where and when a natural clip differs from its start.

A fixed-camera natural render changes only where the task acts, so the pixels
that differ from the first frame *are* the task's footprint. This module turns
that into masks, connected components and per-frame motion centroids without
any colour threshold: the change threshold adapts to the frame's own noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .video import delta_e

ABS_THRESHOLD = 12.0
"""Minimum Lab distance (OpenCV scale) a pixel must move to count as changed."""

NOISE_K = 6.0
"""Multiplier on the robust noise estimate that raises the threshold on noisy clips."""

THRESHOLD_CAP = 40.0
"""Ceiling on the adaptive threshold: when most of the frame changes the robust noise
estimate is no longer noise, and an uncapped threshold cuts through the change itself."""

GT_THRESHOLD = 8.0
"""Floor used for the ground-truth render's own change field (a clean render has no
generation noise, so a faint mark should still count)."""


@dataclass
class Component:
    """One connected region of a change mask."""

    centroid: Tuple[float, float]
    area: int
    bbox: Tuple[int, int, int, int]
    weight: float = 0.0

    def to_dict(self) -> dict:
        """Serialise to plain Python types."""
        return {
            "centroid": [float(self.centroid[0]), float(self.centroid[1])],
            "area": int(self.area),
            "bbox": [int(v) for v in self.bbox],
            "weight": float(self.weight),
        }


@dataclass
class ChangeField:
    """The change of a clip's last frame relative to its first."""

    mask: np.ndarray
    components: List[Component] = field(default_factory=list)
    threshold: float = ABS_THRESHOLD

    @property
    def area(self) -> int:
        """Number of changed pixels."""
        return int(self.mask.sum())


def change_threshold(de: np.ndarray, floor: float = ABS_THRESHOLD) -> float:
    """Adaptive threshold: ``floor`` at least, k x robust noise at most ``THRESHOLD_CAP``."""
    sub = de[::2, ::2]
    med = float(np.median(sub))
    mad = float(np.median(np.abs(sub - med))) * 1.4826
    return max(floor, min(med + NOISE_K * mad, THRESHOLD_CAP))


def change_mask(
    lab: np.ndarray,
    ref_lab: np.ndarray,
    min_area: int = 12,
    threshold: Optional[float] = None,
    de: Optional[np.ndarray] = None,
    floor: float = ABS_THRESHOLD,
) -> Tuple[np.ndarray, float]:
    """Binary mask of pixels that changed between two Lab frames.

    Args:
        lab: Frame under test.
        ref_lab: Reference frame (usually the clip's first frame).
        min_area: Components smaller than this are dropped as noise.
        threshold: Fixed threshold; adaptive when ``None``.
        de: Precomputed ``delta_e(lab, ref_lab)``, to avoid computing it twice.

    Returns:
        ``(mask, threshold_used)`` with ``mask`` boolean.
    """
    if de is None:
        de = delta_e(lab, ref_lab)
    thr = change_threshold(de, floor) if threshold is None else threshold
    raw = (de > thr).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k3)
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k5)
    if min_area > 1:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        raw = keep[labels].astype(np.uint8)
    return raw.astype(bool), float(thr)


def components_of(mask: np.ndarray, weights: Optional[np.ndarray] = None) -> List[Component]:
    """Connected components of a boolean mask, largest first."""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    out: List[Component] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        weight = float(weights[labels == i].sum()) if weights is not None else float(area)
        out.append(
            Component(
                centroid=(float(cents[i][0]), float(cents[i][1])),
                area=int(area),
                bbox=(int(x), int(y), int(x + w), int(y + h)),
                weight=weight,
            )
        )
    out.sort(key=lambda c: c.area, reverse=True)
    return out


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a boolean mask by a circular radius in pixels."""
    if radius <= 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def change_field(
    last_lab: np.ndarray, first_lab: np.ndarray, min_area: int = 12, floor: float = ABS_THRESHOLD
) -> ChangeField:
    """Change of the last frame relative to the first, with its components."""
    de = delta_e(last_lab, first_lab)
    mask, thr = change_mask(last_lab, first_lab, min_area=min_area, de=de, floor=floor)
    comps = components_of(mask, weights=de * mask)
    return ChangeField(mask=mask, components=comps, threshold=thr)


def motion_track(
    labs: Sequence[np.ndarray], min_area: int = 12
) -> List[Optional[Tuple[float, float]]]:
    """Per-frame centroid of consecutive-frame change (``None`` where nothing moves).

    The centroid of the pixels that differ between frame ``t-1`` and ``t`` follows
    whatever is moving. For a single moving object it lags the object by half a
    step; because the ground truth is treated identically, the comparison is
    unbiased. Entry 0 is always ``None``.
    """
    track: List[Optional[Tuple[float, float]]] = [None]
    for t in range(1, len(labs)):
        de = delta_e(labs[t], labs[t - 1])
        mask, _ = change_mask(labs[t], labs[t - 1], min_area=min_area, de=de)
        if not mask.any():
            track.append(None)
            continue
        w = de * mask
        total = float(w.sum())
        if total <= 0:
            track.append(None)
            continue
        ys, xs = np.nonzero(mask)
        cx = float((xs * w[ys, xs]).sum() / total)
        cy = float((ys * w[ys, xs]).sum() / total)
        track.append((cx, cy))
    return track


def motion_energy(labs: Sequence[np.ndarray]) -> np.ndarray:
    """Fraction of pixels changing between consecutive frames (length ``len(labs)``)."""
    out = np.zeros(len(labs), dtype=np.float32)
    for t in range(1, len(labs)):
        mask, _ = change_mask(labs[t], labs[t - 1])
        out[t] = float(mask.mean())
    return out


def displaced_track(
    labs: Sequence[np.ndarray],
    first_lab: np.ndarray,
    start_mask: np.ndarray,
    min_area: int = 40,
) -> List[Optional[Tuple[float, float]]]:
    """Per-frame centroid of change versus the first frame, excluding the start zone.

    For a single moving object this is the object's current position once it has
    left its starting place: the vacated start region is masked out, so only the
    arrived pixels contribute. Frames where nothing has left the start zone read
    ``None``.
    """
    track: List[Optional[Tuple[float, float]]] = []
    for lab in labs:
        de_full = delta_e(lab, first_lab)
        mask, _ = change_mask(lab, first_lab, min_area=min_area, de=de_full)
        mask = mask & ~start_mask
        if not mask.any():
            track.append(None)
            continue
        de = de_full * mask
        total = float(de.sum())
        ys, xs = np.nonzero(mask)
        track.append(
            (float((xs * de[ys, xs]).sum() / total), float((ys * de[ys, xs]).sum() / total))
        )
    return track
