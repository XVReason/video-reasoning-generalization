"""Domain-agnostic measurements of a generated clip against its natural ground truth.

Every measurement is localised to the task's footprint (the region the ground
truth changes) and expressed relative to the ground truth's own first and last
frames, so neither absolute colour nor global rendering style enters a score.

The footprint is split in two. The *start zone* is the part that changes as
soon as the task begins (where something left); the *arrival zone* is the rest
(where something arrived or appeared). A correct clip must empty the start zone
and fill the arrival zone; a wrong instance fills the wrong place; a frozen clip
does neither.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .change import (
    GT_THRESHOLD,
    ChangeField,
    Component,
    change_field,
    change_mask,
    components_of,
    dilate,
    displaced_track,
    motion_track,
)
from .video import (
    WORK_SIZE,
    align_luminance,
    delta_e,
    resample_indices,
    ssim_gray,
    to_lab,
    to_work,
)

CURVE_POINTS = 24
"""Number of normalised time points the progress curve and tracks are compared on."""

ZONE_RADIUS_FRAC = 0.03
"""Tolerance zone around the expected change, as a fraction of the frame side."""

TRACK_SIGMA_FRAC = 0.08
"""Distance scale (fraction of the frame side) for trajectory agreement."""

STATIC_DE_SCALE = 20.0
"""Lab distance outside the task zone that zeroes the static-preservation score."""

ENDPOINT_SCALE_FRAC = 0.2
"""Distance (fraction of the frame side) at which an object's endpoint scores zero."""

TEMPLATE_MIN_NCC = 0.55
"""An object is trackable by appearance only if its template finds itself this well in the GT."""

TEMPLATE_MATCH_FRAC = 0.3
"""A candidate match counts if its NCC is at least this fraction of the template's self-match."""

MIN_GT_AREA = 20
"""A ground truth whose change field is smaller than this (working pixels) is unmeasurable."""

MIN_ARRIVAL_FRAC = 0.1
"""The arrival zone must be at least this share of the zone, else the whole zone is used."""

Track = List[Optional[Tuple[float, float]]]


@dataclass
class ObjectTemplate:
    """A moving object identified by its appearance in the first frame."""

    bbox: Tuple[int, int, int, int]
    start: Tuple[float, float]
    end: Tuple[float, float]
    ncc_self: float

    def to_dict(self) -> Dict[str, object]:
        """Serialise to plain Python types."""
        return {
            "bbox": [int(v) for v in self.bbox],
            "start": [float(self.start[0]), float(self.start[1])],
            "end": [float(self.end[0]), float(self.end[1])],
            "ncc_self": float(self.ncc_self),
        }


@dataclass
class Reference:
    """Everything precomputed from a natural ground-truth clip."""

    first_bgr: np.ndarray
    last_bgr: np.ndarray
    first_lab: np.ndarray
    last_lab: np.ndarray
    field: ChangeField
    zone: np.ndarray
    start_zone: np.ndarray
    arrival_zone: np.ndarray
    static_mask: np.ndarray
    progress_curve: np.ndarray
    track: Track
    displaced: Track
    energy: np.ndarray
    templates: List[ObjectTemplate]
    n_frames: int
    dynamic: bool
    arrival_curve: Optional[np.ndarray] = None
    zone_bbox: Optional[Tuple[int, int, int, int]] = None
    arrival_bbox: Optional[Tuple[int, int, int, int]] = None
    start_bbox: Optional[Tuple[int, int, int, int]] = None
    arrival_curve_full: Optional[np.ndarray] = None
    measurable: bool = True

    @property
    def size(self) -> int:
        """Working frame side in pixels."""
        return int(self.first_lab.shape[0])


@dataclass
class Measurements:
    """Component scores of one generated clip, all in [0, 1], plus raw evidence."""

    first_frame: float = 0.0
    progress: float = 0.0
    arrival: float = 0.0
    departure: float = 0.0
    coverage: float = 0.0
    unexpected: float = 0.0
    object_endpoint: float = -1.0
    final_state: float = 0.0
    no_extra: float = 0.0
    timing: float = 0.0
    monotone: float = 0.0
    trajectory: float = 0.0
    track_coverage: float = 0.0
    static: float = 0.0
    preservation: float = 0.0
    process: float = 0.0
    details: Dict[str, object] = field(default_factory=dict)
    tracks: Tuple[Track, Track] = field(default_factory=lambda: ([], []))

    FIELDS = (
        "first_frame",
        "progress",
        "arrival",
        "departure",
        "coverage",
        "unexpected",
        "object_endpoint",
        "final_state",
        "no_extra",
        "timing",
        "monotone",
        "trajectory",
        "track_coverage",
        "static",
        "preservation",
        "process",
    )

    def to_dict(self) -> Dict[str, object]:
        """Serialise to plain Python types."""
        out: Dict[str, object] = {k: float(getattr(self, k)) for k in self.FIELDS}
        out["details"] = self.details
        return out


def first_frame_score(ssim: float) -> float:
    """The EvalKit's piecewise mapping from first-frame SSIM to a score."""
    if ssim >= 0.95:
        return 1.0
    if ssim >= 0.85:
        return 0.8 + (ssim - 0.85) / 0.10 * 0.2
    if ssim >= 0.70:
        return 0.5 + (ssim - 0.70) / 0.15 * 0.3
    return max(0.0, ssim / 0.70 * 0.5)


def mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """``(y0, y1, x0, x1)`` bounding box of a mask's true pixels, ``None`` if empty."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def progress_in(
    lab: np.ndarray,
    first_lab: np.ndarray,
    last_lab: np.ndarray,
    zone: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    noise: float = 0.0,
) -> float:
    """How far a frame has moved from the first frame toward the last, inside a zone.

    Returns 0 when the zone is empty; a frame identical to the first reads 0
    and one identical to the last reads 1. ``noise`` is the frame's own rendering
    difference from the ground truth measured where nothing should change (see
    :func:`noise_floor`); it is subtracted from both distances so that codec,
    exposure or blur differences, which add the same amount to both, do not pull
    the ratio toward one half. ``bbox`` (the zone's bounding box) only limits the
    computation; it does not change the result.
    """
    if bbox is None:
        bbox = mask_bbox(zone)
    if bbox is None:
        return 0.0
    y0, y1, x0, x1 = bbox
    z = zone[y0:y1, x0:x1]
    sub = lab[y0:y1, x0:x1]
    d0 = max(0.0, float(delta_e(sub, first_lab[y0:y1, x0:x1])[z].mean()) - noise)
    d1 = max(0.0, float(delta_e(sub, last_lab[y0:y1, x0:x1])[z].mean()) - noise)
    return d0 / (d0 + d1 + 1e-6)


def noise_floor(lab: np.ndarray, ref_lab: np.ndarray, static_mask: np.ndarray) -> float:
    """Mean Lab distance to the reference where nothing should differ (strided sample)."""
    sub = static_mask[::3, ::3]
    if sub.sum() < 64:
        return 0.0
    de = delta_e(lab[::3, ::3], ref_lab[::3, ::3])
    # an upper quantile, not the median: a saturated answer region shifts more than a
    # grey floor under the same exposure change, and under-subtracting punishes it
    return float(np.percentile(de[sub], 80))


def _resample_track(track: Track, n: int) -> Track:
    idx = resample_indices(len(track), n)
    return [track[i] for i in idx]


def _onset_zone(
    labs: Sequence[np.ndarray], field_mask: np.ndarray, first_lab: np.ndarray
) -> np.ndarray:
    """Part of the change footprint that is already changed early in the clip.

    Pixels of the final change field that differ from the first frame by the
    time a fifth of the clip has played are where something *left*. For an
    appearing marker there is no early part and the start zone is empty.
    """
    if not field_mask.any() or len(labs) < 3:
        return np.zeros_like(field_mask)
    k = max(1, int(round(0.2 * (len(labs) - 1))))
    early_mask, _ = change_mask(labs[k], first_lab)
    return early_mask & field_mask


def _match_template(gray: np.ndarray, template: np.ndarray) -> Tuple[float, Tuple[float, float]]:
    """Best normalised cross-correlation of a template in a frame: ``(score, centre)``."""
    th, tw = template.shape[:2]
    if th < 4 or tw < 4 or th >= gray.shape[0] or tw >= gray.shape[1]:
        return 0.0, (0.0, 0.0)
    res = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    return float(score), (float(loc[0] + tw / 2.0), float(loc[1] + th / 2.0))


def _gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _object_templates(
    first_bgr: np.ndarray, last_bgr: np.ndarray, start_zone: np.ndarray, size: int
) -> List[ObjectTemplate]:
    """Templates of the objects that leave the start zone, with their GT endpoints.

    Each connected component of the start zone is an object's initial footprint.
    Its first-frame crop is matched in the GT last frame; when the match is
    confident the object is trackable by appearance and its GT endpoint is the
    match location. Components that do not find themselves (rotated, deformed,
    occluded or merged objects) are dropped, so the measure self-validates.
    """
    out: List[ObjectTemplate] = []
    comps = components_of(start_zone)
    g_first, g_last = _gray(first_bgr), _gray(last_bgr)
    min_side = max(6, int(0.015 * size))
    pad = max(2, int(0.01 * size))
    for comp in comps[:12]:
        x0, y0, x1, y1 = comp.bbox
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(size, x1 + pad), min(size, y1 + pad)
        if x1 - x0 < min_side or y1 - y0 < min_side:
            continue
        template = g_first[y0:y1, x0:x1]
        if float(template.std()) < 4.0:
            continue
        score, end = _match_template(g_last, template)
        if score < TEMPLATE_MIN_NCC:
            continue
        start = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        if np.hypot(end[0] - start[0], end[1] - start[1]) < 0.02 * size:
            continue
        out.append(ObjectTemplate(bbox=(x0, y0, x1, y1), start=start, end=end, ncc_self=score))
    return out


def build_reference(
    gt_frames_bgr: Sequence[np.ndarray], dynamic: Optional[bool] = None
) -> Reference:
    """Precompute the oracle from the natural ground-truth frames.

    Args:
        gt_frames_bgr: Ground-truth frames (any resolution, BGR uint8).
        dynamic: Whether the family moves objects (chooses the process measure).
            Inferred from the motion track when ``None``.
    """
    work = [to_work(f) for f in gt_frames_bgr]
    labs = [to_lab(f) for f in work]
    first_lab, last_lab = labs[0], labs[-1]
    fld = change_field(last_lab, first_lab, floor=GT_THRESHOLD)
    measurable = fld.area >= MIN_GT_AREA
    radius = max(2, int(round(ZONE_RADIUS_FRAC * WORK_SIZE)))
    zone = dilate(fld.mask, radius)
    start_core = _onset_zone(labs, fld.mask, first_lab)
    start_zone = dilate(start_core, radius) & zone
    arrival_zone = zone & ~start_zone
    if arrival_zone.sum() < max(MIN_GT_AREA, MIN_ARRIVAL_FRAC * zone.sum()):
        # a sliver left over by the onset split is noise, not an arrival: judge the
        # whole footprint instead (an early-appearing marker lands here too)
        arrival_zone = zone.copy()
        start_zone = np.zeros_like(zone)
        start_core = np.zeros_like(zone)
    static_mask = ~zone
    zone_bbox, arrival_bbox, start_bbox = (
        mask_bbox(zone),
        mask_bbox(arrival_zone),
        mask_bbox(start_zone),
    )
    idx = resample_indices(len(labs), CURVE_POINTS)
    curve = np.array([progress_in(labs[i], first_lab, last_lab, zone, zone_bbox) for i in idx])
    arrival_curve = np.array(
        [progress_in(labs[i], first_lab, last_lab, arrival_zone, arrival_bbox) for i in idx]
    )
    arrival_curve_full = np.array(
        [progress_in(lab, first_lab, last_lab, arrival_zone, arrival_bbox) for lab in labs]
    )
    track = motion_track(labs)
    displaced = displaced_track(labs, first_lab, start_zone)
    energy = np.zeros(0, dtype=np.float32)
    templates = _object_templates(work[0], work[-1], start_core, WORK_SIZE)
    if dynamic is None:
        moving = sum(1 for p in track if p is not None)
        dynamic = moving >= max(3, 0.3 * len(track))
    return Reference(
        first_bgr=work[0],
        last_bgr=work[-1],
        first_lab=first_lab,
        last_lab=last_lab,
        field=fld,
        zone=zone,
        start_zone=start_zone,
        arrival_zone=arrival_zone,
        static_mask=static_mask,
        progress_curve=curve,
        track=track,
        displaced=displaced,
        energy=energy,
        templates=templates,
        n_frames=len(labs),
        dynamic=bool(dynamic),
        arrival_curve=arrival_curve,
        zone_bbox=zone_bbox,
        arrival_bbox=arrival_bbox,
        start_bbox=start_bbox,
        arrival_curve_full=arrival_curve_full,
        measurable=measurable,
    )


def compare_tracks(gen: Track, ref: Track, size: int) -> Tuple[float, float]:
    """Time-normalised agreement of two motion tracks.

    Returns:
        ``(agreement, coverage)``: mean of ``exp(-d / sigma)`` over time points
        where both tracks are defined, times the fraction of the reference's
        defined points at which the candidate is also defined; and that fraction.
    """
    n = CURVE_POINTS
    g = _resample_track(gen, n)
    r = _resample_track(ref, n)
    sigma = TRACK_SIGMA_FRAC * size
    both: List[float] = []
    ref_defined = 0
    gen_defined_at_ref = 0
    for a, b in zip(g, r):
        if b is not None:
            ref_defined += 1
            if a is not None:
                gen_defined_at_ref += 1
                d = float(np.hypot(a[0] - b[0], a[1] - b[1]))
                both.append(float(np.exp(-d / sigma)))
    if ref_defined == 0:
        return 1.0, 1.0
    coverage = gen_defined_at_ref / ref_defined
    agreement = float(np.mean(both)) if both else 0.0
    return agreement * coverage, coverage


def object_endpoints(
    gen_last_bgr: np.ndarray, ref: Reference
) -> Tuple[float, List[Dict[str, object]]]:
    """Per-object endpoint accuracy: each trackable object must end where it ends in the GT.

    Returns ``(-1, [])`` when the reference has no trackable objects.
    """
    if not ref.templates:
        return -1.0, []
    g_first = _gray(ref.first_bgr)
    g_gen = _gray(gen_last_bgr)
    scale = ENDPOINT_SCALE_FRAC * ref.size
    scores: List[float] = []
    evidence: List[Dict[str, object]] = []
    for tpl in ref.templates:
        x0, y0, x1, y1 = tpl.bbox
        template = g_first[y0:y1, x0:x1]
        ncc, found = _match_template(g_gen, template)
        d = float(np.hypot(found[0] - tpl.end[0], found[1] - tpl.end[1]))
        s = max(0.0, 1.0 - d / scale) if ncc >= TEMPLATE_MATCH_FRAC * tpl.ncc_self else 0.0
        scores.append(s)
        evidence.append(
            {
                "ncc": ncc,
                "found": [found[0], found[1]],
                "expected": list(tpl.end),
                "distance": d,
                "score": s,
            }
        )
    return float(np.mean(scores)), evidence


def measure(gen_frames_bgr: Sequence[np.ndarray], ref: Reference) -> Measurements:
    """Score a generated clip's components against a precomputed reference."""
    m = Measurements()
    if len(gen_frames_bgr) == 0:
        m.details["error"] = "no frames"
        return m
    work = [to_work(f) for f in gen_frames_bgr]
    labs = [align_luminance(to_lab(f), ref.first_lab, ref.static_mask) for f in work]
    gen_first, gen_last = labs[0], labs[-1]
    size = ref.size

    # 1. First-frame consistency (the I2V conditioning frame must be honoured).
    ssim = ssim_gray(work[0], ref.first_bgr)
    m.first_frame = first_frame_score(ssim)

    # 2. Final state: arrival zone filled, start zone emptied, nothing changed elsewhere.
    gen_field = change_field(gen_last, gen_first)
    gt_area = max(1, ref.field.area)
    inside = gen_field.mask & ref.zone
    outside = gen_field.mask & ~ref.zone
    m.coverage = float(min(1.0, inside.sum() / gt_area))
    m.unexpected = float(outside.sum() / max(gen_field.area, gt_area, 1))
    eps_last = noise_floor(gen_last, ref.first_lab, ref.static_mask)
    m.progress = progress_in(
        gen_last, ref.first_lab, ref.last_lab, ref.zone, ref.zone_bbox, eps_last
    )
    m.arrival = progress_in(
        gen_last, ref.first_lab, ref.last_lab, ref.arrival_zone, ref.arrival_bbox, eps_last
    )
    has_start = ref.start_bbox is not None
    m.departure = (
        progress_in(gen_last, ref.first_lab, ref.last_lab, ref.start_zone, ref.start_bbox, eps_last)
        if has_start
        else 1.0
    )
    region_final = (0.7 * m.arrival + 0.3 * m.departure) if has_start else m.arrival
    m.object_endpoint, endpoint_evidence = object_endpoints(work[-1], ref)
    if m.object_endpoint >= 0:
        final = 0.5 * region_final + 0.5 * m.object_endpoint
    else:
        final = region_final
    m.final_state = float(np.clip(final, 0.0, 1.0) * (1.0 - m.unexpected))
    m.no_extra = float(1.0 - m.unexpected)

    # 3. Process: progress-curve timing and motion trajectory.
    idx = resample_indices(len(labs), CURVE_POINTS)
    curve = np.array(
        [
            progress_in(
                labs[i],
                ref.first_lab,
                ref.last_lab,
                ref.zone,
                ref.zone_bbox,
                noise_floor(labs[i], ref.first_lab, ref.static_mask),
            )
            for i in idx
        ]
    )
    m.timing = float(1.0 - np.mean(np.abs(curve - ref.progress_curve)))
    steps = np.diff(curve)
    m.monotone = float(np.mean(steps >= -0.05)) if len(steps) else 1.0
    track = motion_track(labs)
    displaced = displaced_track(labs, labs[0], ref.start_zone)
    m.tracks = (track, displaced)
    m.trajectory, m.track_coverage = compare_tracks(track, ref.track, size)
    timing_score = 0.7 * m.timing + 0.3 * m.monotone
    m.process = 0.5 * timing_score + 0.5 * m.trajectory if ref.dynamic else timing_score

    # 4. Preservation: nothing outside the task zone may change, and the
    #    conditioning frame must be honoured.
    radius = max(2, int(round(ZONE_RADIUS_FRAC * size)))
    static_zone = ~dilate(ref.field.mask | gen_field.mask, radius)
    de_static = (
        float(delta_e(gen_last, gen_first)[static_zone].mean()) if static_zone.any() else 0.0
    )
    m.static = float(np.clip(1.0 - de_static / STATIC_DE_SCALE, 0.0, 1.0))
    m.preservation = 0.5 * m.first_frame + 0.5 * m.static

    m.details = {
        "first_frame_ssim": float(ssim),
        "gen_change_area": int(gen_field.area),
        "gt_change_area": int(ref.field.area),
        "gen_threshold": float(gen_field.threshold),
        "static_delta_e": float(de_static),
        "noise_floor_last": float(eps_last),
        "measurable": bool(ref.measurable),
        "zone_frac": float(ref.zone.mean()),
        "progress_curve": [float(v) for v in curve],
        "gt_progress_curve": [float(v) for v in ref.progress_curve],
        "n_frames": len(labs),
        "gt_n_frames": ref.n_frames,
        "dynamic": bool(ref.dynamic),
        "has_start_zone": has_start,
        "n_templates": len(ref.templates),
        "object_endpoints": endpoint_evidence,
        "gen_track": [None if p is None else [float(p[0]), float(p[1])] for p in track],
    }
    return m


def track_of(gen_frames_bgr: Sequence[np.ndarray], ref: Reference) -> Tuple[Track, Track]:
    """Motion and displaced-object tracks of a generated clip in the reference frame."""
    work = [to_work(f) for f in gen_frames_bgr]
    labs = [align_luminance(to_lab(f), ref.first_lab, ref.static_mask) for f in work]
    return motion_track(labs), displaced_track(labs, labs[0], ref.start_zone)


def arrival_components(ref: Reference) -> List[Component]:
    """Connected components of the reference's arrival zone (largest first)."""
    return components_of(ref.arrival_zone & ref.field.mask)


def _arrival_curve(ref: Reference) -> np.ndarray:
    if ref.arrival_curve_full is not None and len(ref.arrival_curve_full):
        return ref.arrival_curve_full
    if ref.arrival_curve is not None:
        return ref.arrival_curve
    return ref.progress_curve


def progress_time(ref: Reference, level: float) -> float:
    """Normalised time (0-1) at which the GT's arrival-zone progress first reaches ``level``."""
    curve = _arrival_curve(ref)
    if len(curve) == 0:
        return 1.0
    target = level * float(curve[-1])
    for i, v in enumerate(curve):
        if v >= target:
            return i / max(1, len(curve) - 1)
    return 1.0


def partial_cut_frame(ref: Reference, level: float, n_frames: int) -> int:
    """Frame index after which a partial-answer control holds its last frame.

    Moving families accrue their answer along the path, so the cut is by time.
    Otherwise the ground truth's own per-frame arrival progress decides: the 25 %
    control stops just *before* the answer reaches a quarter (so a marker that
    appears in one frame is absent), the 50 % and 75 % controls stop at the first
    frame that reaches their level.
    """
    if n_frames <= 1:
        return 0
    if ref.dynamic:
        return int(round(level * (n_frames - 1)))
    curve = _arrival_curve(ref)
    if len(curve) == 0:
        return n_frames - 1
    target = level * float(curve[-1])
    first = next((i for i, v in enumerate(curve) if v >= target), len(curve) - 1)
    if level < 0.5:
        first = max(0, first - 1)
    # map the GT's frame index onto the control's frame count
    k = int(round(first * (n_frames - 1) / max(1, len(curve) - 1)))
    return min(max(k, 0), n_frames - 1)
