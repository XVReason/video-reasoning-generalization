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
from .register import Anchor, build_anchor, register
from .video import (
    WORK_SIZE,
    align_luminance,
    channel_stats,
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

WARP_BAND = 0.25
"""Largest time shift (fraction of the clip) the process comparison forgives. The EvalKit's
process criteria judge the path (movement, sequence, path length), not its pace; compared
point by point, a correct clip that finished early and held lost ~0.24 of its process
credit. A banded monotone alignment keeps order (reversed, frozen, partial clips cannot
align) while absorbing pace."""

VOTE_LO, VOTE_HI = 0.25, 0.75
"""Per-pixel ratio band of :func:`progress_vote` (below: not arrived; above: arrived)."""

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
    static_stats: Optional[np.ndarray] = None
    """Per GT frame, the static region's per-channel (median, MAD): shape ``(n, 3, 2)``."""
    static_samples: Optional[np.ndarray] = None
    """Strided static-region Lab pixels of the GT at the ``CURVE_POINTS`` times."""
    gt_change: Optional[np.ndarray] = None
    """The GT's own last-vs-first Lab distance per pixel: how much each pixel carries the
    answer (weights the progress measure) and how much lighting legitimately moves
    outside the task (discounted from preservation)."""
    anchor: Optional[Anchor] = None
    """Static-region features of the GT's first frame, for camera registration."""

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
    weight: Optional[np.ndarray] = None,
) -> float:
    """How far a frame has moved from the first frame toward the last, inside a zone.

    Returns 0 when the zone is empty; a frame identical to the first reads 0
    and one identical to the last reads 1. ``noise`` is the frame's own rendering
    difference from the ground truth measured where nothing should change (see
    :func:`noise_floor`); it is subtracted from both distances *per pixel* so that
    codec, exposure or blur differences, which add the same amount to both, do not
    pull the ratio toward one half. ``weight`` (a full-frame map, normally the GT's
    own last-vs-first change) makes each pixel count by how much of the answer it
    carries: the tolerance ring around a thin mark then no longer dilutes the mark
    (subtracted after averaging, the noise swallowed a diluted mark whole -- a
    brightened but correct G-134 clip read 0). ``bbox`` (the zone's bounding box)
    only limits the computation; it does not change the result.
    """
    if bbox is None:
        bbox = mask_bbox(zone)
    if bbox is None:
        return 0.0
    y0, y1, x0, x1 = bbox
    z = zone[y0:y1, x0:x1]
    sub = lab[y0:y1, x0:x1]
    e0 = np.maximum(0.0, delta_e(sub, first_lab[y0:y1, x0:x1])[z] - noise)
    e1 = np.maximum(0.0, delta_e(sub, last_lab[y0:y1, x0:x1])[z] - noise)
    w = weight[y0:y1, x0:x1][z] if weight is not None else None
    if w is None or float(w.sum()) <= 1e-6:
        d0, d1 = float(e0.mean()), float(e1.mean())
    else:
        d0, d1 = float((w * e0).sum() / w.sum()), float((w * e1).sum() / w.sum())
    return d0 / (d0 + d1 + 1e-6)


def progress_vote(
    lab: np.ndarray,
    first_lab: np.ndarray,
    last_lab: np.ndarray,
    zone: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    weight: Optional[np.ndarray] = None,
) -> float:
    """Share of the answer's pixels that have clearly arrived, with a soft band.

    Per pixel, ``r = d0 / (d0 + d1)`` (distances to the GT's first and last frames);
    ``r >= VOTE_HI`` counts fully, ``r <= VOTE_LO`` not at all, linear between; pixels
    count by ``weight`` (the GT's own change). Where the zone-mean ratio of
    :func:`progress_in` shrinks with every photometric residual on the answer, a mark
    that is 15 % washed out still reads as arrived here, while a displaced, frozen or
    reversed answer still reads 0. The GT against itself reads exactly 1.
    """
    if bbox is None:
        bbox = mask_bbox(zone)
    if bbox is None:
        return 0.0
    y0, y1, x0, x1 = bbox
    z = zone[y0:y1, x0:x1]
    sub = lab[y0:y1, x0:x1]
    e0 = delta_e(sub, first_lab[y0:y1, x0:x1])[z]
    e1 = delta_e(sub, last_lab[y0:y1, x0:x1])[z]
    r = e0 / (e0 + e1 + 1e-6)
    s = np.clip((r - VOTE_LO) / (VOTE_HI - VOTE_LO), 0.0, 1.0)
    w = weight[y0:y1, x0:x1][z] if weight is not None else None
    if w is None or float(w.sum()) <= 1e-6:
        return float(s.mean())
    return float((w * s).sum() / w.sum())


def noise_floor(lab: np.ndarray, ref_lab: np.ndarray, static_mask: np.ndarray) -> float:
    """Mean Lab distance to the reference where nothing should differ (strided sample)."""
    sub = static_mask[::3, ::3]
    if sub.sum() < 64:
        return 0.0
    de = delta_e(lab[::3, ::3], ref_lab[::3, ::3])
    # an upper quantile, not the median: a saturated answer region shifts more than a
    # grey floor under the same exposure change, and under-subtracting punishes it
    return float(np.percentile(de[sub], 80))


def _static_pixels(lab: np.ndarray, static_mask: np.ndarray) -> np.ndarray:
    return lab[::3, ::3][static_mask[::3, ::3]]


def noise_floor_at(lab: np.ndarray, ref: "Reference", k: int) -> float:
    """:func:`noise_floor` against the GT frame at curve time ``k`` (0..CURVE_POINTS-1).

    The rendering difference must be measured against the ground truth *at the same
    moment*: where the scene's lighting legitimately changes over the clip (O-55's
    rotating polycube re-lights the room), the first frame's static region is not
    the last frame's, and that difference is not noise.
    """
    if ref.static_samples is None:
        return noise_floor(lab, ref.first_lab if k == 0 else ref.last_lab, ref.static_mask)
    samples = ref.static_samples[k]
    if len(samples) < 64:
        return 0.0
    de = delta_e(_static_pixels(lab, ref.static_mask), samples)
    return float(np.percentile(de, 80))


def ref_index(i: int, n_gen: int, n_ref: int) -> int:
    """The GT frame at the same normalised time as frame ``i`` of an ``n_gen``-frame clip."""
    return int(round(i * (n_ref - 1) / max(1, n_gen - 1)))


def _align_one(lab: np.ndarray, ref: "Reference", i: int, n: int) -> np.ndarray:
    if ref.static_stats is None:
        return align_luminance(lab, ref.first_lab, ref.static_mask)
    stats = ref.static_stats[ref_index(i, n, ref.n_frames)]
    return align_luminance(lab, mask=ref.static_mask, ref_stats=stats)


def align_clip(labs: Sequence[np.ndarray], ref: "Reference") -> List[np.ndarray]:
    """Photometrically align every frame to the GT frame at the same normalised time."""
    return [_align_one(lab, ref, i, len(labs)) for i, lab in enumerate(labs)]


def prepare_clip(
    work: Sequence[np.ndarray], ref: "Reference"
) -> Tuple[List[np.ndarray], Dict[str, float], np.ndarray]:
    """Register every working frame onto the GT camera, then align it photometrically.

    Frames are converted one at a time (a clip's Lab copies are the largest allocation
    in a battery worker). Returns the Lab frames, registration evidence and the
    registered last frame (BGR, for the appearance-based endpoint measure).
    """
    labs: List[np.ndarray] = []
    shifts: List[float] = []
    registered = 0
    g = work[-1]
    for i, f in enumerate(work):
        g, info = register(f, ref.anchor)
        if info.get("registered"):
            registered += 1
            shifts.append(float(info.get("max_displacement_px", 0.0)))
        labs.append(_align_one(to_lab(g), ref, i, len(work)))
    evidence = {
        "registered_frac": registered / max(1, len(work)),
        "median_correction_px": float(np.median(shifts)) if shifts else 0.0,
        "max_correction_px": float(np.max(shifts)) if shifts else 0.0,
    }
    return labs, evidence, g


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
    gt_change = delta_e(last_lab, first_lab).astype(np.float32)
    curve = np.array(
        [progress_in(labs[i], first_lab, last_lab, zone, zone_bbox, 0.0, gt_change) for i in idx]
    )
    arrival_curve = np.array(
        [
            progress_in(labs[i], first_lab, last_lab, arrival_zone, arrival_bbox, 0.0, gt_change)
            for i in idx
        ]
    )
    arrival_curve_full = np.array(
        [
            progress_in(lab, first_lab, last_lab, arrival_zone, arrival_bbox, 0.0, gt_change)
            for lab in labs
        ]
    )
    track = motion_track(labs)
    displaced = displaced_track(labs, first_lab, start_zone)
    energy = np.zeros(0, dtype=np.float32)
    static_stats = np.stack([channel_stats(lab, static_mask) for lab in labs])
    static_samples = np.stack([_static_pixels(labs[i], static_mask) for i in idx])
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
        static_stats=static_stats,
        static_samples=static_samples,
        gt_change=gt_change,
        anchor=build_anchor(work[0], static_mask),
    )


def banded_alignment(cost: np.ndarray, band_frac: float = WARP_BAND) -> List[Tuple[int, int]]:
    """Cheapest monotone alignment of two sequences inside a diagonal band.

    ``cost[i, j]`` is the cost of pairing element ``i`` of the first sequence with
    element ``j`` of the second; the path starts at ``(0, 0)``, ends at the last pair,
    moves by one step in either or both sequences, and never strays more than
    ``band_frac`` of the length from the diagonal (Sakoe-Chiba band).
    """
    n, m = cost.shape
    band = max(1.0, band_frac * max(n, m))
    acc = np.full((n, m), np.inf)
    back = np.zeros((n, m, 2), dtype=int)
    for i in range(n):
        centre = i * (m - 1) / max(1, n - 1)
        lo, hi = max(0, int(np.ceil(centre - band))), min(m - 1, int(np.floor(centre + band)))
        for j in range(lo, hi + 1):
            if i == 0 and j == 0:
                acc[0, 0] = cost[0, 0]
                continue
            best, arg = np.inf, (0, 0)
            for pi, pj in ((i - 1, j - 1), (i - 1, j), (i, j - 1)):
                if pi >= 0 and pj >= 0 and acc[pi, pj] < best:
                    best, arg = acc[pi, pj], (pi, pj)
            if np.isfinite(best):
                acc[i, j] = cost[i, j] + best
                back[i, j] = arg
    if not np.isfinite(acc[n - 1, m - 1]):
        return [(k, k) for k in range(min(n, m))]
    path = [(n - 1, m - 1)]
    while path[-1] != (0, 0):
        i, j = path[-1]
        path.append((int(back[i, j][0]), int(back[i, j][1])))
    return path[::-1]


def curve_agreement(gen: np.ndarray, ref: np.ndarray) -> float:
    """``1 - mean |gen - ref|`` along the banded alignment of two progress curves."""
    cost = np.abs(gen[:, None] - ref[None, :])
    path = banded_alignment(cost)
    return float(1.0 - np.mean([cost[i, j] for i, j in path]))


def _moving_span(track: Track) -> Track:
    """The track from its first to its last defined point (empty if it never moves)."""
    idx = [i for i, p in enumerate(track) if p is not None]
    return list(track[idx[0] : idx[-1] + 1]) if idx else []


def compare_tracks(gen: Track, ref: Track, size: int) -> Tuple[float, float]:
    """Pace-invariant agreement of two motion tracks.

    Stillness before the first and after the last moving frame is pace, not path, and
    is trimmed from both tracks; the moving spans are resampled to ``CURVE_POINTS``
    time points and aligned by :func:`banded_alignment` (distance cost where both are
    defined; a pause in the candidate where the reference moves costs the maximum).

    Returns:
        ``(agreement, coverage)``: over the aligned pairs whose reference point is
        defined, the mean of ``exp(-d / sigma)`` (0 where the candidate is not
        moving), and the fraction of those pairs whose candidate point is defined.
    """
    n = CURVE_POINTS
    gen, ref = _moving_span(gen), _moving_span(ref)
    if not ref:
        return 1.0, 1.0
    if not gen:
        return 0.0, 0.0
    g = _resample_track(gen, n)
    r = _resample_track(ref, n)
    sigma = TRACK_SIGMA_FRAC * size
    sim = np.zeros((n, n))
    cost = np.zeros((n, n))
    for i, a in enumerate(g):
        for j, b in enumerate(r):
            if b is None:
                continue
            if a is None:
                cost[i, j] = 1.0
                continue
            sim[i, j] = float(np.exp(-float(np.hypot(a[0] - b[0], a[1] - b[1])) / sigma))
            cost[i, j] = 1.0 - sim[i, j]
    pairs = [(i, j) for i, j in banded_alignment(cost) if r[j] is not None]
    agreement = float(np.mean([sim[i, j] for i, j in pairs])) if pairs else 0.0
    coverage = float(np.mean([g[i] is not None for i, _ in pairs])) if pairs else 0.0
    order, reach = track_order(gen, ref)
    return agreement * order * reach, coverage


def track_order(gen: Track, ref: Track) -> Tuple[float, float]:
    """How the candidate's track runs along the reference path: ``(order, reach)``.

    Each defined candidate point is located at its nearest reference point (an index
    along the reference path). ``order`` is the share of steps that move forward
    (a step falling back by more than a tenth of the path does not): pace changes keep
    it at 1.0, a shuffled clip does not (~0.5), which the pace-tolerant alignment alone
    would forgive. ``reach`` is how far along the reference path the candidate got:
    trimming the still ending (so a finished-early clip is not penalised) must not
    make a clip that stopped a quarter of the way look like a short complete path.
    """
    rp = [p for p in ref if p is not None]
    gp = [p for p in gen if p is not None]
    if len(rp) < 2 or len(gp) < 2:
        return 1.0, 1.0
    ra = np.array(rp, dtype=float)
    pos = [int(np.argmin(np.hypot(ra[:, 0] - x, ra[:, 1] - y))) for x, y in gp]
    slack = max(1, int(round(0.1 * len(rp))))
    steps = np.diff(pos)
    reach = min(1.0, (max(pos) + 1 + slack) / len(rp))
    return float(np.mean(steps >= -slack)), float(reach)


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
    # 1. First-frame consistency (the I2V conditioning frame must be honoured), on the
    #    frame as generated, before any registration, as the EvalKit measures it.
    ssim = ssim_gray(work[0], ref.first_bgr)
    m.first_frame = first_frame_score(ssim)
    labs, reg, gen_last_bgr = prepare_clip(work, ref)
    del work
    gen_first, gen_last = labs[0], labs[-1]
    size = ref.size

    # 2. Final state: arrival zone filled, start zone emptied, nothing changed elsewhere.
    gen_field = change_field(gen_last, gen_first)
    gt_area = max(1, ref.field.area)
    inside = gen_field.mask & ref.zone
    outside = gen_field.mask & ~ref.zone
    m.coverage = float(min(1.0, inside.sum() / gt_area))
    m.unexpected = float(outside.sum() / max(gen_field.area, gt_area, 1))
    eps_last = noise_floor_at(gen_last, ref, CURVE_POINTS - 1)
    m.progress = progress_in(
        gen_last, ref.first_lab, ref.last_lab, ref.zone, ref.zone_bbox, eps_last, ref.gt_change
    )
    m.arrival = progress_in(
        gen_last,
        ref.first_lab,
        ref.last_lab,
        ref.arrival_zone,
        ref.arrival_bbox,
        eps_last,
        ref.gt_change,
    )
    has_start = ref.start_bbox is not None
    m.departure = (
        progress_in(
            gen_last,
            ref.first_lab,
            ref.last_lab,
            ref.start_zone,
            ref.start_bbox,
            eps_last,
            ref.gt_change,
        )
        if has_start
        else 1.0
    )
    # the zone-mean ratio grades partial answers; the per-pixel vote keeps a correct but
    # photometrically shifted answer from reading as half-arrived (v10a)
    m.arrival = 0.5 * m.arrival + 0.5 * progress_vote(
        gen_last, ref.first_lab, ref.last_lab, ref.arrival_zone, ref.arrival_bbox, ref.gt_change
    )
    if has_start:
        m.departure = 0.5 * m.departure + 0.5 * progress_vote(
            gen_last, ref.first_lab, ref.last_lab, ref.start_zone, ref.start_bbox, ref.gt_change
        )
    region_final = (0.7 * m.arrival + 0.3 * m.departure) if has_start else m.arrival
    m.object_endpoint, endpoint_evidence = object_endpoints(gen_last_bgr, ref)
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
                noise_floor_at(labs[i], ref, k),
                ref.gt_change,
            )
            for k, i in enumerate(idx)
        ]
    )
    steps = np.diff(curve)
    m.monotone = float(np.mean(steps >= -0.05)) if len(steps) else 1.0
    # pace tolerance is granted only to a clip that keeps the answer's order
    m.timing = curve_agreement(curve, ref.progress_curve) * m.monotone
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
    de_gen = delta_e(gen_last, gen_first)
    if ref.gt_change is not None:
        # only change beyond what the GT's own static region does (a scene re-lit by
        # the task is not a preservation failure)
        de_gen = np.maximum(0.0, de_gen - ref.gt_change)
    de_static = float(de_gen[static_zone].mean()) if static_zone.any() else 0.0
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
        "registration": reg,
    }
    return m


def track_of(gen_frames_bgr: Sequence[np.ndarray], ref: Reference) -> Tuple[Track, Track]:
    """Motion and displaced-object tracks of a generated clip in the reference frame."""
    labs, _, _ = prepare_clip([to_work(f) for f in gen_frames_bgr], ref)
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


def gt_progress_at(ref: Reference, frame: int, n_frames: int) -> float:
    """The GT's own arrival progress at frame ``frame`` of an ``n_frames`` clip."""
    curve = _arrival_curve(ref)
    if len(curve) == 0:
        return 1.0
    i = int(round(frame * (len(curve) - 1) / max(1, n_frames - 1)))
    return float(curve[min(max(i, 0), len(curve) - 1)] / max(float(curve[-1]), 1e-6))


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
