
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "work/selected-renders/input/O-46"
ABSTRACT = sorted(glob.glob(str(ROOT / "data/VBVR-Bench-Data/Out-of-Domain_50/O-46_*")))[0]
SCALE = 4.0 / 3.0  # native 768x512 -> centred 1024 canvas
OFFSET_Y = (1024 - 512 * SCALE) / 2.0
COLOUR_TOL = 40
VISIBLE_FRAC = 0.90
AT_TOL = 2.5  # canvas px: "at the start / at the end"


def frames_of(path: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(frame[..., ::-1].astype(np.int16))  # RGB
    cap.release()
    return out


def to_canvas(x: float, y: float) -> Tuple[float, float]:
    return x * SCALE, y * SCALE + OFFSET_Y


def blob(rgb_frame: np.ndarray, rgb) -> Tuple[float, float, int, np.ndarray]:
    """Centroid (canvas px), area (native px) and mask of the largest blob of this colour."""
    mask = (np.abs(rgb_frame - np.asarray(rgb)).max(axis=2) < COLOUR_TOL).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return math.nan, math.nan, 0, mask
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cx, cy = to_canvas(*ce[i])
    return cx, cy, int(st[i, cv2.CC_STAT_AREA]), (lab == i).astype(np.uint8)


def silhouette(mask: np.ndarray) -> Tuple[List[List[float]], str]:
    """Regularised outline in canvas px and its shape class."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    hull = cv2.convexHull(c)
    solidity = area / max(cv2.contourArea(hull), 1e-6)
    corners = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if solidity < 0.75:
        kind = "star"
        eps = 0.01 * cv2.arcLength(c, True)
        pts = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        while len(pts) > 10 and eps < 0.05 * cv2.arcLength(c, True):
            eps *= 1.25
            pts = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    elif len(corners) >= 7:
        kind = "circle"
        m = cv2.moments(c)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        (_, _), r_enc = cv2.minEnclosingCircle(c)
        r = 0.5 * (math.sqrt(area / math.pi) + r_enc)
        pts = np.array(
            [(cx + r * math.cos(2 * math.pi * k / 48), cy + r * math.sin(2 * math.pi * k / 48)) for k in range(48)]
        )
    else:
        kind = {3: "triangle", 4: "quadrilateral", 5: "pentagon", 6: "hexagon"}.get(len(corners), "polygon")
        pts = corners
    return [[round(v, 2) for v in to_canvas(float(x), float(y))] for x, y in pts], kind


def rebuild(track: List[Tuple[float, float, int]], start, end, full_area: float) -> Tuple[List[List[float]], Dict]:
    n = len(track)
    s = np.asarray(start, float)
    e = np.asarray(end, float)
    seg = e - s
    length = float(np.linalg.norm(seg))
    unit = seg / length if length > 0 else np.array([1.0, 0.0])
    visible = [a >= VISIBLE_FRAC * full_area and not math.isnan(x) for x, y, a in track]
    pos = [np.asarray((x, y)) for x, y, a in track]
    # progress along the slide (0 at start, 1 at end) on fully visible frames
    prog = [float(np.dot(p - s, unit) / length) if (v and length > 0) else math.nan for p, v in zip(pos, visible)]
    perp = [abs(float(np.cross(unit, p - s))) for p, v in zip(pos, visible) if v]
    away = [i for i in range(n) if visible[i] and np.linalg.norm(pos[i] - s) > AT_TOL]
    if not away or length < AT_TOL:
        return [list(map(float, s))] * n, dict(moves=False, max_perpendicular=max(perp or [0.0]))
    t0 = away[0] - 1  # last frame at the start
    arrived = [i for i in range(t0 + 1, n) if visible[i] and np.linalg.norm(pos[i] - e) < AT_TOL]
    t1 = arrived[0] if arrived else n - 1
    known_t = [t0] + [i for i in range(t0 + 1, t1) if visible[i] and not math.isnan(prog[i])] + [t1]
    known_p = [0.0] + [min(max(prog[i], 0.0), 1.0) for i in known_t[1:-1]] + [1.0]
    known_p = list(np.maximum.accumulate(known_p))  # never slides backwards
    progress = np.interp(np.arange(n), known_t, known_p)
    progress[: t0 + 1] = 0.0
    progress[t1:] = 1.0
    inner = progress[t0 : t1 + 1].copy()
    if len(inner) > 4:  # light smoothing inside the slide, endpoints pinned
        sm = np.convolve(np.pad(inner, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        sm[0], sm[-1] = 0.0, 1.0
        progress[t0 : t1 + 1] = np.maximum.accumulate(sm)
    path = [[round(float(v), 2) for v in s + p * seg] for p in progress]
    info = dict(
        moves=True,
        start_frame=int(t0),
        arrive_frame=int(t1),
        visible_frames_in_slide=int(sum(visible[t0 : t1 + 1])),
        slide_frames=int(t1 - t0),
        max_perpendicular=round(max(perp or [0.0]), 2),
    )
    return path, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    report = {}
    for inp in sorted(INPUTS.glob("*/input.json")):
        sample = inp.parent.name
        state = json.loads(inp.read_text())
        video = frames_of(f"{ABSTRACT}/{sample}/ground_truth.mp4")
        checks = []
        for o in state["objects"]:
            old_path = o.get("path_tracker_v1", o["path"])
            old_poly = o.get("polygon_tracker_v1", o["polygon"])
            track = [blob(f, o["rgb"])[:3] for f in video]
            first = blob(video[0], o["rgb"])
            full_area = float(np.median([a for _, _, a in track[:3]]))
            poly, kind = silhouette(first[3])
            start, end = old_path[0], old_path[-1]
            path, info = rebuild(track, start, end, full_area)
            steps = np.linalg.norm(np.diff(np.asarray(path), axis=0), axis=1)
            old_steps = np.linalg.norm(np.diff(np.asarray(old_path, float), axis=0), axis=1)
            info.update(
                id=o["id"],
                shape=kind,
                max_step=round(float(steps.max()), 2),
                max_step_tracker_v1=round(float(old_steps.max()), 2),
                start_error=round(float(np.linalg.norm(np.asarray(first[:2]) - np.asarray(start))), 2),
            )
            checks.append(info)
            if not args.dry_run:
                o.setdefault("path_tracker_v1", old_path)
                o.setdefault("polygon_tracker_v1", old_poly)
                o["path"] = path
                o["polygon"] = poly
                o["shape_class"] = kind
        # one card at a time: slide intervals must not overlap
        spans = sorted((c["start_frame"], c["arrive_frame"], c["id"]) for c in checks if c.get("moves"))
        overlaps = [(a[2], b[2]) for a, b in zip(spans, spans[1:]) if b[0] < a[1]]
        report[sample] = dict(objects=checks, slide_order=[s[2] for s in spans], overlapping_slides=overlaps)
        if not args.dry_run:
            state["path_recovery"] = dict(
                script="scripts/scenes/recover_o46_slides.py",
                date="2026-09-24",
                method="per-card colour tracking on the abstract clip; straight slide with monotone "
                "progress from fully visible frames, interpolated where covered; first-frame "
                "silhouettes regularised (hull corners / 48-gon circle / 10-point star)",
                checks=report[sample],
            )
            inp.write_text(json.dumps(state, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
