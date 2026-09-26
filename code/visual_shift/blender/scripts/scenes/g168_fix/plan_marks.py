"""G-168 answer-mark plan: where the red circle goes, how big, and when it is drawn."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / (
    "data/VBVR-Bench-Data/Out-of-Domain_50/"
    "G-168_identify_nearest_to_square_rectangle_data-generator"
)
SAMPLES = ["00000", "00001", "00002", "00003", "00004"]
HALF_WIDTH = 6.0
MARGIN = 10.0  # canvas px of visible bench between the stroke and any frame
ELEVATION_DEG = 38.0
SHADOW = 0.1 / np.tan(np.radians(ELEVATION_DEG))


def gt_frames(video: Path) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    return np.frombuffer(raw, np.uint8).reshape(-1, 512, 512, 3)


def red_mask(fr: np.ndarray) -> np.ndarray:
    r, g, b = (fr[..., i].astype(int) for i in range(3))
    return (r > 180) & (g < 140) & (b < 140) & (r - g > 80)


def first_frame_rects(path: Path) -> list[dict]:
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(int)
    mask = ((rgb.max(2) - rgb.min(2)) > 40) & (rgb.max(2) > 60)
    lab, n = ndimage.label(mask)
    out = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < 50:
            continue
        out.append(
            dict(
                rgb=np.median(rgb[ys, xs], 0).astype(int).tolist(),
                center=[float(xs.min() + xs.max() + 1), float(ys.min() + ys.max() + 1)],
                size=[float(2 * (xs.max() - xs.min() + 1)), float(2 * (ys.max() - ys.min() + 1))],
            )
        )
    return out  # canvas px (x2)


def rect_near_far(c: np.ndarray, o: dict, shadow: float = SHADOW) -> tuple[float, float]:
    """Nearest and farthest distance from point c to frame o's footprint as the camera sees it."""
    cx, cy = o["center"]
    w, h = o["size"]
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    y0 -= shadow * max(w, h)
    nx, ny = min(max(c[0], x0), x1), min(max(c[1], y0), y1)
    near = float(np.hypot(nx - c[0], ny - c[1]))
    far = max(float(np.hypot(px - c[0], py - c[1])) for px in (x0, x1) for py in (y0, y1))
    return near, far


def clearances(c: np.ndarray, r: float, answer: dict, others: list[dict]) -> tuple[float, float]:
    inner = r - HALF_WIDTH - rect_near_far(c, answer)[1]
    outer = min(rect_near_far(c, o)[0] for o in others) - r - HALF_WIDTH
    return inner, outer


def plan_sample(sid: str, inputs: Path) -> dict:
    d = BENCH / sid
    P = json.loads((inputs / sid / "input.json").read_text())
    cands = [
        dict(id=f"c{i}", rgb=o["rgb"], center=o["center"], size=o["size"])
        for i, o in enumerate(P["initial_objects"])
    ]
    rects = first_frame_rects(d / "first_frame.png")
    assert len(rects) == len(cands), (sid, len(rects), len(cands))
    for c in cands:
        best = min(rects, key=lambda r: np.hypot(*np.subtract(r["center"], c["center"])))
        assert np.hypot(*np.subtract(best["center"], c["center"])) <= 4, (sid, c, best)
        assert max(abs(a - b) for a, b in zip(best["size"], c["size"])) <= 6, (sid, c, best)
        assert max(abs(a - b) for a, b in zip(best["rgb"], c["rgb"])) <= 6, (sid, c, best)
    vid = gt_frames(d / "ground_truth.mp4")
    radius, centres = [], []
    for fr in vid:
        m = red_mask(fr)
        if not m.any():
            radius.append(0.0)
            centres.append(None)
            continue
        ys, xs = np.nonzero(m)
        cx, cy = xs.mean(), ys.mean()
        radius.append(float(np.median(np.hypot(xs - cx, ys - cy))) * 2)
        centres.append([float(cx) * 2, float(cy) * 2])
    onset = next(i for i, r in enumerate(radius) if r > 0)
    r_final = radius[-1]
    settle = next(i for i, r in enumerate(radius) if i >= onset and r >= 0.98 * r_final)
    progress = np.maximum.accumulate(np.clip(np.asarray(radius) / radius[settle], 0, 1))
    progress[settle:] = 1.0
    c_abs = np.asarray(centres[-1])
    # Which rectangle the abstract circles (flat 2-D, as the abstract draws it).
    enclosed = [c for c in cands if rect_near_far(c_abs, c, shadow=0.0)[1] < r_final]
    assert len(enclosed) == 1, (sid, [c["id"] for c in enclosed])
    answer = enclosed[0]
    others = [c for c in cands if c is not answer]
    # Keep the abstract's centre, and its radius wherever both clearances allow it.
    r_min = rect_near_far(c_abs, answer)[1] + HALF_WIDTH + MARGIN
    r_max = min(rect_near_far(c_abs, o)[0] for o in others) - HALF_WIDTH - MARGIN
    source = "abstract"
    centre, r = c_abs, r_final
    if r_min <= r_max and not r_min <= r_final <= r_max:
        r = float(np.clip(r_final, r_min, r_max))
        source = "abstract_centre_radius_cleared"
    inner, outer = clearances(centre, r, answer, others)
    if min(inner, outer) < MARGIN:
        feasible, widest = [], None
        for dx in np.arange(-80, 81, 1.0):
            for dy in np.arange(-80, 81, 1.0):
                c = c_abs + (dx, dy)
                far = rect_near_far(c, answer)[1]
                near = min(rect_near_far(c, o)[0] for o in others)
                lo, hi = far + HALF_WIDTH + MARGIN, near - HALF_WIDTH - MARGIN
                if lo <= hi:
                    feasible.append((float(np.hypot(dx, dy)), c, float(np.clip(r_final, lo, hi))))
                score = (near - far) / 2 - HALF_WIDTH
                if widest is None or score > widest[0] + 1e-9:
                    widest = (score, c, (far + near) / 2)
        if feasible:
            _, centre, r = min(feasible, key=lambda t: (t[0], abs(t[2] - r_final)))
            source = "centre_moved_min_to_clear"
        else:
            _, centre, r = widest
            source = "centre_moved_widest_clearance"
        inner, outer = clearances(centre, r, answer, others)
    return dict(
        sample=sid,
        source_sha256=P["source_sha256"],
        frames=int(len(vid)),
        fps=float(P["fps"]),
        candidates=cands,
        answer=answer["id"],
        abstract_circle=dict(
            center=[round(float(v), 1) for v in c_abs],
            radius=round(r_final, 1),
            clearance_inner=round(clearances(c_abs, r_final, answer, others)[0], 1),
            clearance_outer=round(clearances(c_abs, r_final, answer, others)[1], 1),
            clearance_note="canvas px, footprints extended by the frames' height projection",
        ),
        circle=dict(
            center=[round(float(v), 1) for v in centre],
            radius=round(float(r), 1),
            half_width=HALF_WIDTH,
            clearance_inner=round(inner, 1),
            clearance_outer=round(outer, 1),
            source=source,
        ),
        onset_frame=onset,
        settle_frame=settle,
        progress=[round(float(p), 4) for p in progress],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True, help="frozen bundle input/G-168 dir")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plan = {s: plan_sample(s, args.inputs) for s in SAMPLES}
    args.out.write_text(json.dumps(plan, indent=1))
    for s, p in plan.items():
        print(
            s,
            "answer",
            p["answer"],
            "onset",
            p["onset_frame"],
            "settle",
            p["settle_frame"],
            "abstract",
            p["abstract_circle"],
            "use",
            p["circle"],
        )


if __name__ == "__main__":
    main()
