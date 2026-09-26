"""Recover G-193's designated area and the added piece's timing from the abstract GT."""

from __future__ import annotations

import hashlib
import json
import pprint
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = (
    ROOT / "data/VBVR-Bench-Data/Out-of-Domain_50/G-193_draw_next_sized_shape_data-generator"
)
INPUTS = ROOT / "work/selected-renders/input/G-193"
OUT = Path(__file__).with_name("scene_g193_state.py")
SAMPLES = ["00000", "00001", "00002", "00003", "00004"]
WIN = (830, 400, 1022, 566)


def frames_of(video: Path) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    return np.frombuffer(raw, np.uint8).reshape(-1, 1024, 1024, 3).astype(np.int32)


def box_of(first: np.ndarray) -> dict:
    """The black outline's centre lines, measured on the first frame."""
    dark = first.sum(-1) < 200
    cols = np.nonzero(dark.sum(0) > 50)[0]
    rows = np.nonzero(dark.sum(1) > 50)[0]
    left = float(cols.mean())
    top, bottom = float(rows[rows < 512].mean()), float(rows[rows > 512].mean())
    thick = int(len(cols))
    return {"left": left, "top": top, "bottom": bottom, "line_px": thick}


def track_of(fr: np.ndarray, rgb: list[int], bg: list[int]) -> tuple[list[float], dict]:
    x0, y0, x1, y1 = WIN
    ref = np.abs(np.asarray(rgb) - np.asarray(bg)).sum()
    loose, edge = 12.0, max(12.0, 0.5 * ref)
    areas, boxes = [], []
    for f in fr:
        reg = f[y0:y1, x0:x1]
        dist = np.abs(reg - np.asarray(bg)).sum(-1)
        lit = reg.sum(-1) > 200
        areas.append(int(((dist > loose) & lit).sum()))
        ys, xs = np.nonzero((dist > edge) & lit)
        boxes.append(
            None
            if len(xs) == 0
            else [int(xs.min() + x0), int(ys.min() + y0), int(xs.max() + x0), int(ys.max() + y0)]
        )
    final = float(np.median(areas[-20:]))
    scale, peak = [], 0.0
    for a in areas:
        s = min(1.0, (a / final) ** 0.5) if final > 0 else 0.0
        s = 0.0 if a < 4 else s
        peak = max(peak, s)
        scale.append(round(1.0 if peak >= 0.97 else peak, 3))
    first = next(i for i, s in enumerate(scale) if s > 0)
    full = next(i for i, s in enumerate(scale) if s >= 1.0)
    fb = boxes[-1]
    return scale, {
        "first_visible_frame": first,
        "full_size_frame": full,
        "final_bbox_px": fb,
        "final_centre_px": [(fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2],
        "final_size_px": [fb[2] - fb[0] + 1, fb[3] - fb[1] + 1],
        "final_area_px": final,
    }


def main() -> None:
    state = {}
    for s in SAMPLES:
        video = BENCH / s / "ground_truth.mp4"
        sha = hashlib.sha256(video.read_bytes()).hexdigest()
        P = json.loads((INPUTS / s / "input.json").read_text())
        assert P["source_sha256"] == sha, (s, "input.json was recovered from another video")
        fr = frames_of(video)
        rgb, bg = P["source_palette"][1], P["source_palette"][0]
        box = box_of(fr[0])
        scale, info = track_of(fr, rgb, bg)
        cx, cy = info["final_centre_px"]
        box["right"] = round(2 * cx - box["left"], 1)
        box["right_edge_in_source"] = False
        state[sha] = {
            "sample": s,
            "frames": int(len(fr)),
            "shape_rgb": rgb,
            "background_rgb": bg,
            "area_px": [box["left"], box["top"], box["right"], box["bottom"]],
            "area_line_px": box["line_px"],
            "added": info,
            "added_scale": scale,
        }
        print(s, sha[:12], box, {k: v for k, v in info.items() if "bbox" not in k})
    body = pprint.pformat(state, width=100, sort_dicts=False)
    OUT.write_text(
        '"""G-193 recovered state: designated box + added-piece timing, measured from the\n'
        "abstract ground truth by `recover_g193_area.py`. Keyed by source SHA-256.\n"
        'Data only."""\n\n'
        "# ruff: noqa: E501\n"
        f"STATE = {body}\n"
    )
    print(OUT)


if __name__ == "__main__":
    main()
