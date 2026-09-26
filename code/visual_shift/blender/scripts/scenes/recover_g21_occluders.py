"""Recover G-21 object identities and the measured mask track from the native clips."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = (
    ROOT
    / "data/VBVR-Bench-Data/In-Domain_50/G-21_multiple_occlusions_vertical_data-generator"
)
SHARED = ROOT / "work/selected-renders/input/G-21"
SAMPLES = ["00000", "00001", "00002", "00003", "00004"]
MASK_COLUMN = 150


def classify(component: np.ndarray) -> str:
    """Shape class of one binary silhouette from its fill ratio and row-width profile."""
    ys, xs = np.nonzero(component)
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    fill = len(ys) / float(w * h)
    if fill > 0.9:
        return "square"
    if fill > 0.68:
        return "circle"
    widths = component[ys.min() : ys.max() + 1].sum(1)
    widest = float(np.argmax(widths)) / max(h - 1, 1)
    return "triangle" if widest > 0.75 else "diamond"


def recover(sample: str) -> dict:
    folder = BENCH / sample
    frame = cv2.cvtColor(cv2.imread(str(folder / "first_frame.png")), cv2.COLOR_BGR2RGB)
    background = np.median(frame.reshape(-1, 3), axis=0)
    band = np.zeros(frame.shape[:2], bool)
    band[380:680] = True  # object row; the mask sits at rows 30..280 in frame 1
    foreground = (np.abs(frame.astype(int) - background).sum(2) > 40) & band
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        foreground.astype(np.uint8), connectivity=8
    )
    objects = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 400:
            continue
        component = labels == i
        core = cv2.erode(component.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        rgb = [int(round(v)) for v in np.median(frame[core], axis=0)]
        objects.append(
            dict(
                shape=classify(component),
                rgb=rgb,
                bbox=[x, y, w, h],
                center=[round(float(centroids[i][0]), 2), round(float(y + h / 2), 2)],
                area=area,
            )
        )
    objects.sort(key=lambda o: o["center"][0])
    # Identity classes: identical shape AND identical colour (within codec noise).
    classes: list[tuple[str, list[int]]] = []
    for o in objects:
        match = next(
            (
                k
                for k, (shape, rgb) in enumerate(classes)
                if shape == o["shape"] and max(abs(a - b) for a, b in zip(rgb, o["rgb"])) <= 6
            ),
            None,
        )
        if match is None:
            classes.append((o["shape"], o["rgb"]))
            match = len(classes) - 1
        o["identity"] = match

    cap = cv2.VideoCapture(str(folder / "ground_truth.mp4"))
    track = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        column = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[:, MASK_COLUMN].astype(int)
        rows = np.nonzero(column < 230)[0]
        track.append([int(rows.min()), int(rows.max())] if len(rows) else None)
    cap.release()
    visible = [i for i, t in enumerate(track) if t]
    moving = next(i for i, t in enumerate(track) if t and t[0] != track[0][0])
    return dict(
        occluder_objects=objects,
        mask_track=track,
        mask_track_note=(
            "Rows of the mask's top/bottom edge in column 150 per native frame (0-based); "
            "null once the mask has left the frame."
        ),
        mask_hold_frames=moving,
        mask_last_visible_frame=visible[-1],
        abstract_first_frame_sha256=hashlib.sha256(
            (folder / "first_frame.png").read_bytes()
        ).hexdigest(),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "work/g21-rerender/input")
    args = ap.parse_args()
    for sample in SAMPLES:
        P = json.loads((SHARED / sample / "input.json").read_text())
        video = BENCH / sample / "ground_truth.mp4"
        assert hashlib.sha256(video.read_bytes()).hexdigest() == P["source_sha256"]
        P.update(recover(sample))
        assert len(P["occluder_objects"]) == len(P["objects"]), sample
        dest = args.out / "G-21" / sample / "input.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(P, indent=1) + "\n")
        row = ", ".join(
            f"{o['shape']}{tuple(o['rgb'])}#{o['identity']}" for o in P["occluder_objects"]
        )
        print(sample, P["mask_hold_frames"], P["mask_last_visible_frame"], row)


if __name__ == "__main__":
    main()
