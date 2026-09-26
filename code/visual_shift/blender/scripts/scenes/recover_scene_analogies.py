"""Recover analogy states from native colored pixels, including hollow outlines."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def measure(frame, center, radius, background=None):
    x, y = center
    rx, ry = radius
    x0, x1 = max(0, int(x - rx)), min(frame.shape[1], int(x + rx + 1))
    y0, y1 = max(0, int(y - ry)), min(frame.shape[0], int(y + ry + 1))
    crop = frame[y0:y1, x0:x1]
    mask = (np.linalg.norm(crop.astype(float) - [251, 254, 251], axis=2) > 32).astype("uint8") * 255
    contours, _ = cv2.findContours(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 35:
        return None
    hullmask = np.zeros_like(mask)
    cv2.drawContours(hullmask, [contour], -1, 255, -1)
    bx, by, bw, bh = cv2.boundingRect(contour)
    pixels = crop[(mask > 0) & (hullmask > 0)]
    sat = pixels.max(1).astype(float) - pixels.min(1)
    strong = pixels[sat >= np.percentile(sat, 65)]
    rgb = np.median(strong, axis=0).round().astype(int).tolist()
    coverage = float(((mask > 0) & (hullmask > 0)).sum() / max(1, (hullmask > 0).sum()))
    poly = cv2.approxPolyDP(contour, 0.65, True)[:, 0, :] + [x0, y0]
    return dict(
        center=[x0 + bx + (bw - 1) / 2, y0 + by + (bh - 1) / 2],
        size=[bw, bh],
        polygon=poly.tolist(),
        rgb=rgb,
        coverage=coverage,
    )


def main():
    gallery = json.loads((ROOT / "configs/scenes/families.json").read_text())
    for family in ["O-10", "O-11", "O-12", "O-13", "O-14"]:
        source = next(x for x in gallery if x["id"] == family)
        for sample in range(5):
            input_path = (
                ROOT
                / "work/selected-renders/input"
                / family
                / f"{sample:05}"
                / "input.json"
            )
            P = json.loads(input_path.read_text())
            video = (
                ROOT
                / Path(source["source"]["video"]).parent.parent
                / f"{sample:05}"
                / "ground_truth.mp4"
            )
            cap = cv2.VideoCapture(str(video))
            frames = []
            while True:
                ok, a = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
            cap.release()
            cols = 2 if family == "O-10" else 3
            xs = [80, 432] if cols == 2 else [136, 376, 616]
            ys = [128, 384] if cols == 2 else [133, 266]
            radius = (65, 100) if cols == 2 else (106, 65)
            refs = []
            for col, x in enumerate(xs):
                expected = ys[0]
                if col == 2 and family in ["O-11", "O-13"]:
                    # Only the completed reference is present in this column at t=0.
                    found = measure(frames[0], [x, 200], (90, 195))
                else:
                    found = measure(
                        frames[0],
                        [x, expected],
                        (106, 130) if cols == 3 and col > 0 else (106, 67) if cols == 3 else radius,
                    )
                assert found, (family, sample, col)
                refs.append(found)
            query = measure(frames[0], [xs[0], ys[1]], radius)
            assert query, (family, sample, "query")
            shift = (
                refs[-1]["center"][1] - refs[0]["center"][1] if family in ["O-11", "O-13"] else 0
            )
            ratio = (
                refs[1]["size"][0] / refs[0]["size"][0]
                if family == "O-14"
                else refs[-1]["size"][0] / refs[0]["size"][0]
                if family == "O-12"
                else 1
            )
            factor = (
                P["normalization"]["scale"]
                if "normalization" in P
                else P["coordinate_mapping"]["isotropic_scale"]
            )
            offset = [0, (1024 - frames[0].shape[0] * factor) / 2]
            cells = []
            for row in range(2):
                for col in range(cols):
                    proto = refs[col] if row == 0 else query
                    birth = (
                        0 if row == 0 or col == 0 else 15 if cols == 2 else 20 if col == 1 else 45
                    )
                    states = []
                    for f, frame in enumerate(frames):
                        t = np.clip((f - birth) / 24, 0, 1)
                        sizefactor = 1
                        if row == 0:
                            c = proto["center"]
                            size = proto["size"]
                        else:
                            if family == "O-14" and col == 1:
                                sizefactor = 1 + (ratio - 1) * t
                            if family == "O-14" and col == 2:
                                sizefactor = ratio
                            if family == "O-12" and col == 2:
                                sizefactor = 1 + (ratio - 1) * t
                            c = [xs[col], query["center"][1] + (shift * t if col == 2 else 0)]
                            size = [v * sizefactor for v in query["size"]]
                        obs = (
                            measure(frame, c, (max(size[0] / 2 + 5, 20), max(size[1] / 2 + 5, 20)))
                            if f >= birth
                            else None
                        )
                        rgb = obs["rgb"] if obs else proto["rgb"]
                        coverage = obs["coverage"] if obs else proto["coverage"]
                        states.append(
                            dict(
                                visible=f >= birth,
                                center=[c[0] * factor + offset[0], c[1] * factor + offset[1]],
                                size=[v * factor for v in size],
                                rgb=rgb,
                                fill=round(float(np.clip((coverage - 0.23) / 0.68, 0, 1)), 3),
                                coverage=round(coverage, 4),
                            )
                        )
                    polygon = [
                        [
                            (q[0] - proto["center"][0]) / proto["size"][0],
                            (q[1] - proto["center"][1]) / proto["size"][1],
                        ]
                        for q in proto["polygon"]
                    ]
                    # Every answer keeps the query silhouette, including its concavity.
                    cells.append(
                        dict(row=row, col=col, birth=birth, polygon=polygon, states=states)
                    )
            P["review_cells"] = cells
            P["review_transform"] = dict(
                vertical_shift_px=shift * factor,
                size_ratio=ratio,
                method="native colored-pixel coverage and measured reference transform",
                reveal_frames=[15] if cols == 2 else [20, 45],
                layout="Original relative scale and displacement retained; rows spaced for physical props.",
            )
            input_path.write_text(json.dumps(P, indent=2) + "\n")
            print(
                family,
                sample,
                "ratio",
                round(ratio, 3),
                "shift",
                round(shift, 2),
                "fills",
                [
                    (c["row"], c["col"], c["states"][0]["fill"], c["states"][-1]["fill"])
                    for c in cells
                ],
            )


if __name__ == "__main__":
    main()
