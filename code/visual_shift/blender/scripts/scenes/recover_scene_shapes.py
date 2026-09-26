"""Recover immutable silhouettes and holes from native reference frames."""

from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    sources = {
        x["id"]: x for x in json.loads((ROOT / "configs/scenes/families.json").read_text())
    }
    for family in ["O-5", "O-6", "O-43", "O-56", "O-58", "O-59", "O-60", "O-61"]:
        for path in sorted(
            (ROOT / "work/selected-renders/input" / family).glob("*/input.json")
        ):
            P = json.loads(path.read_text())
            source = ROOT / sources[family]["source"]["video"]
            source = source.parent.parent / path.parent.name / source.name
            cap = cv2.VideoCapture(str(source))
            frames = []
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            cap.release()
            scale = 1024 / max(P["width"], P["height"])
            offset = np.array([(1024 - P["width"] * scale) / 2, (1024 - P["height"] * scale) / 2])
            for o in P["objects"]:
                alpha = o.get("alpha", [1] * P["frames"])
                f = next((i for i, a in enumerate(alpha) if a > 0.96), int(np.argmax(alpha)))
                center = np.array(o.get("path", [o["center"]] * P["frames"])[f])
                size = np.array(o.get("sizes", [o["bbox"][2:]] * P["frames"])[f])
                radius = max(size) * 0.64
                if family == "O-5" and alpha[-1] < 0.1:
                    radius = 68
                c = (center - offset) / scale
                r = radius / scale
                x0, y0 = np.maximum(0, np.floor(c - r)).astype(int)
                x1, y1 = np.minimum([P["width"], P["height"]], np.ceil(c + r + 1)).astype(int)
                crop = frames[f][y0:y1, x0:x1]
                rgb = np.array(o.get("rgb_path", [o["rgb"]] * P["frames"])[f])
                distance = np.linalg.norm(crop.astype(float) - rgb, axis=2)
                mask = (distance < 85).astype("uint8") * 255
                if family == "O-56":
                    mask = (crop.mean(2) < 150).astype("uint8") * 255
                contours, hierarchy = cv2.findContours(
                    mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
                )
                assert contours, (family, P["sample"], o["id"])
                outside = [i for i, h in enumerate(hierarchy[0]) if h[3] < 0]
                ci = max(outside, key=lambda i: cv2.contourArea(contours[i]))
                contour = contours[ci]

                def local(q):
                    return (
                        (cv2.approxPolyDP(q, 0.65, True).reshape(-1, 2) + [x0, y0]) * scale
                        + offset
                        - center
                    ).tolist()

                poly = local(contour)
                holes = [
                    local(contours[i])
                    for i, h in enumerate(hierarchy[0])
                    if h[3] == ci and cv2.contourArea(contours[i]) > 3
                ]
                # A circle is smooth geometry, not a polygonal compression contour.
                a = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * a / max(1, perimeter**2)
                if circularity > 0.84:
                    (cx, cy), rr = cv2.minEnclosingCircle(contour)
                    cc = np.array([cx + x0, cy + y0]) * scale + offset - center
                    poly = [
                        (cc + rr * scale * np.array([np.cos(t), np.sin(t)])).tolist()
                        for t in np.linspace(0, 2 * np.pi, 96, endpoint=False)
                    ]
                o["review_local_polygon"] = poly
                o["review_holes"] = holes
                o["review_shape_frame"] = f
                o["review_shape_source"] = "native RGB contour, immutable local geometry"
                o["review_size"] = (np.ptp(poly, axis=0)).tolist()
            if family == "O-56":
                P["matrix"] = P["objects"]
            path.write_text(json.dumps(P, indent=2) + "\n")
            print(
                family,
                P["sample"],
                len(P["objects"]),
                [len(o["review_holes"]) for o in P["objects"]],
            )


if __name__ == "__main__":
    main()
