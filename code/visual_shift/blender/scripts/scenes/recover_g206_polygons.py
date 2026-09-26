"""Recover the G-206 polygons that the selected-renders measurement dropped."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import tarfile
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
FROZEN_SHA = "a2e8da568d824ba6feb30549d6216bf27522096108a0f8796775ce4039cbc75b"
FROZEN_TAR = ROOT / f"work/bundles/{FROZEN_SHA}.tar.gz"
ABSTRACT = (
    ROOT / "data/VBVR-Bench-Data/Out-of-Domain_50/G-206_identify_pentagons_data-generator"
)
OUT = ROOT / "work/g206-rerender"
SAMPLES = ["00000", "00001", "00002", "00003", "00004"]
BACKGROUND_DISTANCE = 25.0  # RGB distance from the flat canvas; neutral fills sit >= 60
MATCH_PX = 12.0  # 1024-canvas centre distance for "already recovered"


def frozen_inputs(tar_path: Path) -> dict[str, dict]:
    """Read the G-206 input.json files from the frozen, hash-verified bundle."""
    data = tar_path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == FROZEN_SHA, "frozen bundle hash mismatch"
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for sample in SAMPLES:
            out[sample] = json.load(t.extractfile(f"input/G-206/{sample}/input.json"))
    return out


def detect(image: np.ndarray) -> tuple[list[dict], float, np.ndarray]:
    """Find every polygon on the flat canvas, at prepare_c's 512-px processing scale."""
    h, w = image.shape[:2]
    ps = min(1, 512 / max(w, h))
    pw, ph = round(w * ps), round(h * ps)
    im = cv2.resize(image, (pw, ph))
    scale = 1024 / max(pw, ph)
    off = np.array([(1024 - pw * scale) / 2, (1024 - ph * scale) / 2])
    border = np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]])
    bg = np.median(border, axis=0)
    mask = (np.linalg.norm(im.astype(float) - bg, axis=2) > BACKGROUND_DISTANCE).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        if cv2.contourArea(c) < 20:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        fill = np.zeros(im.shape[:2], np.uint8)
        cv2.drawContours(fill, [c], 0, 1, -1)
        core = cv2.erode(fill, np.ones((3, 3), np.uint8))
        pixels = im[(core if core.sum() else fill) > 0]
        rgb = np.median(pixels, axis=0).astype(int).tolist()
        mom = cv2.moments(c)
        center = [mom["m10"] / max(mom["m00"], 1), mom["m01"] / max(mom["m00"], 1)]
        poly = cv2.approxPolyDP(c, max(0.8, cv2.arcLength(c, True) * 0.009), True).reshape(-1, 2)
        coarse = len(cv2.approxPolyDP(c, cv2.arcLength(c, True) * 0.02, True))
        edge = np.zeros(im.shape[:2], np.uint8)
        cv2.polylines(edge, [poly.astype(np.int32)], True, 1, 4)
        has_border = bool(
            ((im.max(2) < 80) & (edge > 0)).sum()
            > max(8, cv2.arcLength(poly.astype(np.int32), True) * 0.15)
        )
        found.append(
            {
                "center": (np.array(center) * scale + off).tolist(),
                "bbox": [x * scale + off[0], y * scale + off[1], bw * scale, bh * scale],
                "rgb": rgb,
                "polygon": (poly.astype(float) * scale + off).tolist(),
                "area": float(cv2.contourArea(c)) * scale**2,
                "hue": float(cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0, 0]),
                "has_border": has_border,
                "_coarse_sides": coarse,
                "_saturation": int(cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0, 1]),
            }
        )
    return found, scale, off


def recover(sample: str, frozen: dict) -> tuple[dict | None, dict]:
    """Add the polygons the frozen input is missing for one sample."""
    src = ABSTRACT / sample
    digest = hashlib.sha256((src / "ground_truth.mp4").read_bytes()).hexdigest()
    assert digest == frozen["source_sha256"], (sample, "abstract source differs from frozen input")
    image = cv2.cvtColor(cv2.imread(str(src / "first_frame.png")), cv2.COLOR_BGR2RGB)
    found, _, _ = detect(image)
    existing = frozen["objects"]
    matched, added = set(), []
    for d in found:
        dist = [np.hypot(*(np.array(o["center"]) - d["center"])) for o in existing]
        j = int(np.argmin(dist)) if dist else -1
        if j >= 0 and dist[j] < MATCH_PX:
            assert j not in matched, (sample, "two detections matched one frozen object")
            matched.add(j)
        else:
            added.append(d)
    assert matched == set(range(len(existing))), (sample, "a frozen object was not re-detected")
    report = {
        "sample": sample,
        "abstract_polygons": len(found),
        "frozen_objects": len(existing),
        "added": [
            {
                "rgb": d["rgb"],
                "saturation": d["_saturation"],
                "vertices": len(d["polygon"]),
                "coarse_sides": d["_coarse_sides"],
                "center": [round(v, 1) for v in d["center"]],
            }
            for d in added
        ],
    }
    if not added:
        return None, report
    for d in added:
        # The new front panel must carry the polygon's true side count.
        assert len(d["polygon"]) == d["_coarse_sides"], (sample, d["polygon"], d["_coarse_sides"])
        d.pop("_coarse_sides")
        d.pop("_saturation")
    repaired = json.loads(json.dumps(frozen))
    objects = [dict(o) for o in repaired["objects"]] + added
    objects.sort(key=lambda o: o["center"][0])
    for i, o in enumerate(objects):
        o["id"] = str(i)
    repaired["objects"] = objects
    repaired["recovery"] = {
        "script": "scripts/scenes/recover_g206_polygons.py",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "frozen_bundle_sha256": FROZEN_SHA,
        "reason": "prepare_c colored() saturation>35 mask dropped a near-neutral polygon",
        "added_centers": [[round(v, 1) for v in d["center"]] for d in added],
    }
    report["repaired_objects"] = len(objects)
    return repaired, report


def main() -> None:
    """Recover missing G-206 polygons into work/g206-rerender/input."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen", type=Path, default=FROZEN_TAR)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    frozen = frozen_inputs(args.frozen)
    reports = []
    for sample in SAMPLES:
        repaired, report = recover(sample, frozen[sample])
        reports.append(report)
        logger.info(json.dumps(report))
        if repaired is not None:
            dst = args.out / "input/G-206" / sample
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "input.json").write_text(json.dumps(repaired, separators=(",", ":")))
    (args.out / "recovery.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
