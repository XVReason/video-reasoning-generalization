#!/usr/bin/env python3
"""Geometric QC for the `construction` regime (VideoThinkBench eyeballing)."""
import argparse, json, os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = (480, 873)          # the eyeballing canvas, width x height


def ink_mask(path):
    """Ink on the page, with the page found first."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    bright = (img > np.percentile(img, 60)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    num, lab, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    page = np.ones_like(img, bool)
    if num > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[big, cv2.CC_STAT_AREA] > 0.15 * img.size:
            page = cv2.dilate((lab == big).astype(np.uint8),
                              np.ones((9, 9), np.uint8)).astype(bool)
    paper = float(np.median(img[page])) if page.any() else float(np.median(img))
    m = ((img < paper * 0.55) & page).astype(np.uint8)
    return cv2.resize(m, REF, interpolation=cv2.INTER_NEAREST)


def _iou(a, b):
    u = int((a | b).sum())
    return int((a & b).sum()) / u if u else 0.0


NORM = 256


def _norm_crop(m, keep=0.99):
    """Crop to the ink bounding box and scale into a NORM square, ASPECT PRESERVED."""
    ys, xs = np.nonzero(m)
    if len(xs) < 10:
        return None, None
    lo = (1 - keep) / 2 * 100
    x0, x1 = np.percentile(xs, [lo, 100 - lo])
    y0, y1 = np.percentile(ys, [lo, 100 - lo])
    x0, x1, y0, y1 = int(x0), int(np.ceil(x1)) + 1, int(y0), int(np.ceil(y1)) + 1
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4:
        return None, None
    crop = m[y0:y1, x0:x1]
    f = (NORM - 8) / max(w, h)
    rs = cv2.resize(crop, (max(1, int(w * f)), max(1, int(h * f))),
                    interpolation=cv2.INTER_NEAREST)
    out = np.zeros((NORM, NORM), np.uint8)
    oy, ox = (NORM - rs.shape[0]) // 2, (NORM - rs.shape[1]) // 2
    out[oy:oy + rs.shape[0], ox:ox + rs.shape[1]] = rs
    return out, (w / m.shape[1], h / m.shape[0])


def _soft_ncc(a, b, sigma=5):
    """Normalised cross-correlation of the blurred masks."""
    fa = cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigma)
    fb = cv2.GaussianBlur(b.astype(np.float32), (0, 0), sigma)
    fa -= fa.mean(); fb -= fb.mean()
    d = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    return float((fa * fb).sum() / d) if d else 0.0


def compare(orig, edited):
    a, b = ink_mask(orig), ink_mask(edited)
    if a is None or b is None or not a.any() or not b.any():
        return None
    iou = _iou(a, b)

    def cm(m):
        ys, xs = np.nonzero(m)
        return xs.mean() / REF[0], ys.mean() / REF[1]

    (ax, ay), (bx, by) = cm(a), cm(b)
    shift = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 * 100

    fa = cv2.GaussianBlur(a.astype(np.float32), (9, 9), 0)
    fb = cv2.GaussianBlur(b.astype(np.float32), (9, 9), 0)
    try:
        (dx, dy), _ = cv2.phaseCorrelate(fa, fb)
    except Exception:                                   # noqa: BLE001
        dx, dy = (bx - ax) * REF[0], (by - ay) * REF[1]
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    b_al = cv2.warpAffine(b, M, REF, flags=cv2.INTER_NEAREST, borderValue=0)
    aligned = max(_iou(a, b_al), iou)

    na, boxa = _norm_crop(a)
    nb, boxb = _norm_crop(b)
    if na is None or nb is None:
        norm_iou, ncc, scale = 0.0, 0.0, 0.0
    else:
        k = np.ones((3, 3), np.uint8)
        norm_iou = _iou(cv2.dilate(na, k), cv2.dilate(nb, k))
        ncc = _soft_ncc(na, nb)
        scale = (boxb[0] * boxb[1]) / (boxa[0] * boxa[1]) if boxa[0] * boxa[1] else 0.0

    return {"iou": round(iou, 3), "aligned_iou": round(aligned, 3),
            "norm_iou": round(norm_iou, 3), "ncc": round(ncc, 3),
            "box_area_ratio": round(scale, 3),
            "shift_pct": round(shift, 2),
            "ink_pct_orig": round(100 * a.mean(), 3), "ink_pct_edit": round(100 * b.mean(), 3)}


def main():
    ap = argparse.ArgumentParser(description="Aligned ink IoU between an original and an edited figure.")
    ap.add_argument("original")
    ap.add_argument("edited")
    args = ap.parse_args()
    print(json.dumps(compare(args.original, args.edited)))


if __name__ == "__main__":
    main()
