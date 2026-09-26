"""Recover G-43 furniture icons, room by room, from the abstract first frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pprint
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = (
    ROOT / "data/VBVR-Bench-Data/In-Domain_50/G-43_understand_scene_structure_data-generator"
)
SHARED = ROOT / "work/selected-renders/input/G-43"
MODULE = ROOT / "scripts/scenes/scene_floorplan_furniture.py"
SAMPLES = ["00000", "00001", "00002", "00003", "00004"]


def near(cr: np.ndarray, rgb, tol: int) -> np.ndarray:
    return np.abs(cr - np.array(rgb)).max(2) <= tol


def comps(mask: np.ndarray, min_area: int = 1) -> list[dict]:
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = map(int, st[i])
        if a >= min_area:
            out.append(dict(bbox=[x, y, w, h], area=a, mask=lab == i))
    return out


def close(mask: np.ndarray, k: int) -> np.ndarray:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0


def inside(bbox, box) -> bool:
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    return box[0] <= cx <= box[0] + box[2] and box[1] <= cy <= box[1] + box[3]


def union(a, b):
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return [x0, y0, x1 - x0, y1 - y0]


def grow(bbox, d, limit):
    x, y, w, h = bbox
    x0, y0 = max(0, x - d), max(0, y - d)
    x1, y1 = min(limit[1], x + w + d), min(limit[0], y + h + d)
    return [x0, y0, x1 - x0, y1 - y0]


def largest_rect(mask: np.ndarray):
    """Largest axis-aligned all-true rectangle (histogram method)."""
    h, w = mask.shape
    heights = np.zeros(w, int)
    best = (0, None)
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                start, height = stack.pop()
                area = height * (x - start)
                if area > best[0]:
                    best = (area, [start, y - height + 1, x - start, height])
            stack.append((start, cur))
    return best[1]


def decompose(mask: np.ndarray, min_area: int = 500, limit: int = 3) -> list:
    mask = mask.copy()
    rects = []
    for _ in range(limit):
        r = largest_rect(mask)
        if r is None or r[2] * r[3] < min_area:
            break
        rects.append(r)
        x, y, w, h = r
        mask[y : y + h, x : x + w] = False
    return rects


def side_of(bbox, point) -> str:
    """Which side of `bbox` the point lies toward (image axes: y grows downward)."""
    x, y, w, h = bbox
    dx = (point[0] - (x + w / 2)) / max(w, 1)
    dy = (point[1] - (y + h / 2)) / max(h, 1)
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    return "bottom" if dy > 0 else "top"


def nearest_wall(bbox, room) -> str:
    x, y, w, h = bbox
    rx, ry, rw, rh = room
    gaps = dict(left=x - rx, right=rx + rw - (x + w), top=y - ry, bottom=ry + rh - (y + h))
    return min(gaps, key=gaps.get)


def windows(cr: np.ndarray):
    # Glazing is (200, 216, 248); the bathroom towel (218, 239, 248) must not match.
    blue = (cr[..., 2] >= 225) & (cr[..., 2] - cr[..., 0] >= 40) & (cr[..., 0] <= 212)
    panes = np.zeros(blue.shape, bool)
    for c in comps(blue, 120):
        x, y, w, h = c["bbox"]
        panes[y : y + h, x : x + w] = True
    # Mullions split one window into 2-4 panes; join them before adding the frame.
    return [grow(c["bbox"], 3, cr.shape) for c in comps(close(panes, 15), 120)]


def detect_room(im: np.ndarray, room: dict) -> dict:
    """Icons in one room, in padded-crop coordinates first, then shifted to the frame."""
    pad = 14
    x0, y0, w0, h0 = room["bbox"]
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(1024, x0 + w0 + pad), min(1024, y0 + h0 + pad)
    cr = im[Y0:Y1, X0:X1].astype(int)
    rb = [x0 - X0, y0 - Y0, w0, h0]  # room rect inside the padded crop
    floor = np.array(room["rgb"])
    interior = np.zeros(cr.shape[:2], bool)
    interior[rb[1] : rb[1] + rb[3], rb[0] : rb[0] + rb[2]] = True
    wins = windows(np.where(interior[..., None], cr, 0))
    for wb in wins:
        # Window icons (glazing + frame) are not furniture; drop them from every mask.
        gx, gy, gw, gh = grow(wb, 4, cr.shape)
        interior[gy : gy + gh, gx : gx + gw] = False
    nf = (np.abs(cr - floor).max(2) > 14) & interior
    items: list[dict] = []
    kind = room["kind"]

    def add(t, bbox, **extra):
        items.append(dict(type=t, bbox=[int(v) for v in bbox], **extra))

    if kind == "bedroom":
        brown = (near(cr, (154, 137, 115), 16) | near(cr, (124, 110, 90), 16)) & interior
        pillows = near(cr, (214, 217, 226), 14) & interior
        lamps = (cr[..., 0] > 150) & (cr[..., 1] > 160) & (cr[..., 2] < 130) & interior
        lamp_c = [c["bbox"] for c in comps(lamps, 8)]
        parts = comps(close(brown, 3), 250)
        beds = []
        for c in parts:
            x, y, w, h = c["bbox"]
            pil = pillows[y + 4 : y + h - 4, x + 4 : x + w - 4]
            if pil.sum() > 80 and c["area"] > 5000:
                beds.append(c)
        for c in parts:
            x, y, w, h = c["bbox"]
            if c in beds:
                continue
            # The dark headboard band is drawn as its own strip along one bed edge.
            if min(w, h) < 20 and any(
                inside(c["bbox"], grow(bd["bbox"], 12, (9999, 9999))) for bd in beds
            ):
                for bd in beds:
                    if inside(c["bbox"], grow(bd["bbox"], 12, (9999, 9999))):
                        bd["bbox"] = union(bd["bbox"], c["bbox"])
                continue
            lamp = any(inside(lb, grow(c["bbox"], 14, cr.shape)) for lb in lamp_c)
            if lamp or c["area"] < 2000:
                add("nightstand", c["bbox"], lamp=lamp)
            else:
                add("wardrobe", c["bbox"], wall=nearest_wall(c["bbox"], rb))
        for bd in beds:
            x, y, w, h = bd["bbox"]
            pil = pillows[y + 4 : y + h - 4, x + 4 : x + w - 4]
            ys, xs = np.nonzero(pil)
            head = side_of(bd["bbox"], (x + 4 + xs.mean(), y + 4 + ys.mean()))
            npil = len(comps(pil, 40))
            add("bed", bd["bbox"], head=head, pillows=max(1, min(2, npil)))
    elif kind == "storage":
        grey = near(cr, (163, 169, 161), 12) & interior
        for c in comps(close(grey, 5), 1200):
            bb = grow(c["bbox"], 2, cr.shape)
            x, y, w, h = bb
            sub = cr[y : y + h, x : x + w]
            cells = ~(sub.max(2) < 140) & interior[y : y + h, x : x + w]
            bins = []
            for bc in comps(cells, 80):
                bx, by, bw, bh = bc["bbox"]
                if (
                    min(bw, bh) < 8
                    or max(bw, bh) > 0.7 * min(w, h) + 12
                    or bc["area"] < 0.75 * bw * bh
                    or bx == 0
                    and bw > 0.6 * w
                ):
                    continue
                rgb = np.median(sub[bc["mask"]], axis=0).round().astype(int).tolist()
                if near(np.array([[rgb]]), (163, 169, 161), 3).all() or min(rgb) > 200:
                    continue  # a plain shelf section, or a neighbouring mirror's edge
                bins.append(dict(bbox=[bx + x - 1, by + y - 1, bw + 2, bh + 2], rgb=rgb))
            base = (np.abs(sub - floor).max(2) > 14) & (sub.min(2) <= 200)
            base &= ~near(sub, (163, 169, 161), 10) & interior[y : y + h, x : x + w]
            base &= sub.max(2) > 140  # bin fills, not their dark outlines
            R, G, B = sub[..., 0], sub[..., 1], sub[..., 2]
            hues = [R > B + 20, B > R + 15, (G > R + 8) & (G > B + 8)]

            def overlap_frac(a, q):
                ix = max(0, min(a[0] + a[2], q[0] + q[2]) - max(a[0], q[0]))
                iy = max(0, min(a[1] + a[3], q[1] + q[3]) - max(a[1], q[1]))
                return ix * iy / float(a[2] * a[3])

            for hue in hues:
                for bc in comps(base & hue, 60):
                    bx, by, bw, bh = bc["bbox"]
                    cand = [bx + x - 1, by + y - 1, bw + 2, bh + 2]
                    if min(bw, bh) < 8 or any(overlap_frac(cand, q["bbox"]) > 0.3 for q in bins):
                        continue
                    rgb = np.median(sub[bc["mask"]], axis=0).round().astype(int).tolist()
                    bins.append(dict(bbox=cand, rgb=rgb))
            add("rack", bb, bins=bins, wall=nearest_wall(bb, rb))
    elif kind == "kitchen":
        brown = near(cr, (174, 156, 134), 20) & interior
        dark = (cr.max(2) < 100) & interior
        outline = (cr.max(2) < 150) & nf
        sinkw = (cr[..., 2] >= cr[..., 0] + 4) & (cr.min(2) >= 215) & nf
        group = close(brown | dark | sinkw | outline, 7) & interior
        cands = comps(group, 300)
        counter = max(cands, key=lambda c: (brown & c["mask"]).sum())
        # The sink (with its dark tap dot) comes first so the hob cannot swallow it.
        sinks = comps(sinkw & counter["mask"], 150)
        no_sink = np.ones_like(dark)
        if sinks:
            s_bb = grow(max(sinks, key=lambda s: s["area"])["bbox"], 2, cr.shape)
            no_sink[s_bb[1] : s_bb[1] + s_bb[3], s_bb[0] : s_bb[0] + s_bb[2]] = False
        darks = comps(close(dark & no_sink, 5) & counter["mask"] & no_sink, 150)
        hob = None
        run_mask = close(counter["mask"], 5) & interior
        for d in sorted(darks, key=lambda d: -d["area"]):
            x, y, w, h = d["bbox"]
            sub = cr[y : y + h, x : x + w]
            rings = ((sub.max(2) >= 95) & (sub.max(2) <= 150)).mean()
            if hob is None and rings > 0.10 and d["area"] > 600:
                hob = d
                add("hob", d["bbox"])
                continue
            g = grow(d["bbox"], 5, cr.shape)
            ring = np.zeros_like(brown)
            ring[g[1] : g[1] + g[3], g[0] : g[0] + g[2]] = True
            ring[y : y + h, x : x + w] = False
            embedded = (brown | outline)[ring].mean() > 0.7
            add("appliance", d["bbox"], embedded=bool(embedded))
            if not embedded:
                run_mask[y - 2 : y + h + 2, x - 2 : x + w + 2] = False
        if sinks:
            add("sink", s_bb)
        for r in decompose(run_mask, 500, 3):
            add("counter", r, wall=nearest_wall(r, rb))
        for c in cands:
            if c is counter:
                continue
            x, y, w, h = c["bbox"]
            if c["area"] > 500 and min(w, h) > 20:
                add("fridge", c["bbox"], wall=nearest_wall(c["bbox"], rb))
    elif kind == "living":
        inner = interior.copy()
        inner[: rb[1] + 2], inner[rb[1] + rb[3] - 2 :] = False, False
        inner[:, : rb[0] + 2], inner[:, rb[0] + rb[2] - 2 :] = False, False
        tv = (cr.max(2) < 75) & inner
        rug = close(near(cr, (213, 197, 173), 7) & interior, 11)
        rugs = comps(rug, 3000)
        rug_bb = max(rugs, key=lambda c: c["area"])["bbox"] if rugs else None
        if rug_bb:
            add("rug", rug_bb)
        tan = near(cr, (194, 179, 147), 14) & interior
        outline = near(cr, (120, 118, 112), 18) & interior
        cells = comps(tan & ~outline, 40)
        units = []
        for t in comps(close(tv, 3), 250):
            x, y, w, h = t["bbox"]
            if min(w, h) < 12:
                continue
            bb = grow(t["bbox"], 3, cr.shape)
            for c in cells:  # the tan stand drawn against the screen
                if inside(c["bbox"], grow(bb, 14, cr.shape)) and c["area"] < 1.2 * t["area"]:
                    bb = union(bb, grow(c["bbox"], 3, cr.shape))
            units.append(bb)
            add("tv_unit", bb, screen=t["bbox"], wall=nearest_wall(bb, rb))
        cells = [c for c in cells if not any(inside(c["bbox"], u) for u in units)]
        used = set()
        if rug_bb:
            core = grow(rug_bb, -12, (9999, 9999))
            for i, c in enumerate(cells):
                if inside(c["bbox"], core) and 200 <= c["area"] < 3500:
                    x, y, w, h = c["bbox"]
                    oval = near(cr[y : y + h, x : x + w], (138, 122, 100), 26)
                    add("table", grow(c["bbox"], 3, cr.shape), centrepiece=bool(oval.sum() > 20))
                    used.add(i)

        def aligned(a, b, axis, gap):
            # same extent across `axis`, touching along it
            if axis == 0:  # stacked vertically
                return (
                    abs(a[0] - b[0]) <= 5
                    and abs(a[2] - b[2]) <= 6
                    and (abs(a[1] + a[3] - b[1]) <= gap or abs(b[1] + b[3] - a[1]) <= gap)
                )
            return (
                abs(a[1] - b[1]) <= 5
                and abs(a[3] - b[3]) <= 6
                and (abs(a[0] + a[2] - b[0]) <= gap or abs(b[0] + b[2] - a[0]) <= gap)
            )

        def chains(idx, gap):
            groups = []
            for i in idx:
                for g in groups:
                    if any(
                        aligned(cells[i]["bbox"], cells[j]["bbox"], ax, gap)
                        for j in g
                        for ax in (0, 1)
                    ):
                        g.append(i)
                        break
                else:
                    groups.append([i])
            return groups

        rest = [
            i
            for i, c in enumerate(cells)
            if i not in used and not (rug_bb and inside(c["bbox"], core))
        ]
        shelf_groups = [
            g for g in chains([i for i in rest if cells[i]["area"] < 900], 8) if len(g) >= 3
        ]
        for g in shelf_groups:
            bb = cells[g[0]]["bbox"]
            for j in g[1:]:
                bb = union(bb, cells[j]["bbox"])
            bb = grow(bb, 3, cr.shape)
            add("bookshelf", bb, shelves=len(g), wall=nearest_wall(bb, rb))
        shelved = {j for g in shelf_groups for j in g}
        seats = [i for i in rest if i not in shelved and min(cells[i]["bbox"][2:]) >= 16]
        for g in chains(seats, 4):
            bb = cells[g[0]]["bbox"]
            for j in g[1:]:
                bb = union(bb, cells[j]["bbox"])
            x, y, w, h = bb
            if sum(cells[j]["area"] for j in g) < 500:
                continue
            if len(g) >= 2 or max(w, h) >= 100:
                # upholstered arms are drawn as heavy outline bars at both ends
                bb = [x - 9, y - 3, w + 18, h + 6] if w >= h else [x - 3, y - 9, w + 6, h + 18]
                add("sofa", bb, seats=max(2, len(g)), wall=nearest_wall(bb, rb))
            else:
                add("armchair", grow(bb, 3, cr.shape), wall=nearest_wall(bb, rb))
        if rug_bb:
            blur = cv2.blur(cr.astype(np.float32), (3, 3))
            dots = near(blur, (207, 190, 166), 3) & ~near(blur, (213, 197, 173), 3)
            x, y, w, h = rug_bb
            region = np.zeros_like(dots)
            region[y : y + h, x : x + w] = True
            for it in items:
                if it["type"] != "rug":
                    ix, iy, iw, ih = grow(it["bbox"], 3, cr.shape)
                    region[iy : iy + ih, ix : ix + iw] = False
            for d in comps(dots & region, 20):
                dx, dy, dw, dh = d["bbox"]
                if d["area"] <= 260 and 0.5 < dw / dh < 2:
                    add("chair", d["bbox"])
    elif kind == "bathroom":
        grey = near(cr, (195, 198, 206), 7)
        white = cr.min(2) >= 246
        towel = near(cr, (218, 239, 248), 7) & interior
        drains = [d["bbox"] for d in comps((cr.max(2) < 90) & interior, 20) if d["area"] < 200]
        for c in comps(close(nf, 3), 60):
            x, y, w, h = c["bbox"]
            m = c["mask"]
            if (grey & m).sum() >= 150:
                g = max(comps(grey & m, 60), key=lambda q: q["area"])
                add("vanity", grow(g["bbox"], 2, cr.shape), wall=nearest_wall(g["bbox"], rb))
                mirror = near(cr, (216, 226, 233), 8) & ~interior
                mm = comps(mirror & grow_mask(m, 18), 40)
                mirror_bb = max(mm, key=lambda q: q["area"])["bbox"] if mm else None
                if mirror_bb:
                    add("mirror", mirror_bb)
                gx, gy, gw, gh = grow(c["bbox"], 30, cr.shape)
                gray = cv2.cvtColor(
                    cr[gy : gy + gh, gx : gx + gw].astype(np.uint8), cv2.COLOR_RGB2GRAY
                )
                circles = cv2.HoughCircles(
                    gray,
                    cv2.HOUGH_GRADIENT,
                    1,
                    10,
                    param1=60,
                    param2=14,
                    minRadius=12,
                    maxRadius=30,
                )
                anchor = (
                    (mirror_bb[0] + mirror_bb[2] / 2, mirror_bb[1] + mirror_bb[3])
                    if mirror_bb
                    else (x + w / 2, y + h / 2)
                )
                if circles is not None:
                    cx_, cy_, r_ = min(
                        circles[0],
                        key=lambda q: math.dist((q[0] + gx, q[1] + gy), anchor),
                    )
                    cx_, cy_ = cx_ + gx, cy_ + gy
                    add("basin", [cx_ - r_, cy_ - r_, 2 * r_, 2 * r_])
                else:
                    basins = comps(close(white & close(m, 5), 3) & ~grey, 60)
                    if basins:
                        add("basin", max(basins, key=lambda q: q["area"])["bbox"])
            elif any(inside(d, c["bbox"]) for d in drains) and c["area"] >= 1000:
                d = next(d for d in drains if inside(d, c["bbox"]))
                add(
                    "bathtub",
                    c["bbox"],
                    wall=nearest_wall(c["bbox"], rb),
                    drain=[int(d[0] + d[2] / 2 + X0), int(d[1] + d[3] / 2 + Y0)],
                )
            elif c["area"] >= 300 and not any((t["mask"] & m).any() for t in comps(towel, 150)):
                sub = close(m, 3)[y : y + h, x : x + w]

                def spread(lines):
                    widths = [np.ptp(np.nonzero(q)[0]) for q in lines if q.any()]
                    return float(np.mean(widths)) if widths else 0.0

                qv, qh = max(3, h // 5), max(3, w // 5)
                vert = dict(top=spread(sub[:qv]), bottom=spread(sub[-qv:]))
                horz = dict(left=spread(sub[:, :qh].T), right=spread(sub[:, -qh:].T))

                def ratio(d):
                    a, c = sorted(d.values())
                    return c / max(a, 1.0)

                ends = vert if ratio(vert) >= ratio(horz) else horz
                add("toilet", c["bbox"], cistern=max(ends, key=ends.get))
        for t in comps(towel, 150):
            if min(t["bbox"][2:]) >= 10:
                add("towel_rail", grow(t["bbox"], 2, cr.shape))
    for it in items:
        it["bbox"][0] += X0
        it["bbox"][1] += Y0
        if "screen" in it:
            it["screen"] = [it["screen"][0] + X0, it["screen"][1] + Y0, *it["screen"][2:]]
        for bn in it.get("bins", []):
            bn["bbox"][0] += X0
            bn["bbox"][1] += Y0
    return dict(
        bbox=room["bbox"],
        kind=kind,
        items=items,
        windows=[[w[0] + X0, w[1] + Y0, w[2], w[3]] for w in wins],
    )


def grow_mask(m: np.ndarray, d: int) -> np.ndarray:
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * d + 1, 2 * d + 1), np.uint8)) > 0


COLORS = dict(
    bed=(200, 0, 0),
    wardrobe=(0, 120, 0),
    nightstand=(0, 0, 220),
    rack=(160, 0, 160),
    counter=(200, 100, 0),
    hob=(255, 0, 0),
    sink=(0, 160, 255),
    appliance=(0, 0, 0),
    fridge=(0, 200, 0),
    rug=(120, 60, 0),
    tv_unit=(255, 0, 255),
    table=(0, 0, 255),
    chair=(255, 0, 0),
    sofa=(0, 150, 0),
    armchair=(0, 150, 150),
    bookshelf=(150, 150, 0),
    toilet=(255, 0, 0),
    bathtub=(0, 0, 255),
    vanity=(0, 150, 0),
    basin=(255, 0, 255),
    towel_rail=(255, 140, 0),
    mirror=(0, 200, 200),
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--debug", type=Path, help="Write overlay PNGs of the recovered icons here")
    args = ap.parse_args()
    data = {}
    for s in SAMPLES:
        P = json.loads((SHARED / s / "input.json").read_text())
        src = BENCH / s / "ground_truth.mp4"
        assert hashlib.sha256(src.read_bytes()).hexdigest() == P["source_sha256"], s
        im = cv2.cvtColor(cv2.imread(str(BENCH / s / "first_frame.png")), cv2.COLOR_BGR2RGB)
        assert im.shape[:2] == (1024, 1024)
        rooms = [detect_room(im, r) for r in P["rooms"]]
        data[P["source_sha256"]] = dict(sample=s, rooms=rooms)
        if args.debug:
            args.debug.mkdir(parents=True, exist_ok=True)
            dbg = im.copy()
            for r in rooms:
                for it in r["items"]:
                    x, y, w, h = it["bbox"]
                    col = COLORS.get(it["type"], (0, 0, 0))
                    cv2.rectangle(dbg, (x, y), (x + w, y + h), col, 2)
                    cv2.putText(
                        dbg, it["type"][:6], (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1
                    )
            cv2.imwrite(str(args.debug / f"icons_{s}.png"), cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))
        for r in rooms:
            print(s, r["kind"], [it["type"] for it in r["items"]])
    body = pprint.pformat(data, width=100, sort_dicts=False)
    MODULE.write_text(
        '"""G-43 furniture icons recovered from the abstract first frames.\n\n'
        "Generated by recover_floorplan_furniture.py; keyed by source video SHA-256.\n"
        "Boxes are [x, y, w, h] in the source's 1024-px frame.\n"
        '"""\n\n'
        "# fmt: off\n"
        f"FURNITURE = {body}\n"
    )
    print("wrote", MODULE.relative_to(ROOT))


if __name__ == "__main__":
    main()
