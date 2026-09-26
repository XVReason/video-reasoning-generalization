"""Render any VBVR family from its recovered state plus a staging card."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import bpy
import mathutils
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/design_previews"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kits as K  # noqa: E402
import render_designs as b  # noqa: E402
import stage as st  # noqa: E402

CANVAS = 1024.0
PLAY = 10.0
S = PLAY / CANVAS
TARGET_SPAN = 7.2  # nominal world units a task occupies
MIN_ELEMENT = 1.05  # world units the median element should reach, for legibility
MAX_SPAN = 11.5
MAX_SPAN_OPEN = 42.0  # a corridor, yard or warehouse floor is long; a bench is not
CENTRE = [CANVAS / 2, CANVAS / 2]
HEIGHTS: dict[str, float] = {}
BUILT_W: list[float] = []
ANSWER_RING: dict = {}  # G-160 answer_rings provenance


def px(p):
    """Canvas pixel (x, y-down) -> world (x, y-up), centred on the task."""
    return ((p[0] - CENTRE[0]) * S, -(p[1] - CENTRE[1]) * S)


def lattice(P: dict) -> dict | None:
    """Recover the grid a family's `cells` sit on, or None when it cannot be confirmed."""
    cells = P.get("cells") or []
    if not cells or not all("row" in c and "col" in c for c in cells):
        return None
    rows = max(c["row"] for c in cells) + 1
    cols = max(c["col"] for c in cells) + 1
    if P.get("grid_bounds"):
        gx0, gy0, gx1, gy1 = P["grid_bounds"]
    else:
        gx0, gy0, gx1, gy1 = 0.0, 0.0, float(P["width"]), float(P["height"])
    pw, ph = (gx1 - gx0) / cols, (gy1 - gy0) / rows
    path = (P.get("objects") or [{}])[0].get("path") or []
    if not path:
        return None
    col0 = int((path[0][0] - gx0) // pw)
    row0 = int((path[0][1] - gy0) // ph)
    if not (0 <= row0 < rows and 0 <= col0 < cols):
        return None
    plain = _plain_rgb(cells)
    start = next((c for c in cells if c["row"] == row0 and c["col"] == col0), None)
    if start is None or tuple(start.get("rgb") or plain) == plain:
        return None
    return dict(rows=rows, cols=cols, x0=gx0, y0=gy0, pw=pw, ph=ph, plain=plain, start=(row0, col0))


def _plain_rgb(cells: list) -> tuple:
    """The colour most cells share is the floor; everything else is a mark."""
    counts: dict = {}
    for c in cells:
        k = tuple(c.get("rgb") or ())
        counts[k] = counts.get(k, 0) + 1
    return max(counts, key=counts.get) if counts else ()


def waypoint_roles(P: dict, lat: dict) -> dict:
    """Name each marked cell: where the run starts, where it ends, and the stops in order."""
    plain = lat["plain"]
    marked = {
        (c["row"], c["col"]): tuple(c.get("rgb") or ())
        for c in (P.get("cells") or [])
        if tuple(c.get("rgb") or ()) != plain and c.get("rgb")
    }
    if not marked:
        return {}
    walk = [tuple(rc) for rc in ((P.get("input_audit") or {}).get("cell_path") or [])]
    roles = {}
    start = lat["start"]
    roles[start] = dict(role="start", label="")
    end = walk[-1] if walk else None
    if end and end in marked and end != start:
        roles[end] = dict(role="goal", label="")
    n = 0
    for rc in walk:
        if rc in marked and rc not in roles:
            n += 1
            roles[rc] = dict(role="stop", label=str(n))
    for rc in marked:  # marked but never walked: still show it
        roles.setdefault(rc, dict(role="stop", label=""))
    return roles


def calibrate(
    P: dict, open_ground: bool = False, min_element: float | None = None,
    max_span: float | None = None,
) -> dict:
    """Scale and centre the canvas so every task spans the same width in the world."""
    global S
    S = PLAY / CANVAS
    x0, y0, x1, y1 = play_extent(P)
    span = max(x1 - x0, y1 - y0, 1e-6)
    sizes = [max(footprint(o, 0)) for o in P.get("objects", []) if max(footprint(o, 0)) > 0]
    if P.get("points"):
        sizes = [26.0 * S]
    for c in P.get("cells", []) or []:
        if c.get("bbox"):
            sizes.append(max(c["bbox"][2], c["bbox"][3]) * S)
    med = float(np.median(sizes)) if sizes else span
    ceiling = MAX_SPAN_OPEN if open_ground else MAX_SPAN
    if max_span:
        # A room has walls: a grid scaled past them starts its runs inside the plaster.
        ceiling = min(ceiling, float(max_span))
    want = MIN_ELEMENT if min_element is None else float(min_element)
    factor = min(want / max(med, 1e-6), ceiling / span)
    factor = min(max(factor, 0.35), 6.0)
    S *= factor
    CENTRE[0] = (x0 + x1) / 2 / (PLAY / CANVAS) + CANVAS / 2
    CENTRE[1] = CANVAS / 2 - (y0 + y1) / 2 / (PLAY / CANVAS)
    return {
        "raw_span": round(span, 2),
        "median_element_raw": round(med, 2),
        "scale_factor": round(factor, 3),
        "scaled_span": round(span * factor, 2),
        "scaled_median_element": round(med * factor, 2),
        "units_per_px": round(S, 6),
    }


def shape_of(o: dict) -> str:
    """The element's shape class: stated if the extractor recorded one, else measured."""
    if o.get("shape"):
        return {"circle": "disc"}.get(o["shape"], o["shape"])
    poly = o.get("polygon")
    if not poly:
        return "square"
    pts = np.asarray(poly, float)
    n = len(pts)
    w = pts[:, 0].max() - pts[:, 0].min()
    h = pts[:, 1].max() - pts[:, 1].min()
    aspect = w / max(h, 1e-6)
    area = 0.5 * abs(
        np.dot(pts[:, 0], np.roll(pts[:, 1], 1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], 1))
    )
    fill = area / max(w * h, 1e-6)
    if n >= 12 and fill > 0.7:
        return "disc" if 0.8 < aspect < 1.25 else "disc"
    if n <= 3:
        return "triangle"
    if fill < 0.62:
        return "triangle"
    if n <= 8 and fill < 0.86:
        return "polygon"
    return "square" if 0.82 < aspect < 1.22 else "rect"


def footprint(o: dict, f: int = 0):
    """Recovered (width, height) in world units at frame f."""
    if o.get("sizes"):
        s = o["sizes"][min(f, len(o["sizes"]) - 1)]
        return s[0] * S, s[1] * S
    if o.get("size"):
        return o["size"][0] * S, o["size"][1] * S
    if o.get("bbox"):
        return o["bbox"][2] * S, o["bbox"][3] * S
    poly = np.asarray(o.get("polygon", [[0, 0], [10, 10]]), float)
    return (poly[:, 0].ptp() or 10) * S, (poly[:, 1].ptp() or 10) * S


def centre(o: dict, f: int = 0):
    if o.get("path"):
        return o["path"][min(f, len(o["path"]) - 1)]
    if o.get("center"):
        return o["center"]
    poly = np.asarray(o["polygon"], float)
    return [poly[:, 0].mean(), poly[:, 1].mean()]


def present(o: dict, f: int) -> bool:
    """Whether the element exists at frame f, from whichever record the extractor wrote."""
    if o.get("visible") is not None:
        v = o["visible"]
        return bool(v[min(f, len(v) - 1)])
    if o.get("alpha") is not None:
        al = o["alpha"]
        return float(al[min(f, len(al) - 1)]) > 0.08
    birth, death = o.get("birth"), o.get("death")
    if birth is not None and f < birth:
        return False
    if death is not None and f > death:
        return False
    return True


def set_visible(ob, on: bool, frame: int):
    ob.hide_render = not on
    ob.hide_viewport = not on
    ob.keyframe_insert("hide_render", frame=frame)
    ob.keyframe_insert("hide_viewport", frame=frame)


def bind_objects(P: dict, card: dict, m: dict) -> None:
    """One real object per recovered element, replaying its recovered track."""
    kit = card["kit"]
    frames = P["frames"]
    overrides = card.get("element_overrides", {})
    lat = lattice(P) if not any(c.get("bbox") for c in (P.get("cells") or [])) else None
    lat_cell = min(lat["pw"], lat["ph"]) * S if lat else 0.0
    for i, o in enumerate(P.get("objects", [])):
        shape = shape_of(o)
        w, h = footprint(o, 0)
        if w <= 0 or h <= 0:
            continue
        rgb = o.get("rgb") or o.get("rgb_path", [[180, 180, 180]])[0]
        if card.get("element_cells") and lat_cell:
            want = float(card["element_cells"]) * lat_cell
            k = want / max(w, h, 1e-6)
            w, h = w * k, h * k
        root = b.root(f"Element {i}")
        over = dict(overrides.get(str(i), {}))
        if "hollow" in o and kit == "plumbing":
            over["hollow"] = bool(o["hollow"])
        height = K.build(kit, shape, root, w, h, rgb, m, seed=i, **over)
        HEIGHTS[str(o.get("id", i))] = round(height, 3)
        BUILT_W.append(round(max(w, h), 3))
        lift = card.get("lift", 0.0)
        # Position, scale and presence per frame — all recovered, none invented.
        base_w, base_h = w, h
        for f in range(frames):
            x, y = px(centre(o, f))
            root.location = (x, y, lift)
            root.keyframe_insert("location", frame=f + 1)
            if o.get("sizes"):
                fw, fh = footprint(o, f)
                if card.get("element_cells") and lat_cell:
                    fw, fh = fw * k, fh * k
                root.scale = (fw / max(base_w, 1e-6), fh / max(base_h, 1e-6), 1.0)
                root.keyframe_insert("scale", frame=f + 1)
            set_visible(root, present(o, f), f + 1)


def bind_sorter(P: dict, card: dict, m: dict) -> list:
    """Iced biscuits cut to the recorded silhouettes, each with its marked destination."""
    built = []
    for i, o in enumerate(P.get("objects") or []):
        poly = o.get("polygon") or []
        if len(poly) < 3:
            continue
        cx, cy = centre(o, 0)
        local = [((q[0] - cx) * S, -(q[1] - cy) * S) for q in poly]
        root = b.root(f"Sorted biscuit {i}")
        K.cookie(root, local, o.get("rgb", [220, 180, 140]), m)
        for f in range(P["frames"]):
            root.location = (*px(centre(o, f)), 0.04)
            root.keyframe_insert("location", frame=f + 1)
            set_visible(root, present(o, f), f + 1)
        built.append(root)
        built += K.destination(local, px(centre(o, P["frames"] - 1)),
                               o.get("rgb", [220, 180, 140]),
                               (o.get("animal") or f"{i + 1}").upper(), m)
    return built


VERT_LIFT = 0.0


def upright(q):
    """Map a canvas point onto a vertical plane standing on the floor."""
    x, y = px(q)
    return (x, 0.0, y + VERT_LIFT)


def face_on(cam, built: list, fill: float) -> dict:
    """Point the camera square at a vertical arrangement and fit its real extent."""
    xs, zs = [], []
    for ob in built:
        if not hasattr(ob, "bound_box"):
            continue
        for corner in ob.bound_box:
            world = ob.matrix_world @ mathutils.Vector(corner)
            xs.append(world.x)
            zs.append(world.z)
    if not xs:
        return {}
    x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    span = max(x1 - x0, z1 - z0) / max(fill, 0.05)
    lens = cam.data.lens
    distance = span * lens / cam.data.sensor_width + 1.0
    cam.location = (cx, -distance, cz)
    cam.rotation_euler = (math.radians(82), 0.0, 0.0)
    cam.location = (cx, -distance, cz + distance * 0.14)
    return dict(plane="vertical", x_span=round(x1 - x0, 3), z_span=round(z1 - z0, 3),
                distance=round(distance, 2))


def bind_drop(P: dict, card: dict, m: dict) -> list:
    """A ball falling vertically past a measured height post."""
    built = []
    phys = P.get("physics") or {}
    objs = P.get("objects") or []
    if not objs:
        return built
    pts = [upright(centre(o, f)) for o in objs for f in range(P["frames"])]
    xs = [p[0] for p in pts]
    zs = [p[2] for p in pts]
    post_x = min(xs) - 1.4
    top, bottom = max(zs), min(zs)
    # The ball itself is rebuilt here so it rides the vertical plane, not the floor.
    for i, o in enumerate(objs):
        r = max(footprint(o, 0)) / 2 or 0.35
        ball = b.sphere(f"Falling ball {i}", (0, 0, 0), r,
                        st.tint("Rubber ball", o.get("rgb", [217, 59, 58]), 0.45))
        for f in range(P["frames"]):
            ball.location = upright(centre(o, f))
            ball.keyframe_insert("location", frame=f + 1)
            set_visible(ball, present(o, f), f + 1)
        built.append(ball)
    built.append(b.box("Height post", (post_x, 0.0, (top + bottom) / 2),
                       (0.16, 0.16, top - bottom + 0.6),
                       st.tint("Survey post", [232, 232, 228], 0.6), bevel=0.02))
    marks = int(float(phys.get("initial_height_m") or card.get("drop_height_m") or 10)) or 10
    for k in range(marks + 1):
        z = bottom + (top - bottom) * k / marks
        wide = k % 5 == 0
        built.append(b.box("Height graduation", (post_x + 0.16, 0.0, z),
                           (0.22 if wide else 0.13, 0.02, 0.04),
                           b.mat("Graduation", (30, 30, 32) if wide else (110, 110, 112), 0.6),
                           bevel=0))
        if wide:
            built.append(b.text(f"Height mark {k}", f"{k}m", (post_x - 0.55, 0.0, z), 0.30,
                                b.mat("Height numeral", (30, 30, 32), 0.6), plane="XZ"))
    return built


def bind_tank(P: dict, card: dict, m: dict) -> list:
    """A torch beam entering an aquarium and refracting at the waterline."""
    built = []
    start, hit, end = P.get("ray_start"), P.get("ray_hit"), P.get("ray_end")
    if not (start and hit and end):
        return built
    n = float(P.get("optical_coefficient") or 1.0)
    A, H, B = upright(start), upright(hit), upright(end)
    xs = [A[0], H[0], B[0]]
    zs = [A[2], H[2], B[2]]
    pad = (max(xs) - min(xs)) * 0.10
    x0, x1 = min(xs) - pad, max(xs) + pad
    z0, z1 = min(zs) - pad * 0.35, max(zs) + pad * 0.35
    built += K.fish_tank(x0, x1, z0, z1, H[2], m)

    beam_in = b.mat("Torch beam", (255, 244, 198), 0.1, emission=9.0)
    beam_out = b.mat("Refracted beam", (150, 216, 255), 0.1, emission=11.0)
    r = (x1 - x0) * 0.022
    FRONT = -0.08
    A = (A[0], FRONT, A[2]); H = (H[0], FRONT, H[2]); B = (B[0], FRONT, B[2])
    built.append(b.tube("Incident beam", [A, H], r, beam_in))
    built.append(b.tube("Refracted beam", [H, B], r * 1.25, beam_out))
    # The beam must reach the glass, so extend it to the tank wall if it stops short.
    import mathutils as _mu
    dvec = (_mu.Vector(B) - _mu.Vector(H))
    if dvec.length > 1e-6:
        far = _mu.Vector(H) + dvec.normalized() * (x1 - x0) * 1.2
        built.append(b.tube("Refracted beam to wall", [B, tuple(far)], r * 1.25, beam_out))
    built.append(b.sphere("Entry point", H, r * 2.0,
                          b.mat("Entry glow", (255, 255, 240), 0.1, emission=16.0)))
    built += K.torch(A, H, m, length=(x1 - x0) * 0.22)

    top = (H[0], H[1], H[2] + (z1 - z0) * 0.34)
    bot = (H[0], H[1], H[2] - (z1 - z0) * 0.34)
    dash = b.mat("Surface normal", (250, 250, 248), 0.4, emission=1.2)
    for k in range(11):
        t0, t1 = k / 11.0, (k + 0.55) / 11.0
        p0 = tuple(top[i] + (bot[i] - top[i]) * t0 for i in range(3))
        p1 = tuple(top[i] + (bot[i] - top[i]) * t1 for i in range(3))
        built.append(b.tube("Normal dash", [p0, p1], r * 0.45, dash))

    def arc(p_from, up, label, rgb, radius):
        v = mathutils.Vector((p_from[0] - H[0], 0.0, p_from[2] - H[2])).normalized()
        nrm = mathutils.Vector((0.0, 0.0, 1.0 if up else -1.0))
        steps = 22
        pts = []
        for k in range(steps + 1):
            t = k / steps
            d = (nrm.lerp(v, t)).normalized() * radius
            pts.append((H[0] + d.x, H[1], H[2] + d.z))
        built.append(b.tube(f"Angle arc {label}", pts, r * 0.5,
                            b.mat(f"Angle ink {label}", rgb, 0.4, emission=1.6)))
        mid = pts[len(pts) // 2]
        deg = math.degrees(nrm.angle(v))
        built.append(b.text(f"Angle label {label}",
                            f"{label} {deg:.0f}\u00b0",
                            (mid[0] + radius * 0.34, mid[1], mid[2] + radius * 0.18),
                            radius * 0.42,
                            b.mat(f"Angle text {label}", rgb, 0.4, emission=1.2), plane="XZ"))

    arc(A, True, "i", (255, 214, 120), (x1 - x0) * 0.13)
    arc(B, False, "r", (150, 214, 255), (x1 - x0) * 0.17)
    built.append(b.text("Refractive index", f"n = {n:g}",
                        (x0 + (x1 - x0) * 0.06, 0.0, z1 - (z1 - z0) * 0.07),
                        (x1 - x0) * 0.055,
                        b.mat("Index text", (248, 248, 244), 0.4, emission=0.9), plane="XZ"))
    return built


_FONTS: dict = {}


def bundled_font(name: str):
    if name not in _FONTS:
        path = Path(bpy.utils.resource_path("LOCAL")) / "datafiles" / "fonts" / name
        _FONTS[name] = bpy.data.fonts.load(str(path)) if path.exists() else None
    return _FONTS[name]


def show_tree(ob, on: bool, frame: int) -> None:
    """set_visible for an assembly: Blender does not hide children with their parent."""
    for x in [ob, *ob.children_recursive]:
        set_visible(x, on, frame)


def ink_stroke(name, p0, p1, width, mat, z):
    (x0, y0), (x1, y1) = px(p0), px(p1)
    length = math.hypot(x1 - x0, y1 - y0)
    ob = b.box(name, ((x0 + x1) / 2, (y0 + y1) / 2, z), (max(length, 1e-4), width, 0.0006),
               mat, bevel=0)
    ob.rotation_euler.z = math.atan2(y1 - y0, x1 - x0)
    return ob


def ink_arrowhead(name, tip, toward, size, mat, z):
    """A filled arrowhead with its point at `tip`, aimed away from `toward`."""
    (tx, ty), (fx, fy) = px(tip), px(toward)
    a = math.atan2(ty - fy, tx - fx)
    ux, uy, nx, ny = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
    verts = [(0.0, 0.0, 0.0),
             (-size * ux + 0.42 * size * nx, -size * uy + 0.42 * size * ny, 0.0),
             (-size * ux - 0.42 * size * nx, -size * uy - 0.42 * size * ny, 0.0)]
    root = b.root(name, (tx, ty, z))
    b.mesh(name + " body", verts, [(0, 1, 2)], mat, root)
    return root


CANVAS_FACE = -0.20  # stretched canvas face, in front of a wall at y=0


def trace_progress(P: dict) -> tuple[list, list]:
    """The outline the source draws, as one path plus how far along it each frame is."""
    ann = polyline_frames(P) or []
    frames = [(a[0].get("polygon") if isinstance(a[0], dict) else a[0]) if a else None for a in ann]
    fin = next((p for p in reversed(frames) if p), None)
    if not fin or len(fin) < 3:
        return [], []

    def length(p):
        return sum(math.dist(p[i], p[i + 1]) for i in range(len(p) - 1))

    total = length(fin)
    fwd = list(fin) + [fin[0]]
    rev = [fin[0]] + list(reversed(fin[1:])) + [fin[0]]

    def at(path, s):
        acc = 0.0
        for i in range(len(path) - 1):
            d = math.dist(path[i], path[i + 1])
            if acc + d >= s:
                t = (s - acc) / max(d, 1e-9)
                return (path[i][0] + (path[i + 1][0] - path[i][0]) * t,
                        path[i][1] + (path[i + 1][1] - path[i][1]) * t)
            acc += d
        return tuple(path[-1])

    prog, best = [], 0.0
    for p in frames:
        if not p:
            v = 0.0
        elif p == fin:
            v = 1.0
        else:
            v = min(1.0, length(p) / (2 * total))
        best = max(best, v)
        prog.append(best)
    path = fwd
    for p, v in zip(frames, prog):
        if p and 0.15 < v < 0.45:
            tip = max(p, key=lambda q: math.dist(q, fin[0]))
            if math.dist(tip, at(rev, v * total)) < math.dist(tip, at(fwd, v * total)):
                path = rev
            break
    return path, prog


def bind_wall_canvas(P: dict, card: dict, m: dict) -> list:
    """The recorded shapes as a painting on a stretched canvas hanging on a studio wall."""
    built = []
    span = CANVAS * S
    zc = VERT_LIFT
    yf = CANVAS_FACE
    linen = b.mat("Primed canvas", (240, 237, 228), 0.88, noise=0.45)
    canvas = b.box("Stretched canvas", (0.0, yf / 2, zc), (span, -yf, span), linen, bevel=0.012)
    built.append(canvas)
    objs = [o for o in (P.get("objects") or []) if len(o.get("polygon") or []) >= 3]
    film = 0.0022
    for i, o in enumerate(objs):
        if o.get("shape") == "circle" and o.get("bbox"):
            bx, by, bw, bh = o["bbox"]
            cx, cy = bx + bw / 2, by + bh / 2
            poly = [(cx + bw / 2 * math.cos(2 * math.pi * k / 96),
                     cy + bh / 2 * math.sin(2 * math.pi * k / 96)) for k in range(96)]
        else:
            poly = o["polygon"]
        pts = [upright(q) for q in poly]
        y0, y1 = yf - film * (i + 1), yf - film * i + 0.0004
        n = len(pts)
        verts = [(x, y0, z) for x, _, z in pts] + [(x, y1, z) for x, _, z in pts]
        faces = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
        faces += [(k, n + k, n + (k + 1) % n, (k + 1) % n) for k in range(n)]
        paint = st.tint(f"Oil paint {i}", o.get("rgb", [200, 190, 170]), 0.34, noise=0.12)
        built.append(b.mesh(f"Painted shape {i}", verts, faces, paint))
    face = yf - film * len(objs)
    # The outline, painted on progressively along the source's own trace.
    path, prog = trace_progress(P)
    frames = P["frames"]
    if path:
        red = b.mat("Cadmium red", (206, 22, 18), 0.32)
        r = float(card.get("stroke_px", 4.0)) * S
        pts3 = [upright(q) for q in path]
        stroke = b.tube("Outline stroke", [(x, face - r * 0.35, z) for x, _, z in pts3], r, red)
        cu = stroke.data
        cu.bevel_factor_mapping_end = "SPLINE"
        cu.use_fill_caps = True
        f0 = next((f for f, v in enumerate(prog) if v > 0), frames)
        for f in range(frames):
            cu.bevel_factor_end = max(prog[min(f, len(prog) - 1)], 0.002)
            cu.keyframe_insert("bevel_factor_end", frame=f + 1)
            set_visible(stroke, f >= f0, f + 1)
        built.append(stroke)
        built.append(brush_follow(path, prog, face, f0, frames, m))
    return built


def brush_follow(path: list, prog: list, face: float, f0: int, frames: int, m: dict):
    """A round brush loaded with red, its tip riding the drawn end of the outline."""
    wood = b.mat("Brush handle", (26, 30, 36), 0.35)
    ferrule = m.get("steel") or b.mat("Ferrule", (190, 190, 186), 0.25, metal=1)
    hair = b.mat("Loaded bristle", (186, 26, 20), 0.5)
    root = b.root("Paint brush")
    b.lathe("Brush bristles", [(0.0, 0.004), (0.03, 0.022), (0.13, 0.034), (0.17, 0.032)], hair, root)
    b.lathe("Brush ferrule", [(0.16, 0.036), (0.34, 0.040), (0.36, 0.036)], ferrule, root)
    b.lathe("Brush handle", [(0.35, 0.034), (0.55, 0.042), (1.25, 0.030), (1.30, 0.0)], wood, root)
    axis = mathutils.Vector((0.42, -0.78, -0.46)).normalized()
    root.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
    lengths = [0.0]
    for i in range(len(path) - 1):
        lengths.append(lengths[-1] + math.dist(path[i], path[i + 1]))
    total = lengths[-1] or 1.0

    def point(v):
        s = v * total
        for i in range(len(path) - 1):
            if lengths[i + 1] >= s:
                t = (s - lengths[i]) / max(lengths[i + 1] - lengths[i], 1e-9)
                return (path[i][0] + (path[i + 1][0] - path[i][0]) * t,
                        path[i][1] + (path[i + 1][1] - path[i][1]) * t)
        return path[-1]

    done = next((f for f, v in enumerate(prog) if v >= 1.0), frames)
    for f in range(frames):
        v = prog[min(f, len(prog) - 1)]
        x, _, z = upright(point(v))
        # Poised just off the canvas before the first touch; lifted clear once closed.
        lift = 0.0
        if f < f0:
            lift = min(0.35, 0.05 * (f0 - f))
        elif f > done:
            lift = min(0.45, 0.06 * (f - done))
        root.location = (x + axis.x * lift, face + axis.y * lift - 0.004, z + axis.z * lift)
        root.keyframe_insert("location", frame=f + 1)
    return root


def bind_paper_ray(P: dict, card: dict, m: dict) -> list:
    built = []
    A, H, E = P.get("ray_start"), P.get("ray_hit"), P.get("ray_end")
    if not (A and H and E):
        return built
    frames = P["frames"]
    unit = S
    bnd = P.get("boundary") or [0, H[1] / 2, 511, H[1] / 2]
    # The boundary is recorded on the native 512 grid; the rays on the 1024 canvas.
    by = bnd[1] * 2.0 if abs(bnd[1] * 2.0 - H[1]) < abs(bnd[1] - H[1]) else bnd[1]
    zp = 0.012

    paper = b.mat("Cartridge paper", (244, 241, 231), 0.92, noise=0.25)
    under = b.mat("Under sheet", (236, 232, 220), 0.93, noise=0.2)
    grid = b.mat("Graph ruling", (176, 198, 212), 0.8)
    black = b.mat("Black drawing ink", (24, 24, 28), 0.45)
    pencil = b.mat("Graphite", (96, 96, 102), 0.6)
    blue = b.mat("Blue drawing ink", (30, 58, 196), 0.4)
    red = b.mat("Red drawing ink", (204, 30, 32), 0.4)

    cx, cy = px([512, 512])
    side = 1024 * unit
    sheet2 = b.box("Under sheet", (cx + side * 0.03, cy - side * 0.02, zp / 2 - 0.002),
                   (side * 1.08, side * 1.06, zp - 0.004), under, bevel=0)
    sheet2.rotation_euler.z = math.radians(-2.5)
    built += [sheet2, b.box("Optics worksheet", (cx, cy, zp / 2), (side * 1.06, side * 1.06, zp),
                             paper, bevel=0)]
    for k in range(0, 1025, 64):
        built.append(ink_stroke("Grid rule", [k, 0], [k, 1024], 1.3 * unit, grid, zp + 0.0003))
        built.append(ink_stroke("Grid rule", [0, k], [1024, k], 1.3 * unit, grid, zp + 0.0003))

    built.append(ink_stroke("Boundary line", [0, by], [1024, by], 5.0 * unit, black, zp + 0.0010))
    for x in range(8, 1024, 22):
        built.append(ink_stroke("Boundary hatch", [x, by + 5], [x + 11, by + 19], 1.8 * unit,
                                pencil, zp + 0.0008))
    built.append(ink_stroke("Normal tick", [H[0], H[1] - 36], [H[0], H[1] + 36], 2.2 * unit,
                            pencil, zp + 0.0009))

    d = math.hypot(H[0] - A[0], H[1] - A[1]) or 1.0
    base = [H[0] - (H[0] - A[0]) / d * 20, H[1] - (H[1] - A[1]) / d * 20]
    built.append(ink_stroke("Incident ray", A, base, 6.5 * unit, blue, zp + 0.0014))
    built.append(ink_arrowhead("Incident arrowhead", H, A, 24 * unit, blue, zp + 0.0016))

    sid = str(P.get("sample", "00000"))
    deg = (card.get("angle_labels") or {}).get(sid)
    shown = int(card.get("label_frames", 13))
    a_norm = math.atan2(-1.0, 0.0)
    a_ray = math.atan2(A[1] - H[1], A[0] - H[0])
    r = 60.0
    arc = []
    for k in range(25):
        t = a_norm + (a_ray - a_norm) * k / 24
        q = px([H[0] + r * math.cos(t), H[1] + r * math.sin(t)])
        arc.append((q[0], q[1], zp + 0.0015))
    arc_ob = b.tube("Angle arc", arc, 1.6 * unit, black)
    label = None
    if deg is not None:
        lx, ly = px([H[0] + 150, H[1] - 44])
        label = b.text("Angle label", f"θ = {deg}°", (lx, ly, zp + 0.0015),
                       40 * unit, b.mat("Label ink", (6, 6, 8), 0.85), plane="XY")
        font = bundled_font("NotoSansMath-Regular.woff2")
        if font is not None:
            label.data.font = font
    for f in range(frames):
        on = f < shown
        set_visible(arc_ob, on, f + 1)
        if label is not None:
            set_visible(label, on, f + 1)
    built.append(arc_ob)
    if label is not None:
        built.append(label)

    n = P.get("optical_coefficient")
    built.append(b.text("Air note", "AIR", (*px([74, by - 58]), zp + 0.0012), 28 * unit,
                        pencil, plane="XY"))
    if n is not None:
        built.append(b.text("Glass note", f"GLASS  n = {n:g}", (*px([170, by + 62]), zp + 0.0012),
                            28 * unit, pencil, plane="XY"))
    for ob in built[-2:]:
        if getattr(ob, "type", "") == "FONT" and bundled_font("NotoSansMath-Regular.woff2"):
            ob.data.font = bundled_font("NotoSansMath-Regular.woff2")

    tips = []
    for ann in P.get("red_annotations") or []:
        pts = [q for a in (ann or []) for q in a.get("polygon", [])]
        tips.append(max(pts, key=lambda q: (q[0] - H[0]) ** 2 + (q[1] - H[1]) ** 2) if pts else None)
    tips += [tips[-1] if tips else None] * max(0, frames - len(tips))
    (hx, hy), (ex, ey) = px(H), px(E)
    ang = math.atan2(ey - hy, ex - hx)
    full = math.hypot(ex - hx, ey - hy) or 1.0
    ray = b.root("Refracted ray", (hx, hy, zp + 0.0014))
    ray.rotation_euler.z = ang
    b.box("Refracted ink", (full / 2, 0, 0), (full, 6.5 * unit, 0.0006), red, ray, bevel=0)
    head = b.root("Refracted arrowhead", (hx, hy, zp + 0.0016))
    head.rotation_euler.z = ang
    s24 = 24 * unit
    b.mesh("Refracted arrowhead body",
           [(0, 0, 0), (-s24, 0.42 * s24, 0), (-s24, -0.42 * s24, 0)], [(0, 1, 2)], red, head)
    pen = b.root("Drawing pen", (hx, hy, zp))
    L = 330 * unit
    b.cyl("Pen nib", (0, 0, 0.035 * L), 0.018 * L, 0.07 * L, red, pen)
    b.lathe("Pen cone", [(0.0, 0.020 * L), (0.10 * L, 0.050 * L), (0.16 * L, 0.052 * L)],
            b.mat("Pen grip", (40, 42, 46), 0.5), pen)
    b.cyl("Pen barrel", (0, 0, 0.52 * L), 0.050 * L, 0.72 * L,
          b.mat("Pen barrel", (236, 236, 232), 0.3), pen)
    b.cyl("Pen cap end", (0, 0, 0.94 * L), 0.053 * L, 0.12 * L, red, pen)
    b.box("Pen clip", (0.058 * L, 0, 0.74 * L), (0.012 * L, 0.03 * L, 0.34 * L),
          b.mat("Pen clip", (200, 202, 206), 0.25, metal=0.8), pen, bevel=0)
    pen.rotation_euler = (math.radians(-38), 0.0, math.radians(-40))
    for f in range(frames):
        tip = tips[f]
        on = tip is not None
        if on:
            tx, ty = px(tip)
            length = min(full, math.hypot(tx - hx, ty - hy))
            ray.scale = (max(length, 1e-4) / full, 1, 1)
            head.location = (hx + length * math.cos(ang), hy + length * math.sin(ang), zp + 0.0016)
            pen.location = (head.location.x, head.location.y, zp + 0.0005)
        ray.keyframe_insert("scale", frame=f + 1)
        head.keyframe_insert("location", frame=f + 1)
        pen.keyframe_insert("location", frame=f + 1)
        show_tree(ray, on, f + 1)
        show_tree(head, on, f + 1)
        show_tree(pen, on, f + 1)
    built += [ray, head, pen]

    steel = b.mat("Steel rule", (196, 198, 202), 0.25, metal=0.85)
    built.append(b.box("Steel rule", (cx - side * 0.05, cy - side * 0.62, 0.012),
                       (side * 0.9, side * 0.06, 0.012), steel, bevel=0.002))
    for k in range(31):
        x = cx - side * 0.5 + k * side * 0.03
        built.append(b.box("Rule mark", (x, cy - side * 0.62 + side * 0.018, 0.0186),
                           (0.004, side * (0.022 if k % 5 else 0.034), 0.0008), black, bevel=0))
    built.append(b.cyl("Pencil", (cx + side * 0.62, cy + side * 0.10, 0.05), 0.045,
                       side * 0.42, b.mat("Pencil paint", (232, 184, 44), 0.4), axis="Y"))
    built.append(b.box("Eraser", (cx + side * 0.64, cy - side * 0.30, 0.06),
                       (side * 0.08, side * 0.05, 0.12), b.mat("Eraser", (236, 150, 150), 0.8),
                       bevel=0.02))
    prot = b.root("Protractor", (cx + side * 0.36, cy + side * 0.64, 0.004))
    b.lathe("Protractor disc", [(0.0, side * 0.16), (0.004, side * 0.16), (0.004, 0.0)],
            b.mat("Frosted acrylic", (220, 232, 236), 0.35), prot)
    built.append(prot)
    return built


def frame_rect(cam, x0: float, y0: float, x1: float, y1: float, elevation: float,
               fill: float) -> dict:
    """Fit a flat rectangle lying on the desk into frame at the given elevation."""
    from bpy_extras.object_utils import world_to_camera_view
    target = mathutils.Vector(((x0 + x1) / 2, (y0 + y1) / 2, 0.0))
    ang = math.radians(elevation)
    direction = mathutils.Vector((0.0, -math.cos(ang), math.sin(ang)))
    corners = [mathutils.Vector((x, y, 0.0)) for x in (x0, x1) for y in (y0, y1)]
    margin = (1 - fill) / 2

    def fits(dist):
        cam.location = target + direction * dist
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        pts = [world_to_camera_view(bpy.context.scene, cam, c) for c in corners]
        return all(p.z > 0 and margin <= p.x <= 1 - margin and margin <= p.y <= 1 - margin
                   for p in pts)

    lo, hi = 0.2, 400.0
    for _ in range(44):
        mid = (lo + hi) / 2
        if fits(mid):
            hi = mid
        else:
            lo = mid
    fits(hi)
    cam.data.clip_end = 800
    return dict(plane="paper", distance=round(hi, 2), elevation=elevation)


def bind_manometer(P: dict, card: dict, m: dict) -> list:
    """Three connected glass tubes whose fluid columns replay the recorded levels."""
    built = []
    cols = P.get("fluid_columns") or []
    if not cols:
        return built
    rgb = P.get("fluid_color", [75, 75, 253])
    glass = b.mat("Borosilicate tube", (228, 234, 238), 0.06, transmission=0.9)
    fluid = st.tint("Coloured fluid", rgb, 0.18)
    bore = float(card.get("tube_bore", 22.0)) * S
    base_y = min(min(c["levels_y"]) for c in cols)
    floor_y = max(max(c["levels_y"]) for c in cols)
    zb = upright([0, floor_y])[2]
    zt = upright([0, base_y])[2]
    for i, c in enumerate(cols):
        x = upright([c["x"], 0])[0]
        built.append(b.cyl(f"Glass tube {i}", (x, 0, (zb + zt) / 2 + 0.6),
                           bore, abs(zt - zb) + 1.8, glass))
        col = b.cyl(f"Fluid column {i}", (x, 0, zb), bore * 0.88, 1.0, fluid)
        for f in range(P["frames"]):
            level = upright([0, c["levels_y"][min(f, len(c["levels_y"]) - 1)]])[2]
            h = max(0.02, level - zb)
            col.scale = (1, 1, h)
            col.location = (x, 0, zb + h / 2)
            col.keyframe_insert("scale", frame=f + 1)
            col.keyframe_insert("location", frame=f + 1)
        built.append(col)
        built.append(b.text(f"Tube label {i}", chr(65 + i), (x, 0, zb - 0.45), 0.30,
                            b.mat("Tube label", (32, 32, 34), 0.6), plane="XZ"))
    x0, x1 = upright([cols[0]["x"], 0])[0], upright([cols[-1]["x"], 0])[0]
    built.append(b.cyl("Connecting manifold", ((x0 + x1) / 2, 0, zb - 0.22),
                       bore * 0.9, abs(x1 - x0) + bore * 2, glass, axis="X"))
    return built


def bind_spin(P: dict, card: dict, m: dict) -> list:
    """Rigid plates turning about their own centroids by the recorded angle."""
    built = []
    total = float(P.get("rotation_degrees", 0)) * float(P.get("rotation_sign", 1))
    for i, o in enumerate(P.get("objects") or []):
        poly = o.get("polygon") or []
        if len(poly) < 3:
            continue
        cx, cy = o["center"]
        g = float(card.get("plate_scale", 1.0))
        local = [((q[0] - cx) * S * g, -(q[1] - cy) * S * g) for q in poly]
        root = b.root(f"Turning plate {i}", (*px([cx, cy]), 0.0))
        K.prism(f"Rigid source plate {i}", local, 0.04, float(card.get("plate_thickness", 0.26)),
                st.tint(f"Plate {i}", o.get("rgb", [200, 80, 200]), 0.45), root)
        K.prism(f"Plate face inlay {i}", [(x * 0.82, y * 0.82) for x, y in local],
                0.26, 0.30, st.tint(f"Inlay {i}", [246, 244, 238], 0.5), root)
        for f in range(P["frames"]):
            t = f / max(P["frames"] - 1, 1)
            root.rotation_euler = (0, 0, math.radians(total * t))
            root.keyframe_insert("rotation_euler", frame=f + 1)
        built.append(root)
    return built


def bind_canvas(P: dict, card: dict, m: dict) -> list:
    """Stage the recorded shapes as paint on a stretched canvas."""
    objs = [o for o in (P.get("objects") or []) if len(o.get("polygon") or []) >= 3]
    if not objs:
        return []
    xs = [q[0] for o in objs for q in o["polygon"]]
    ys = [q[1] for o in objs for q in o["polygon"]]
    (x0, y0), (x1, y1) = px([min(xs), min(ys)]), px([max(xs), max(ys)])
    built = K.canvas_ground(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), m)
    frames = P["frames"]
    for i, o in enumerate(objs):
        xy = [px(q) for q in o["polygon"]]
        z = 0.05 + i * 0.010          # later in the list = painted later = on top
        built.append(K.paint_shape(xy, z, o.get("rgb", [200, 190, 170]), f"Paint {i}"))
        alpha = o.get("border_alpha")
        if isinstance(alpha, list) and alpha:
            built += K.paint_border(xy, z + 0.05, frames, alpha)
        elif o.get("has_border"):
            built += K.paint_border(xy, z + 0.05, frames, [1.0] * frames)
    return built


def bind_workpiece(P: dict, card: dict, m: dict) -> list:
    """Stage a recorded polygon as a real cut panel, keeping its outline exactly."""
    built = []
    for o in P.get("objects", []) or []:
        poly = o.get("polygon") or []
        if len(poly) < 3:
            continue
        xy = [px(q) for q in poly]
        built += K.panel(
            None, xy, float(card.get("stock_thickness", 16.0)) * S, o.get("rgb", [190, 180, 160]), m
        )
    return built


def bind_scatter(P: dict, card: dict, m: dict) -> list:
    """Build a real object at every scattered point the state records."""
    pts = P.get("points") or []
    if not pts:
        return []
    size = float(card.get("scatter_size", 26.0)) * S
    built = []
    for i, p in enumerate(pts):
        x, y = px(p)
        root = b.root(f"Item {i}", (x, y, 0.0))
        rgb = SCATTER_RGB[i % len(SCATTER_RGB)]
        K.build(card["kit"], "square", root, size, size, rgb, m, seed=i)
        built.append(root)
    return built


SCATTER_RGB = [
    [196, 40, 44],
    [232, 148, 30],
    [246, 206, 52],
    [58, 150, 74],
    [42, 104, 186],
    [138, 74, 168],
    [236, 236, 232],
    [60, 62, 66],
]


def tape_loop(name: str, ring: list, width: float, z0: float, material) -> list:
    """A closed loop of floor-marking tape: one straight strip per recorded edge."""
    t = 0.006
    made = []
    for k in range(len(ring)):
        (ax, ay), (cx, cy) = ring[k], ring[(k + 1) % len(ring)]
        L = math.hypot(cx - ax, cy - ay) or 1e-6
        ux, uy = (cx - ax) / L, (cy - ay) / L
        nx, ny = -uy * width / 2, ux * width / 2
        ext = width * 0.35
        a = (ax - ux * ext, ay - uy * ext)
        c = (cx + ux * ext, cy + uy * ext)
        z = z0 + k * 0.0008
        quad = [(a[0] - nx, a[1] - ny), (a[0] + nx, a[1] + ny), (c[0] + nx, c[1] + ny), (c[0] - nx, c[1] - ny)]
        verts = [(x, y, z) for x, y in quad] + [(x, y, z + t) for x, y in quad]
        faces = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        made.append(b.mesh(f"{name} strip {k}", verts, faces, material))
    return made


def bind_loops(P: dict, card: dict, m: dict) -> list:
    """Stage overlapping regions as loops of tape laid flat on the surface."""
    objs = P.get("objects") or []
    polys = [o.get("polygon") or [] for o in objs]
    keep = []
    for i, poly in enumerate(polys):
        if not poly:
            continue
        others = [j for j in range(len(polys)) if j != i and polys[j]]
        if len(others) >= 2 and all(_inside(poly, polys[j]) for j in others):
            continue  # the intersection region: the two hoops already describe it
        keep.append(i)
    built = []
    w = float(card.get("tape_width", 24.0)) * S
    for layer, i in enumerate(keep):
        o = objs[i]
        ring = [px(q) for q in o["polygon"]]
        tape = st.tint(f"Marking tape {i}", o.get("rgb", [200, 80, 60]), 0.58, noise=0.10)
        built += tape_loop(f"Tape loop {i}", ring, w, 0.001 + layer * 0.02, tape)
    return built


def _inside(inner: list, outer: list) -> bool:

    def hit(pt, poly):
        x, y = pt
        c = False
        for k in range(len(poly)):
            x1, y1 = poly[k]
            x2, y2 = poly[(k + 1) % len(poly)]
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
                c = not c
        return c

    return all(hit(q, outer) for q in inner)


def bind_lattice(P: dict, lat: dict, card: dict, m: dict) -> list:
    """Paint the route as real floor markings and stand a real station on every mark."""
    built = []
    rows, cols, pw, ph = lat["rows"], lat["cols"], lat["pw"], lat["ph"]
    roles = waypoint_roles(P, lat)
    if not card.get("stop_numbers", True):
        roles = {rc: dict(spec, label="") for rc, spec in roles.items()}
    cw, ch = pw * S, ph * S
    line = st.tint("Lane paint", [196, 198, 200], 0.72, noise=0.12)

    def centre(r, c):
        return px([lat["x0"] + (c + 0.5) * pw, lat["y0"] + (r + 0.5) * ph])

    x_lo, y_lo = centre(0, 0)
    x_hi, y_hi = centre(rows - 1, cols - 1)
    w_all, h_all = abs(x_hi - x_lo) + cw, abs(y_hi - y_lo) + ch
    for c in range(cols + 1):
        x = min(x_lo, x_hi) - cw / 2 + c * cw
        built.append(
            b.box(
                "Lane line",
                (x, (y_lo + y_hi) / 2, 0.012),
                (cw * 0.035, h_all, 0.024),
                line,
                bevel=0,
            )
        )
    for r in range(rows + 1):
        y = min(y_lo, y_hi) - ch / 2 + r * ch
        built.append(
            b.box(
                "Lane line",
                ((x_lo + x_hi) / 2, y, 0.012),
                (w_all, ch * 0.035, 0.024),
                line,
                bevel=0,
            )
        )

    for c in P.get("cells") or []:
        if c.get("blocked"):
            x, y = centre(c["row"], c["col"])
            built += K.waypoint(card["kit"], "blocked", "", (x, y), min(cw, ch), m,
                            style=card.get("waypoint_style", "station"))

    for (r, c), spec in roles.items():
        x, y = centre(r, c)
        built += K.waypoint(
            card["kit"],
            spec["role"],
            spec["label"],
            (x, y),
            min(cw, ch),
            m,
            style=card.get("waypoint_style", "station"),
            rgb=next(
                (
                    cc.get("rgb")
                    for cc in (P.get("cells") or [])
                    if cc["row"] == r and cc["col"] == c
                ),
                None,
            ),
        )
    return built


def bind_extras(P: dict, card: dict, m: dict) -> list:
    """Payloads that carry the scene when `objects` is empty."""
    built = []
    frames = P["frames"]
    lat = lattice(P) if not any(c.get("bbox") for c in (P.get("cells") or [])) else None
    if lat and not P.get("grid_bounds"):
        built += bind_lattice(P, lat, card, m)
    # A lit grid: every cell is a real panel that switches with the recorded state.
    for c in P.get("cells", []) or []:
        if lat and not c.get("bbox"):
            continue  # already staged as lane markings above
        bbox = c.get("bbox")
        if bbox:
            x, y = px([bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2])
            w, h = bbox[2] * S, bbox[3] * S
        elif "row" in c and P.get("grid_bounds"):
            gx0, gy0, gx1, gy1 = P["grid_bounds"]
            rows, cols = P.get("grid_shape", [6, 6])
            w, h = (gx1 - gx0) / cols * S, (gy1 - gy0) / rows * S
            x, y = px(
                [
                    gx0 + (c["col"] + 0.5) * (gx1 - gx0) / cols,
                    gy0 + (c["row"] + 0.5) * (gy1 - gy0) / rows,
                ]
            )
        else:
            continue
        rgb = c.get("rgb", [210, 210, 205])
        body = b.box(
            "Grid panel",
            (x, y, 0.05),
            (w * 0.94, h * 0.94, 0.1),
            st.tint("Panel", rgb, 0.5),
            bevel=0.01,
        )
        face = b.box(
            "Panel face",
            (x, y, 0.105),
            (w * 0.8, h * 0.8, 0.02),
            b.mat(f"Panel lit {tuple(rgb)}", rgb, 0.3, emission=2.2),
            bevel=0,
        )
        on = c.get("on")
        if isinstance(on, list):
            for f in range(frames):
                set_visible(face, bool(on[min(f, len(on) - 1)]), f + 1)
        built += [body, face]
    for r in P.get("rooms", []) or []:
        bx = r["bbox"]
        x, y = px([bx[0] + bx[2] / 2, bx[1] + bx[3] / 2])
        built.append(
            b.box(
                f"Room floor {r.get('kind', '')}",
                (x, y, 0.02),
                (bx[2] * S, bx[3] * S, 0.04),
                st.tint("Floor finish", r.get("rgb", [220, 220, 215]), 0.7, noise=0.15),
                bevel=0,
            )
        )
    for w_rect in P.get("wall_rects", []) or []:
        wx, wy, ww, wh = w_rect
        x, y = px([wx + ww / 2, wy + wh / 2])
        built.append(
            b.box(
                "Partition wall",
                (x, y, 0.32),
                (max(ww, 3) * S, max(wh, 3) * S, 0.64),
                m["cream_ptd"],
                bevel=0.01,
            )
        )
    # Numeric displays: a real instrument face carrying the recorded reading.
    nums = P.get("numbers", []) or []
    centres = [px([n["bbox"][0] + n["bbox"][2] / 2, n["bbox"][1] + n["bbox"][3] / 2]) for n in nums]
    gap = min((math.dist(a, c) for i, a in enumerate(centres) for c in centres[i + 1:]), default=0.0)
    for i, num in enumerate(nums):
        bx = num["bbox"]
        x, y = centres[i]
        w, h = bx[2] * S, bx[3] * S
        if card.get("layout") == "weighing":
            d = max(w, h) * float(card.get("scale_size", 1.25))
            if gap:
                d = min(d, gap / 1.45)
            built += K.scale(None, x, y, w, h, num.get("text", ""), num.get("rgb"), m, seed=i, size=d)
            continue
        built.append(
            b.box(
                "Display body", (x, y, 0.12), (w * 1.5, h * 1.6, 0.24), m["black_ptd"], bevel=0.02
            )
        )
        built.append(
            b.box(
                "Display face",
                (x, y, 0.245),
                (w * 1.25, h * 1.2, 0.02),
                b.mat("LCD face", (188, 206, 190), 0.35),
                bevel=0,
            )
        )
        built.append(
            b.text(f"Reading {i}", str(num.get("text", "")), (x, y, 0.26), h * 0.9, m["black"])
        )
    if card.get("layout") == "rope_lines":
        built += bind_ropes(P, card, m)
    for i, seg in enumerate([] if card.get("layout") == "rope_lines" else (P.get("segments", []) or [])):
        (ax, ay), (bx, by) = px(seg[0]), px(seg[1])
        r = float(card.get("rope_radius", 7.0)) * S
        rgb = card.get("rope_rgb", [[214, 186, 130], [186, 92, 72]])[i % 2]
        # A laid rope sags and wanders a little; it is not a ruled line.
        pts = []
        for t in np.linspace(0, 1, 24):
            jx = math.sin(t * 7.0 + i) * r * 0.5
            jy = math.cos(t * 5.0 + i * 2) * r * 0.5
            pts.append((ax + (bx - ax) * t + jx, ay + (by - ay) * t + jy, r))
        built.append(b.tube(f"Rope {i}", pts, r, st.tint(f"Rope {i}", rgb, 0.85, noise=0.55)))
    obj_centres = {
        (round(o.get("center", [0, 0])[0]), round(o.get("center", [0, 0])[1]))
        for o in (P.get("objects") or [])
        if o.get("center")
    }
    for i, c in enumerate(P.get("circles", []) or []):
        if (round(c["center"][0]), round(c["center"][1])) in obj_centres:
            continue  # already built as a real object above
        # G-250 records a radius; G-174 records a measured blob with a size box.
        x, y = px(c["center"])
        r = (c.get("radius") or max(c.get("size", [40, 40])) / 2) * S
        built.append(
            b.torus(
                f"Coverage ring {i}", (x, y, 0.02), r, 0.05, b.mat("Wet ring", (86, 118, 140), 0.6)
            )
        )
    # A clock: real hands on the recorded angles.
    angles = P.get("hour_angles")
    if angles:
        b.cyl("Clock case", (0, 0, 0.06), 3.2, 0.12, m["cream_ptd"])
        b.cyl("Clock face", (0, 0, 0.125), 3.0, 0.02, m["paperwhite"])
        for k in range(12):
            t = math.tau * k / 12
            b.box(
                "Hour index",
                (2.6 * math.sin(t), 2.6 * math.cos(t), 0.14),
                (0.1, 0.32, 0.02),
                m["black"],
                bevel=0,
            )
        hand = b.box("Hour hand", (0, 1.0, 0.16), (0.16, 2.0, 0.03), m["black"], bevel=0)
        for f in range(frames):
            hand.rotation_euler.z = -float(angles[min(f, len(angles) - 1)])
            hand.keyframe_insert("rotation_euler", frame=f + 1)
        built.append(hand)
    # A level indicator that lights when the recorded activation turns on.
    lv = P.get("levels")
    if lv and P.get("activation") is not None:
        act = P["activation"]
        b.box("Fader track", (0, 0, 0.05), (1.2, 7.0, 0.1), m["black_ptd"], bevel=0.02)
        knob = b.box("Fader knob", (0, 0, 0.16), (1.6, 0.8, 0.22), m["alu"], bevel=0.04)
        glow = b.box(
            "Level lamp",
            (2.2, 0, 0.14),
            (0.7, 0.7, 0.14),
            b.mat("Level lamp lit", (255, 190, 90), 0.3, emission=4),
            bevel=0.02,
        )
        start, end = float(lv.get("start", 0)), float(lv.get("end", 1))
        for f in range(frames):
            t = f / max(frames - 1, 1)
            knob.location = (0, (start + (end - start) * t - 0.5) * 6.0, 0.16)
            knob.keyframe_insert("location", frame=f + 1)
            set_visible(glow, bool(act[min(f, len(act) - 1)]), f + 1)
        built += [knob, glow]
    return built


def polyline_frames(P: dict):
    """Per-frame annotation polylines, from whichever annotation record exists."""
    if P.get("annotation"):
        return P["annotation"]
    if P.get("red_annotations"):
        return P["red_annotations"]
    return None


def bind_ropes(P: dict, card: dict, m: dict) -> list:
    """Two real ropes laid on the ground along the recorded segments, one over the other."""
    segs = P.get("segments") or []
    if len(segs) < 1:
        return []
    r = float(card.get("rope_px", 6.0)) * S
    cols = card.get("rope_rgb", [[196, 158, 102], [36, 70, 140]])
    made = []
    cross = None
    if len(segs) >= 2:
        (a0, a1), (b0, b1) = segs[0], segs[1]
        d = (a1[0] - a0[0]) * (b1[1] - b0[1]) - (a1[1] - a0[1]) * (b1[0] - b0[0])
        if abs(d) > 1e-9:
            t = ((b0[0] - a0[0]) * (b1[1] - b0[1]) - (b0[1] - a0[1]) * (b1[0] - b0[0])) / d
            cross = px([a0[0] + t * (a1[0] - a0[0]), a0[1] + t * (a1[1] - a0[1])])
    for i, (p0, p1) in enumerate(segs[:2]):
        (ax, ay), (bx, by) = px(p0), px(p1)
        L = math.hypot(bx - ax, by - ay) or 1e-6
        ux, uy = (bx - ax) / L, (by - ay) / L
        nx, ny = -uy, ux
        n = max(24, int(L / (r * 0.6)))
        pitch = r * 7.0
        strand = st.tint(f"Rope fibre {i}", cols[i % len(cols)], 0.9, noise=0.6)
        for k in range(3):
            pts = []
            for j in range(n + 1):
                s_ = L * j / n
                x, y = ax + ux * s_, ay + uy * s_
                z = r
                if i == 1 and cross is not None:
                    # Lie over the first rope near the crossing: a smooth hump two radii high.
                    dist = math.hypot(x - cross[0], y - cross[1])
                    z += 2.0 * r * math.exp(-((dist / (r * 5.0)) ** 2))
                th = 2 * math.pi * (s_ / pitch + k / 3.0)
                off = r * 0.48
                pts.append((x + nx * off * math.cos(th), y + ny * off * math.cos(th), z + off * math.sin(th)))
            made.append(b.tube(f"Rope {i} strand {k}", pts, r * 0.56, strand))
        # Whipped ends, so each rope reads as a cut length of rope.
        for (ex, ey) in ((ax, ay), (bx, by)):
            made.append(b.sphere(f"Rope {i} whipping", (ex, ey, r), r * 1.05,
                                 st.tint("Whipping", [30, 30, 32], 0.6), scale=(1, 1, 0.9)))
    return made


def bind_expanding_ring(P: dict, card: dict, m: dict) -> list:
    """The source's red circle, as a true ring at the recorded centre and size per frame."""
    red = b.mat("Ring red", tuple(card.get("ring_rgb", (224, 34, 28))), 0.45)
    stroke = float(card.get("stroke_px", 6.0)) * S
    frames = P["frames"]
    ann = P.get("red_annotations") or []
    per_frame = []
    for f in range(frames):
        items = [it for it in (ann[f] if f < len(ann) else []) or [] if isinstance(it, dict) and it.get("size")]
        if not items:
            per_frame.append(None)
            continue
        it = max(items, key=lambda q: max(q["size"]))
        cx, cy = it.get("center") or [sum(v) / len(v) for v in zip(*it["polygon"])]
        per_frame.append((round(cx), round(cy), max(2.0, round(max(it["size"]) / 2 - stroke / S / 2))))
    rings = {}
    for f, key in enumerate(per_frame):
        if key and key not in rings:
            x, y = px(key[:2])
            z = float(card.get("ring_z_px", 0.0)) * S or stroke * 0.6
            ring = b.torus(f"Marker ring r{key[2]}", (x, y, z), key[2] * S, stroke / 2, red)
            ring.scale.z = 0.45
            rings[key] = ring
    for key, ring in rings.items():
        for f in range(frames):
            set_visible(ring, per_frame[f] == key, f + 1)
    return list(rings.values())


def bind_annotation(P: dict, card: dict, m: dict) -> None:
    """The source's red annotation, drawn as a real mark in the scene's own idiom."""
    style = card.get("mark", "paint")
    red = b.mat("Marker red", (228, 32, 26), 0.45, emission=1.6 if style == "laser" else 0.0)
    frames = P["frames"]
    ann = polyline_frames(P)
    if ann:
        strokes: dict[int, list] = {}
        for f, polys in enumerate(ann):
            for j, item in enumerate(polys or []):
                pl = item.get("polygon") if isinstance(item, dict) else item
                if not pl or len(pl) < 2:
                    continue
                strokes.setdefault(j, [f, pl])
                if len(pl) > len(strokes[j][1]):
                    strokes[j] = [strokes[j][0], pl]
        grow = float(card.get("mark_grow", 1.0))
        for j, (f0, pl) in strokes.items():
            if grow != 1.0 and pl:
                gx = sum(q[0] for q in pl) / len(pl)
                gy = sum(q[1] for q in pl) / len(pl)
                pl = [(gx + (q[0] - gx) * grow, gy + (q[1] - gy) * grow) for q in pl]
            fit = (card.get("answer_rings") or {}).get(str(P.get("sample")))
            if fit and j == 0:
                ring = [px(p) for p in fit["pts_src"]]
                tube = b.tube(
                    f"Marker stroke {j}",
                    [(x, y, float(fit["z"])) for x, y in ring],
                    float(fit.get("tube_r", 0.055)),
                    red,
                )
                tube.data.splines[0].use_cyclic_u = True
                ANSWER_RING.update(sample=str(P.get("sample")), z=float(fit["z"]),
                                   points=len(ring), onset_frame_index=f0,
                                   spec_sha256=fit.get("spec_sha256"))
                for f in range(frames):
                    set_visible(tube, f >= f0, f + 1)
                continue
            pts = [px(p) for p in pl]
            if len(pts) < 2:
                continue
            tube = b.tube(
                f"Marker stroke {j}",
                [(x, y, 0.035) for x, y in pts] + [(pts[0][0], pts[0][1], 0.035)],
                0.055,
                red,
            )
            for f in range(frames):
                set_visible(tube, f >= f0, f + 1)
    for j, mk in enumerate(P.get("markers", []) or []):
        path = mk.get("path") or []
        if not path:
            continue
        ring = b.torus(f"Marker ring {j}", (0, 0, 0.04), 1.0, 0.045, red)
        for f in range(frames):
            k = path[min(f, len(path) - 1)]
            x, y = px(k.get("center", mk.get("center", [512, 512])))
            size = k.get("size") or mk.get("size") or [40, 40]
            r = max(size[0], size[1]) / 2 * S
            ring.location = (x, y, 0.04)
            ring.scale = (max(r, 0.01),) * 3
            ring.keyframe_insert("location", frame=f + 1)
            ring.keyframe_insert("scale", frame=f + 1)
            set_visible(ring, float(k.get("alpha", 1)) > 0.02, f + 1)
    if style == "laser":
        b.box("Laser head", (0, 0, 9.4), (0.5, 0.5, 0.3), m["black_ptd"], bevel=0.03)
        b.cyl("Laser stalk", (0, 0, 10.0), 0.04, 1.0, m["steel"])


def restage_sequence_rows(P: dict, spec: dict) -> dict:
    """Bring a far sequence row toward its candidate row (card `sequence_rows`)."""
    split = float(spec.get("split_y", CANVAS / 2))
    gap = float(spec["row_gap_px"])
    objs = P.get("objects", [])
    upper = [i for i, o in enumerate(objs) if centre(o)[1] < split]
    lower = [i for i, o in enumerate(objs) if centre(o)[1] >= split]
    if not upper or not lower:
        return {"applied": False}
    dy = float(
        np.mean([centre(objs[i])[1] for i in lower])
        - np.mean([centre(objs[i])[1] for i in upper])
        - gap
    )

    def move(q):
        return [q[0], q[1] + dy]

    for i in upper:
        o = objs[i]
        if o.get("center"):
            o["center"] = move(o["center"])
        if o.get("bbox"):
            o["bbox"] = [o["bbox"][0], o["bbox"][1] + dy, *o["bbox"][2:]]
        for key in ("polygon", "path"):
            if o.get(key):
                o[key] = [move(q) for q in o[key]]
    shifted = 0
    for key in ("annotation", "red_annotations"):
        for frame in P.get(key) or []:
            for j, item in enumerate(frame or []):
                pl = item.get("polygon") if isinstance(item, dict) else item
                if pl and np.mean([q[1] for q in pl]) < split:
                    pl[:] = [move(q) for q in pl]
                    shifted += 1
    return {
        "applied": True,
        "split_y": split,
        "row_gap_px": gap,
        "shift_px": round(dy, 2),
        "moved_elements": upper,
        "annotation_strokes_moved": shifted,
    }


def play_extent(P: dict) -> tuple[float, float, float, float]:
    xs, ys = [], []
    for o in P.get("objects", []):
        w, h = footprint(o, 0)
        path = o.get("path") or [centre(o, 0)]
        for p in path:
            x, y = px(p)
            xs += [x - w / 2, x + w / 2]
            ys += [y - h / 2, y + h / 2]
    if P.get("designated_area"):
        # G-193: the outlined area the answer is drawn into is part of the task layout.
        ax0, ay0, ax1, ay1 = P["designated_area"]
        for q in ((ax0, ay0), (ax1, ay1)):
            x, y = px(q)
            xs.append(x)
            ys.append(y)
    for key in ("annotation", "red_annotations"):
        for frame in P.get(key) or []:
            for item in frame or []:
                pl = item.get("polygon") if isinstance(item, dict) else item
                for q in pl or []:
                    x, y = px(q)
                    xs.append(x)
                    ys.append(y)
    for mk in P.get("markers", []) or []:
        for k in mk.get("path") or []:
            x, y = px(k.get("center", [512, 512]))
            r = max(k.get("size", [40, 40])) / 2 * S
            xs += [x - r, x + r]
            ys += [y - r, y + r]
    for q in P.get("points") or []:
        x, y = px(q)
        xs.append(x)
        ys.append(y)
    lat = lattice(P) if not any(c.get("bbox") for c in (P.get("cells") or [])) else None
    if lat:
        for r, c in ((0, 0), (lat["rows"] - 1, lat["cols"] - 1)):
            x, y = px([lat["x0"] + (c + 0.5) * lat["pw"], lat["y0"] + (r + 0.5) * lat["ph"]])
            xs += [x - lat["pw"] * S / 2, x + lat["pw"] * S / 2]
            ys += [y - lat["ph"] * S / 2, y + lat["ph"] * S / 2]
    for c in P.get("cells", []) or []:
        if c.get("bbox"):
            bx = c["bbox"]
            x, y = px([bx[0] + bx[2] / 2, bx[1] + bx[3] / 2])
            xs += [x - bx[2] * S / 2, x + bx[2] * S / 2]
            ys += [y - bx[3] * S / 2, y + bx[3] * S / 2]
    if P.get("grid_bounds"):
        gx0, gy0, gx1, gy1 = P["grid_bounds"]
        for cx, cy in ((gx0, gy0), (gx1, gy1)):
            x, y = px([cx, cy])
            xs.append(x)
            ys.append(y)
    for r in P.get("rooms", []) or []:
        bx = r["bbox"]
        for cx, cy in ((bx[0], bx[1]), (bx[0] + bx[2], bx[1] + bx[3])):
            x, y = px([cx, cy])
            xs.append(x)
            ys.append(y)
    for c in P.get("circles", []) or []:
        x, y = px(c["center"])
        r = (c.get("radius") or max(c.get("size", [40, 40])) / 2) * S
        xs += [x - r, x + r]
        ys += [y - r, y + r]
    for num in P.get("numbers", []) or []:
        bx = num["bbox"]
        x, y = px([bx[0] + bx[2] / 2, bx[1] + bx[3] / 2])
        xs += [x - bx[2] * S, x + bx[2] * S]
        ys += [y - bx[3] * S, y + bx[3] * S]
    if not xs:
        return -PLAY / 2, -PLAY / 2, PLAY / 2, PLAY / 2
    return min(xs), min(ys), max(xs), max(ys)


def aim(cam, elevation_deg: float | None, P: dict, fill: float = 0.5, height: float = 0.0):
    """Place the camera at the family's elevation, framing the task AND its setting."""
    from mathutils import Vector

    x0, y0, x1, y1 = play_extent(P)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    span = max(x1 - x0, y1 - y0, 1.5)
    target = Vector((cx, cy, height))
    loc = np.array(cam.location)
    plan = loc[:2] / max(np.linalg.norm(loc[:2]), 1e-6)
    # Distance that makes `span` fill `fill` of the sensor at this lens.
    half_fov = math.atan(cam.data.sensor_width / (2 * cam.data.lens))
    radius = (span / 2) / max(math.tan(half_fov) * fill, 1e-6)
    elev = math.radians(elevation_deg if elevation_deg is not None else 38)
    cam.location = (
        cx + plan[0] * radius * math.cos(elev),
        cy + plan[1] * radius * math.cos(elev),
        height + radius * math.sin(elev),
    )
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    return {
        "play_extent": [round(v, 2) for v in (x0, y0, x1, y1)],
        "span": round(span, 2),
        "distance": round(radius, 2),
    }


def configure(args, P):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.use_animated_seed = False
    scene.cycles.adaptive_threshold = 0.04
    scene.render.use_persistent_data = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.render.resolution_x = scene.render.resolution_y = args.size
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 6
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.fps = round(P["fps"])
    scene.frame_start, scene.frame_end = 1, P["frames"]
    devices = []
    if args.device != "cpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ["METAL"] if args.device == "metal" else ["OPTIX", "CUDA"]:
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                for dev in prefs.devices:
                    dev.use = dev.type != "CPU"
                devices = [dev.name for dev in prefs.devices if dev.use]
                if devices:
                    scene.cycles.device = "GPU"
                    if backend == "OPTIX":
                        scene.cycles.denoiser = "OPTIX"
                    break
            except Exception:
                pass
        if not devices:
            raise RuntimeError("Requested GPU unavailable")
    return scene, devices


def main():
    global S, VERT_LIFT
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cards", type=Path, default=ROOT / "configs/scenes/cards.json")
    ap.add_argument("--inputs", type=Path, default=ROOT / "work/selected-renders/input")
    ap.add_argument("--assets", type=Path, default=ROOT / "assets/theme-real-v3")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--device", default="gpu", choices=["metal", "gpu", "cpu"])
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    b.ASSETS = args.assets
    P = json.loads((args.inputs / args.family / args.sample / "input.json").read_text())
    if args.family == "G-193":
        # G-193 only: row, designated area and added piece from the frozen state.
        import scene_g193_pattern as g193

        P = g193.prepare(P)
    if args.family == "O-47":
        # O-47 only: the eight numbered tiles replace the per-cell colour blobs.
        import scene_o47_puzzle as o47

        P = o47.prepare(P)
    cards = json.loads(args.cards.read_text())
    card = cards["cards"][args.design]
    # A card may re-stage single samples (G-135 00002) without touching its others.
    card = {**card, **(card.get("sample_overrides") or {}).get(args.sample, {})}
    if card.get("objects_from") and card["objects_from"] in P:
        P["objects"] = P[card["objects_from"]]
    if card.get("review_scene"):
        from scene_closeups import render

        render(args, P, card, sys.modules[__name__])
        return
    rows = restage_sequence_rows(P, card["sequence_rows"]) if card.get("sequence_rows") else None
    scene, devices = configure(args, P)
    started = time.time()
    env_spec = st.ENVIRONMENTS[card["environment"]]
    calibration = calibrate(
        P,
        env_spec.get("surface", "bench") in ("floor", "ground"),
        card.get("min_element"),
        card.get("max_span"),
    )
    if card.get("layout") == "paper_ray":
        # A sheet on a desk wants a deliberate size, not the element-driven calibration.
        S = float(card.get("paper_span", 8.4)) / CANVAS
        CENTRE[0], CENTRE[1] = CANVAS / 2, CANVAS / 2
        calibration.update(units_per_px=round(S, 6), paper_span=card.get("paper_span", 8.4))
    if card.get("layout") == "rope_lines":
        S = float(card.get("canvas_span", 10.0)) / CANVAS
        CENTRE[0], CENTRE[1] = CANVAS / 2, CANVAS / 2
        calibration.update(units_per_px=round(S, 6), canvas_span=card.get("canvas_span", 10.0))
    if card.get("layout") == "wall_canvas":
        S = float(card.get("canvas_span", 6.0)) / CANVAS
        CENTRE[0], CENTRE[1] = CANVAS / 2, CANVAS / 2
        VERT_LIFT = float(card.get("canvas_centre", 7.4))
        calibration.update(units_per_px=round(S, 6), canvas_span=card.get("canvas_span", 6.0))
    m = st.mats()
    cam, hdri, power = st.build_environment(card["environment"], m)
    if card.get("lens"):
        # A longer lens from further back flattens the depth scaling between rows.
        cam.data.lens = float(card["lens"])
    loops = bind_loops(P, card, m) if card.get("layout") == "overlap_loops" else []
    work = bind_workpiece(P, card, m) if card.get("layout") == "workpiece" else []
    paint = bind_canvas(P, card, m) if card.get("layout") == "canvas" else []
    special = {"sorter": bind_sorter, "drop": bind_drop,
               "manometer": bind_manometer, "spin": bind_spin,
               "tank": bind_tank, "paper_ray": bind_paper_ray,
               "wall_canvas": bind_wall_canvas}.get(card.get("layout"))
    extra_layout = special(P, card, m) if special else []
    if not loops and not work and not paint and card.get("layout") not in ("sorter", "spin", "manometer", "drop", "tank", "paper_ray", "wall_canvas", "rope_lines"):
        bind_objects(P, card, m)
    scatter = bind_scatter(P, card, m)
    extras = bind_extras(P, card, m) + loops + work + paint + extra_layout + scatter
    n = len([o for o in P.get("objects", []) if max(footprint(o, 0)) > 0])
    fill = card.get("fill", 0.72 if n <= 2 else 0.52)
    if card.get("layout") in ("drop", "manometer", "tank"):
        ys = [px([0, q])[1] for q in (0.0, float(P["height"]))]
        VERT_LIFT = -min(ys) + 0.15
        card = dict(card, elevation=card.get("elevation", 4))
    framing = aim(cam, card.get("elevation"), P, fill, card.get("camera_height", 0.0))
    if card.get("layout") in ("drop", "manometer", "tank"):
        framing = face_on(cam, extra_layout, fill)
    if card.get("layout") == "wall_canvas":
        framing = face_on(cam, [o for o in extra_layout if o.name == "Stretched canvas"], fill)
    if card.get("layout") == "rope_lines":
        pts = [q for sg in (P.get("segments") or []) for q in sg]
        for fr in P.get("red_annotations") or []:
            for it in fr or []:
                if isinstance(it, dict) and it.get("center") and it.get("size"):
                    c_, h_ = it["center"], max(it["size"]) / 2
                    pts += [[c_[0] - h_, c_[1] - h_], [c_[0] + h_, c_[1] + h_]]
        xs, ys = [px(q)[0] for q in pts], [px(q)[1] for q in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        half = max(max(xs) - min(xs), max(ys) - min(ys), CANVAS * S * 0.45) * 0.62
        framing = frame_rect(cam, cx - half, cy - half, cx + half, cy + half,
                             float(card.get("elevation", 55)), fill)
    if card.get("layout") == "paper_ray":
        half = 1024 * S * 0.56
        framing = frame_rect(cam, -half, -half, half, half, float(card.get("elevation", 56)), fill)
    framing.update(calibration)
    if rows:
        framing["sequence_rows"] = rows
    if card.get("mark_style") == "expanding_ring":
        bind_expanding_ring(P, card, m)
    elif card.get("layout") not in ("paper_ray", "wall_canvas"):
        bind_annotation(P, card, m)
    if args.family == "G-193":
        extras += g193.bind(P, card, m, sys.modules[__name__])
    if args.family == "O-47":
        extras += o47.bind(P, card, m, sys.modules[__name__])
    b.studio(hdri, power)
    for ob in scene.objects:
        if ob.animation_data and ob.animation_data.action:
            for fc in ob.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT" if fc.data_path.startswith("hide_") else "LINEAR"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frames").mkdir(exist_ok=True)
    report = {
        "schema": "scenes/v2",
        "design": args.design,
        "family": args.family,
        "sample": args.sample,
        "environment": card["environment"],
        "kit": card["kit"],
        "built_element_width": max(BUILT_W) if BUILT_W else None,
        "scatter_items": len(P.get("points") or []),
        "lattice_cells": len(P.get("cells") or []),
        "lattice_recovered": bool(
            lattice(P) if not any(c.get("bbox") for c in (P.get("cells") or [])) else None
        ),
        "mark": card.get("mark", "paint"),
        "source_prompt": P.get("source_prompt"),
        "source_sha256": P.get("source_sha256"),
        "frames": P["frames"],
        "fps": P["fps"],
        "width": scene.render.resolution_x,
        "height": scene.render.resolution_y,
        "renderer": bpy.app.version_string,
        "engine": "CYCLES",
        "samples": args.samples,
        "devices": devices or ["CPU"],
        "hdri": hdri,
        "world_units_per_px": S,
        "calibration": calibration,
        "elements": len(P.get("objects", [])),
        "shape_classes": [shape_of(o) for o in P.get("objects", [])],
        "camera": {
            "matrix_world": [list(r) for r in cam.matrix_world],
            "lens_mm": cam.data.lens,
            "sensor_width_mm": cam.data.sensor_width,
            "elevation_deg": round(
                math.degrees(
                    math.atan2(cam.location.z, math.hypot(cam.location.x, cam.location.y))
                ),
                1,
            ),
        },
        "object_heights": dict(HEIGHTS),
        "framing": framing,
        "extra_parts": len(extras),
        "answer_ring": dict(ANSWER_RING) or None,
        "source_code_sha256": hashlib.sha256(
            b"".join(
                Path(__file__).with_name(n).read_bytes()
                for n in ("render_any.py", "kits.py", "stage.py")
            )
        ).hexdigest(),
        "status": "started",
    }
    if args.family == "G-193":
        report["g193"] = P["g193"]
    if args.family == "O-47":
        report["o47"] = {"board": P["o47_board"], "moves": P["o47_moves"]}
    (args.out / "render.json").write_text(json.dumps(report, indent=2))
    frames = (
        [1, round(P["frames"] * 0.45), P["frames"]] if args.probe else range(1, P["frames"] + 1)
    )
    animated = [ob for ob in scene.objects if ob.animation_data]
    cache, reused = {}, 0
    for f in frames:
        scene.frame_set(f)
        scene.render.filepath = str(args.out / "frames" / f"frame_{f:04d}.png")
        pose = tuple(
            tuple(round(float(v), 5) for v in (*ob.location, *ob.rotation_euler, *ob.scale))
            + (ob.hide_render,)
            for ob in animated
        )
        if not Path(scene.render.filepath).exists():
            if pose in cache:
                shutil.copy2(cache[pose], scene.render.filepath)
                reused += 1
            else:
                bpy.ops.render.render(write_still=True)
        cache[pose] = scene.render.filepath
        print(f"ANY_FRAME {args.design} {args.sample} {f}/{P['frames']}", flush=True)
    report.update(
        status="probe" if args.probe else "frames_complete",
        elapsed_s=round(time.time() - started, 1),
        identical_pose_frames_reused=reused,
    )
    (args.out / "render.json").write_text(json.dumps(report, indent=2))
    print(f"ANY_COMPLETE {args.design} {args.sample} {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
