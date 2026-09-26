"""Object kits: what an abstract element becomes in a real scene."""

from __future__ import annotations

import math
import random

import numpy as np
import render_designs as b
import stage as st
import v2_assets as a


def annulus(name, r_in, r_out, z0, z1, material, parent=None, n=44):
    """An open ring with a real bore — the shape a capped lathe cannot make."""
    loops = [
        [(r * math.cos(math.tau * j / n), r * math.sin(math.tau * j / n), z) for j in range(n)]
        for r, z in ((r_out, z0), (r_out, z1), (r_in, z1), (r_in, z0))
    ]
    verts = [v for loop in loops for v in loop]
    faces = []
    for i in range(4):
        base, nxt = i * n, ((i + 1) % 4) * n
        faces += [(base + j, base + (j + 1) % n, nxt + (j + 1) % n, nxt + j) for j in range(n)]
    ob = b.mesh(name, verts, faces, material, parent)
    for poly in ob.data.polygons:
        poly.use_smooth = True
    return ob


def prism(name, pts, z0, z1, material, parent=None):
    n = len(pts)
    verts = [(x, y, z0) for x, y in pts] + [(x, y, z1) for x, y in pts]
    faces = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))]
    faces += [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
    return b.mesh(name, verts, faces, material, parent)


def outline(w, h, shape, n=40):
    """The element's footprint as a polygon in local coordinates."""
    if shape in ("disc", "circle", "ring"):
        return [
            (w / 2 * math.cos(t), h / 2 * math.sin(t))
            for t in np.linspace(0, math.tau, n, endpoint=False)
        ]
    if shape == "triangle":
        return [(-w / 2, -h / 2), (w / 2, -h / 2), (0, h / 2)]
    if shape == "polygon":
        return [
            (w / 2 * math.cos(t), h / 2 * math.sin(t))
            for t in np.linspace(math.pi / 2, math.pi / 2 + math.tau, 6, endpoint=False)
        ]
    return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]


def tin(root, w, h, rgb, m, shape="disc", seed=0):
    d = max(w, h)
    wall = st.tint("Tin steel", rgb, 0.38, metal=0.55)
    if shape in ("disc", "circle"):
        annulus("Tin wall", d * 0.42, d * 0.5, 0.0, d * 0.30, wall, root)
        b.cyl("Tin base", (0, 0, 0.02), d * 0.46, 0.035, wall, root)
        annulus("Rolled rim", d * 0.47, d * 0.52, d * 0.30, d * 0.33, wall, root)
    else:
        pts = outline(w, h, shape)
        inner = [(x * 0.84, y * 0.84) for x, y in pts]
        for j in range(len(pts)):
            p, q, pi, qi = pts[j], pts[(j + 1) % len(pts)], inner[j], inner[(j + 1) % len(pts)]
            b.mesh(
                "Tin wall",
                [
                    (p[0], p[1], 0.02),
                    (q[0], q[1], 0.02),
                    (q[0], q[1], d * 0.3),
                    (p[0], p[1], d * 0.3),
                ],
                [(0, 1, 2, 3)],
                wall,
                root,
            )
            b.mesh(
                "Tin inner wall",
                [
                    (pi[0], pi[1], 0.03),
                    (qi[0], qi[1], 0.03),
                    (qi[0], qi[1], d * 0.3),
                    (pi[0], pi[1], d * 0.3),
                ],
                [(0, 1, 2, 3)],
                wall,
                root,
            )
        prism("Tin base", pts, 0.0, 0.035, wall, root)
    return d * 0.33


def cutter(root, w, h, rgb, m, shape="disc", seed=0):
    """A biscuit cutter: a thin open band with a rolled top edge."""
    d = max(w, h)
    steel = st.tint("Cutter steel", rgb, 0.32, metal=0.7)
    if shape in ("disc", "circle"):
        annulus("Cutter band", d * 0.46, d * 0.5, 0.0, d * 0.26, steel, root)
        annulus("Rolled edge", d * 0.45, d * 0.52, d * 0.26, d * 0.29, steel, root)
    else:
        pts = outline(w, h, shape)
        inner = [(x * 0.9, y * 0.9) for x, y in pts]
        for j in range(len(pts)):
            p, q, pi, qi = pts[j], pts[(j + 1) % len(pts)], inner[j], inner[(j + 1) % len(pts)]
            b.mesh(
                "Cutter band",
                [(p[0], p[1], 0), (q[0], q[1], 0), (q[0], q[1], d * 0.26), (p[0], p[1], d * 0.26)],
                [(0, 1, 2, 3)],
                steel,
                root,
            )
            b.mesh(
                "Cutter inner",
                [
                    (pi[0], pi[1], 0),
                    (qi[0], qi[1], 0),
                    (qi[0], qi[1], d * 0.26),
                    (pi[0], pi[1], d * 0.26),
                ],
                [(0, 1, 2, 3)],
                steel,
                root,
            )
    return d * 0.29


def bread(root, w, h, rgb, m, shape="disc", seed=0):
    d = max(w, h)
    paper = st.tint("Bakery paper", rgb, 0.75, noise=0.35)
    crust = b.mat("Baked crust", (172, 104, 40), 0.75, noise=0.5)
    pts = outline(w, h, shape)
    prism("Paper cradle", pts, 0.0, 0.03, paper, root)
    inner = [(x * 0.9, y * 0.9) for x, y in pts]
    for j in range(len(pts)):
        p, q, pi, qi = pts[j], pts[(j + 1) % len(pts)], inner[j], inner[(j + 1) % len(pts)]
        b.mesh(
            "Cradle wall",
            [(p[0], p[1], 0.03), (q[0], q[1], 0.03), (qi[0], qi[1], 0.14), (pi[0], pi[1], 0.14)],
            [(0, 1, 2, 3)],
            paper,
            root,
        )
    if shape in ("disc", "circle"):
        loaf = b.sphere(
            "Sourdough boule", (0, 0, d * 0.14), d * 0.44, crust, root, scale=(1, 0.96, 0.56)
        )
        loaf.rotation_euler.z = 0.3 * seed
        for t in (-0.16, 0.0, 0.16):
            b.box(
                "Scoring cut",
                (0, d * t, d * 0.38),
                (d * 0.5, d * 0.03, d * 0.03),
                b.mat("Crumb", (232, 208, 160), 0.85, noise=0.3),
                root,
                bevel=0,
            )
    elif shape == "triangle":
        w2 = prism(
            "Focaccia", [(x * 0.86, y * 0.86) for x, y in pts], 0.03, 0.03 + d * 0.22, crust, root
        )
        a.bevel(w2, d * 0.03, 3)
        rng = random.Random(7 + seed)
        for _ in range(7):
            b.sphere(
                "Oil dimple",
                (
                    rng.uniform(-w * 0.25, w * 0.25),
                    rng.uniform(-h * 0.3, h * 0.08),
                    0.03 + d * 0.215,
                ),
                d * 0.03,
                b.mat("Olive oil", (150, 120, 40), 0.15),
                root,
                scale=(1, 1, 0.3),
            )
    else:
        b.box(
            "Sandwich loaf",
            (0, 0, 0.03 + d * 0.16),
            (w * 0.86, h * 0.86, d * 0.28),
            crust,
            root,
            bevel=d * 0.05,
        )
        b.sphere(
            "Loaf dome",
            (0, 0, 0.03 + d * 0.28),
            w * 0.43,
            crust,
            root,
            scale=(1, h / max(w, 1e-6) * 0.98, 0.32),
        )
    return d * 0.45


def collar(root, w, h, rgb, m, shape="disc", seed=0, hollow=True):
    """Threaded pipe collar (open bore) or a solid hex end cap."""
    d = max(w, h)
    iron = st.tint("Cast fitting", rgb, 0.5, noise=0.3, metal=0.5)
    if hollow:
        annulus("Threaded collar", d * 0.30, d * 0.5, 0.0, d * 0.40, iron, root)
        for zz in np.linspace(d * 0.05, d * 0.35, 5):
            b.torus("Thread ridge", (0, 0, zz), d * 0.505, d * 0.012, iron, root)
        annulus("Bore chamfer", d * 0.30, d * 0.36, d * 0.40, d * 0.42, m["steel"], root)
        return d * 0.42
    b.lathe(
        "Solid end cap",
        [(0.0, d * 0.5), (d * 0.30, d * 0.5), (d * 0.36, d * 0.46), (d * 0.36, 0.0)],
        iron,
        root,
    )
    b.cyl("Hex flats", (0, 0, d * 0.20), d * 0.5, d * 0.16, iron, root, vertices=6)
    return d * 0.4


def nut(root, w, h, rgb, m, shape="polygon", seed=0):
    d = max(w, h)
    steel = st.tint("Plated steel", rgb, 0.35, metal=0.75)
    b.cyl("Hex nut", (0, 0, d * 0.16), d * 0.5, d * 0.32, steel, root, vertices=6)
    annulus("Nut bore", d * 0.24, d * 0.3, 0.0, d * 0.32, steel, root)
    return d * 0.32


def wrench(root, w, h, rgb, m, shape="rect", seed=0):
    """A bicycle/service wrench: the grip carries the recovered colour."""
    long_axis, short = (w, h) if w >= h else (h, w)
    grip = st.tint("Wrench grip", rgb, 0.7, noise=0.3)
    body = b.box(
        "Wrench shank",
        (0, 0, short * 0.16),
        (long_axis * 0.62, short * 0.3, short * 0.3),
        m["chrome"],
        root,
        bevel=short * 0.06,
    )
    if h > w:
        body.rotation_euler.z = math.pi / 2
    for s in (-1, 1):
        head = b.cyl(
            "Wrench head",
            (s * long_axis * 0.36, 0, short * 0.16),
            short * 0.36,
            short * 0.22,
            m["chrome"],
            root,
        )
        if h > w:
            head.location = (0, s * long_axis * 0.36, short * 0.16)
        b.cyl(
            "Head opening",
            (s * long_axis * 0.36, 0, short * 0.16),
            short * 0.2,
            short * 0.3,
            m["black"],
            root,
        )
    g = b.box(
        "Coloured grip",
        (0, 0, short * 0.17),
        (long_axis * 0.3, short * 0.34, short * 0.34),
        grip,
        root,
        bevel=short * 0.08,
    )
    if h > w:
        g.rotation_euler.z = math.pi / 2
    return short * 0.36


def lid(root, w, h, rgb, m, shape="disc", seed=0):
    d = max(w, h)
    steel = st.tint("Lid steel", rgb, 0.24, metal=0.78)
    dark = st.tint("Lid rim", [max(0, c - 58) for c in rgb], 0.34, metal=0.6)
    glass = b.mat("Lid glass", (226, 232, 234), 0.08, transmission=0.82)
    # The rim sits proud, and the dome is inset from it — a visible step at the edge.
    annulus("Lid rim", d * 0.40, d * 0.48, 0, d * 0.055, dark, root)
    b.lathe(
        "Lid dome",
        [
            (d * 0.045, d * 0.44),
            (d * 0.075, d * 0.40),
            (d * 0.145, d * 0.30),
            (d * 0.185, d * 0.16),
            (d * 0.195, d * 0.05),
        ],
        glass,
        root,
    )
    b.cyl("Lid skirt", (0, 0, d * 0.022), d * 0.40, d * 0.044, steel, root)
    b.cyl("Handle plate", (0, 0, d * 0.20), d * 0.085, d * 0.022, dark, root)
    b.cyl("Handle post", (0, 0, d * 0.235), d * 0.038, d * 0.07, m["steel"], root)
    b.lathe(
        "Lid knob",
        [(0, d * 0.11), (d * 0.035, d * 0.115), (d * 0.075, d * 0.085), (d * 0.09, 0)],
        m["black_ptd"],
        root,
        center=(0, 0, d * 0.26),
    )
    b.cyl(
        "Lid vent",
        (d * 0.24, 0, d * 0.155),
        d * 0.022,
        d * 0.03,
        b.mat("Vent", (32, 32, 34), 0.6),
        root,
    )
    return d * 0.35


def hoop(root, w, h, rgb, m, shape="disc", seed=0):
    """An embroidery hoop: two open rings and a tension screw."""
    d = max(w, h)
    wood = st.tint("Hoop timber", rgb, 0.6, noise=0.25)
    annulus("Inner hoop", d * 0.4, d * 0.44, 0.0, d * 0.09, wood, root)
    annulus("Outer hoop", d * 0.45, d * 0.5, 0.0, d * 0.11, wood, root)
    b.box(
        "Tension bracket",
        (0, d * 0.5, d * 0.09),
        (d * 0.14, d * 0.1, d * 0.1),
        m["steel"],
        root,
        bevel=0.01,
    )
    b.cyl("Tension screw", (0, d * 0.56, d * 0.09), d * 0.02, d * 0.12, m["steel"], root, axis="Y")
    return d * 0.11


def carton(root, w, h, rgb, m, shape="square", seed=0):
    """A shipping carton with taped seam and a printed label."""
    d = max(w, h)
    board = st.tint("Carton board", rgb, 0.85, noise=0.3)
    b.box(
        "Carton body", (0, 0, d * 0.22), (w * 0.96, h * 0.96, d * 0.44), board, root, bevel=d * 0.02
    )
    b.box(
        "Tape seam",
        (0, 0, d * 0.443),
        (w * 0.2, h * 0.96, d * 0.005),
        m["paperwhite"],
        root,
        bevel=0,
    )
    b.box(
        "Shipping label",
        (0, -h * 0.485, d * 0.26),
        (w * 0.44, d * 0.004, d * 0.18),
        m["paperwhite"],
        root,
        bevel=0,
    )
    return d * 0.44


def wedge_carton(root, w, h, rgb, m, shape="triangle", seed=0):
    """A triangular shipping carton standing on its triangular end."""
    d = max(w, h)
    board = st.tint("Carton board", rgb, 0.85, noise=0.3)
    pts = [(x * 0.96, y * 0.96) for x, y in outline(w, h, "triangle")]
    top = d * 0.44
    prism("Wedge carton body", pts, 0.0, top, board, root)
    y0, ya = pts[0][1], pts[2][1]
    run = 0.85 * (ya - y0)  # stop short of the apex, where the lid is narrower than tape
    b.box(
        "Tape seam",
        (0, y0 + run / 2, top + d * 0.0025),
        (w * 0.12, run, d * 0.005),
        m["paperwhite"],
        root,
        bevel=0,
    )
    b.box(
        "Shipping label",
        (0, y0 - d * 0.004, d * 0.26),
        (w * 0.44, d * 0.004, d * 0.18),
        m["paperwhite"],
        root,
        bevel=0,
    )
    return top


def crate(root, w, h, rgb, m, shape="square", seed=0):
    d = max(w, h)
    plastic = st.tint("Crate plastic", rgb, 0.55)
    b.box(
        "Crate floor",
        (0, 0, d * 0.03),
        (w * 0.94, h * 0.94, d * 0.06),
        plastic,
        root,
        bevel=d * 0.02,
    )
    for sx, sy, size in (
        (1, 0, (d * 0.05, h * 0.94, d * 0.3)),
        (-1, 0, (d * 0.05, h * 0.94, d * 0.3)),
        (0, 1, (w * 0.94, d * 0.05, d * 0.3)),
        (0, -1, (w * 0.94, d * 0.05, d * 0.3)),
    ):
        b.box(
            "Crate wall",
            (sx * w * 0.46, sy * h * 0.46, d * 0.18),
            size,
            plastic,
            root,
            bevel=d * 0.015,
        )
    for j in range(3):
        b.box(
            "Crate vent",
            (0, -h * 0.47, d * 0.1 + j * d * 0.07),
            (w * 0.5, d * 0.06, d * 0.03),
            m["black"],
            root,
            bevel=0,
        )
    return d * 0.33


def container(root, w, h, rgb, m, shape="rect", seed=0):
    """A shipping container: corrugated sides, corner castings, door bars, ID plate."""
    depth = max(w, h) * 0.9
    body = st.tint("Container paint", rgb, 0.6, noise=0.25)
    b.box("Container body", (0, 0, 0), (w, depth, h), body, root, bevel=min(w, h) * 0.03)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                b.box(
                    "Corner casting",
                    (sx * (w / 2 - 0.03), sy * (depth / 2 - 0.03), sz * (h / 2 - 0.03)),
                    (0.07, 0.07, 0.07),
                    m["black"],
                    root,
                    bevel=0,
                )
        b.box(
            "Door bar",
            (sx * 0.12, -depth / 2 - 0.01, 0),
            (0.02, 0.02, h * 0.85),
            m["steel"],
            root,
            bevel=0,
        )
    b.box(
        "ID plate",
        (0, -depth / 2 - 0.012, h * 0.3),
        (w * 0.42, 0.01, h * 0.16),
        m["white"],
        root,
        bevel=0,
    )
    b.text(
        "Container ID",
        f"MSCU {2140 + 37 * seed}",
        (0, -depth / 2 - 0.02, h * 0.3),
        h * 0.09,
        m["black"],
        root,
        plane="XZ",
    )
    return h


def block(root, w, h, rgb, m, shape="square", seed=0):
    """A painted wooden play block with visible grain and worn edges."""
    d = max(w, h)
    paint = st.tint("Block paint", rgb, 0.6, noise=0.2)
    ob = b.box(
        "Wooden block", (0, 0, d * 0.25), (w * 0.94, h * 0.94, d * 0.5), paint, root, bevel=d * 0.05
    )
    a.bevel(ob, d * 0.02, 2)
    return d * 0.5


def lego(root, w, h, rgb, m, shape="square", seed=0):
    """A LEGO-style brick: studs on an 8 mm pitch, scaled to the footprint."""
    d = max(w, h)
    plastic = st.tint("Brick ABS", rgb, 0.35)
    b.box(
        "Brick body",
        (0, 0, d * 0.19),
        (w * 0.96, h * 0.96, d * 0.38),
        plastic,
        root,
        bevel=d * 0.012,
    )
    nx, ny = max(1, int(round(w / (d * 0.42)))), max(1, int(round(h / (d * 0.42))))
    for i in range(nx):
        for j in range(ny):
            x = (i - (nx - 1) / 2) * w * 0.96 / nx
            y = (j - (ny - 1) / 2) * h * 0.96 / ny
            b.cyl("Stud", (x, y, d * 0.41), min(w / nx, h / ny) * 0.28, d * 0.06, plastic, root)
    return d * 0.44


def book(root, w, h, rgb, m, shape="rect", seed=0):
    d = max(w, h)
    cover = st.tint("Book cloth", rgb, 0.8, noise=0.3)
    b.box(
        "Book cover", (0, 0, d * 0.11), (w * 0.96, h * 0.96, d * 0.22), cover, root, bevel=d * 0.01
    )
    b.box(
        "Page block",
        (0, 0, d * 0.11),
        (w * 0.9, h * 0.92, d * 0.17),
        m["paperwhite"],
        root,
        bevel=0,
    )
    b.box(
        "Spine",
        (-w * 0.47, 0, d * 0.11),
        (d * 0.04, h * 0.96, d * 0.23),
        cover,
        root,
        bevel=d * 0.01,
    )
    return d * 0.22


def ball(root, w, h, rgb, m, shape="disc", seed=0, finish=0.34):
    r = max(w, h) / 2
    ob = b.sphere("Ball", (0, 0, r), r, st.tint("Ball finish", rgb, finish), root)
    ob.rotation_mode = "XYZ"
    return 2 * r


def puck(root, w, h, rgb, m, shape="disc", seed=0):
    d = max(w, h)
    b.cyl(
        "Puck",
        (0, 0, d * 0.11),
        d * 0.5,
        d * 0.22,
        st.tint("Puck rubber", rgb, 0.8, noise=0.25),
        root,
    )
    for t in np.linspace(0, math.tau, 24, endpoint=False):
        b.box(
            "Knurl",
            (d * 0.49 * math.cos(t), d * 0.49 * math.sin(t), d * 0.11),
            (d * 0.02, d * 0.02, d * 0.18),
            st.tint("Puck rubber", rgb, 0.8, noise=0.25),
            root,
            bevel=0,
        )
    return d * 0.22


def plate(root, w, h, rgb, m, shape="disc", seed=0):
    d = max(w, h)
    glaze = st.tint("Glaze", rgb, 0.22)
    b.lathe(
        "Plate",
        [
            (0, d * 0.22),
            (d * 0.012, d * 0.3),
            (d * 0.05, d * 0.48),
            (d * 0.06, d * 0.5),
            (d * 0.045, d * 0.44),
            (0.0, d * 0.2),
        ],
        glaze,
        root,
    )
    return d * 0.06


def medallion(root, w, h, rgb, m, shape="disc", seed=0):
    d = max(w, h)
    icing = st.tint("Icing", rgb, 0.45, noise=0.2)
    b.cyl("Paper case", (0, 0, 0.012), d * 0.5, 0.024, m["paperwhite"], root)
    b.sphere("Piped dome", (0, 0, d * 0.13), d * 0.42, icing, root, scale=(1, 1, 0.62))
    for k in range(3):
        b.torus(
            "Piping swirl",
            (0, 0, d * 0.13 + k * d * 0.05),
            d * (0.34 - k * 0.09),
            d * 0.035,
            icing,
            root,
        )
    return d * 0.33


def hold(root, w, h, rgb, m, shape="polygon", seed=0):
    """A sculpted climbing hold with a recessed fixing bolt."""
    d = max(w, h)
    resin = st.tint("Hold resin", rgb, 0.72, noise=0.5)
    ob = b.sphere(
        "Climbing hold",
        (0, 0, d * 0.16),
        d * 0.5,
        resin,
        root,
        scale=(1, h / max(w, 1e-6) * 0.86, 0.62),
    )
    ob.rotation_euler.z = 0.4 * seed
    b.cyl("Bolt recess", (0, 0, d * 0.3), d * 0.12, d * 0.06, m["black"], root)
    b.cyl("Fixing bolt", (0, 0, d * 0.29), d * 0.08, d * 0.05, m["steel"], root, vertices=6)
    return d * 0.34


def pot(root, w, h, rgb, m, shape="disc", seed=0):
    d = max(w, h)
    terra = st.tint("Pot clay", rgb, 0.85, noise=0.4)
    b.lathe(
        "Plant pot",
        [
            (0, d * 0.32),
            (d * 0.03, d * 0.33),
            (d * 0.42, d * 0.48),
            (d * 0.46, d * 0.5),
            (d * 0.46, d * 0.44),
            (d * 0.4, d * 0.42),
        ],
        terra,
        root,
    )
    b.cyl(
        "Pot soil",
        (0, 0, d * 0.4),
        d * 0.42,
        d * 0.03,
        b.mat("Compost", (52, 38, 26), 0.95, noise=0.7),
        root,
    )
    return d * 0.46


def tile(root, w, h, rgb, m, shape="square", seed=0):
    d = max(w, h)
    glaze = st.tint("Tile glaze", rgb, 0.3, noise=0.1)
    ob = prism("Floor tile", outline(w * 0.97, h * 0.97, shape), 0.0, d * 0.07, glaze, root)
    a.bevel(ob, d * 0.008, 2)
    return d * 0.07


def signblank(root, w, h, rgb, m, shape="polygon", seed=0):
    """A reflective sign blank on a short post — the outline is the answer."""
    d = max(w, h)
    face = st.tint("Sign face", rgb, 0.4)
    pts = outline(w * 0.96, h * 0.96, shape)
    ob = prism("Sign face", pts, 0.0, d * 0.05, face, root)
    a.bevel(ob, d * 0.01, 2)
    prism("Sign rim", [(x * 1.03, y * 1.03) for x, y in pts], d * 0.05, d * 0.062, m["alu"], root)
    return d * 0.062


def card_item(root, w, h, rgb, m, shape="rect", seed=0):
    """A printed slip: the proof, label or ticket kinds of element."""
    d = max(w, h)
    stock = st.tint("Card stock", rgb, 0.88, noise=0.15)
    ob = prism("Printed slip", outline(w * 0.98, h * 0.98, shape), 0.0, d * 0.012, stock, root)
    a.bevel(ob, d * 0.003, 2)
    return d * 0.012


def fabric(root, w, h, rgb, m, shape="rect", seed=0):
    """A cut cloth piece with a bound edge — tailor and sail work."""
    d = max(w, h)
    cloth = st.tint("Cut cloth", rgb, 0.88, noise=0.45)
    pts = outline(w * 0.98, h * 0.98, shape)
    prism("Cut piece", pts, 0.0, d * 0.014, cloth, root)
    for j in range(len(pts)):
        p, q = pts[j], pts[(j + 1) % len(pts)]
        b.tube(
            "Bound edge", [(p[0], p[1], d * 0.016), (q[0], q[1], d * 0.016)], d * 0.008, cloth, root
        )
    return d * 0.02


def frame(root, w, h, rgb, m, shape="rect", seed=0):
    """A picture frame: moulding around glazing, so the aspect ratio is the object."""
    d = max(w, h)
    moulding = st.tint("Frame moulding", rgb, 0.55, noise=0.25)
    t = min(w, h) * 0.12
    for sx, sy, size in (
        (1, 0, (t, h, d * 0.1)),
        (-1, 0, (t, h, d * 0.1)),
        (0, 1, (w, t, d * 0.1)),
        (0, -1, (w, t, d * 0.1)),
    ):
        b.box(
            "Frame moulding",
            (sx * (w / 2 - t / 2), sy * (h / 2 - t / 2), d * 0.05),
            size,
            moulding,
            root,
            bevel=t * 0.12,
        )
    b.box("Glazing", (0, 0, d * 0.03), (w - 2 * t, h - 2 * t, d * 0.01), m["glassy"], root, bevel=0)
    b.box("Backing", (0, 0, d * 0.02), (w - 2 * t, h - 2 * t, d * 0.008), m["card"], root, bevel=0)
    return d * 0.1


def spoon(root, w, h, rgb, m, shape="rect", seed=0):
    """Service cutlery: a bowl and a handle in the recovered colour film."""
    long_axis, short = (w, h) if w >= h else (h, w)
    film = st.tint("Cutlery film", rgb, 0.35, metal=0.5)
    bowl = b.sphere(
        "Spoon bowl",
        (long_axis * 0.28, 0, short * 0.1),
        short * 0.42,
        film,
        root,
        scale=(1.3, 1, 0.36),
    )
    handle = b.box(
        "Spoon handle",
        (-long_axis * 0.14, 0, short * 0.06),
        (long_axis * 0.6, short * 0.22, short * 0.1),
        film,
        root,
        bevel=short * 0.04,
    )
    if h > w:
        for ob in (bowl, handle):
            ob.rotation_euler.z = math.pi / 2
            ob.location = (ob.location.y, ob.location.x, ob.location.z)
    return short * 0.18


def robot(root, w, h, rgb, m, shape="rect", seed=0):
    """A service robot: chassis, wheels, sensor mast — for the courier/cleaner families."""
    d = max(w, h)
    shell = st.tint("Robot shell", rgb, 0.45)
    b.box(
        "Robot chassis",
        (0, 0, d * 0.16),
        (w * 0.94, h * 0.94, d * 0.24),
        m["black_ptd"],
        root,
        bevel=d * 0.04,
    )
    b.box(
        "Robot shell", (0, 0, d * 0.36), (w * 0.9, h * 0.9, d * 0.22), shell, root, bevel=d * 0.06
    )
    b.box(
        "Payload drawer",
        (0, -h * 0.3, d * 0.36),
        (w * 0.5, d * 0.03, d * 0.13),
        m["cream_ptd"],
        root,
        bevel=0,
    )
    b.cyl("Sensor mast", (0, h * 0.24, d * 0.55), d * 0.05, d * 0.2, m["steel"], root)
    b.cyl("Sensor head", (0, h * 0.24, d * 0.68), d * 0.1, d * 0.07, m["black_ptd"], root)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.cyl(
                "Drive wheel",
                (sx * w * 0.36, sy * h * 0.3, d * 0.09),
                d * 0.09,
                d * 0.06,
                m["black"],
                root,
                axis="X",
            )
    return d * 0.72


def cart(root, w, h, rgb, m, shape="rect", seed=0):
    d = max(w, h)
    body = st.tint("Cart panel", rgb, 0.5)
    b.box("Cart deck", (0, 0, d * 0.2), (w * 0.94, h * 0.94, d * 0.08), body, root, bevel=d * 0.02)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.cyl(
                "Castor",
                (sx * w * 0.38, sy * h * 0.36, d * 0.07),
                d * 0.07,
                d * 0.05,
                m["black"],
                root,
                axis="X",
            )
    b.box(
        "Push handle",
        (0, h * 0.42, d * 0.5),
        (w * 0.7, d * 0.04, d * 0.04),
        m["steel"],
        root,
        bevel=0,
    )
    for sx in (-1, 1):
        b.cyl(
            "Handle post", (sx * w * 0.32, h * 0.42, d * 0.36), d * 0.02, d * 0.3, m["steel"], root
        )
    return d * 0.54


def _kit(**pairs):
    """A kit maps shape class -> (builder, kwargs)."""
    return pairs


def shaker(root, w, h, rgb, m, shape="triangle", seed=0):
    """A cruet: conical pepper shaker, square salt cellar, or a round sprinkler jar."""
    d = max(w, h)
    glass = b.mat("Cruet glass", (236, 238, 240), 0.12, transmission=0.86)
    steel = st.tint("Cruet cap", [206, 208, 212], 0.28)
    body_rgb = st.tint("Cruet contents", rgb, 0.7, noise=0.3)
    if shape in ("square", "rect"):
        # Square salt cellar: taller, straight-sided.
        b.box(
            "Cellar body",
            (0, 0, d * 0.42),
            (d * 0.52, d * 0.52, d * 0.84),
            glass,
            root,
            bevel=d * 0.05,
        )
        b.box(
            "Cellar salt",
            (0, 0, d * 0.30),
            (d * 0.42, d * 0.42, d * 0.56),
            body_rgb,
            root,
            bevel=d * 0.03,
        )
        b.box(
            "Cellar cap",
            (0, 0, d * 0.89),
            (d * 0.54, d * 0.54, d * 0.12),
            steel,
            root,
            bevel=d * 0.02,
        )
        top = d * 0.95
    elif shape in ("disc", "circle", "ellipse"):
        # Round sprinkler jar.
        b.lathe(
            "Jar body",
            [
                (0, d * 0.34),
                (d * 0.10, d * 0.38),
                (d * 0.46, d * 0.34),
                (d * 0.58, d * 0.22),
                (d * 0.62, d * 0.20),
            ],
            glass,
            root,
        )
        b.cyl("Jar contents", (0, 0, d * 0.26), d * 0.30, d * 0.46, body_rgb, root)
        b.cyl("Jar cap", (0, 0, d * 0.66), d * 0.21, d * 0.13, steel, root)
        top = d * 0.74
    else:
        # Conical pepper shaker.
        b.lathe(
            "Shaker body",
            [(0, d * 0.30), (d * 0.06, d * 0.32), (d * 0.52, d * 0.20), (d * 0.62, d * 0.16)],
            glass,
            root,
        )
        b.lathe("Shaker contents", [(d * 0.03, d * 0.25), (d * 0.44, d * 0.15)], body_rgb, root)
        b.cyl("Shaker cap", (0, 0, d * 0.68), d * 0.17, d * 0.14, steel, root)
        for k in range(5):
            a = math.tau * k / 5
            b.cyl(
                "Shaker hole",
                (math.cos(a) * d * 0.07, math.sin(a) * d * 0.07, d * 0.75),
                d * 0.017,
                d * 0.03,
                b.mat("Hole", (40, 40, 42), 0.6),
                root,
            )
        top = d * 0.76
    return top


KITS = {
    "bakeware": _kit(
        disc=(tin, {}),
        circle=(tin, {}),
        square=(tin, {}),
        rect=(tin, {}),
        triangle=(tin, {}),
        polygon=(tin, {}),
        default=(tin, {}),
    ),
    "cutters": _kit(
        disc=(cutter, {}),
        circle=(cutter, {}),
        square=(cutter, {}),
        rect=(cutter, {}),
        triangle=(cutter, {}),
        polygon=(cutter, {}),
        default=(cutter, {}),
    ),
    "bread": _kit(
        disc=(bread, {}),
        circle=(bread, {}),
        square=(bread, {}),
        rect=(bread, {}),
        triangle=(bread, {}),
        default=(bread, {}),
    ),
    "plumbing": _kit(disc=(collar, {}), circle=(collar, {}), default=(collar, {})),
    "fasteners": _kit(polygon=(nut, {}), disc=(nut, {}), circle=(nut, {}), default=(nut, {})),
    "tools": _kit(rect=(wrench, {}), square=(wrench, {}), default=(wrench, {})),
    "lids": _kit(disc=(lid, {}), circle=(lid, {}), default=(lid, {})),
    "hoops": _kit(disc=(hoop, {}), circle=(hoop, {}), ring=(hoop, {}), default=(hoop, {})),
    "cartons": _kit(
        square=(carton, {}),
        rect=(carton, {}),
        disc=(crate, {}),
        circle=(crate, {}),
        default=(carton, {}),
    ),
    # `cartons` with each triangle kept a triangle (G-135 00002).
    "cartons_shaped": _kit(
        square=(carton, {}),
        rect=(carton, {}),
        triangle=(wedge_carton, {}),
        disc=(crate, {}),
        circle=(crate, {}),
        default=(carton, {}),
    ),
    "crates": _kit(square=(crate, {}), rect=(crate, {}), default=(crate, {})),
    "containers": _kit(rect=(container, {}), square=(container, {}), default=(container, {})),
    "blocks": _kit(
        square=(block, {}),
        rect=(block, {}),
        disc=(block, {}),
        triangle=(block, {}),
        default=(block, {}),
    ),
    "lego": _kit(square=(lego, {}), rect=(lego, {}), default=(lego, {})),
    "books": _kit(rect=(book, {}), square=(book, {}), default=(book, {})),
    "balls": _kit(disc=(ball, {}), circle=(ball, {}), default=(ball, {})),
    "pucks": _kit(disc=(puck, {}), circle=(puck, {}), default=(puck, {})),
    "plates": _kit(disc=(plate, {}), circle=(plate, {}), default=(plate, {})),
    "confection": _kit(disc=(medallion, {}), circle=(medallion, {}), default=(medallion, {})),
    "holds": _kit(
        polygon=(hold, {}),
        disc=(hold, {}),
        circle=(hold, {}),
        square=(hold, {}),
        triangle=(hold, {}),
        default=(hold, {}),
    ),
    "pots": _kit(disc=(pot, {}), circle=(pot, {}), square=(pot, {}), default=(pot, {})),
    "tiles": _kit(
        square=(tile, {}),
        rect=(tile, {}),
        disc=(tile, {}),
        triangle=(tile, {}),
        polygon=(tile, {}),
        default=(tile, {}),
    ),
    "signs": _kit(
        polygon=(signblank, {}),
        triangle=(signblank, {}),
        disc=(signblank, {}),
        square=(signblank, {}),
        rect=(signblank, {}),
        default=(signblank, {}),
    ),
    "slips": _kit(
        rect=(card_item, {}),
        square=(card_item, {}),
        disc=(card_item, {}),
        polygon=(card_item, {}),
        triangle=(card_item, {}),
        default=(card_item, {}),
    ),
    "fabric": _kit(
        rect=(fabric, {}),
        square=(fabric, {}),
        triangle=(fabric, {}),
        polygon=(fabric, {}),
        disc=(fabric, {}),
        default=(fabric, {}),
    ),
    "frames": _kit(rect=(frame, {}), square=(frame, {}), default=(frame, {})),
    "cutlery": _kit(rect=(spoon, {}), square=(spoon, {}), default=(spoon, {})),
    "robots": _kit(rect=(robot, {}), square=(robot, {}), disc=(robot, {}), default=(robot, {})),
    "carts": _kit(rect=(cart, {}), square=(cart, {}), default=(cart, {})),
    "cruets": _kit(
        triangle=(shaker, {}),
        square=(shaker, {}),
        rect=(shaker, {}),
        disc=(shaker, {}),
        circle=(shaker, {}),
        polygon=(shaker, {}),
        default=(shaker, {}),
    ),
}


def build(kit_id: str, shape: str, root, w, h, rgb, m, seed=0, **over):
    """Build one element's object from the named kit and return its height."""
    kit = KITS[kit_id]
    builder, kwargs = kit.get(shape) or kit["default"]
    kwargs = dict(kwargs)
    kwargs.update(over)
    return builder(root, w, h, rgb, m, shape=shape, seed=seed, **kwargs)


def _post(x, y, h, rgb, m, label="", cap=None):
    """A floor-standing marker post with an optional numbered plate facing the camera."""
    made = []
    made.append(b.cyl("Post", (x, y, h * 0.5), h * 0.045, h, st.tint("Post", [92, 96, 102], 0.45)))
    made.append(
        b.cyl("Post foot", (x, y, 0.03), h * 0.16, 0.06, st.tint("Foot", [70, 74, 78], 0.5))
    )
    if cap:
        made.append(b.sphere("Beacon", (x, y, h + h * 0.05), h * 0.09, cap))
    if label:
        made.append(
            b.box(
                "Station plate",
                (x, y, h * 0.80),
                (h * 0.80, 0.04, h * 0.62),
                st.tint("Plate", [248, 248, 244], 0.32),
                bevel=0.01,
            )
        )
        made.append(
            b.box(
                "Plate band",
                (x, y - 0.025, h * 1.06),
                (h * 0.80, 0.03, h * 0.10),
                st.tint("Band", rgb, 0.3),
                bevel=0,
            )
        )
        made.append(
            b.text(
                "Station number",
                label,
                (x, y - 0.05, h * 0.78),
                h * 0.46,
                b.mat("Numeral", [24, 26, 30], 0.4),
                plane="XZ",
            )
        )
    return made


def tape_square(x, y, side, width, rgb, name="Floor tape"):
    """A square taped out on the floor: four flat strips, overlapping at the corners."""
    tape = st.tint(name, rgb, 0.55, noise=0.08)
    h, t = side / 2, 0.008
    made = []
    for k, (cx, cy, sx, sy) in enumerate(((x, y + h, side + width, width), (x, y - h, side + width, width),
                                          (x - h, y, width, side + width), (x + h, y, width, side + width))):
        made.append(b.box(f"{name} {k}", (cx, cy, 0.004 + k * 0.0015), (sx, sy, t), tape, bevel=0))
    return made


def waypoint(kit_id, role, label, xy, cell, m, rgb=None, style="station"):
    """Build what stands on a marked cell."""
    x, y = xy
    made = []
    base = {
        "start": [40, 190, 90],
        "goal": [214, 52, 46],
        "stop": [246, 200, 40],
        "blocked": [70, 74, 78],
    }[role]
    paint = list(rgb) if rgb else base
    if style == "pad" and role != "blocked":
        made.append(b.box(f"{role.title()} pad", (x, y, 0.014), (cell * 0.84, cell * 0.84, 0.028),
                          st.tint(f"Pad {role}", paint, 0.55, noise=0.06), bevel=0))
        if role == "stop" and label:
            made.append(b.text("Pad number", label, (x, y, 0.03), cell * 0.72,
                               b.mat("Pad numeral", [26, 28, 32], 0.6), plane="XY"))
        return made
    if style == "tape" and role != "blocked":
        made += tape_square(x, y, cell * 0.80, cell * 0.10, paint, f"{role.title()} tape")
        if role == "stop" and label:
            made.append(b.text("Bay number", label, (x, y, 0.02), cell * 0.46,
                               b.mat("Bay numeral", [40, 42, 46], 0.6), plane="XY"))
        return made
    made.append(
        b.box(
            "Bay tape",
            (x, y, 0.02),
            (cell * 0.80, cell * 0.80, 0.04),
            st.tint(f"Bay {role}", paint, 0.55, noise=0.08),
            bevel=0,
        )
    )
    made.append(
        b.torus(
            "Marker ring",
            (x, y, 0.05),
            cell * 0.36,
            cell * 0.035,
            st.tint(f"Ring {role}", paint, 0.30),
        )
    )
    if role == "blocked":
        # An obstacle the route must go round.
        made.append(
            b.box(
                "Obstacle",
                (x, y, cell * 0.30),
                (cell * 0.70, cell * 0.70, cell * 0.60),
                st.tint("Obstacle", [86, 90, 96], 0.6),
                bevel=cell * 0.04,
            )
        )
        return made
    h = cell * 1.5
    if role == "start":
        # A dispatch point: the trolley the run sets out from.
        made.append(
            b.box(
                "Dispatch trolley",
                (x, y, h * 0.30),
                (cell * 0.52, cell * 0.36, h * 0.55),
                st.tint("Trolley", [206, 210, 214], 0.38),
                bevel=0.02,
            )
        )
        made += _post(
            x + cell * 0.34, y, h, paint, m, cap=b.mat("Start lamp", base, 0.3, emission=3.0)
        )
    elif role == "goal":
        # The destination: a receiving bay under a canopy, so it reads from a high angle.
        made.append(
            b.box(
                "Receiving counter",
                (x, y, h * 0.26),
                (cell * 0.76, cell * 0.40, h * 0.5),
                st.tint("Counter", [222, 218, 208], 0.42),
                bevel=0.02,
            )
        )
        made.append(
            b.box(
                "Canopy",
                (x, y, h * 1.02),
                (cell * 0.94, cell * 0.94, h * 0.06),
                st.tint("Canopy", paint, 0.35),
                bevel=0.01,
            )
        )
        for sx in (-1, 1):
            made.append(
                b.cyl(
                    "Canopy leg",
                    (x + sx * cell * 0.4, y, h * 0.5),
                    cell * 0.035,
                    h,
                    st.tint("Leg", [96, 100, 104], 0.4),
                )
            )
        made.append(
            b.sphere(
                "Goal lamp",
                (x, y, h * 1.12),
                cell * 0.10,
                b.mat("Goal lamp", base, 0.3, emission=3.4),
            )
        )
    else:
        made.append(
            b.box(
                "Station stand",
                (x, y, cell * 0.30),
                (cell * 0.40, cell * 0.40, cell * 0.60),
                st.tint("Stand", [214, 216, 218], 0.4),
                bevel=cell * 0.03,
            )
        )
        made.append(
            b.box(
                "Station tray",
                (x, y, cell * 0.64),
                (cell * 0.52, cell * 0.44, cell * 0.10),
                st.tint("Tray", paint, 0.4),
                bevel=cell * 0.02,
            )
        )
        made += _post(x, y + cell * 0.34, h, paint, m, label=label)
        # Painted numeral on the bay itself, for the steep camera angles.
        made.append(
            b.text(
                "Bay number",
                label,
                (x, y - cell * 0.10, 0.05),
                cell * 0.40,
                b.mat("Bay numeral", [40, 42, 46], 0.6),
                plane="XY",
            )
        )
    return made


def scale(root, x, y, w, h, reading, rgb, m, seed=0, size=None):
    """A digital platform scale: the load on the platform, the reading on its front display."""
    made = []
    d = size or max(w, h)
    body = st.tint("Scale body", [206, 210, 214], 0.34)
    made.append(b.box("Scale base", (x, y, d * 0.09), (d * 1.30, d * 1.15, d * 0.18), body,
                      bevel=d * 0.04))
    for sx in (-1, 1):
        for sy in (-1, 1):
            made.append(b.cyl("Scale foot", (x + sx * d * 0.52, y + sy * d * 0.45, d * 0.015),
                              d * 0.07, d * 0.03, st.tint("Foot", [60, 62, 66], 0.5)))
    made.append(b.box("Scale platform", (x, y + d * 0.14, d * 0.20), (d * 1.10, d * 0.70, d * 0.04),
                      st.tint("Platform", [222, 224, 228], 0.25), bevel=d * 0.015))
    # The weighed load: a short stack of weights, more of them the heavier it reads.
    try:
        n = max(1, min(3, int(round(float(str(reading)) / 34.0)) + 1))
    except ValueError:
        n = 1
    for k in range(n):
        made.append(b.lathe(f"Weight {k}", [(0, d * 0.20), (d * 0.03, d * 0.22), (d * 0.10, d * 0.21),
                                             (d * 0.12, d * 0.06), (d * 0.13, 0)],
                            st.tint("Cast iron", [64, 66, 70], 0.55),
                            center=(x, y + d * 0.16, d * 0.22 + k * d * 0.13)))
    # Front display, tilted back so it faces the camera above it.
    pod = b.root(f"Display {seed}", (x, y - d * 0.50, d * 0.12))
    b.box("Display housing", (0, 0, d * 0.20), (d * 1.20, d * 0.07, d * 0.42),
          st.tint("Display housing", [48, 52, 58], 0.45), parent=pod, bevel=d * 0.02)
    b.box("Display glass", (0, -d * 0.038, d * 0.20), (d * 1.06, d * 0.01, d * 0.33),
          b.mat("LCD face", (206, 220, 200), 0.3), parent=pod, bevel=0)
    b.text(f"Reading {seed}", str(reading), (0, -d * 0.046, d * 0.20), d * 0.36,
           b.mat("Display digits", (18, 20, 24), 0.4), parent=pod, plane="XZ")
    pod.rotation_euler = (math.radians(-38), 0.0, 0.0)
    made.append(pod)
    return made


def panel(root, poly_xy, thick, rgb, m, seed=0):
    """A cut panel whose outline is exactly the recorded polygon."""
    n = len(poly_xy)
    verts = [(x, y, 0.0) for x, y in poly_xy] + [(x, y, thick) for x, y in poly_xy]
    faces = [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    ob = b.mesh("Workpiece", verts, faces, st.tint("Panel stock", rgb, 0.42, noise=0.18))
    made = [ob]
    # Edge banding, so each side reads as its own cut length.
    for i in range(n):
        a, c = poly_xy[i], poly_xy[(i + 1) % n]
        made.append(
            b.tube(
                f"Edge {i}",
                [(a[0], a[1], thick), (c[0], c[1], thick)],
                thick * 0.42,
                st.tint("Edge band", [212, 206, 190], 0.5),
            )
        )
    return made


def canvas_ground(x0, y0, x1, y1, m):
    """A stretched canvas: bars, linen and a painted ground, sized to the work."""
    made = []
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * 1.22, (y1 - y0) * 1.22
    bar = st.tint("Stretcher bar", [176, 142, 96], 0.7, noise=0.3)
    made.append(b.box("Stretcher", (cx, cy, -0.16), (w + 0.5, h + 0.5, 0.30), bar, bevel=0.03))
    made.append(
        b.box("Canvas linen", (cx, cy, 0.0), (w, h, 0.06),
              b.mat("Canvas weave", (240, 235, 222), 0.88, noise=0.75), bevel=0.01)
    )
    made.append(
        b.box("Canvas ground", (cx, cy, 0.035), (w * 0.985, h * 0.985, 0.012),
              b.mat("Ground wash", (232, 226, 210), 0.9, noise=0.55), bevel=0)
    )
    return made


def paint_shape(poly_xy, z, rgb, name="Paint", t=0.008):
    """One painted form: the recorded polygon, laid on as a skin of matte colour."""
    n = len(poly_xy)
    verts = [(x, y, z) for x, y in poly_xy] + [(x, y, z + t) for x, y in poly_xy]
    faces = [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return b.mesh(name, verts, faces, st.tint(name, rgb, 0.78, noise=0.35))


def paint_border(poly_xy, z, frames, alpha, segments=44):
    """A black outline drawn on progressively, following the recorded per-frame alpha."""
    made = []
    ink = b.mat("Border ink", (24, 24, 26), 0.5)
    pts = list(poly_xy) + [poly_xy[0]]
    # Resample the closed outline to a fixed number of equal steps.
    import math as _m
    segs = []
    total = sum(_m.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)) or 1.0
    step = total / segments
    acc, i, cur = 0.0, 0, pts[0]
    while i < len(pts) - 1 and len(segs) < segments:
        nxt = pts[i + 1]
        d = _m.dist(cur, nxt)
        if acc + d >= step:
            f = (step - acc) / max(d, 1e-9)
            mid = (cur[0] + (nxt[0] - cur[0]) * f, cur[1] + (nxt[1] - cur[1]) * f)
            segs.append((cur, mid))
            cur, acc = mid, 0.0
        else:
            acc += d
            cur = nxt
            i += 1
    for k, (a, c) in enumerate(segs):
        ob = b.tube(f"Border {k}", [(a[0], a[1], z), (c[0], c[1], z)], 0.045, ink)
        made.append(ob)
        want = (k + 1) / len(segs)
        for f in range(frames):
            on = float(alpha[min(f, len(alpha) - 1)]) >= want
            ob.hide_viewport = ob.hide_render = not on
            ob.keyframe_insert("hide_viewport", frame=f + 1)
            ob.keyframe_insert("hide_render", frame=f + 1)
    return made


def cookie(root, poly_xy, rgb, m, thick=0.10):
    """A flat iced biscuit cut to the recorded silhouette, readable from above."""
    dough = st.tint("Biscuit crumb", [198, 152, 90], 0.90, noise=0.35)
    icing = st.tint("Royal icing", rgb, 0.42, noise=0.06)
    n = len(poly_xy)
    made = []
    for z0, z1, mat, shrink in ((0.0, thick, dough, 1.0), (thick, thick * 1.28, icing, 0.90)):
        pts = [(x * shrink, y * shrink) for x, y in poly_xy]
        verts = [(x, y, z0) for x, y in pts] + [(x, y, z1) for x, y in pts]
        faces = [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
        faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        made.append(b.mesh("Iced biscuit", verts, faces, mat, root))
    made.append(b.tube("Piped outline",
                       [(x * 0.955, y * 0.955, thick * 1.30) for x, y in poly_xy + [poly_xy[0]]],
                       thick * 0.16, icing, root))
    return made


def destination(poly_xy, at, rgb, label, m, cell=None):
    """The marked target a sorted object must land in: a routed tray with a bold rim."""
    made = []
    tray = [(at[0] + x * 1.18, at[1] + y * 1.18) for x, y in poly_xy]
    bed = [(at[0] + x, at[1] + y) for x, y in poly_xy]
    made.append(prism("Destination tray", tray, 0.004, 0.026,
                      st.tint("Routed tray", [202, 192, 172], 0.80, noise=0.1)))
    made.append(prism("Destination bed", bed, 0.027, 0.034,
                      st.tint("Destination identity", rgb, 0.7, noise=0.08)))
    made.append(b.tube("Destination rim", [(x, y, 0.040) for x, y in tray + [tray[0]]],
                       0.042, b.mat("Destination ink", (26, 26, 28), 0.5)))
    if label:
        ys = [y for _, y in tray]
        made.append(b.text("Destination label", label, (at[0], min(ys) - 0.30, 0.030), 0.20,
                           b.mat("Label ink", (32, 32, 34), 0.6)))
    return made


def prism(name, poly_xy, z0, z1, material, parent=None):
    """A closed extrusion of a polygon — the shape's own outline, top and bottom."""
    n = len(poly_xy)
    verts = [(x, y, z0) for x, y in poly_xy] + [(x, y, z1) for x, y in poly_xy]
    faces = [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return b.mesh(name, verts, faces, material, parent)


def fish_tank(x0, x1, z0, z1, water_z, m):
    """A glazed aquarium seen head-on, filled to the recorded waterline."""
    made = []
    glass = b.mat("Aquarium glass", (222, 232, 236), 0.05, transmission=0.92)
    water = b.mat("Tank water", (46, 124, 152), 0.10, transmission=0.12)
    w, h = x1 - x0, z1 - z0
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    t = max(w, h) * 0.022
    made.append(b.box("Tank back glass", (cx, 0.9, cz), (w, t, h), glass))
    for sx in (-1, 1):
        made.append(b.box("Tank side glass", (cx + sx * w / 2, 0.45, cz), (t, 1.0, h), glass))
    made.append(b.box("Tank base", (cx, 0.45, z0), (w + t, 1.0, t * 2.4),
                      st.tint("Tank trim", [38, 40, 44], 0.5)))
    made.append(b.box("Tank top trim", (cx, 0.45, z1), (w + t, 1.0, t * 2.0),
                      st.tint("Tank trim", [38, 40, 44], 0.5)))
    # Water fills to the recorded boundary; its top face is the refracting surface.
    made.append(b.box("Tank water body", (cx, 0.42, (z0 + water_z) / 2),
                      (w - t * 1.6, 0.86, water_z - z0), water))
    made.append(b.box("Waterline meniscus", (cx, 0.45, water_z), (w - t, 0.98, h * 0.014),
                      b.mat("Meniscus", (224, 246, 252), 0.06, emission=0.5)))
    # Gravel, a plant and a fish: it has to read as an aquarium, not a glass box.
    made.append(b.box("Aquarium gravel", (cx, 0.45, z0 + h * 0.035), (w - t, 0.92, h * 0.07),
                      st.tint("Gravel", [126, 116, 98], 0.95, noise=0.8)))
    for k in range(5):
        px_ = x0 + w * (0.13 + 0.18 * k)
        for j in range(4):
            b.sphere("Plant leaf", (px_, 0.5, z0 + h * (0.09 + 0.05 * j)), h * 0.035,
                     st.tint("Aquarium plant", [52, 112, 58], 0.86), scale=(0.5, 0.4, 1.5))
    body = b.sphere("Aquarium fish", (x0 + w * 0.76, 0.5, z0 + h * 0.30), h * 0.030,
                    st.tint("Fish", [232, 146, 52], 0.42), scale=(1.7, 0.6, 1.0))
    made.append(body)
    return made


def torch(at, aim_at, m, length=2.6):
    """A hand torch pointing along the incident ray."""
    made = []
    import mathutils as _mu
    d = (_mu.Vector(aim_at) - _mu.Vector(at)).normalized()
    back = _mu.Vector(at) - d * length
    made.append(b.tube("Torch body", [tuple(back), tuple(_mu.Vector(at) - d * 0.35)],
                       length * 0.13, st.tint("Torch shell", [58, 62, 68], 0.32)))
    made.append(b.tube("Torch grip", [tuple(back + d * 0.25), tuple(back + d * 1.15)],
                       length * 0.15, st.tint("Torch grip", [26, 28, 32], 0.7)))
    made.append(b.tube("Torch head", [tuple(_mu.Vector(at) - d * 0.42), tuple(at)],
                       length * 0.18, st.tint("Torch bezel", [188, 192, 198], 0.25)))
    made.append(b.sphere("Torch lens", tuple(_mu.Vector(at) - d * 0.03), length * 0.15,
                         b.mat("Torch lens", (255, 246, 214), 0.05, emission=14.0),
                         scale=(1, 1, 0.4)))
    return made
