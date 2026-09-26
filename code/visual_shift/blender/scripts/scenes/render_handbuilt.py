
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/design_previews"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_designs as b  # noqa: E402
import v2_assets as a  # noqa: E402

INPUTS = ROOT / "work/selected-renders/input"
CANVAS = 1024.0
PLAY = 10.0  # world units spanned by the 1024-px canvas
S = PLAY / CANVAS
TABLE_H = 5.0  # table-top height above the floor, world units
FAMILIES = ("G-3", "O-15", "O-22", "G-206", "G-158")
HEIGHTS: dict[str, float] = {}  # object id -> height above its support, for the report


def px(p) -> tuple[float, float]:
    """Canvas pixel (x, y-down) -> world (x, y-up), origin at the canvas centre."""
    return ((p[0] - CANVAS / 2) * S, -(p[1] - CANVAS / 2) * S)


def tinted_pbr(key: str, color, scale: float = 1, rough: float = 0.55, metal: float = 0):
    """A PBR set's roughness/normal maps under a flat base colour (for answer colours)."""
    m = b.mat(f"tint_{key}_{color}_{scale}", color, rough, metal)
    base = b.ASSETS / "pbr" / key
    n, links = m.node_tree.nodes, m.node_tree.links
    tc = n.new("ShaderNodeTexCoord")
    mp = n.new("ShaderNodeVectorMath")
    mp.operation = "SCALE"
    mp.inputs[3].default_value = scale
    links.new(tc.outputs["Object"], mp.inputs[0])
    bs = n.get("Principled BSDF")
    for pattern, socket in [("*Roughness*", "Roughness"), ("*NormalGL*", "Normal")]:
        fs = sorted(p for p in base.glob(pattern) if not p.name.startswith("."))
        if not fs:
            continue
        tex = n.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(fs[0]), check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color"
        tex.projection = "BOX"
        links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        if socket == "Normal":
            nm = n.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 0.6
            links.new(tex.outputs["Color"], nm.inputs["Color"])
            links.new(nm.outputs["Normal"], bs.inputs["Normal"])
        else:
            links.new(tex.outputs["Color"], bs.inputs[socket])
    return m


def prism(name, pts, z0, z1, material, parent=None, plane="XY"):
    """Extrude a 2-D polygon."""
    n = len(pts)
    if plane == "XY":
        verts = [(x, y, z0) for x, y in pts] + [(x, y, z1) for x, y in pts]
    else:
        verts = [(x, z0, z) for x, z in pts] + [(x, z1, z) for x, z in pts]
    faces = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))]
    faces += [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
    return b.mesh(name, verts, faces, material, parent)


def keyframe_path(ob, path, frames, z=0.0, to_world=px, lift=None):
    """Keyframe an object's location from a per-frame canvas path."""
    for f in range(frames):
        p = path[min(f, len(path) - 1)]
        x, y = to_world(p)
        zz = z if lift is None else z + lift(f)
        ob.location = (x, y, zz)
        ob.keyframe_insert("location", frame=f + 1)


def visible(ob, on: bool, frame: int):
    ob.hide_render = not on
    ob.hide_viewport = not on
    ob.keyframe_insert("hide_render", frame=frame)
    ob.keyframe_insert("hide_viewport", frame=frame)


def table(size, top, legs, thickness=0.32, apron=True, z=0.0):
    """A table whose top surface sits at z."""
    w, d = size
    b.box("Table top", (0, 0, z - thickness / 2), (w, d, thickness), top, bevel=0.03)
    for x in (-w / 2 + 0.45, w / 2 - 0.45):
        for y in (-d / 2 + 0.45, d / 2 - 0.45):
            b.box(
                "Table leg",
                (x, y, z - thickness - (TABLE_H - thickness) / 2),
                (0.42, 0.42, TABLE_H - thickness),
                legs,
                bevel=0.02,
            )
    if apron:
        for y in (-d / 2 + 0.25, d / 2 - 0.25):
            b.box(
                "Table apron", (0, y, z - thickness - 0.35), (w - 0.9, 0.12, 0.7), legs, bevel=0.01
            )
        for x in (-w / 2 + 0.25, w / 2 - 0.25):
            b.box(
                "Table apron", (x, 0, z - thickness - 0.35), (0.12, d - 0.9, 0.7), legs, bevel=0.01
            )


def room(floor, wall, wall_y=10.0, side_x=None, height=14.0, skirting=None, floor_z=-TABLE_H):
    b.box("Room floor", (0, 0, floor_z - 0.1), (60, 60, 0.2), floor, bevel=0)
    b.box(
        "Room back wall", (0, wall_y + 0.15, floor_z + height / 2), (60, 0.3, height), wall, bevel=0
    )
    if side_x is not None:
        b.box("Room side wall", (side_x, 0, floor_z + height / 2), (0.3, 60, height), wall, bevel=0)
    if skirting:
        b.box(
            "Wall skirting", (0, wall_y - 0.02, floor_z + 0.22), (60, 0.08, 0.44), skirting, bevel=0
        )


def sun(loc, energy=3.0, angle=2.0, color=(1, 0.98, 0.94)):
    dat = bpy.data.lights.new("Sun", "SUN")
    dat.energy, dat.angle, dat.color = energy, math.radians(angle), color
    ob = bpy.data.objects.new("Sun", dat)
    bpy.context.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


def annulus(name, r_in, r_out, z0, z1, material, parent=None, n=48):
    """An open ring: real inner wall and a real through-bore (lathe() caps its profile)."""
    ring = []
    for r, z in ((r_out, z0), (r_out, z1), (r_in, z1), (r_in, z0)):
        ring.append(
            [
                (r * math.cos(2 * math.pi * j / n), r * math.sin(2 * math.pi * j / n), z)
                for j in range(n)
            ]
        )
    verts = [v for loop in ring for v in loop]
    faces = []
    for i in range(4):
        base, nxt = i * n, ((i + 1) % 4) * n
        faces += [(base + j, base + (j + 1) % n, nxt + (j + 1) % n, nxt + j) for j in range(n)]
    ob = b.mesh(name, verts, faces, material, parent)
    for poly in ob.data.polygons:
        poly.use_smooth = True
    return ob


def ring_marker(name, center, radius, material, z, parent=None, plane="XY", minor=0.04):
    axis = "Z" if plane == "XY" else "Y"
    loc = (center[0], center[1], z) if plane == "XY" else (center[0], z, center[1])
    return b.torus(name, loc, radius, minor, material, parent, axis)


def scene_g3(P):
    m = b.common_mats()
    maple = b.pbr("Wood048", (196, 152, 96), 0.7)
    dark_wood = b.pbr("Wood062", (96, 62, 34), 0.6)
    tiles = b.pbr("Tiles074", (170, 160, 145), 0.9)
    plaster = a.surface("Bakery wall plaster", (226, 214, 190), 0.9, 30, 0.06)
    steel = b.mat("Bakery steel", (150, 158, 160), 0.35, 0.8)
    crust = b.mat("Baked crust", (172, 104, 40), 0.75, noise=0.5)
    crumb = b.mat("Pale crumb", (232, 208, 160), 0.85, noise=0.3)
    flour = b.mat("Flour dust", (240, 236, 226), 1.0, noise=0.2)

    room(tiles, plaster, wall_y=9.5, side_x=-12.5, skirting=dark_wood)
    table((15.0, 12.5), maple, dark_wood, 0.35)

    # Back wall: bread rack, deck oven, chalkboard, pendant lamps.
    for i, x in enumerate((-7.5, -3.8)):
        for z in (-3.6, -1.8, 0.0, 1.8):
            b.box("Rack shelf", (x, 8.6, z), (3.2, 1.3, 0.06), steel)
            for j in range(3):
                ob = b.sphere(
                    "Shelved boule",
                    (x - 1.0 + j * 1.0, 8.6, z + 0.36),
                    0.42,
                    crust,
                    scale=(1, 0.85, 0.7),
                )
                ob.rotation_euler.z = 0.4 * j + i
        for xx in (x - 1.6, x + 1.6):
            b.box("Rack upright", (xx, 8.6, -0.9), (0.08, 1.3, 5.6), steel)
    b.box(
        "Deck oven body",
        (4.6, 8.4, -2.4),
        (6.0, 2.2, 5.2),
        b.mat("Oven enamel", (52, 56, 60), 0.45, 0.4),
    )
    for z in (-3.7, -2.1, -0.5):
        b.box(
            "Oven door",
            (4.6, 7.25, z),
            (5.2, 0.12, 1.25),
            b.mat("Oven door steel", (140, 146, 150), 0.3, 0.85),
            bevel=0.02,
        )
        b.box(
            "Oven window",
            (4.6, 7.17, z + 0.1),
            (2.4, 0.03, 0.55),
            b.mat("Oven glass", (40, 30, 20), 0.15, 0.1),
        )
        b.cyl("Oven handle", (4.6, 7.1, z - 0.4), 0.05, 4.6, steel, axis="X")
    b.box("Chalkboard frame", (0.6, 9.3, 3.6), (4.8, 0.08, 3.0), dark_wood)
    b.box("Chalkboard", (0.6, 9.25, 3.6), (4.4, 0.03, 2.6), b.mat("Slate", (32, 36, 36), 0.9))
    b.text(
        "Chalk menu",
        "TODAY'S ORDERS\n\nsourdough  x6\nsandwich  x4\nfocaccia  x2",
        (0.6, 9.22, 3.75),
        0.32,
        m["white"],
        plane="XZ",
    )
    for x in (-4.0, 2.5):
        b.cyl("Pendant cord", (x, 2.0, 9.0), 0.02, 4.0, m["black"])
        b.lathe(
            "Pendant shade",
            [(0, 0.05), (0.02, 0.5), (0.55, 0.9), (0.6, 0.9), (0.6, 0.85), (0.5, 0.5)],
            b.mat("Enamel shade", (48, 90, 82), 0.35),
            center=(x, 2.0, 6.6),
        )
        b.sphere(
            "Pendant bulb", (x, 2.0, 6.55), 0.14, b.mat("Warm bulb", (255, 220, 160), emission=18)
        )
    # Counter props outside the sorting area.
    for x in np.linspace(-6.4, -3.0, 9):
        b.cyl("Cooling rack wire", (x, 5.55, 0.12), 0.018, 2.3, steel, axis="Y")
    for y in (4.5, 6.6):
        b.box("Cooling rack rail", (-4.7, y, 0.12), (3.5, 0.05, 0.05), steel)
    for x in (-6.4, -3.0):
        for y in (4.5, 6.6):
            b.cyl("Rack foot", (x, y, 0.05), 0.03, 0.1, steel)
    b.box(
        "Delivery carton",
        (5.4, 5.6, 0.55),
        (2.4, 1.7, 1.1),
        b.mat("Kraft carton", (168, 128, 82), 0.85, noise=0.3),
        bevel=0.02,
    )
    b.box(
        "Carton flap",
        (5.4, 6.55, 1.3),
        (2.4, 1.1, 0.04),
        b.mat("Kraft carton", (168, 128, 82), 0.85, noise=0.3),
        bevel=0,
    )
    b.text("Carton stamp", "FRAGILE", (5.4, 4.73, 0.6), 0.22, m["black"], plane="XZ")
    b.cyl("Rolling pin", (0.8, 5.9, 0.22), 0.22, 2.6, maple, axis="X")
    for x in (-1.75, 1.75):
        b.cyl("Rolling pin handle", (0.8 + x, 5.9, 0.22), 0.09, 0.9, dark_wood, axis="X")
    b.box("Wooden peel blade", (7.0, 0.0, 0.03), (0.9, 3.4, 0.06), maple, bevel=0.01)
    b.cyl("Peel handle", (7.0, -3.2, 0.06), 0.07, 3.0, maple, axis="Y")
    for k in range(14):
        rng = random.Random(31 + k)
        b.sphere(
            "Flour dusting",
            (rng.uniform(-7, 7), rng.uniform(4.6, 5.9), 0.005),
            rng.uniform(0.12, 0.4),
            flour,
            scale=(1, 0.7, 0.03),
        )
    b.lathe(
        "Bakery scale",
        [(0, 0.22), (0.55, 0.28), (0.6, 0.3), (0.62, 0.34), (0.62, 0.38), (0.62, 0.5), (0.05, 0.5)],
        b.mat("Scale enamel", (216, 218, 210), 0.35),
        center=(-7.0, -4.5, 0),
    )
    b.cyl("Scale dial", (-7.0, -4.5, 0.86), 0.42, 0.06, m["white"])
    b.torus("Scale dial rim", (-7.0, -4.5, 0.9), 0.42, 0.03, steel)

    # The six baked products.
    for i, o in enumerate(P["objects"]):
        w, h = o["size"][0] * S, o["size"][1] * S
        size = max(w, h)
        root = b.root("Product " + o["id"])
        paper = b.mat(f"Bakery paper {o['rgb']}", o["rgb"], 0.75, noise=0.35)
        if o["shape"] == "disc":
            pts = [
                (w * 0.5 * math.cos(t), h * 0.5 * math.sin(t))
                for t in np.linspace(0, math.tau, 48, endpoint=False)
            ]
        elif o["shape"] == "triangle":
            pts = [(-w * 0.5, -h * 0.5), (w * 0.5, -h * 0.5), (0, h * 0.5)]
        else:
            pts = [
                (-w * 0.5, -h * 0.5),
                (w * 0.5, -h * 0.5),
                (w * 0.5, h * 0.5),
                (-w * 0.5, h * 0.5),
            ]
        prism("Paper cradle base", pts, 0.0, 0.03, paper, root)
        inner = [(x * 0.9, y * 0.9) for x, y in pts]
        for j in range(len(pts)):
            p, q = pts[j], pts[(j + 1) % len(pts)]
            pi, qi = inner[j], inner[(j + 1) % len(pts)]
            verts = [
                (p[0], p[1], 0.03),
                (q[0], q[1], 0.03),
                (qi[0], qi[1], 0.14),
                (pi[0], pi[1], 0.14),
            ]
            b.mesh("Paper cradle wall", verts, [(0, 1, 2, 3)], paper, root)
        if o["shape"] == "disc":
            loaf = b.sphere(
                "Sourdough boule",
                (0, 0, size * 0.14),
                size * 0.44,
                crust,
                root,
                scale=(1, 0.96, 0.56),
            )
            loaf.rotation_euler.z = 0.3 * i
            for t in (-0.16, 0.0, 0.16):
                b.box(
                    "Scoring cut",
                    (0, size * t, size * 0.38),
                    (size * 0.52, size * 0.03, size * 0.03),
                    crumb,
                    root,
                    bevel=0,
                )
            b.sphere(
                "Flour on crust", (0, 0, size * 0.38), size * 0.3, flour, root, scale=(1, 0.9, 0.05)
            )
        elif o["shape"] == "triangle":
            wedge = prism(
                "Focaccia wedge",
                [(x * 0.86, y * 0.86) for x, y in pts],
                0.03,
                0.03 + size * 0.22,
                crust,
                root,
            )
            a.bevel(wedge, size * 0.03, 3)
            rng = random.Random(7 + i)
            for _ in range(9):
                x, y = rng.uniform(-w * 0.28, w * 0.28), rng.uniform(-h * 0.36, h * 0.1)
                b.sphere(
                    "Oil dimple",
                    (x, y, 0.03 + size * 0.215),
                    size * 0.03,
                    b.mat("Olive oil", (150, 120, 40), 0.15),
                    root,
                    scale=(1, 1, 0.3),
                )
                b.box(
                    "Rosemary",
                    (x + 0.05, y - 0.02, 0.04 + size * 0.22),
                    (size * 0.06, size * 0.012, size * 0.01),
                    m["green"],
                    root,
                    bevel=0,
                )
        else:
            b.box(
                "Sandwich loaf body",
                (0, 0, 0.03 + size * 0.16),
                (w * 0.86, h * 0.86, size * 0.28),
                crust,
                root,
                bevel=size * 0.05,
            )
            b.sphere(
                "Loaf dome",
                (0, 0, 0.03 + size * 0.28),
                w * 0.43,
                crust,
                root,
                scale=(1, h / w * 0.98, 0.32),
            )
            b.box(
                "Loaf crumb side",
                (w * 0.43, 0, 0.03 + size * 0.14),
                (0.01, h * 0.7, size * 0.18),
                crumb,
                root,
                bevel=0,
            )
        HEIGHTS[o["id"]] = round(size * 0.45, 3)
        keyframe_path(root, o["path"], P["frames"])
    return b.camera((2.2, -15.6, 12.4), (0, 1.2, 0.9), 40), "art_studio_2k.hdr", 0.6


def scene_o15(P):
    """Pool hall: a cushioned square practice table, the cue ball replaced by an 8-ball."""
    m = b.common_mats()
    (x0, y0), (x1, y1) = P["bounds"]
    half = (x1 - x0) / 2 * S  # inner cushion half-width
    cloth = a.surface("Tournament cloth", (30, 104, 62), 0.95, 220, 0.05)
    rail_wood = b.pbr("Wood062", (78, 48, 26), 0.5)
    cushion = b.mat("Cushion rubber", (22, 74, 44), 0.8)
    planks = b.pbr("Planks012", (110, 78, 48), 0.7)
    plaster = a.surface("Pool hall wall", (74, 42, 40), 0.92, 30, 0.06)
    brass = m["brass"]

    room(planks, plaster, wall_y=10.5, side_x=-13.0, skirting=rail_wood)
    rail_w = 0.75
    outer = half + 0.28 + rail_w
    b.box("Table bed", (0, 0, -0.35), (outer * 2, outer * 2, 0.7), rail_wood, bevel=0.02)
    b.box("Cloth bed", (0, 0, -0.01), ((half + 0.3) * 2, (half + 0.3) * 2, 0.04), cloth, bevel=0)
    for sx, sy, size in [
        (1, 0, (0.28, half * 2 + 0.56, 0.3)),
        (-1, 0, (0.28, half * 2 + 0.56, 0.3)),
        (0, 1, (half * 2 + 0.56, 0.28, 0.3)),
        (0, -1, (half * 2 + 0.56, 0.28, 0.3)),
    ]:
        b.box(
            "Rubber cushion",
            (sx * (half + 0.14), sy * (half + 0.14), 0.15),
            size,
            cushion,
            bevel=0.06,
        )
        rail_size = (rail_w, outer * 2, 0.36) if sx else (outer * 2, rail_w, 0.36)
        b.box(
            "Wooden rail",
            (sx * (half + 0.28 + rail_w / 2), sy * (half + 0.28 + rail_w / 2), 0.18),
            rail_size,
            rail_wood,
            bevel=0.04,
        )
        for t in np.linspace(-half * 0.75, half * 0.75, 7):
            loc = (
                (sx * (half + 0.28 + rail_w / 2), t, 0.365)
                if sx
                else (t, sy * (half + 0.28 + rail_w / 2), 0.365)
            )
            d = b.cyl(
                "Diamond sight",
                loc,
                0.07,
                0.01,
                b.mat("Mother of pearl", (240, 236, 228), 0.25),
                vertices=4,
            )
            d.rotation_euler.z = math.pi / 4
    for x in (-outer + 0.9, outer - 0.9):
        for y in (-outer + 0.9, outer - 0.9):
            b.lathe(
                "Turned table leg",
                [
                    (0, 0.5),
                    (0.3, 0.5),
                    (0.5, 0.42),
                    (2.0, 0.34),
                    (2.4, 0.42),
                    (3.6, 0.36),
                    (4.3, 0.46),
                    (4.3, 0.0),
                ],
                rail_wood,
                center=(x, y, -TABLE_H + 0.35),
            )
    b.box("Cue rack board", (-6.5, 10.3, 2.4), (4.4, 0.12, 5.2), rail_wood)
    for i, x in enumerate(np.linspace(-8.2, -4.8, 6)):
        b.lathe(
            "House cue",
            [(0, 0.06), (5.4, 0.035), (5.6, 0.03)],
            b.pbr("Wood048", (190, 150, 95), 1.2),
            center=(x, 10.1, -0.2),
        )
    b.box("Score board frame", (5.5, 10.3, 3.2), (5.0, 0.1, 3.0), rail_wood)
    b.box("Score board", (5.5, 10.24, 3.2), (4.6, 0.03, 2.6), b.mat("Slate", (34, 36, 38), 0.9))
    b.text(
        "Score chalk",
        "TABLE 4\nPRACTICE  DRILL\n5 CUSHIONS",
        (5.5, 10.21, 3.3),
        0.36,
        m["white"],
        plane="XZ",
    )
    b.cyl("Lamp bar", (0, 0, 7.6), 0.05, 7.0, brass, axis="X")
    for x in (-2.6, 0, 2.6):
        b.cyl("Lamp drop", (x, 0, 7.1), 0.02, 1.0, brass)
        b.lathe(
            "Lamp shade",
            [(0, 0.06), (0.05, 0.5), (0.7, 1.05), (0.75, 1.05), (0.75, 0.98), (0.62, 0.5)],
            b.mat("Green glass shade", (36, 92, 60), 0.3),
            center=(x, 0, 5.75),
        )
        b.sphere("Lamp bulb", (x, 0, 5.9), 0.16, b.mat("Warm bulb", (255, 226, 170), emission=60))
        b.area(f"Table key {x}", (x, 0, 5.4), 2600, 2.4, (x, 0, 0), (1, 0.95, 0.86))
    b.cyl("Bar stool seat", (9.6, 5.0, -1.3), 0.7, 0.16, b.pbr("Leather011", (70, 40, 30), 1.0))
    for ang in np.linspace(0, math.tau, 4, endpoint=False):
        b.cyl(
            "Stool leg",
            (9.6 + 0.5 * math.cos(ang), 5.0 + 0.5 * math.sin(ang), -3.2),
            0.05,
            3.7,
            m["black"],
        )
    b.box("Side table", (10.2, -3.0, -1.2), (2.6, 2.6, 0.12), rail_wood)
    for x in (-1.1, 1.1):
        for y in (-1.1, 1.1):
            b.box("Side table leg", (10.2 + x, -3.0 + y, -3.1), (0.12, 0.12, 3.7), rail_wood)
    rack = b.root("Ball rack", (10.2, -3.0, -1.14))
    for j, (dx, dy, col) in enumerate(
        [
            (0, 0.5, (238, 200, 30)),
            (-0.32, -0.05, (200, 30, 30)),
            (0.32, -0.05, (40, 80, 200)),
            (0, -0.6, (250, 245, 235)),
        ]
    ):
        b.sphere("Racked ball", (dx, dy, 0.28), 0.28, b.mat(f"Ball {col}", col, 0.3), rack)
    cue = b.lathe(
        "Cue on the floor rack",
        [(0, 0.06), (6.0, 0.035), (6.2, 0.03)],
        b.pbr("Wood048", (190, 150, 95), 1.2),
        center=(-outer - 1.6, -5.5, 0.4),
    )
    cue.rotation_euler = (0, 0.22, 0.35)
    b.box(
        "Cue chalk",
        (outer + 0.2, 3.0, 0.42),
        (0.22, 0.22, 0.18),
        b.mat("Chalk blue", (40, 90, 170), 0.9),
    )

    # The ball, its rolling and the chalk velocity arrow.
    r = P["ball"].get("radius_px", P["objects"][0]["size"][0] / 2) * S * 2.2
    root = b.root("Cue ball track")
    ball = b.sphere("Eight ball", (0, 0, 0), r, b.mat("Eight ball", (16, 16, 18), 0.32), root)
    ball.rotation_mode = "XYZ"
    b.cyl(
        "Number spot",
        (0, 0, r * 0.995),
        r * 0.42,
        r * 0.02,
        b.mat("Ball ivory", (244, 240, 228), 0.3),
        ball,
    )
    b.text("Number", "8", (0, 0, r * 1.01), r * 0.55, m["black"], ball)
    path = P["ball"]["path"]
    keyframe_path(root, path, P["frames"], z=r)
    rot = np.zeros(3)
    for f in range(P["frames"]):
        if f:
            p0, p1 = (
                np.array(px(path[min(f - 1, len(path) - 1)])),
                np.array(px(path[min(f, len(path) - 1)])),
            )
            d = p1 - p0
            dist = float(np.linalg.norm(d))
            if dist > 1e-6:
                axis = np.array([-d[1], d[0], 0]) / dist
                rot = rot + axis * (dist / r)
        ball.rotation_euler = tuple(rot)
        ball.keyframe_insert("rotation_euler", frame=f + 1)
    start, nxt = np.array(px(path[0])), np.array(px(path[min(3, len(path) - 1)]))
    d = nxt - start
    d = d / max(np.linalg.norm(d), 1e-6)
    chalk = b.mat("Orange chalk", (245, 128, 5), 0.95)
    tip = start + d * 1.6
    arrow = b.tube(
        "Chalk arrow shaft",
        [(start[0] + d[0] * 0.35, start[1] + d[1] * 0.35, 0.02), (tip[0], tip[1], 0.02)],
        0.035,
        chalk,
    )
    n = np.array([-d[1], d[0]])
    head = b.mesh(
        "Chalk arrow head",
        [
            (tip[0] + d[0] * 0.3, tip[1] + d[1] * 0.3, 0.02),
            (tip[0] + n[0] * 0.18, tip[1] + n[1] * 0.18, 0.02),
            (tip[0] - n[0] * 0.18, tip[1] - n[1] * 0.18, 0.02),
        ],
        [(0, 1, 2)],
        chalk,
    )
    for ob in (arrow, head):
        visible(ob, True, 1)
        visible(ob, False, 4)
    HEIGHTS["obj0"] = round(2 * r, 3)
    return b.camera((2.6, -13.2, 10.4), (0, 0.4, 0.5), 42), "billiard_hall_2k.hdr", 0.9


def scene_o22(P):
    """Container yard: a rail-mounted gantry moves the top container of each stack."""
    m = b.common_mats()
    objs = P["objects"]
    ground_px = max(o["path"][0][1] + o["bbox"][3] / 2 for o in objs)

    def side(p):
        return ((p[0] - CANVAS / 2) * S, (ground_px - p[1]) * S)

    asphalt = b.pbr("Asphalt014", (70, 70, 68), 1.6)
    concrete = b.pbr("Concrete034", (150, 150, 143), 1.2)
    yellow = b.mat("Safety yellow", (232, 180, 20), 0.5)
    steel = b.mat("Galvanised steel", (140, 148, 150), 0.4, 0.8)
    b.box("Yard asphalt", (0, 0, -0.1), (80, 80, 0.2), asphalt, bevel=0)
    b.box("Concrete apron", (0, 4.5, -0.09), (80, 9, 0.2), concrete, bevel=0)
    bays = sorted({round(o["path"][0][0] / 40) * 40 for o in objs})
    for bx in bays:
        wx = (bx - CANVAS / 2) * S
        for dx in (-0.62, 0.62):
            b.box("Bay line", (wx + dx, 0, 0.004), (0.06, 1.6, 0.006), m["white"], bevel=0)
        b.text("Bay number", f"{bays.index(bx) + 1}", (wx, -1.05, 0.004), 0.32, m["white"])
    # Gantry crane: two portal legs, a box girder, a trolley with a spreader.
    beam_z = 4.6
    for x in (-5.2, 5.2):
        for y in (-1.4, 1.4):
            b.box("Gantry leg", (x, y, beam_z / 2), (0.34, 0.34, beam_z), yellow, bevel=0.03)
        b.box("Gantry sill beam", (x, 0, 0.35), (0.42, 3.4, 0.3), yellow, bevel=0.02)
        for y in (-1.4, 1.4):
            b.cyl("Rail wheel", (x, y, 0.16), 0.16, 0.2, m["black"], axis="Y")
    for y in (-1.4, 1.4):
        b.cyl("Crane rail", (0, y, 0.03), 0.04, 24, steel, axis="X")
    b.box("Box girder", (0, 0, beam_z + 0.35), (12.2, 0.9, 0.7), yellow, bevel=0.04)
    b.text("Crane name", "RTG 07", (0, -0.46, beam_z + 0.35), 0.3, m["black"], plane="XZ")
    b.box(
        "Operator cab",
        (3.6, -0.9, beam_z - 0.4),
        (0.9, 0.9, 0.8),
        b.mat("Cab glazing", (60, 90, 110), 0.15, 0.2),
        bevel=0.03,
    )
    rng = random.Random(22)
    for i, cx in enumerate(np.arange(-14, 15, 1.2)):
        for k in range(rng.choice([1, 2, 3])):
            col = rng.choice(
                [(150, 40, 35), (35, 80, 140), (60, 120, 70), (170, 120, 40), (110, 110, 110)]
            )
            b.box(
                "Yard container",
                (cx, 8.0 + rng.uniform(-0.3, 0.3), 0.32 + k * 0.64),
                (1.15, 2.4, 0.62),
                tinted_pbr("CorrugatedSteel005", col, 3.0),
                bevel=0.015,
            )
    b.cyl("Lamp mast", (-9, 4, 4.0), 0.08, 8.0, steel)
    b.box("Lamp head", (-9, 4, 8.1), (0.8, 0.5, 0.2), m["black"])
    for x in (7.8, 9.0):
        b.torus("Old tyre", (x, -2.5, 0.22), 0.28, 0.1, m["black"], axis="Y")
    for x in np.linspace(-11, 11, 6):
        b.cyl("Bollard", (x, 3.2, 0.32), 0.08, 0.64, yellow)
    b.box(
        "Site cabin",
        (10.5, 5.5, 0.9),
        (3.2, 2.2, 1.8),
        b.mat("Cabin cladding", (210, 212, 205), 0.6),
        bevel=0.02,
    )
    b.box(
        "Cabin window",
        (10.5, 4.38, 1.05),
        (1.4, 0.03, 0.6),
        b.mat("Cabin window", (60, 80, 100), 0.15, 0.3),
    )
    b.box(
        "Cabin door", (11.6, 4.38, 0.8), (0.55, 0.03, 1.4), b.mat("Cabin door", (60, 100, 150), 0.5)
    )

    # Containers replaying the block tracks.
    roots = []
    for o in objs:
        w, h = o["bbox"][2] * S, o["bbox"][3] * S
        depth = w * 0.9
        root = b.root("Container " + o["id"])
        b.box(
            "Container body",
            (0, 0, 0),
            (w, depth, h),
            tinted_pbr("CorrugatedSteel005", o["rgb"], 3.0),
            root,
            bevel=0.012,
        )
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
        for sx in (-1, 1):
            b.box(
                "Door bar",
                (sx * 0.12, -depth / 2 - 0.01, 0),
                (0.02, 0.02, h * 0.85),
                steel,
                root,
                bevel=0,
            )
            b.box(
                "Door hinge",
                (sx * (w / 2 - 0.05), -depth / 2 - 0.01, 0),
                (0.03, 0.02, h * 0.7),
                steel,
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
            f"MSCU {2140 + 37 * int(o['id'])}",
            (0, -depth / 2 - 0.02, h * 0.3),
            h * 0.09,
            m["black"],
            root,
            plane="XZ",
        )
        HEIGHTS[o["id"]] = round(h, 3)
        for f in range(P["frames"]):
            p = o["path"][min(f, len(o["path"]) - 1)]
            x, z = side(p)
            root.location = (x, 0, z)
            root.keyframe_insert("location", frame=f + 1)
        roots.append((o, root))
    spreader = b.root("Spreader")
    b.box(
        "Spreader beam",
        (0, 0, 0.08),
        (roots[0][0]["bbox"][2] * S * 0.98, 0.3, 0.14),
        yellow,
        spreader,
        bevel=0.02,
    )
    for sx in (-1, 1):
        b.box(
            "Twist lock",
            (sx * roots[0][0]["bbox"][2] * S * 0.44, 0, 0.0),
            (0.06, 0.06, 0.05),
            m["black"],
            spreader,
            bevel=0,
        )
    trolley = b.box("Trolley", (0, 0, beam_z + 0.9), (1.1, 1.1, 0.4), m["black"], bevel=0.02)
    cables = [b.cyl("Hoist cable", (0, 0, 0), 0.012, 1, steel, vertices=8) for _ in range(2)]
    last_x = 0.0
    for f in range(P["frames"]):
        mover = None
        for o, root in roots:
            pth = o["path"]
            p0, p1 = pth[max(f - 1, 0)], pth[min(f + 1, len(pth) - 1)]
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 0.8:
                mover = (o, root)
                break
        if mover:
            o, root = mover
            x, z = side(o["path"][min(f, len(o["path"]) - 1)])
            top = z + o["bbox"][3] * S / 2
            last_x = x
        else:
            x, top = last_x, beam_z - 0.5
        spreader.location = (x, 0, top)
        spreader.keyframe_insert("location", frame=f + 1)
        trolley.location = (x, 0, beam_z + 0.9)
        trolley.keyframe_insert("location", frame=f + 1)
        for k, c in enumerate(cables):
            cx = x + (-0.35 if k == 0 else 0.35)
            length = beam_z + 0.7 - (top + 0.15)
            c.location = (cx, 0, top + 0.15 + length / 2)
            c.scale = (1, 1, max(length, 0.01))
            c.keyframe_insert("location", frame=f + 1)
            c.keyframe_insert("scale", frame=f + 1)
    return b.camera((-4.2, -14.5, 3.4), (0.2, 0.3, 1.5), 42), "docklands_01_2k.hdr", 2.2


def scene_g206(P):
    m = b.common_mats()
    planks = b.pbr("Planks012", (128, 96, 62), 0.8)
    bench_top = b.pbr("Wood062", (150, 108, 62), 0.6)
    wall = a.surface("Workshop wall", (196, 190, 176), 0.9, 40, 0.06)
    peg = b.mat("Pegboard", (214, 196, 160), 0.7)
    shingle = b.pbr("Wood048", (92, 60, 34), 1.4)
    steel = b.mat("Tool steel", (150, 155, 158), 0.35, 0.85)
    depth = 1.6

    room(
        planks,
        wall,
        wall_y=6.0,
        side_x=-12.0,
        height=26.0,
        skirting=b.mat("Skirting", (90, 70, 50), 0.6),
    )
    table((16.0, 7.0), bench_top, b.pbr("Wood062", (110, 76, 42), 0.6), 0.4)
    b.box("Bench vise body", (-7.2, -2.6, 0.35), (1.0, 0.7, 0.7), steel, bevel=0.03)
    b.cyl("Vise handle", (-7.2, -3.1, 0.35), 0.04, 1.2, steel, axis="X")
    # Pegboard with hanging tools, a shelf of paint tins, a window.
    b.box("Pegboard panel", (0, 5.82, 4.0), (14, 0.06, 5.0), peg, bevel=0)
    for x in np.linspace(-6.6, 6.6, 34):
        for z in np.linspace(1.8, 6.2, 12):
            b.cyl("Peg hole", (x, 5.78, z), 0.03, 0.02, m["black"], axis="Y", vertices=8)
    b.cyl("Hammer handle", (-4.4, 5.7, 4.3), 0.06, 1.7, bench_top)
    b.box("Hammer head", (-4.4, 5.7, 5.25), (0.7, 0.25, 0.28), steel, bevel=0.03)
    b.box("Hand saw blade", (-1.8, 5.7, 4.4), (2.4, 0.02, 0.5), steel, bevel=0)
    b.box("Saw handle", (-0.4, 5.7, 4.4), (0.5, 0.12, 0.7), bench_top, bevel=0.05)
    for x in (1.6, 2.4):
        b.box("F clamp bar", (x, 5.7, 4.4), (0.08, 0.1, 1.9), steel, bevel=0)
        b.box("F clamp jaw", (x + 0.25, 5.7, 3.55), (0.6, 0.1, 0.1), steel, bevel=0)
    b.box(
        "Spirit level",
        (4.8, 5.7, 4.8),
        (2.6, 0.12, 0.3),
        b.mat("Level yellow", (230, 190, 40), 0.5),
        bevel=0.02,
    )
    b.box("Wall shelf", (0, 5.4, 6.6), (14, 0.9, 0.08), bench_top)
    for i, col in enumerate(
        [(200, 60, 50), (60, 110, 190), (240, 230, 200), (70, 140, 80), (240, 170, 60)]
    ):
        b.cyl("Paint tin", (-5.0 + i * 2.4, 5.4, 7.05), 0.38, 0.82, steel)
        b.cyl(
            "Tin label",
            (-5.0 + i * 2.4, 5.4, 7.05),
            0.385,
            0.5,
            b.mat(f"Tin label {col}", col, 0.6),
        )
    b.box("Window frame", (-9.8, 5.9, 4.6), (3.4, 0.16, 3.0), m["white"])
    b.box(
        "Window pane",
        (-9.8, 5.92, 4.6),
        (3.0, 0.02, 2.6),
        b.mat("Daylight pane", (240, 245, 255), 0.1, emission=2.5),
    )
    # Bench dressing: cordless drill, shavings, sawdust, pencil, rule.
    b.box(
        "Drill body",
        (6.4, 1.2, 0.34),
        (1.1, 0.35, 0.5),
        b.mat("Drill housing", (40, 120, 60), 0.5),
        bevel=0.06,
    )
    b.box("Drill grip", (6.7, 1.2, 0.0), (0.35, 0.3, 0.6), m["black"], bevel=0.05)
    b.cyl("Drill chuck", (5.7, 1.2, 0.44), 0.14, 0.35, steel, axis="X")
    rng = random.Random(206)
    for _ in range(26):
        x, y = rng.uniform(-7, 7), rng.uniform(-3.0, 3.0)
        if abs(y) < 1.0 and abs(x) < 5.5:
            continue
        ob = b.torus(
            "Wood shaving",
            (x, y, 0.05),
            0.12,
            0.03,
            b.mat("Shaving", (214, 178, 122), 0.8),
            axis="Y",
        )
        ob.rotation_euler.z = rng.uniform(0, 3.1)
    for _ in range(60):
        b.box(
            "Sawdust",
            (rng.uniform(-7.5, 7.5), rng.uniform(1.4, 3.2), 0.01),
            (0.05, 0.03, 0.01),
            b.mat("Sawdust", (214, 178, 122), 0.9),
            bevel=0,
        )
    b.cyl(
        "Carpenter pencil",
        (-3.5, 2.6, 0.06),
        0.06,
        1.4,
        b.mat("Pencil", (220, 70, 40), 0.6),
        axis="X",
    )
    b.box("Steel rule", (2.5, 2.7, 0.02), (3.0, 0.3, 0.02), steel, bevel=0)

    # Birdhouses: front profile = source polygon, on a post to the bench.
    zs_all = [[-(pt[1] - CANVAS / 2) * S for pt in o["polygon"]] for o in P["objects"]]
    z_min = min(min(z) for z in zs_all)
    z_shift = 1.3 - z_min  # lowest house bottom sits 1.3 above the bench

    def front(p):
        return ((p[0] - CANVAS / 2) * S, -(p[1] - CANVAS / 2) * S + z_shift)

    for o in P["objects"]:
        pts = [front(pt) for pt in o["polygon"]]
        cx = sum(x for x, _ in pts) / len(pts)
        cz = sum(z for _, z in pts) / len(pts)
        zb = min(z for _, z in pts)
        paint = b.mat(f"House paint {o['rgb']}", o["rgb"], 0.65, noise=0.25)
        root = b.root("Birdhouse " + o["id"])
        house = prism("Birdhouse body", pts, 0.0, depth, paint, root, plane="XZ")
        a.bevel(house, 0.02, 2)
        for j in range(len(pts)):
            (x0, z0), (x1, z1) = pts[j], pts[(j + 1) % len(pts)]
            mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
            if mz <= cz + 0.05:
                continue
            length = math.hypot(x1 - x0, z1 - z0) + 0.25
            slab = b.box(
                "Roof slab",
                (mx, depth / 2, mz + 0.05),
                (length, depth + 0.3, 0.09),
                shingle,
                root,
                bevel=0.01,
            )
            slab.rotation_euler.y = -math.atan2(z1 - z0, x1 - x0)
        hole_z = zb + (cz - zb) * 0.9
        b.cyl("Entrance hole", (cx, 0.0, hole_z), 0.17, 0.08, m["black"], root, axis="Y")
        b.cyl("Perch dowel", (cx, -0.15, hole_z - 0.32), 0.035, 0.36, bench_top, root, axis="Y")
        b.cyl("Mounting post", (cx, depth / 2, zb / 2), 0.09, zb, bench_top, root)
        b.box(
            "Post base plate", (cx, depth / 2, 0.03), (0.6, 0.6, 0.06), bench_top, root, bevel=0.01
        )
        HEIGHTS[o["id"]] = round(max(z for _, z in pts) - zb, 3)
    # The expanding red laser ring, in the plane of the fronts.
    laser = b.mat("Laser red", (255, 30, 20), 0.4, emission=6)
    for mk in P["markers"]:
        ring = b.torus("Laser ring", (0, -0.35, 0), 1.0, 0.03, laser, axis="Y")
        for f in range(P["frames"]):
            k = mk["path"][min(f, len(mk["path"]) - 1)]
            x, z = front(k["center"])
            radius = max(k["size"][0], k["size"][1]) / 2 * S
            ring.location = (x, -0.35, z)
            ring.scale = (max(radius, 0.01),) * 3
            ring.keyframe_insert("location", frame=f + 1)
            ring.keyframe_insert("scale", frame=f + 1)
            visible(ring, k["alpha"] > 0.02, f + 1)
    b.area("Bench bounce", (0, -9.0, 4.0), 900, 7, (0, 0, 0.6))
    b.box("Laser head", (0, 0.0, 9.6), (0.5, 0.5, 0.3), m["black"], bevel=0.03)
    b.cyl("Laser stalk", (0, 0.0, 10.2), 0.04, 1.0, steel)
    return b.camera((1.4, -18.5, 6.8), (0, 0.5, 2.9), 45), "art_studio_2k.hdr", 0.6


def scene_g158(P):
    m = b.common_mats()
    concrete = b.pbr("Concrete033", (140, 138, 130), 1.0)
    bench_top = a.surface("Pale inspection bench", (222, 218, 206), 0.7, 60, 0.05)
    wall = a.surface("Workshop wall grey", (172, 176, 172), 0.9, 40, 0.06)
    iron = b.mat("Cast iron", (48, 50, 52), 0.5, 0.7, noise=0.3)
    steel = b.mat("Plumbing steel", (150, 155, 158), 0.35, 0.85)
    copper = b.mat("Copper pipe", (184, 115, 51), 0.3, 0.9)
    red = b.mat("Marker red", (225, 30, 30), 0.5, emission=1.2)

    room(
        concrete,
        wall,
        wall_y=9.0,
        side_x=-12.5,
        skirting=b.mat("Rubber skirting", (40, 40, 42), 0.8),
    )
    table((15.0, 12.0), bench_top, b.mat("Bench frame", (60, 64, 70), 0.5, 0.6), 0.3)
    # Wall: pipe rack, fittings shelf with bins, wrench board, hose reel.
    for z, mat in ((2.2, steel), (2.9, copper), (3.6, steel)):
        b.cyl("Racked pipe", (-3.0, 8.5, z), 0.12, 12.0, mat, axis="X")
    for x in (-8.0, -3.0, 2.0):
        for z in (2.2, 2.9, 3.6):
            b.box("Pipe bracket", (x, 8.75, z), (0.3, 0.4, 0.08), m["black"])
    b.box("Fittings shelf", (3.0, 8.4, 5.0), (10, 1.0, 0.08), steel)
    for i, col in enumerate([(200, 60, 40), (40, 90, 170), (230, 200, 40), (60, 140, 80)]):
        b.box(
            "Parts bin",
            (-1.0 + i * 2.5, 8.4, 5.4),
            (2.0, 0.9, 0.7),
            b.mat(f"Bin {col}", col, 0.55),
            bevel=0.04,
        )
        b.text(
            "Bin label",
            ["ELBOWS", "TEES", "CAPS", "COLLARS"][i],
            (-1.0 + i * 2.5, 7.93, 5.45),
            0.2,
            m["white"],
            plane="XZ",
        )
    b.box("Wrench board", (-8.0, 8.8, 5.6), (4.0, 0.1, 3.0), b.pbr("Wood062", (120, 88, 52), 0.8))
    for i, L in enumerate((2.4, 2.0, 1.6)):
        b.cyl(
            "Hung wrench",
            (-9.2 + i * 1.2, 8.7, 5.6),
            0.06,
            L,
            b.mat("Wrench red", (190, 40, 30), 0.5),
        )
        b.box(
            "Wrench jaw",
            (-9.2 + i * 1.2, 8.7, 5.6 + L / 2 + 0.15),
            (0.45, 0.14, 0.32),
            steel,
            bevel=0.02,
        )
    b.torus(
        "Hose reel", (7.5, 8.6, 5.5), 0.9, 0.35, b.mat("Hose green", (40, 110, 60), 0.6), axis="Y"
    )
    # Bench dressing outside the inspection area.
    b.box(
        "Pipe wrench handle",
        (-6.8, 4.9, 0.12),
        (3.0, 0.32, 0.24),
        b.mat("Wrench red", (190, 40, 30), 0.5),
        bevel=0.04,
    )
    b.box("Pipe wrench head", (-5.0, 4.9, 0.2), (0.7, 0.5, 0.4), steel, bevel=0.03)
    b.torus("PTFE tape", (5.6, 5.2, 0.08), 0.32, 0.08, m["white"])
    b.cyl("Copper pipe offcut", (1.2, 5.6, 0.16), 0.16, 3.0, copper, axis="X")
    b.cyl("Copper pipe offcut", (-1.6, 6.1, 0.16), 0.16, 1.8, copper, axis="X")
    b.box(
        "Clipboard",
        (6.3, -4.8, 0.03),
        (1.6, 2.1, 0.05),
        b.mat("Clipboard brown", (150, 110, 70), 0.7),
        bevel=0.01,
    )
    b.box("Inspection sheet", (6.3, -4.8, 0.06), (1.45, 1.95, 0.01), m["white"], bevel=0)
    b.text("Sheet heading", "INSPECTION\n-----\n-----\n-----", (6.3, -4.4, 0.07), 0.16, m["black"])
    b.cyl("Marker pen body", (-6.4, -5.0, 0.1), 0.1, 1.5, red, axis="X")
    b.cyl("Marker cap", (-5.55, -5.0, 0.1), 0.11, 0.35, m["black"], axis="X")

    # Fittings on the recovered footprints.
    for i, o in enumerate(P["objects"]):
        d = o["bbox"][2] * S
        x, y = px(o["center"])
        root = b.root(f"Fitting {i}", (x, y, 0))
        if o["hollow"]:
            annulus("Threaded collar", d * 0.30, d * 0.5, 0.0, d * 0.40, iron, root)
            for zz in np.linspace(d * 0.05, d * 0.35, 5):
                b.torus("Thread ridge", (0, 0, zz), d * 0.505, d * 0.012, iron, root)
            annulus("Bore chamfer", d * 0.30, d * 0.36, d * 0.40, d * 0.42, steel, root)
        else:
            b.lathe(
                "Solid end cap",
                [(0.0, d * 0.5), (d * 0.30, d * 0.5), (d * 0.36, d * 0.46), (d * 0.36, d * 0.0)],
                iron,
                root,
            )
            b.cyl("Hex flats", (0, 0, d * 0.20), d * 0.5, d * 0.16, iron, root, vertices=6)
            b.cyl("Cap crown", (0, 0, d * 0.385), d * 0.30, d * 0.03, steel, root)
        HEIGHTS[str(i)] = round(d * 0.42, 3)
    # Red marker rings appear when the source annotation reaches each hollow fitting.
    centers = [np.array(px(o["center"])) for o in P["objects"]]
    first = {}
    for f, polylines in enumerate(P["annotation"]):
        for pl in polylines:
            c = np.mean([px(pt) for pt in pl], axis=0)
            k = int(np.argmin([np.linalg.norm(c - cc) for cc in centers]))
            first.setdefault(k, f)
    for k, f0 in first.items():
        d = P["objects"][k]["bbox"][2] * S
        ring = ring_marker("Marker ring", centers[k], d * 0.62, red, 0.02)
        for f in range(P["frames"]):
            on = f >= f0
            grow = min(1.0, 0.55 + 0.15 * (f - f0)) if on else 0.01
            ring.scale = (grow, grow, 1)
            ring.keyframe_insert("scale", frame=f + 1)
            visible(ring, on, f + 1)
    return b.camera((2.2, -15.0, 12.0), (0, 1.0, 0.8), 40), "storeroom_2k.hdr", 0.55


SCENES = {
    "G-3": scene_g3,
    "O-15": scene_o15,
    "O-22": scene_o22,
    "G-206": scene_g206,
    "G-158": scene_g158,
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
    scene.render.resolution_x = args.size
    scene.render.resolution_y = args.size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 6
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.fps = round(P["fps"])
    scene.frame_start = 1
    scene.frame_end = P["frames"]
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--assets", type=Path, default=ROOT / "assets/theme-real-v3")
    ap.add_argument("--inputs", type=Path, default=INPUTS)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--device", default="metal", choices=["metal", "gpu", "cpu"])
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    b.ASSETS = args.assets
    random.seed(20260921)
    P = json.loads((args.inputs / args.family / args.sample / "input.json").read_text())
    scene, devices = configure(args, P)
    started = time.time()
    camera, hdri, power = SCENES[args.family](P)
    camera.data.sensor_width = 36
    b.studio(hdri, power)
    if args.family == "O-22":
        sun((-6, -9, 14), 3.5)
    for ob in scene.objects:
        if ob.animation_data and ob.animation_data.action:
            for fc in ob.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT" if fc.data_path.startswith("hide_") else "LINEAR"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frames").mkdir(exist_ok=True)
    report = {
        "schema": "scenes/v1",
        "family": args.family,
        "sample": args.sample,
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
        "camera": {
            "matrix_world": [list(r) for r in camera.matrix_world],
            "lens_mm": camera.data.lens,
            "sensor_width_mm": camera.data.sensor_width,
            "elevation_deg": round(
                math.degrees(
                    math.atan2(camera.location.z, math.hypot(camera.location.x, camera.location.y))
                ),
                1,
            ),
        },
        "object_heights": dict(HEIGHTS),
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "status": "started",
    }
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
        print(f"RENDER_FRAME {args.family} {args.sample} {f}/{P['frames']}", flush=True)
    report.update(
        status="probe" if args.probe else "frames_complete",
        elapsed_s=round(time.time() - started, 1),
        identical_pose_frames_reused=reused,
    )
    (args.out / "render.json").write_text(json.dumps(report, indent=2))
    print(f"RENDER_COMPLETE {args.family} {args.sample} {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
