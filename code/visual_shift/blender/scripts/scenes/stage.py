"""Staging kit: real environments and real objects for the VBVR natural re-staging."""

from __future__ import annotations

import math
import random

import bpy
import numpy as np
import render_designs as b
import v2_assets as a


def mats() -> dict:
    """The shared palette."""
    m = b.common_mats()
    m.update(
        steel=b.mat("Satin steel", (150, 156, 158), 0.35, 0.8),
        iron=b.mat("Cast iron", (48, 50, 52), 0.5, 0.7, noise=0.3),
        alu=b.mat("Brushed aluminium", (188, 192, 196), 0.3, 0.9),
        copper=b.mat("Copper", (184, 115, 51), 0.3, 0.9),
        maple=b.pbr("Wood048", (196, 152, 96), 0.7),
        walnut=b.pbr("Wood062", (96, 62, 34), 0.6),
        ply=b.pbr("Planks012", (170, 132, 84), 0.8),
        concrete=b.pbr("Concrete033", (140, 138, 130), 1.0),
        pale_concrete=b.pbr("Concrete034", (150, 150, 143), 1.2),
        asphalt=b.pbr("Asphalt014", (70, 70, 68), 1.6),
        tile=b.pbr("Tiles074", (170, 160, 145), 0.9),
        rubbermat=b.pbr("Rubber004", (48, 56, 58), 1.5),
        kraft=b.mat("Kraft board", (168, 128, 82), 0.85, noise=0.3),
        card=b.mat("Grey board", (176, 172, 162), 0.85, noise=0.25),
        paperwhite=b.mat("Paper", (236, 232, 222), 0.9),
        felt=a.surface("Felt", (60, 78, 92), 0.95, 200, 0.05),
        leather=b.pbr("Leather011", (86, 54, 38), 1.0),
        glassy=b.mat("Glass", (200, 220, 225), 0.12, transmission=0.85),
        chrome=b.mat("Chrome", (220, 224, 228), 0.12, 1.0),
        black_ptd=b.mat("Black powder coat", (36, 38, 40), 0.55),
        cream_ptd=b.mat("Cream enamel", (226, 220, 204), 0.45),
        bulb=b.mat("Warm bulb", (255, 226, 170), emission=45),
        laser=b.mat("Marker red", (235, 34, 26), 0.45, emission=5),
    )
    return m


def tint(name: str, rgb, rough: float = 0.55, noise: float = 0.0, metal: float = 0.0):
    """A matte material in the element's recovered colour (answer colour is never invented)."""
    return b.mat(
        f"{name} {tuple(int(v) for v in rgb)}",
        tuple(int(v) for v in rgb),
        rough,
        metal,
        noise=noise,
    )


TABLE_H = 5.0


def room(
    m,
    floor="tile",
    wall=(214, 208, 194),
    wall_y=9.5,
    side_x=-12.5,
    height=22.0,
    skirting=True,
    floor_z=-TABLE_H,
):
    """Floor, a back wall and one side wall — a place with edges, not an infinite plane."""
    plaster = a.surface(f"Wall plaster {wall}", wall, 0.92, 32, 0.06)
    b.box("Room floor", (0, 0, floor_z - 0.1), (70, 70, 0.2), m[floor], bevel=0)
    b.box(
        "Room back wall",
        (0, wall_y + 0.15, floor_z + height / 2),
        (70, 0.3, height),
        plaster,
        bevel=0,
    )
    if side_x is not None:
        b.box(
            "Room side wall", (side_x, 0, floor_z + height / 2), (0.3, 70, height), plaster, bevel=0
        )
    if skirting:
        b.box(
            "Skirting", (0, wall_y - 0.02, floor_z + 0.22), (70, 0.08, 0.44), m["walnut"], bevel=0
        )
    return plaster


def bench(m, size=(15.0, 12.0), top="maple", frame="walnut", thickness=0.34, apron=True):
    """A work surface with legs that reach the floor, so the scene has furniture in it."""
    w, d = size
    b.box("Bench top", (0, 0, -thickness / 2), (w, d, thickness), m[top], bevel=0.03)
    for x in (-w / 2 + 0.5, w / 2 - 0.5):
        for y in (-d / 2 + 0.5, d / 2 - 0.5):
            b.box(
                "Bench leg",
                (x, y, -thickness - (TABLE_H - thickness) / 2),
                (0.42, 0.42, TABLE_H - thickness),
                m[frame],
                bevel=0.02,
            )
    if apron:
        for y in (-d / 2 + 0.3, d / 2 - 0.3):
            b.box(
                "Bench apron", (0, y, -thickness - 0.4), (w - 1.0, 0.13, 0.8), m[frame], bevel=0.01
            )
        for x in (-w / 2 + 0.3, w / 2 - 0.3):
            b.box(
                "Bench apron", (x, 0, -thickness - 0.4), (0.13, d - 1.0, 0.8), m[frame], bevel=0.01
            )


def lawn(m):
    """A mown lawn: the grass IS the work surface, so it carries the wear and the mow."""
    b.box(
        "Lawn",
        (0, 0, -0.12),
        (90, 90, 0.24),
        b.mat("Turf", (74, 118, 52), 0.92, noise=0.85),
        bevel=0,
    )
    for i, y in enumerate(np.linspace(-14, 14, 15)):
        shade = (68, 112, 48) if i % 2 else (82, 128, 58)
        b.box(
            "Mow stripe",
            # 2 mm proud of the lawn slab: coplanar tops render black in Cycles.
            (0, y, -0.108),
            (60, 1.9, 0.22),
            b.mat(f"Mow {i % 2}", shade, 0.93, noise=0.8),
            bevel=0,
        )


def ground(m, surface="asphalt", apron="pale_concrete"):
    """An outdoor yard: the ground IS the work surface, so it needs wear and markings."""
    b.box("Yard ground", (0, 0, -0.12), (90, 90, 0.24), m[surface], bevel=0)
    if apron:
        b.box("Concrete apron", (0, 7.5, -0.11), (90, 11, 0.24), m[apron], bevel=0)


def lamp(m, loc, energy=2400, size=3.0, target=(0, 0, 0), color=(1, 0.96, 0.9)):
    b.area("Key light", loc, energy, size, target, color)


def pendants(m, xs, y=2.0, z=7.2, shade=(48, 90, 82)):
    for x in xs:
        b.cyl("Pendant cord", (x, y, z + 2.0), 0.02, 4.0, m["black"])
        b.lathe(
            "Pendant shade",
            [(0, 0.05), (0.02, 0.5), (0.55, 0.95), (0.6, 0.95), (0.6, 0.9), (0.5, 0.5)],
            b.mat(f"Shade {shade}", shade, 0.35),
            center=(x, y, z - 0.9),
        )
        b.sphere("Pendant bulb", (x, y, z - 0.95), 0.15, m["bulb"])
        b.area("Pendant key", (x, y, z - 1.4), 1500, 1.6, (x, y, 0), (1, 0.94, 0.86))


def shelf_unit(m, x, y, z0=-3.6, levels=4, w=3.2, d=1.3, rise=1.8, fill=None):
    for k in range(levels):
        z = z0 + k * rise
        b.box("Shelf", (x, y, z), (w, d, 0.07), m["steel"])
        if fill:
            fill(x, y, z + 0.1, k)
    for xx in (x - w / 2 + 0.1, x + w / 2 - 0.1):
        b.box(
            "Shelf upright",
            (xx, y, z0 + levels * rise / 2 - 0.9),
            (0.09, d, levels * rise),
            m["steel"],
        )


def pegboard(m, x=0.0, y=None, z=4.0, w=14.0, h=5.0, wall_y=9.5):
    y = wall_y - 0.12 if y is None else y
    board = b.mat("Pegboard", (214, 196, 160), 0.7)
    b.box("Pegboard panel", (x, y, z), (w, 0.06, h), board, bevel=0)
    for px in np.linspace(x - w / 2 + 0.6, x + w / 2 - 0.6, int(w * 2.4)):
        for pz in np.linspace(z - h / 2 + 0.5, z + h / 2 - 0.5, int(h * 2.4)):
            b.cyl("Peg hole", (px, y - 0.04, pz), 0.028, 0.02, m["black"], axis="Y", vertices=6)
    return y


def wall_board(m, x, z, w, h, wall_y, label=None, lines=None):
    b.box("Board frame", (x, wall_y - 0.1, z), (w, 0.08, h), m["walnut"])
    b.box(
        "Board slate",
        (x, wall_y - 0.16, z),
        (w - 0.4, 0.03, h - 0.4),
        b.mat("Slate", (32, 36, 38), 0.9),
    )
    if label:
        b.text(
            "Board text",
            label if not lines else label + "\n" + "\n".join(lines),
            (x, wall_y - 0.2, z + h * 0.1),
            min(0.34, h * 0.12),
            m["white"],
            plane="XZ",
        )


def window(m, x, z, w, h, wall_y):
    b.box("Window frame", (x, wall_y - 0.1, z), (w, 0.16, h), m["cream_ptd"])
    b.box(
        "Window pane",
        (x, wall_y - 0.08, z),
        (w - 0.5, 0.02, h - 0.5),
        b.mat("Daylight pane", (238, 244, 255), 0.1, emission=2.6),
    )
    b.area("Window light", (x, wall_y - 2.5, z), 2600, 4.0, (0, 0, 0), (0.95, 0.97, 1))


def scatter(m, key, n, xr, yr, z, size, seed=1, scale=(1, 1, 0.3), keep_clear=None):
    """Debris and wear outside the task area; `keep_clear` is the play rectangle to avoid."""
    rng = random.Random(seed)
    for _ in range(n):
        x, y = rng.uniform(*xr), rng.uniform(*yr)
        if keep_clear and abs(x) < keep_clear[0] and abs(y) < keep_clear[1]:
            continue
        b.sphere("Debris", (x, y, z), size * rng.uniform(0.6, 1.3), m[key], scale=scale)


def props_bakery(m, wall_y, dough=True, pendant_y=2.0):
    for i, x in enumerate((-8.0, -4.2)):
        shelf_unit(
            m,
            x,
            wall_y - 0.9,
            levels=4,
            fill=lambda sx, sy, sz, k: [
                b.sphere(
                    "Shelved boule",
                    (sx - 1.0 + j * 1.0, sy, sz + 0.34),
                    0.42,
                    b.mat("Crust", (172, 104, 40), 0.75, noise=0.5),
                    scale=(1, 0.85, 0.7),
                )
                for j in range(3)
            ],
        )
    b.box("Deck oven", (5.0, wall_y - 1.1, -2.4), (6.2, 2.2, 5.2), m["black_ptd"])
    for z in (-3.7, -2.1, -0.5):
        b.box("Oven door", (5.0, wall_y - 2.22, z), (5.4, 0.12, 1.25), m["steel"], bevel=0.02)
        b.box(
            "Oven window",
            (5.0, wall_y - 2.3, z + 0.1),
            (2.4, 0.03, 0.55),
            b.mat("Oven glass", (40, 30, 20), 0.15),
        )
        b.cyl("Oven handle", (5.0, wall_y - 2.38, z - 0.42), 0.05, 4.8, m["steel"], axis="X")
    wall_board(
        m,
        0.4,
        3.8,
        4.8,
        3.0,
        wall_y,
        "TODAY'S ORDERS",
        ["sourdough  x6", "sandwich  x4", "focaccia  x2"],
    )
    pendants(m, (-3.6, 2.6), y=pendant_y)
    for x in np.linspace(-6.6, -3.4, 9):
        b.cyl("Cooling rack wire", (x, 5.6, 0.12), 0.018, 2.2, m["steel"], axis="Y")
    b.box("Delivery carton", (5.6, 5.4, 0.55), (2.4, 1.7, 1.1), m["kraft"], bevel=0.02)
    b.cyl("Rolling pin", (0.9, 6.0, 0.22), 0.22, 2.6, m["maple"], axis="X")
    if dough:
        scatter(m, "paperwhite", 16, (-7, 7), (4.4, 6.2), 0.01, 0.3, seed=3)


def props_bakery_sequence(m, wall_y):
    props_bakery(m, wall_y, dough=False, pendant_y=wall_y - 2.5)


def props_workshop(m, wall_y):
    pegboard(m, 0, None, 4.2, 14, 5.0, wall_y)
    b.cyl("Hammer handle", (-4.4, wall_y - 0.3, 4.3), 0.06, 1.7, m["maple"])
    b.box("Hammer head", (-4.4, wall_y - 0.3, 5.25), (0.7, 0.25, 0.28), m["steel"], bevel=0.03)
    b.box("Saw blade", (-1.7, wall_y - 0.3, 4.4), (2.4, 0.02, 0.5), m["steel"], bevel=0)
    b.box("Saw handle", (-0.3, wall_y - 0.3, 4.4), (0.5, 0.12, 0.7), m["maple"], bevel=0.05)
    for x in (1.7, 2.5):
        b.box("Clamp bar", (x, wall_y - 0.3, 4.4), (0.08, 0.1, 1.9), m["steel"], bevel=0)
    b.box(
        "Spirit level",
        (4.9, wall_y - 0.3, 4.9),
        (2.6, 0.12, 0.3),
        b.mat("Level yellow", (230, 190, 40), 0.5),
        bevel=0.02,
    )
    b.box("Wall shelf", (0, wall_y - 0.6, 6.7), (14, 0.9, 0.08), m["maple"])
    for i, col in enumerate(
        [(200, 60, 50), (60, 110, 190), (238, 230, 200), (70, 140, 80), (240, 170, 60)]
    ):
        b.cyl("Paint tin", (-5.0 + i * 2.4, wall_y - 0.6, 7.15), 0.38, 0.82, m["steel"])
        b.cyl(
            "Tin label",
            (-5.0 + i * 2.4, wall_y - 0.6, 7.15),
            0.385,
            0.5,
            tint("Tin label", col, 0.6),
        )
    window(m, -9.6, 4.6, 3.4, 3.0, wall_y)
    b.box("Vise body", (-7.0, -3.0, 0.35), (1.0, 0.7, 0.7), m["steel"], bevel=0.03)
    b.cyl("Vise handle", (-7.0, -3.5, 0.35), 0.04, 1.2, m["steel"], axis="X")
    scatter(m, "maple", 22, (-7.5, 7.5), (3.6, 5.6), 0.04, 0.1, seed=7)


def props_plumbing(m, wall_y):
    for z, key in ((2.4, "steel"), (3.1, "copper"), (3.8, "steel")):
        b.cyl("Racked pipe", (-2.5, wall_y - 0.8, z), 0.12, 12.0, m[key], axis="X")
    for x in (-8.0, -2.5, 3.0):
        for z in (2.4, 3.1, 3.8):
            b.box("Pipe bracket", (x, wall_y - 0.6, z), (0.3, 0.4, 0.08), m["black"])
    b.box("Fittings shelf", (3.0, wall_y - 1.1, 5.2), (10, 1.0, 0.08), m["steel"])
    for i, (col, lab) in enumerate(
        [
            ((200, 60, 40), "ELBOWS"),
            ((40, 90, 170), "TEES"),
            ((230, 200, 40), "CAPS"),
            ((60, 140, 80), "COLLARS"),
        ]
    ):
        b.box(
            "Parts bin",
            (-1.0 + i * 2.5, wall_y - 1.1, 5.6),
            (2.0, 0.9, 0.7),
            tint("Bin", col),
            bevel=0.04,
        )
        b.text("Bin label", lab, (-1.0 + i * 2.5, wall_y - 1.58, 5.65), 0.2, m["white"], plane="XZ")
    b.box("Wrench board", (-8.0, wall_y - 0.5, 5.8), (4.0, 0.1, 3.0), m["walnut"])
    for i, L in enumerate((2.4, 2.0, 1.6)):
        b.cyl(
            "Hung wrench",
            (-9.2 + i * 1.2, wall_y - 0.6, 5.8),
            0.06,
            L,
            tint("Wrench", (190, 40, 30), 0.5),
        )
    b.torus(
        "Hose reel", (7.5, wall_y - 0.7, 5.6), 0.9, 0.35, tint("Hose", (40, 110, 60), 0.6), axis="Y"
    )
    b.box(
        "Pipe wrench",
        (-6.8, 5.0, 0.14),
        (3.0, 0.32, 0.28),
        tint("Wrench", (190, 40, 30), 0.5),
        bevel=0.04,
    )
    b.torus("PTFE tape", (5.6, 5.3, 0.08), 0.32, 0.08, m["white"])


def props_yard(m, wall_y):
    yellow = b.mat("Safety yellow", (232, 180, 20), 0.5)
    rng = random.Random(22)
    for cx in np.arange(-15, 16, 1.25):
        for k in range(rng.choice([1, 2, 3])):
            col = rng.choice(
                [(150, 40, 35), (35, 80, 140), (60, 120, 70), (170, 120, 40), (110, 110, 110)]
            )
            b.box(
                "Yard container",
                (cx, 9.0 + rng.uniform(-0.4, 0.4), 0.32 + k * 0.64),
                (1.15, 2.4, 0.62),
                tint("Container", col, 0.6, noise=0.2),
                bevel=0.015,
            )
    b.cyl("Lamp mast", (-9.5, 5.0, 4.0), 0.08, 8.0, m["steel"])
    b.box("Lamp head", (-9.5, 5.0, 8.1), (0.8, 0.5, 0.2), m["black"])
    for x in (8.0, 9.2):
        b.torus("Old tyre", (x, -2.8, 0.22), 0.28, 0.1, m["black"], axis="Y")
    for x in np.linspace(-11, 11, 6):
        b.cyl("Bollard", (x, 3.6, 0.32), 0.08, 0.64, yellow)
    b.box("Site cabin", (10.8, 6.0, 0.9), (3.2, 2.2, 1.8), m["cream_ptd"], bevel=0.02)
    b.box("Cabin window", (10.8, 4.88, 1.05), (1.4, 0.03, 0.6), m["glassy"])


def props_tailor(m, wall_y):
    for i, col in enumerate(
        [(160, 40, 60), (40, 70, 130), (200, 180, 120), (60, 110, 80), (120, 60, 140)]
    ):
        b.cyl(
            "Fabric bolt",
            (-8.5 + i * 1.1, wall_y - 1.0, 1.2),
            0.45,
            5.0,
            tint("Bolt", col, 0.85, noise=0.4),
        )
    b.box("Cutting shelf", (4.0, wall_y - 0.9, 3.0), (8, 1.2, 0.1), m["maple"])
    for i in range(4):
        b.cyl(
            "Thread spool",
            (1.6 + i * 0.9, wall_y - 0.9, 3.35),
            0.18,
            0.5,
            tint("Thread", [(210, 60, 70), (60, 90, 170), (240, 220, 120), (70, 140, 90)][i], 0.75),
        )
    b.box("Sewing machine bed", (7.2, 4.6, 0.35), (2.6, 1.2, 0.7), m["cream_ptd"], bevel=0.05)
    b.box("Sewing machine arm", (7.2, 4.6, 1.5), (2.4, 0.6, 0.6), m["cream_ptd"], bevel=0.08)
    b.cyl("Machine wheel", (8.3, 4.6, 1.5), 0.32, 0.12, m["black"], axis="X")
    b.box("Shears blade", (-5.6, 5.4, 0.05), (1.9, 0.2, 0.06), m["chrome"], bevel=0.01)
    for y in (5.25, 5.55):
        b.torus("Shears bow", (-4.3, y, 0.07), 0.22, 0.05, m["black_ptd"], axis="Z")
    scatter(m, "card", 14, (-7, 7), (4.4, 6.0), 0.02, 0.12, seed=11)


def props_kitchen(m, wall_y):
    b.box(
        "Splashback",
        (0, wall_y - 0.16, 2.2),
        (18, 0.06, 5.0),
        b.pbr("Tiles101", (226, 224, 214), 1.6),
        bevel=0,
    )
    b.box("Wall cabinet", (5.6, wall_y - 1.0, 6.2), (8, 1.4, 2.6), m["cream_ptd"], bevel=0.03)
    b.box("Hob plate", (-6.4, 3.8, 0.06), (4.2, 3.2, 0.12), m["black_ptd"], bevel=0.02)
    for x, y in ((-7.4, 4.6), (-5.4, 4.6), (-7.4, 3.0), (-5.4, 3.0)):
        b.torus("Hob ring", (x, y, 0.13), 0.42, 0.05, m["iron"])
    b.lathe(
        "Stock pot",
        [(0, 0.8), (0.1, 0.85), (1.5, 0.85), (1.6, 0.8)],
        m["alu"],
        center=(-6.4, 4.0, 0.12),
    )
    b.box("Knife block", (6.2, 5.0, 0.5), (1.0, 1.4, 1.0), m["walnut"], bevel=0.04)
    for i in range(4):
        b.box(
            "Knife handle", (5.9 + i * 0.2, 5.0, 1.3), (0.1, 0.5, 0.7), m["black_ptd"], bevel=0.02
        )
    for i, col in enumerate([(220, 180, 90), (180, 60, 50), (230, 225, 210)]):
        b.lathe(
            "Storage jar",
            [(0, 0.3), (0.05, 0.34), (0.9, 0.34), (0.95, 0.3)],
            m["glassy"],
            center=(1.0 + i * 0.9, wall_y - 1.4, 0),
        )
        b.cyl(
            "Jar contents",
            (1.0 + i * 0.9, wall_y - 1.4, 0.42),
            0.3,
            0.7,
            tint("Contents", col, 0.85, noise=0.4),
        )


def props_lab(m, wall_y):
    b.box("Fume hood", (6.5, wall_y - 1.4, 2.4), (7.0, 2.6, 6.2), m["cream_ptd"], bevel=0.03)
    b.box("Hood sash", (6.5, wall_y - 2.72, 2.0), (6.4, 0.05, 2.6), m["glassy"])
    shelf_unit(m, -7.0, wall_y - 0.9, z0=0.6, levels=3, w=5.0, d=1.1, rise=1.6)
    for i in range(6):
        b.lathe(
            "Reagent bottle",
            [(0, 0.22), (0.7, 0.22), (0.8, 0.12), (1.0, 0.12)],
            m["glassy"],
            center=(-8.8 + i * 0.7, wall_y - 0.9, 0.7),
        )
    b.box("Monitor", (4.0, 5.6, 1.5), (2.8, 0.12, 1.7), m["black_ptd"], bevel=0.03)
    b.box(
        "Monitor screen",
        (4.0, 5.52, 1.5),
        (2.6, 0.02, 1.5),
        b.mat("Screen", (40, 90, 120), 0.2, emission=1.4),
    )
    b.box("Monitor stand", (4.0, 5.6, 0.4), (0.5, 0.5, 1.4), m["black_ptd"])
    b.lathe(
        "Beaker",
        [(0, 0.35), (0.05, 0.38), (0.8, 0.38), (0.85, 0.34)],
        m["glassy"],
        center=(-4.0, 5.2, 0),
    )
    b.cyl(
        "Beaker liquid",
        (-4.0, 5.2, 0.3),
        0.34,
        0.55,
        b.mat("Reagent", (90, 160, 200), 0.2, transmission=0.6),
    )


def props_warehouse(m, wall_y):
    for x in (-9.0, 0.0, 9.0):
        for z in (0.1, 2.1, 4.1, 6.1):
            b.box(
                "Rack beam",
                (x, wall_y - 1.2, z),
                (7.6, 1.6, 0.16),
                b.mat("Rack orange", (210, 110, 30), 0.5),
            )
        for xx in (x - 3.8, x + 3.8):
            b.box(
                "Rack upright",
                (xx, wall_y - 1.2, 3.2),
                (0.2, 1.6, 7.0),
                b.mat("Rack blue", (40, 70, 140), 0.5),
            )
        for z in (0.2, 2.2, 4.2):
            for j in (-1, 1):
                b.box(
                    "Stock carton",
                    (x + j * 1.8, wall_y - 1.2, z + 0.55),
                    (2.4, 1.3, 1.0),
                    m["kraft"],
                    bevel=0.02,
                )
    for x in np.linspace(-10, 10, 5):
        b.box(
            "Floor lane paint",
            (x, 4.0, 0.005),
            (0.14, 9.0, 0.01),
            b.mat("Lane yellow", (232, 190, 40), 0.7),
            bevel=0,
        )
    b.box("Pallet deck", (8.5, 4.4, 0.12), (2.6, 2.2, 0.24), m["ply"], bevel=0.01)


def props_garden(m, wall_y):
    b.box("Potting shelf", (0, wall_y - 0.9, 2.2), (14, 1.4, 0.1), m["ply"])
    for i in range(7):
        b.lathe(
            "Terracotta pot",
            [(0, 0.3), (0.06, 0.31), (0.7, 0.44), (0.76, 0.44), (0.76, 0.38)],
            a.surface("Terracotta", (168, 92, 56), 0.82, 70, 0.3),
            center=(-5.6 + i * 1.9, wall_y - 0.9, 2.3),
        )
        a.plant((-5.6 + i * 1.9, wall_y - 0.9, 2.3), 0.55)
    b.box("Seed tray", (6.0, 5.0, 0.12), (2.6, 1.8, 0.24), m["black_ptd"], bevel=0.02)
    b.box(
        "Compost",
        (6.0, 5.0, 0.2),
        (2.4, 1.6, 0.12),
        b.mat("Compost", (52, 38, 26), 0.95, noise=0.7),
        bevel=0,
    )
    b.cyl("Hand trowel handle", (-6.2, 5.2, 0.1), 0.08, 0.9, m["maple"], axis="X")
    b.box("Trowel blade", (-5.2, 5.2, 0.06), (1.0, 0.45, 0.05), m["steel"], bevel=0.02)
    scatter(m, "leather", 20, (-7, 7), (4.0, 6.0), 0.02, 0.1, seed=17)


def props_print(m, wall_y):
    b.box("Press frame", (7.0, wall_y - 1.6, 0.8), (5.0, 2.6, 7.0), m["black_ptd"], bevel=0.05)
    b.cyl("Press cylinder", (7.0, wall_y - 2.6, 2.2), 1.1, 4.6, m["iron"], axis="X")
    b.box("Type case", (-7.0, wall_y - 1.0, 1.4), (6.0, 1.8, 0.2), m["walnut"], bevel=0.02)
    for i in range(9):
        for j in range(3):
            b.box(
                "Type compartment",
                (-9.4 + i * 0.62, wall_y - 1.4 + j * 0.55, 1.56),
                (0.5, 0.42, 0.14),
                m["card"],
                bevel=0,
            )
    b.cyl(
        "Ink roller", (-3.0, 5.4, 0.2), 0.2, 2.2, b.mat("Ink rubber", (48, 44, 46), 0.75), axis="X"
    )
    b.cyl("Roller handle", (-1.7, 5.4, 0.2), 0.06, 0.8, m["maple"], axis="X")
    b.box(
        "Ink slab",
        (2.8, 5.4, 0.04),
        (2.4, 1.8, 0.08),
        b.mat("Ink black", (26, 26, 28), 0.3),
        bevel=0,
    )
    for i in range(5):
        a.paper(
            (5.6, 4.6 + i * 0.05, 0.02 + i * 0.006), (2.0, 1.4), m["paperwhite"], angle=0.05 * i
        )


def props_sail(m, wall_y):
    for i in range(3):
        b.cyl(
            "Sailcloth roll",
            (-8.6 + i * 1.2, wall_y - 1.0, 1.4),
            0.5,
            5.4,
            b.mat(f"Sailcloth {i}", (232, 230, 220), 0.8, noise=0.25),
        )
    b.box("Cleat rail", (3.0, wall_y - 0.3, 3.0), (9.0, 0.3, 0.3), m["walnut"])
    for x in np.linspace(-0.6, 6.6, 6):
        b.box("Cleat", (x, wall_y - 0.5, 3.3), (0.5, 0.35, 0.3), m["steel"], bevel=0.04)
        b.tube(
            "Hanging line",
            [(x, wall_y - 0.6, 3.1), (x + 0.1, wall_y - 0.8, 1.6), (x - 0.1, wall_y - 0.7, 0.4)],
            0.035,
            b.mat("Rope", (226, 218, 194), 0.9, noise=0.5),
        )
    b.box("Sewing bed", (7.4, 4.8, 0.35), (2.8, 1.3, 0.7), m["cream_ptd"], bevel=0.05)
    b.box("Sewing arm", (7.4, 4.8, 1.5), (2.6, 0.6, 0.6), m["cream_ptd"], bevel=0.08)
    b.box("Sail batten", (-4.0, 5.4, 0.05), (6.0, 0.22, 0.07), m["ply"], bevel=0.01)


def props_pool(m, wall_y):
    b.box("Cue rack board", (-6.8, wall_y - 0.2, 2.4), (4.4, 0.12, 5.2), m["walnut"])
    for x in np.linspace(-8.4, -5.2, 6):
        b.lathe(
            "House cue",
            [(0, 0.06), (5.4, 0.035), (5.6, 0.03)],
            m["maple"],
            center=(x, wall_y - 0.4, -0.2),
        )
    wall_board(m, 5.6, 3.2, 5.0, 3.0, wall_y, "TABLE 4", ["PRACTICE  DRILL", "5 CUSHIONS"])
    b.cyl("Lamp bar", (0, 0, 7.6), 0.05, 7.0, m["brass"], axis="X")
    for x in (-2.6, 0, 2.6):
        b.cyl("Lamp drop", (x, 0, 7.1), 0.02, 1.0, m["brass"])
        b.lathe(
            "Lamp shade",
            [(0, 0.06), (0.05, 0.5), (0.7, 1.05), (0.75, 1.05), (0.75, 0.98), (0.62, 0.5)],
            b.mat("Green shade", (36, 92, 60), 0.3),
            center=(x, 0, 5.75),
        )
        b.sphere("Lamp bulb", (x, 0, 5.9), 0.16, m["bulb"])
        b.area("Table key", (x, 0, 5.4), 2600, 2.4, (x, 0, 0), (1, 0.95, 0.86))
    b.cyl("Stool seat", (9.8, 5.2, -1.3), 0.7, 0.16, m["leather"])
    for ang in np.linspace(0, math.tau, 4, endpoint=False):
        b.cyl(
            "Stool leg",
            (9.8 + 0.5 * math.cos(ang), 5.2 + 0.5 * math.sin(ang), -3.2),
            0.05,
            3.7,
            m["black"],
        )


def props_office(m, wall_y):
    b.box("Shelf", (-6.0, wall_y - 0.6, 4.4), (7.0, 1.0, 0.1), m["maple"])
    for i in range(9):
        ob = b.box(
            "Binder",
            (-9.0 + i * 0.66, wall_y - 0.6, 5.2),
            (0.52, 0.9, 1.5),
            tint(
                "Binder", [(60, 80, 140), (150, 50, 50), (60, 110, 80), (200, 180, 100)][i % 4], 0.7
            ),
            bevel=0.02,
        )
        ob.rotation_euler.y = 0.04 * (i % 3)
    b.box("Monitor", (5.0, 5.6, 1.6), (3.2, 0.12, 1.9), m["black_ptd"], bevel=0.03)
    b.box(
        "Screen",
        (5.0, 5.52, 1.6),
        (3.0, 0.02, 1.7),
        b.mat("Screen glow", (50, 80, 120), 0.2, emission=1.2),
    )
    b.box("Monitor foot", (5.0, 5.6, 0.35), (1.4, 0.7, 0.1), m["black_ptd"])
    b.box("Keyboard", (4.4, 3.4, 0.08), (2.8, 1.0, 0.16), m["card"], bevel=0.02)
    a.cup((-5.0, 4.6, 0.02), scale=1.6)
    b.box("Desk lamp base", (-7.4, 4.8, 0.1), (0.9, 0.9, 0.2), m["black_ptd"], bevel=0.05)
    b.tube("Lamp arm", [(-7.4, 4.8, 0.2), (-7.0, 4.4, 2.2), (-5.9, 4.0, 2.4)], 0.06, m["black_ptd"])


def props_stage(m, wall_y):
    for x in (-9.0, 9.0):
        b.box("Truss leg", (x, wall_y - 2.0, 2.0), (0.4, 0.4, 14), m["alu"])
    b.box("Truss beam", (0, wall_y - 2.0, 8.6), (19, 0.5, 0.5), m["alu"])
    for x in np.linspace(-7.5, 7.5, 6):
        b.cyl("Fixture body", (x, wall_y - 2.0, 7.6), 0.34, 1.1, m["black_ptd"])
        b.cyl(
            "Fixture lens",
            (x, wall_y - 2.0, 7.0),
            0.3,
            0.08,
            b.mat("Lens", (220, 230, 245), 0.15, emission=3),
        )
    b.box("Road case", (8.0, 5.6, 0.7), (3.0, 2.0, 1.4), m["black_ptd"], bevel=0.04)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.box(
                "Case corner",
                (8.0 + sx * 1.45, 5.6 + sy * 0.95, 0.7),
                (0.16, 0.16, 1.4),
                m["alu"],
                bevel=0,
            )
    b.tube(
        "Stage cable",
        [(-8, 5.4, 0.05), (-5, 6.0, 0.05), (-2, 5.2, 0.05), (1, 5.9, 0.05)],
        0.09,
        m["black"],
    )


def props_climb(m, wall_y):
    b.box(
        "Wall panel",
        (0, wall_y - 0.2, 5.0),
        (18, 0.3, 12),
        b.pbr("Wood067", (176, 150, 110), 0.9),
        bevel=0,
    )
    rng = random.Random(138)
    for _ in range(26):
        x, z = rng.uniform(-8, 8), rng.uniform(0.6, 9.5)
        col = rng.choice(
            [(200, 60, 60), (60, 110, 190), (230, 200, 60), (70, 150, 90), (220, 130, 40)]
        )
        ob = b.sphere(
            "Wall hold",
            (x, wall_y - 0.45, z),
            rng.uniform(0.18, 0.34),
            tint("Hold", col, 0.75, noise=0.5),
            scale=(1, 0.6, 0.8),
        )
        ob.rotation_euler.z = rng.uniform(0, 3)
    b.box(
        "Crash mat",
        (0, 6.4, 0.4),
        (20, 5.0, 0.8),
        b.mat("Crash mat", (60, 70, 120), 0.95, noise=0.3),
        bevel=0.06,
    )
    b.tube(
        "Coiled rope",
        [(7.2, 5.0, 0.1), (8.2, 5.6, 0.1), (7.4, 6.2, 0.1), (6.6, 5.5, 0.1), (7.3, 5.0, 0.22)],
        0.11,
        b.mat("Climb rope", (210, 90, 60), 0.9, noise=0.4),
    )


def props_hospital(m, wall_y, cart_xy=(8.6, 5.4)):
    b.box(
        "Corridor wall band",
        (0, wall_y - 0.14, 0.4),
        (70, 0.08, 0.8),
        b.mat("Bumper rail", (70, 110, 130), 0.5),
        bevel=0,
    )
    for x in (-8.0, 2.0):
        b.box("Door leaf", (x, wall_y - 0.2, 2.4), (3.0, 0.12, 7.0), m["cream_ptd"], bevel=0.02)
        b.box("Door vision panel", (x, wall_y - 0.28, 4.4), (1.2, 0.03, 1.6), m["glassy"])
    cx, cy = cart_xy
    b.box("Supply cart", (cx, cy, 1.0), (2.6, 1.6, 2.0), m["alu"], bevel=0.04)
    for z in (0.4, 1.2, 2.0):
        b.box("Cart shelf", (cx, cy, z), (2.5, 1.5, 0.06), m["alu"])
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.cyl(
                "Cart castor",
                (cx + sx * 1.1, cy + sy * 0.6, 0.08),
                0.16,
                0.1,
                m["black"],
                axis="Y",
            )
    b.box(
        "Wayfinding sign",
        (-3.0, wall_y - 0.2, 6.2),
        (3.4, 0.08, 0.9),
        b.mat("Sign blue", (40, 80, 140), 0.5),
    )
    b.text("Sign text", "PATHOLOGY  >", (-3.0, wall_y - 0.26, 6.2), 0.3, m["white"], plane="XZ")


def props_hospital_service(m, wall_y):
    props_hospital(m, wall_y, cart_xy=(-14.6, 8.0))


def props_retail(m, wall_y):
    for z in (0.2, 1.9, 3.6, 5.3):
        b.box("Gondola shelf", (0, wall_y - 1.0, z), (16, 1.6, 0.1), m["cream_ptd"])
        b.box(
            "Price rail",
            (0, wall_y - 1.78, z + 0.12),
            (16, 0.05, 0.16),
            b.mat("Price rail", (220, 220, 215), 0.4),
        )
        rng = random.Random(29 + int(z * 10))
        for j in range(16):
            col = rng.choice(
                [(200, 70, 60), (60, 110, 180), (230, 200, 70), (80, 150, 100), (230, 230, 225)]
            )
            b.box(
                "Stock box",
                (-7.4 + j * 1.0, wall_y - 1.0, z + 0.45),
                (0.8, 1.0, 0.8),
                tint("Stock", col, 0.6),
                bevel=0.02,
            )
    b.box(
        "Shopping basket",
        (8.0, 5.0, 0.35),
        (2.0, 1.4, 0.7),
        tint("Basket", (60, 90, 160), 0.6),
        bevel=0.06,
    )


def props_survey(m, wall_y):
    for ang, x, y in ((0, -8.0, 6.0), (1.1, 8.4, 5.4)):
        b.cyl("Tripod head", (x, y, 3.2), 0.22, 0.3, m["black_ptd"])
        for k in range(3):
            t = ang + k * 2.094
            b.tube(
                "Tripod leg",
                [(x, y, 3.1), (x + 1.3 * math.cos(t), y + 1.3 * math.sin(t), 0.0)],
                0.06,
                m["steel"],
            )
        b.box("Instrument", (x, y, 3.7), (0.7, 0.5, 0.8), m["cream_ptd"], bevel=0.05)
    for x in np.linspace(-9, 9, 7):
        b.cyl("Survey stake", (x, 7.4, 0.5), 0.06, 1.0, m["maple"])
        b.box(
            "Stake flag",
            (x + 0.12, 7.4, 0.95),
            (0.3, 0.02, 0.2),
            b.mat("Flag pink", (240, 80, 140), 0.7),
            bevel=0,
        )
    scatter(m, "concrete", 30, (-9, 9), (3.6, 7.0), 0.02, 0.09, seed=169)


def props_lawn(m, wall_y):
    """A back garden: fence, shrubs, a swing frame and garden clutter round the play area."""
    fence = b.mat("Fence board", (146, 112, 74), 0.82, noise=0.5)
    post = b.mat("Fence post", (118, 88, 58), 0.85, noise=0.4)
    for x in np.linspace(-13, 13, 27):
        b.box("Fence board", (x, wall_y, 1.5), (0.95, 0.07, 3.0), fence, bevel=0.01)
    for x in np.linspace(-13, 13, 8):
        b.cyl("Fence post", (x, wall_y + 0.12, 1.7), 0.11, 3.4, post)
    b.box("Fence rail", (0, wall_y + 0.10, 2.6), (27, 0.09, 0.18), post, bevel=0)
    b.box("Fence rail", (0, wall_y + 0.10, 0.7), (27, 0.09, 0.18), post, bevel=0)
    # A swing frame at one end of the garden.
    leaf = b.mat("Leaf", (54, 104, 46), 0.86, noise=0.6)
    for sx in (-10.4, -7.2):
        b.tube(
            "Swing leg", [(sx, wall_y - 2.2, 0.0), (sx + 0.9, wall_y - 3.4, 2.9)], 0.09, m["steel"]
        )
        b.tube(
            "Swing leg", [(sx, wall_y - 4.6, 0.0), (sx + 0.9, wall_y - 3.4, 2.9)], 0.09, m["steel"]
        )
    b.tube("Swing beam", [(-9.5, wall_y - 3.4, 2.9), (-6.3, wall_y - 3.4, 2.9)], 0.09, m["steel"])
    for sx in (-8.9, -7.0):
        b.tube(
            "Swing chain", [(sx, wall_y - 3.4, 2.85), (sx, wall_y - 3.4, 1.15)], 0.02, m["steel"]
        )
    b.box(
        "Swing seat",
        (-7.95, wall_y - 3.4, 1.1),
        (1.1, 0.34, 0.08),
        b.mat("Seat", (44, 74, 132), 0.6),
        bevel=0.02,
    )
    # Shrubs along the fence and a few garden things.
    for i, x in enumerate(np.linspace(-12.4, 12.4, 11)):
        r = 0.7 + 0.35 * ((i * 37) % 7) / 7.0
        b.sphere("Shrub", (x, wall_y - 1.0, r * 0.8), r, leaf, scale=(1.2, 1.0, 0.8))
    b.cyl("Watering can", (9.4, 3.2, 0.24), 0.32, 0.48, b.mat("Can", (78, 126, 92), 0.45))
    b.tube(
        "Can spout", [(9.6, 3.2, 0.42), (10.4, 3.2, 0.62)], 0.05, b.mat("Can", (78, 126, 92), 0.45)
    )
    b.box("Planter", (11.6, 5.0, 0.35), (1.5, 0.9, 0.7), m["maple"], bevel=0.03)
    b.sphere("Planter bush", (11.6, 5.0, 0.95), 0.62, leaf, scale=(1.3, 0.9, 0.7))
    scatter(m, "maple", 14, (-11, 11), (2.4, 6.2), 0.03, 0.10, seed=169)


def props_studio(m, wall_y):
    """A painter's studio: easel, loaded palette, brush jars, tubes, rags, leaning canvases."""
    wood = b.mat("Studio pine", (168, 132, 88), 0.72, noise=0.35)
    linen = b.mat("Primed linen", (238, 233, 220), 0.86, noise=0.5)
    # An easel standing behind the work surface with a primed canvas on it.
    for sx in (-1, 1):
        b.tube("Easel leg", [(-7.6 + sx * 1.9, wall_y - 1.4, 0.0),
                             (-7.6 + sx * 0.6, wall_y - 2.6, 7.4)], 0.12, wood)
    b.tube("Easel mast", [(-7.6, wall_y - 2.9, 0.0), (-7.6, wall_y - 2.6, 8.2)], 0.14, wood)
    b.box("Easel tray", (-7.6, wall_y - 2.05, 2.5), (3.6, 0.5, 0.14), wood, bevel=0.02)
    b.box("Easel canvas", (-7.6, wall_y - 2.35, 4.8), (4.4, 0.12, 4.0), linen, bevel=0.02)
    # Canvases leaning against the wall.
    for i, x in enumerate((6.0, 7.6, 9.0)):
        h = 3.4 + 0.5 * i
        b.box("Leaning canvas", (x, wall_y - 0.6 - i * 0.16, h / 2),
              (2.6 + 0.3 * i, 0.1, h), linen, bevel=0.02)
    # Brush jars, tubes and a loaded palette.
    for i, x in enumerate((2.2, 3.3)):
        b.cyl("Brush jar", (x, wall_y - 1.6, 0.8), 0.42, 1.6,
              b.mat("Glass jar", (228, 234, 236), 0.1, transmission=0.8))
        for k in range(6):
            a = k * 1.05 + i
            b.tube("Brush", [(x + 0.2 * math.cos(a), wall_y - 1.6 + 0.2 * math.sin(a), 1.2),
                             (x + 0.55 * math.cos(a), wall_y - 1.6 + 0.55 * math.sin(a), 3.0)],
                   0.045, m["maple"])
    tube_cols = [(198, 40, 44), (232, 176, 36), (36, 92, 178), (44, 128, 66), (232, 232, 228)]
    for i, col in enumerate(tube_cols):
        x = -3.4 + i * 0.85
        b.lathe("Paint tube",
                [(0, 0), (0.02, 0.16), (1.5, 0.19), (1.62, 0.09), (1.75, 0.08)],
                b.mat(f"Tube {i}", col, 0.45), center=(x, wall_y - 1.5, 0.19))
    b.box("Palette", (5.0, wall_y - 3.0, 0.14), (3.2, 2.2, 0.12), m["maple"], bevel=0.06)
    for i, col in enumerate(tube_cols):
        b.sphere("Palette dab", (4.0 + i * 0.5, wall_y - 3.0 + 0.5, 0.24), 0.26,
                 b.mat(f"Dab {i}", col, 0.35), scale=(1.3, 1.1, 0.35))
    b.box("Paint rag", (-2.0, wall_y - 3.4, 0.1), (1.6, 1.1, 0.16),
          b.mat("Rag", (206, 198, 186), 0.9, noise=0.7), bevel=0.05)


def props_museum(m, wall_y):
    b.box("Plinth skirt", (0, 0, -0.6), (16.5, 13.5, 0.9), m["cream_ptd"], bevel=0.04)
    b.box("Label rail", (0, -6.2, 0.06), (6.0, 0.7, 0.12), m["walnut"], bevel=0.02)
    b.text("Exhibit label", "MODEL — SCALE 1:24", (0, -6.2, 0.13), 0.22, m["black"])
    for x in (-8.5, 8.5):
        b.cyl("Barrier post", (x, -7.6, 0.9), 0.09, 1.8, m["chrome"])
        b.sphere("Post finial", (x, -7.6, 1.85), 0.12, m["chrome"])
    b.tube(
        "Barrier rope",
        [(-8.5, -7.6, 1.5), (0, -7.9, 1.1), (8.5, -7.6, 1.5)],
        0.06,
        b.mat("Velvet rope", (120, 30, 40), 0.85, noise=0.4),
    )
    for x in (-6.0, 6.0):
        b.box("Gallery light", (x, wall_y - 1.4, 9.0), (0.5, 0.5, 0.6), m["black_ptd"], bevel=0.03)
        b.area("Gallery key", (x, wall_y - 1.4, 8.6), 1800, 1.4, (x * 0.3, 0, 0))


def props_pool_deck(m, wall_y):
    """Poolside: coping, ladder, loungers, skimmer and a rescue ring past the water."""
    tile = b.pbr("Tiles101", (214, 220, 224), 1.4)
    b.box("Pool deck", (0, 0, -0.04), (90, 90, 0.08), tile, bevel=0)  # top flush with z=0: floor markings sit on it
    for sy in (-1, 1):
        b.box("Pool coping", (0, sy * 13.0, 0.18), (34, 1.2, 0.3), m["cream_ptd"], bevel=0.04)
    for sx in (-1, 1):
        b.box("Pool coping", (sx * 16.5, 0, 0.18), (1.2, 27.2, 0.3), m["cream_ptd"], bevel=0.04)
    for sx in (-1, 1):
        for j in range(4):
            b.cyl(
                "Ladder rung", (sx * 15.0, -1.0 + j * 0.55, 0.5), 0.06, 1.1, m["chrome"], axis="X"
            )
        for dy in (-0.5, 0.5):
            b.tube(
                "Ladder rail",
                [(sx * 15.0, dy, 0.0), (sx * 15.4, dy, 1.4), (sx * 16.2, dy, 1.1)],
                0.07,
                m["chrome"],
            )
    for j, x in enumerate((-9.0, -5.5)):
        b.box("Lounger frame", (x, 15.5, 0.55), (2.0, 5.0, 0.16), m["cream_ptd"], bevel=0.04)
        b.box("Lounger back", (x, 18.0, 1.2), (2.0, 1.8, 0.16), m["cream_ptd"], bevel=0.04)
        for sx in (-0.8, 0.8):
            b.cyl("Lounger leg", (x + sx, 14.0, 0.27), 0.06, 0.5, m["chrome"])
    b.torus("Rescue ring", (10.5, 15.2, 0.1), 0.85, 0.22, b.mat("Rescue ring", (232, 90, 40), 0.7))
    b.box("Skimmer housing", (13.5, 6.0, 0.3), (1.2, 1.6, 0.5), m["cream_ptd"], bevel=0.03)
    b.cyl(
        "Pool hose",
        (11.0, 9.0, 0.12),
        0.12,
        6.0,
        b.mat("Pool hose", (170, 176, 180), 0.8),
        axis="X",
    )
    b.text(
        "Depth mark", "1.8 m", (-2.0, 13.4, 0.34), 0.45, b.mat("Depth paint", (40, 70, 130), 0.6)
    )


def props_studio_wall(m, wall_y):
    """A studio wall for a hanging canvas: picture light above, work table to one side."""
    brass = b.mat("Aged brass", (176, 142, 84), 0.32, metal=1)
    # Brass picture light over the painting, with its own soft downlight.
    b.box("Picture light plate", (0, wall_y - 0.03, 11.35), (0.9, 0.06, 0.4), brass, bevel=0.01)
    for sx in (-0.8, 0.8):
        b.tube("Picture light arm", [(sx * 0.4, wall_y - 0.05, 11.35), (sx, wall_y - 0.72, 11.0)],
               0.028, brass)
    b.cyl("Picture light hood", (0, wall_y - 0.78, 10.98), 0.11, 2.3, brass, axis="X")
    b.area("Picture light", (0, wall_y - 0.95, 10.85), 45, 1.6, target=(0, wall_y - 0.2, 7.2),
           color=(1.0, 0.93, 0.82))
    # Soft key from the studio window side.
    b.area("Studio key", (-4.5, wall_y - 9.0, 12.5), 1300, 5.0, target=(0, wall_y - 0.2, 7.4))
    # Paint-spattered work table at the right, its top just in the lower corner.
    pine = b.mat("Spattered pine", (170, 138, 96), 0.74, noise=0.45)
    b.box("Side table top", (5.0, wall_y - 1.4, 3.6), (2.8, 1.8, 0.12), pine, bevel=0.02)
    for dx in (-1.25, 1.25):
        for dy in (-0.75, 0.75):
            b.box("Side table leg", (5.0 + dx, wall_y - 1.4 + dy, 1.74), (0.12, 0.12, 3.6), pine,
                  bevel=0.01)
    b.cyl("Brush jar", (4.2, wall_y - 1.3, 4.1), 0.26, 0.9,
          b.mat("Glass jar", (228, 234, 236), 0.1, transmission=0.8))
    for k in range(5):
        a = k * 1.25
        b.tube("Standing brush", [(4.2 + 0.1 * math.cos(a), wall_y - 1.3 + 0.1 * math.sin(a), 3.8),
                                  (4.2 + 0.32 * math.cos(a), wall_y - 1.3 + 0.32 * math.sin(a), 5.1)],
               0.028, b.mat("Brush handle", (26, 30, 36), 0.35))
    tube_cols = [(198, 40, 44), (232, 176, 36), (36, 92, 178), (44, 128, 66)]
    for i, col in enumerate(tube_cols):
        b.lathe("Paint tube", [(0, 0), (0.02, 0.12), (1.0, 0.14), (1.1, 0.07), (1.2, 0.06)],
                b.mat(f"Tube {i}", col, 0.45), center=(5.2 + i * 0.32, wall_y - 1.9, 3.8))
    # Finished canvases leaning against the wall below-left.
    linen = b.mat("Primed linen", (238, 233, 220), 0.86, noise=0.5)
    for i, x in enumerate((-5.4, -4.6)):
        h = 3.0 + 0.6 * i
        b.box("Leaning canvas", (x, wall_y - 0.5 - i * 0.14, h / 2 - 0.1), (2.2 + 0.3 * i, 0.1, h),
              linen, bevel=0.02)


PROPS = {
    "studio": props_studio,
    "lawn": props_lawn,
    "bakery": props_bakery,
    "bakery_sequence": props_bakery_sequence,
    "workshop": props_workshop,
    "plumbing": props_plumbing,
    "yard": props_yard,
    "tailor": props_tailor,
    "kitchen": props_kitchen,
    "lab": props_lab,
    "warehouse": props_warehouse,
    "garden": props_garden,
    "print": props_print,
    "sail": props_sail,
    "pool": props_pool,
    "office": props_office,
    "stage": props_stage,
    "climb": props_climb,
    "hospital": props_hospital,
    "hospital_service": props_hospital_service,
    "retail": props_retail,
    "survey": props_survey,
    "museum": props_museum,
    "pool_deck": props_pool_deck,
    "studio_wall": props_studio_wall,
}


ENVIRONMENTS = {
    "bakery_bench": dict(
        props="bakery",
        floor="tile",
        wall=(226, 214, 190),
        top="maple",
        hdri="art_studio_2k.hdr",
        power=0.6,
        cam=(2.2, -15.6, 12.4, (0, 1.2, 0.9), 40),
    ),
    "bakery_bench_sequence": dict(
        props="bakery_sequence",
        floor="tile",
        wall=(226, 214, 190),
        top="maple",
        hdri="art_studio_2k.hdr",
        power=0.6,
        cam=(2.2, -15.6, 12.4, (0, 1.2, 0.9), 40),
    ),
    "workshop_bench": dict(
        props="workshop",
        floor="ply",
        wall=(196, 190, 176),
        top="walnut",
        hdri="art_studio_2k.hdr",
        power=0.6,
        cam=(2.0, -15.4, 12.2, (0, 1.0, 0.8), 40),
    ),
    "workshop_front": dict(
        props="workshop",
        floor="ply",
        wall=(196, 190, 176),
        top="walnut",
        wall_h=26.0,
        hdri="art_studio_2k.hdr",
        power=0.6,
        cam=(1.4, -18.5, 6.8, (0, 0.5, 2.9), 45),
    ),
    "plumbing_bench": dict(
        props="plumbing",
        floor="concrete",
        wall=(172, 176, 172),
        top="cream_ptd",
        hdri="storeroom_2k.hdr",
        power=0.55,
        cam=(2.2, -15.0, 12.0, (0, 1.0, 0.8), 40),
    ),
    "container_yard": dict(
        props="yard",
        surface="ground",
        hdri="docklands_01_2k.hdr",
        power=2.2,
        cam=(-4.2, -14.5, 3.4, (0.2, 0.3, 1.5), 42),
        sun=(-6, -9, 14, 3.5),
    ),
    "tailor_table": dict(
        props="tailor",
        floor="ply",
        wall=(206, 198, 186),
        top="felt",
        hdri="art_studio_2k.hdr",
        power=0.6,
        cam=(2.0, -15.2, 12.0, (0, 1.0, 0.8), 40),
    ),
    "kitchen_counter": dict(
        props="kitchen",
        floor="tile",
        wall=(224, 222, 214),
        top="cream_ptd",
        hdri="art_studio_2k.hdr",
        power=0.65,
        cam=(2.2, -15.4, 12.2, (0, 1.0, 0.8), 40),
    ),
    "lab_bench": dict(
        props="lab",
        floor="tile",
        wall=(208, 212, 210),
        top="black_ptd",
        hdri="vintage_measuring_lab_2k.hdr",
        power=0.7,
        cam=(2.0, -15.0, 12.0, (0, 1.0, 0.8), 40),
    ),
    "warehouse_floor": dict(
        props="warehouse",
        surface="floor",
        floor="pale_concrete",
        wall=(180, 182, 178),
        hdri="empty_warehouse_01_2k.hdr",
        power=0.9,
        cam=(2.4, -16.0, 12.6, (0, 1.0, 0.4), 40),
    ),
    "garden_bench": dict(
        props="garden",
        floor="concrete",
        wall=(198, 194, 178),
        top="ply",
        hdri="farmland_overcast_2k.hdr",
        power=1.1,
        cam=(2.0, -15.2, 12.0, (0, 1.0, 0.8), 40),
    ),
    "print_bench": dict(
        props="print",
        floor="ply",
        wall=(190, 184, 170),
        top="walnut",
        hdri="art_studio_2k.hdr",
        power=0.6,
        cam=(2.0, -15.2, 12.0, (0, 1.0, 0.8), 40),
    ),
    "sail_loft": dict(
        props="sail",
        surface="floor",
        floor="ply",
        wall=(214, 212, 202),
        top="ply",
        hdri="school_hall_2k.hdr",
        power=0.8,
        cam=(2.0, -15.4, 12.2, (0, 1.0, 0.8), 40),
    ),
    "pool_hall": dict(
        props="pool",
        floor="ply",
        wall=(74, 42, 40),
        top="felt",
        hdri="billiard_hall_2k.hdr",
        power=0.9,
        cam=(2.6, -13.2, 10.4, (0, 0.4, 0.5), 42),
    ),
    "office_desk": dict(
        props="office",
        floor="carpet",
        wall=(216, 212, 204),
        top="maple",
        hdri="art_studio_2k.hdr",
        power=0.6,
        cam=(2.0, -15.0, 12.0, (0, 1.0, 0.8), 40),
    ),
    "stage_deck": dict(
        props="stage",
        surface="floor",
        floor="ply",
        wall=(48, 48, 52),
        hdri="theater_01_2k.hdr",
        power=0.7,
        cam=(2.2, -15.6, 12.2, (0, 1.0, 0.4), 40),
    ),
    "climb_wall": dict(
        props="climb",
        surface="floor",
        floor="rubbermat",
        wall=(198, 190, 176),
        wall_h=26.0,
        hdri="school_hall_2k.hdr",
        power=0.8,
        cam=(1.6, -17.5, 7.4, (0, 0.5, 2.4), 44),
    ),
    "hospital_lane": dict(
        props="hospital",
        surface="floor",
        floor="tile",
        wall=(214, 220, 220),
        hdri="hospital_room_2_2k.hdr",
        power=0.8,
        cam=(2.4, -16.0, 12.4, (0, 1.0, 0.4), 40),
    ),
    "hospital_service_room": dict(
        props="hospital_service",
        surface="floor",
        floor="tile",
        wall_y=14.0,
        side_x=-16.5,
        wall=(214, 220, 220),
        hdri="hospital_room_2_2k.hdr",
        power=0.8,
        cam=(2.4, -16.0, 12.4, (0, 1.0, 0.4), 40),
    ),
    "retail_floor": dict(
        props="retail",
        surface="floor",
        floor="terrazzo",
        wall=(222, 220, 214),
        hdri="leadenhall_market_2k.hdr",
        power=0.9,
        cam=(2.4, -16.0, 12.6, (0, 1.0, 0.4), 40),
    ),
    "lawn_yard": dict(
        props="lawn",
        surface="lawn",
        hdri="farmland_overcast_2k.hdr",
        power=1.5,
        cam=(1.8, -15.0, 11.0, (0, 0.6, 0.2), 40),
        sun=(-7, -8, 15, 2.6),
    ),
    "studio_wall": dict(
        props="studio_wall",
        surface="floor",
        floor="ply",
        wall=(206, 200, 190),
        wall_y=0.0,
        side_x=None,
        hdri="art_studio_2k.hdr",
        power=0.5,
        cam=(0.0, -14.0, 8.4, (0, 0, 7.4), 50),
    ),
    "art_studio": dict(
        props="studio",
        surface="bench",
        floor="ply",
        wall=(222, 214, 198),
        top="maple",
        hdri="art_studio_2k.hdr",
        power=0.8,
        cam=(1.6, -14.2, 11.6, (0, 0.8, 0.5), 42),
    ),
    "survey_ground": dict(
        props="survey",
        surface="ground",
        hdri="construction_yard_2k.hdr",
        power=1.6,
        cam=(2.2, -15.6, 11.4, (0, 0.8, 0.3), 40),
        sun=(-7, -8, 15, 3.0),
    ),
    "pool_deck": dict(
        props="pool_deck",
        surface="floor",
        floor="tile",
        wall=(206, 216, 220),
        hdri="farmland_overcast_2k.hdr",
        power=1.2,
        cam=(2.4, -16.0, 12.6, (0, 1.0, 0.4), 40),
    ),
    "museum_plinth": dict(
        props="museum",
        floor="terrazzo",
        wall=(206, 202, 194),
        top="cream_ptd",
        hdri="school_hall_2k.hdr",
        power=0.7,
        cam=(2.2, -15.4, 12.2, (0, 1.0, 0.8), 40),
    ),
}


def build_environment(env_id: str, m: dict):
    """Build the named place and return (camera, hdri, power)."""
    env = ENVIRONMENTS[env_id]
    surface = env.get("surface", "bench")
    wall_y = env.get("wall_y", 9.5)
    if "terrazzo" not in m:
        m["terrazzo"] = b.pbr("Terrazzo004", (196, 192, 182), 1.1)
    if "carpet" not in m:
        m["carpet"] = b.pbr("Carpet013", (120, 116, 108), 1.6)
    if surface == "lawn":
        lawn(m)
    elif surface == "ground":
        ground(m)
    else:
        room(
            m,
            env.get("floor", "tile"),
            env.get("wall", (214, 208, 194)),
            wall_y,
            env.get("side_x", -12.5),
            env.get("wall_h", 22.0),
            floor_z=-TABLE_H if surface == "bench" else -0.12,
        )
        if surface == "bench":
            bench(
                m,
                env.get("bench_size", (15.0, 12.5)),
                env.get("top") or "maple",
                env.get("frame", "walnut"),
            )
    PROPS[env["props"]](m, wall_y)
    if env.get("sun"):
        sx, sy, sz, energy = env["sun"]
        dat = bpy.data.lights.new("Sun", "SUN")
        dat.energy, dat.angle = energy, math.radians(2.0)
        ob = bpy.data.objects.new("Sun", dat)
        bpy.context.collection.objects.link(ob)
        ob.location = (sx, sy, sz)
        ob.rotation_euler = (-np.array([sx, sy, sz])).tolist() and __import__("mathutils").Vector(
            (-sx, -sy, -sz)
        ).to_track_quat("-Z", "Y").to_euler()
    cx, cy, cz, target, lens = env["cam"]
    cam = b.camera((cx, cy, cz), target, lens)
    cam.data.sensor_width = 36
    return cam, env["hdri"], env["power"]
