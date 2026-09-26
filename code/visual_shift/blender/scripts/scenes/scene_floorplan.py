"""G-43 furnished floorplan: a top-down cutaway apartment furnished icon by icon."""

from __future__ import annotations

import math

import bpy
import render_designs as b
from scene_floorplan_furniture import FURNITURE
from scene_objects import S, fade_line, rectangle, result, surface, xy

WALL_H = 0.84
_MATS: dict = {}


def _m(key, make):
    if key not in _MATS:
        _MATS[key] = make()
    return _MATS[key]


def tiles(name, rgb1, rgb2, grout, size, rough=0.22):
    """Square floor tiles with recessed grout, in world units via object coordinates."""

    def make():
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        n, links = mat.node_tree.nodes, mat.node_tree.links
        bs = n.get("Principled BSDF")
        bs.inputs["Roughness"].default_value = rough
        tc = n.new("ShaderNodeTexCoord")
        brick = n.new("ShaderNodeTexBrick")
        brick.offset = 0.0
        brick.squash = 1.0
        brick.inputs["Scale"].default_value = 1.0
        brick.inputs["Brick Width"].default_value = size
        brick.inputs["Row Height"].default_value = size
        brick.inputs["Mortar Size"].default_value = size * 0.045
        brick.inputs["Mortar Smooth"].default_value = 0.1
        brick.inputs["Bias"].default_value = 0.0
        brick.inputs["Color1"].default_value = b.rgba(rgb1)
        brick.inputs["Color2"].default_value = b.rgba(rgb2)
        brick.inputs["Mortar"].default_value = b.rgba(grout)
        links.new(tc.outputs["Object"], brick.inputs["Vector"])
        links.new(brick.outputs["Color"], bs.inputs["Base Color"])
        bump = n.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.35
        bump.inputs["Distance"].default_value = 0.004
        inv = n.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        links.new(brick.outputs["Fac"], inv.inputs[1])
        links.new(inv.outputs[0], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bs.inputs["Normal"])
        return mat

    return _m(name, make)


def mats(m):
    return dict(
        ceramic=_m("ceramic", lambda: b.mat("Glazed sanitary ceramic", (244, 245, 242), 0.08)),
        water=_m(
            "water",
            # opaque glossy surface: a transmissive layer stayed grainy at 96 spp
            lambda: b.mat("Bath water", (176, 210, 222), 0.04),
        ),
        chrome=m["chrome"],
        steel=m["steel"],
        black_glass=_m("bglass", lambda: b.mat("Black ceramic glass", (14, 15, 17), 0.32)),
        rack=_m("rack", lambda: b.mat("Grey powder-coated steel", (118, 124, 120), 0.5, 0.3)),
        curtain=_m("curtain", lambda: surface("Shower curtain", (96, 150, 170), 0.8, 90, 0.05)),
        iron=m["iron"],
        stone=_m("stone", lambda: b.pbr("Marble012", (226, 224, 218), 0.8)),
        oak=_m("oak", lambda: b.pbr("Wood051", (176, 138, 96), 0.7)),
        maple=m["maple"],
        walnut=m["walnut"],
        white_lacquer=_m("wlac", lambda: b.mat("White lacquer cabinet", (236, 234, 228), 0.3)),
        sage=_m("sage", lambda: b.mat("Sage kitchen cabinet", (118, 146, 128), 0.45)),
        mirror=_m("mirror", lambda: b.mat("Mirror glass", (228, 232, 236), 0.02, 1.0)),
        towel=_m("towel", lambda: surface("Terry towel", (126, 176, 196), 0.98, 260, 0.08)),
        bathmat=_m("bathmat", lambda: surface("Bath mat", (104, 150, 170), 0.98, 300, 0.10)),
        sofa=_m("sofa", lambda: surface("Sofa upholstery", (112, 122, 134), 0.95, 180, 0.05)),
        cushion=_m("cushion", lambda: surface("Throw cushion", (196, 138, 72), 0.95, 200, 0.05)),
        rug=_m("rug", lambda: surface("Woven wool rug", (206, 188, 160), 0.98, 240, 0.09)),
        rug_border=_m("rugb", lambda: surface("Rug border", (132, 88, 64), 0.98, 240, 0.09)),
        duvet=_m("duvet", lambda: surface("Duvet cover", (150, 172, 196), 0.95, 120, 0.05)),
        linen=_m("linen", lambda: surface("White bed linen", (238, 236, 230), 0.95, 150, 0.04)),
        shade=_m("shade", lambda: b.mat("Lamp shade", (246, 232, 204), 0.8, emission=0.6)),
        kraft=m["kraft"],
        paper=m["paperwhite"],
        black=_m("blackplastic", lambda: b.mat("Black plastic", (24, 25, 27), 0.45)),
        red=m["red"],
        tv_picture=_m("tvpic", lambda: b.mat("TV picture", (58, 96, 150), 0.2, emission=0.8)),
        pot=_m("pot", lambda: b.mat("Red enamel pot", (168, 40, 34), 0.3)),
    )


def world_box(bbox):
    x, y, w, h = bbox
    cx, cy = xy((x + w / 2, y + h / 2))
    return cx, cy, w * S, h * S


ROT = dict(top=0.0, bottom=math.pi, left=math.pi / 2, right=-math.pi / 2)


def oriented(name, bbox, back):
    """Root at the footprint centre whose local +Y points at `back` (image side)."""
    cx, cy, ww, hh = world_box(bbox)
    root = b.root(name, (cx, cy, 0))
    root.rotation_euler.z = ROT[back]
    if back in ("top", "bottom"):
        return root, ww, hh
    return root, hh, ww


def opposite(side):
    return dict(top="bottom", bottom="top", left="right", right="left")[side]


def toilet(it, t):
    r, W, D = oriented("Toilet", it["bbox"], it["cistern"])
    W, D = min(W, 0.70), min(D, 0.80)
    cw, cd = W * 0.86, D * 0.26
    b.box("Toilet cistern", (0, D / 2 - cd / 2, 0.30), (cw, cd, 0.60), t["ceramic"], r, 0.05)
    b.box(
        "Cistern lid",
        (0, D / 2 - cd / 2, 0.615),
        (cw + 0.03, cd + 0.03, 0.04),
        t["ceramic"],
        r,
        0.02,
    )
    b.cyl("Dual flush plate", (0, D / 2 - cd / 2, 0.64), 0.055, 0.012, t["chrome"], r)
    b.box("Flush split", (0, D / 2 - cd / 2, 0.647), (0.004, 0.10, 0.004), t["steel"], r, 0)
    by = D / 2 - cd - D * 0.30
    rx, ry = W * 0.40, D * 0.36
    b.sphere("Toilet pedestal", (0, by, 0.16), 1, t["ceramic"], r, (rx * 0.75, ry * 0.8, 0.2))
    seat = b.torus("Toilet seat", (0, by, 0.40), 1.0, 0.13, t["ceramic"], r)
    seat.scale = (rx, ry, rx * 1.1)
    b.cyl("Toilet bowl rim", (0, by, 0.36), 1.0, 0.07, t["ceramic"], r).scale = (rx, ry, 1)
    b.cyl("Bowl water", (0, by - ry * 0.12, 0.40), 1.0, 0.004, t["water"], r).scale = (
        rx * 0.62,
        ry * 0.58,
        1,
    )
    b.cyl("Bowl throat", (0, by - ry * 0.18, 0.402), 0.05, 0.003, t["black"], r)
    # toilet-roll holder on the side wall behind the cistern
    rx0 = cw / 2 + 0.16
    b.box("Roll holder arm", (rx0, D / 2 - 0.06, 0.55), (0.03, 0.10, 0.03), t["chrome"], r, 0.008)
    b.cyl("Toilet paper roll", (rx0, D / 2 - 0.12, 0.50), 0.07, 0.12, t["linen"], r, axis="X")


def bathtub(it, t):
    cx, cy, W, D = world_box(it["bbox"])
    long_x = W >= D
    rim = 0.09
    r = b.root("Bathtub", (cx, cy, 0))
    if not long_x:  # build along local X, then turn
        r.rotation_euler.z = math.pi / 2
        W, D = D, W
    b.box("Tub apron base", (0, 0, 0.06), (W, D, 0.12), t["ceramic"], r, 0.03)
    # rim walls butt against each other (no coplanar overlap at the corners)
    for sy in (-1, 1):
        b.box(
            "Bathtub long rim",
            (0, sy * (D / 2 - rim / 2), 0.25),
            (W, rim, 0.50),
            t["ceramic"],
            r,
            0.03,
        )
    for sx in (-1, 1):
        b.box(
            "Bathtub end rim",
            (sx * (W / 2 - rim / 2), 0, 0.25),
            (rim, D - 2 * rim - 0.004, 0.50),
            t["ceramic"],
            r,
            0.03,
        )
    iw, idp = W - 2 * rim, D - 2 * rim
    b.box("Tub inner floor", (0, 0, 0.13), (iw - 0.01, idp - 0.01, 0.03), t["ceramic"], r, 0.06)
    b.box("Bath water", (0, 0, 0.27), (iw - 0.012, idp - 0.012, 0.004), t["water"], r, 0)
    ddx, ddy = xy(it["drain"]) if it.get("drain") else (cx + W * 0.35, cy)
    ddx, ddy = ddx - cx, ddy - cy
    along = ddx if long_x else ddy
    sgn = 1 if along >= 0 else -1
    end = sgn * (W / 2 - rim / 2)
    b.cyl("Bath drain", (sgn * (iw / 2 - 0.12), 0, 0.148), 0.045, 0.01, t["chrome"], r)
    b.cyl("Overflow plate", (sgn * (iw / 2 - 0.01), 0, 0.40), 0.035, 0.01, t["chrome"], r, axis="X")
    b.cyl("Bath mixer body", (end, 0, 0.52), 0.035, 0.06, t["chrome"], r)
    b.tube(
        "Bath spout",
        [(end, 0, 0.52), (end, 0, 0.60), (end - sgn * 0.15, 0, 0.60)],
        0.02,
        t["chrome"],
        r,
    )
    for s in (-1, 1):
        b.cyl("Bath tap handle", (end, s * 0.10, 0.54), 0.03, 0.05, t["chrome"], r)
    b.tube(
        "Shower hose",
        [(end, 0.05, 0.52), (end - sgn * 0.1, 0.16, 0.52), (end - sgn * 0.25, 0.14, 0.51)],
        0.012,
        t["chrome"],
        r,
    )
    b.box("Hand shower", (end - sgn * 0.32, 0.13, 0.515), (0.16, 0.05, 0.03), t["chrome"], r, 0.012)
    # bath caddy across the tub with soap and a sponge
    b.box("Bath caddy", (-sgn * W * 0.12, 0, 0.515), (0.16, D + 0.02, 0.025), t["oak"], r, 0.01)
    b.box("Soap bar", (-sgn * W * 0.12, D * 0.14, 0.54), (0.08, 0.05, 0.03), t["cushion"], r, 0.012)
    b.sphere("Bath sponge", (-sgn * W * 0.12, -D * 0.14, 0.56), 0.05, t["duvet"], r, (1, 1.3, 0.7))
    # shower-curtain rail along the open long side, curtain gathered at the tap end
    open_side = opposite(it.get("wall", "bottom"))
    toward = (open_side == "top") if long_x else (open_side == "left")
    rail_y = (1 if toward else -1) * (D / 2 + 0.03)
    b.cyl("Curtain rail", (0, rail_y, 0.80), 0.014, W, t["chrome"], r, axis="X")
    for sx in (-1, 1):  # free-standing rail: a chrome post at each end, on the floor
        b.cyl("Curtain rail post", (sx * W / 2, rail_y, 0.40), 0.014, 0.80, t["chrome"], r)
    for k in range(10):  # overlapping folds read as one gathered curtain from above
        px = end - sgn * (0.05 + k * 0.03)
        b.cyl(
            "Gathered shower curtain",
            (px, rail_y + (0.018 if k % 2 else -0.018), 0.60),
            0.036,
            0.40,
            t["curtain"],
            r,
        )
    return long_x


def bath_mat(tub, room, others, t):
    """A mat along the tub's open long side, kept clear of every other fixture."""
    x, y, w, h = tub["bbox"]
    rx, ry, rw, rh = room["bbox"]
    if w >= h:
        mw, mh = min(w * 0.55, 70), 34
        up = y - ry > ry + rh - (y + h)
        my = y - mh - 6 if up else y + h + 6
        rect = [x + w / 2 - mw / 2, my, mw, mh]
    else:
        mw, mh = 34, min(h * 0.55, 70)
        left = x - rx > rx + rw - (x + w)
        mx = x - mw - 6 if left else x + w + 6
        rect = [mx, y + h / 2 - mh / 2, mw, mh]
    for o in others:
        ox, oy, ow, oh = o["bbox"]
        if not (
            rect[0] + rect[2] < ox
            or ox + ow < rect[0]
            or rect[1] + rect[3] < oy
            or oy + oh < rect[1]
        ):
            return
    cx, cy, W, D = world_box(rect)
    b.box("Bath mat", (cx, cy, 0.045), (W, D, 0.018), t["bathmat"], None, 0.012)


def basin(it, room, t, mirror_bb):
    x, y, w, h = it["bbox"]
    cx, cy, W, D = world_box(it["bbox"])
    rad = max(0.17, min(0.28, W / 2))
    wall = "top"
    if mirror_bb:
        mx, my, mw, mh = mirror_bb
        wall = "top" if my + mh / 2 < y + h / 2 else "bottom"
    r = b.root("Pedestal washbasin", (cx, cy, 0))
    r.rotation_euler.z = ROT[wall]
    b.lathe(
        "Washbasin bowl",
        [(0.52, rad * 0.35), (0.60, rad * 0.8), (0.68, rad * 1.0), (0.72, rad * 1.0)],
        t["ceramic"],
        r,
    )
    b.lathe("Pedestal column", [(0.0, 0.13), (0.1, 0.09), (0.52, 0.08)], t["ceramic"], r)
    b.torus("Basin rim", (0, 0, 0.72), rad * 0.92, 0.03, t["ceramic"], r)
    b.cyl("Basin interior", (0, -0.01, 0.70), rad * 0.80, 0.01, t["water"], r)
    b.cyl("Basin drain", (0, -0.01, 0.706), 0.03, 0.006, t["chrome"], r)
    b.cyl("Basin tap body", (0, rad * 0.95, 0.80), 0.03, 0.16, t["chrome"], r)
    b.tube(
        "Basin tap spout",
        [(0, rad * 0.95, 0.87), (0, rad * 0.45, 0.87), (0, rad * 0.4, 0.83)],
        0.018,
        t["chrome"],
        r,
    )
    b.box("Tap lever", (0.06, rad * 0.95, 0.89), (0.10, 0.02, 0.015), t["chrome"], r, 0.005)
    return wall


def mirror(bb, room, t):
    """Wall mirror on the room face of the partition, below the wall top."""
    x, y, w, h = bb
    rx, ry, rw, rh = room["bbox"]
    cx, _cy, W, _D = world_box(bb)
    wy = ry if y + h / 2 < ry + rh / 2 else ry + rh
    _, wyw = xy((0, wy))
    inward = -1 if wy == ry else 1
    yy = wyw + inward * 0.06
    b.box("Mirror frame", (cx, yy, 0.70), (W, 0.07, 0.26), t["chrome"], None, 0.01)
    b.box(
        "Wall mirror glass",
        (cx, yy + inward * 0.036, 0.70),
        (W - 0.03, 0.006, 0.23),
        t["mirror"],
        None,
        0,
    )
    b.box(
        "Mirror shelf",
        (cx, yy + inward * 0.09, 0.56),
        (W * 0.8, 0.12, 0.02),
        t["ceramic"],
        None,
        0.006,
    )
    b.cyl(
        "Toothbrush cup", (cx - W * 0.25, yy + inward * 0.09, 0.61), 0.035, 0.09, t["duvet"], None
    )
    b.cyl("Toothbrush", (cx - W * 0.25, yy + inward * 0.09, 0.69), 0.008, 0.10, t["red"], None)


def bath_cabinet(it, t):
    back = it.get("wall", "top")
    r, W, D = oriented("Bathroom cabinet", it["bbox"], back)
    b.box("Vanity cabinet", (0, 0, 0.22), (W, D, 0.44), t["white_lacquer"], r, 0.02)
    b.box("Vanity stone top", (0, 0, 0.455), (W + 0.02, D + 0.02, 0.03), t["stone"], r, 0.01)
    for s in (-1, 1):
        b.box(
            "Cabinet pull",
            (s * W * 0.12, -D / 2 - 0.012, 0.36),
            (0.12, 0.02, 0.02),
            t["chrome"],
            r,
            0.006,
        )
    b.cyl("Soap dispenser", (-W * 0.3, 0, 0.53), 0.035, 0.12, t["ceramic"], r)
    b.cyl("Dispenser pump", (-W * 0.3, 0, 0.61), 0.012, 0.05, t["chrome"], r)
    b.box("Folded hand towel", (W * 0.18, 0, 0.50), (W * 0.35, D * 0.6, 0.06), t["towel"], r, 0.02)


def towel_rail(it, room, t):
    """Free-standing towel stand; the bath towel is draped over its two bars."""
    x, y, w, h = it["bbox"]
    cx, cy, W, D = world_box(it["bbox"])
    r = b.root("Towel stand", (cx, cy, 0))
    if h > w:
        r.rotation_euler.z = math.pi / 2
        W, D = D, W
    W, D = max(W, 0.34), max(D, 0.26)
    for s in (-1, 1):
        b.box("Towel stand side", (s * W / 2, 0, 0.33), (0.025, D, 0.025), t["chrome"], r, 0.006)
        for q in (-1, 1):
            b.cyl("Towel stand leg", (s * W / 2, q * D / 2, 0.30), 0.013, 0.60, t["chrome"], r)
    for q in (-1, 1):
        b.cyl("Towel bar", (0, q * D / 2, 0.60), 0.016, W, t["chrome"], r, axis="X")
    b.box("Draped bath towel", (0, 0, 0.62), (W * 0.9, D + 0.05, 0.02), t["towel"], r, 0.01)
    for q in (-1, 1):
        b.box(
            "Towel hanging side",
            (0, q * (D / 2 + 0.035), 0.45),
            (W * 0.9, 0.02, 0.32),
            t["towel"],
            r,
            0.01,
        )
    b.box("Towel woven band", (0, -D * 0.25, 0.632), (W * 0.9, 0.035, 0.004), t["paper"], r, 0)


def counter(it, t, room):
    x, y, w, h = it["bbox"]
    cx, cy, W, D = world_box(it["bbox"])
    back = it.get("wall", "top")
    b.box("Base cabinet", (cx, cy, 0.25), (W - 0.02, D - 0.02, 0.50), t["sage"], None, 0.012)
    b.box("Stone worktop", (cx, cy, 0.53), (W + 0.02, D + 0.02, 0.05), t["stone"], None, 0.008)
    front = opposite(back)
    n = max(1, round((W if front in ("top", "bottom") else D) / 0.42))
    for j in range(n):
        if front in ("top", "bottom"):
            fx = cx - W / 2 + (j + 0.5) * W / n
            fy = cy + (D / 2 + 0.012) * (1 if front == "top" else -1)
            b.box(
                "Cabinet door", (fx, fy, 0.26), (W / n - 0.03, 0.02, 0.44), t["sage"], None, 0.006
            )
            b.box(
                "Cabinet handle",
                (fx, fy + 0.02 * (1 if front == "top" else -1), 0.44),
                (W / n * 0.4, 0.02, 0.02),
                t["steel"],
                None,
                0.006,
            )
        else:
            fy = cy - D / 2 + (j + 0.5) * D / n
            fx = cx + (W / 2 + 0.012) * (1 if front == "right" else -1)
            b.box(
                "Cabinet door", (fx, fy, 0.26), (0.02, D / n - 0.03, 0.44), t["sage"], None, 0.006
            )
            b.box(
                "Cabinet handle",
                (fx + 0.02 * (1 if front == "right" else -1), fy, 0.44),
                (0.02, D / n * 0.4, 0.02),
                t["steel"],
                None,
                0.006,
            )


def sink(it, t, counters):
    cx, cy, W, D = world_box(it["bbox"])
    z = 0.556
    b.box("Steel sink rim", (cx, cy, z), (W, D, 0.012), t["steel"], None, 0.02)
    b.box(
        "Sink bowl shadow", (cx, cy, z + 0.004), (W * 0.84, D * 0.76, 0.008), t["black"], None, 0.03
    )
    b.box(
        "Sink bowl floor", (cx, cy, z + 0.007), (W * 0.76, D * 0.66, 0.006), t["steel"], None, 0.03
    )
    b.cyl("Sink drain", (cx, cy, z + 0.012), min(W, D) * 0.09, 0.004, t["chrome"], None)
    # tap on the back edge (the wall side of the counter the sink sits in)
    back = next((c.get("wall", "top") for c in counters if _overlap(c["bbox"], it["bbox"])), "top")
    vx, vy = dict(top=(0, 1), bottom=(0, -1), left=(-1, 0), right=(1, 0))[back]
    bx, by = cx + vx * (D / 2 + 0.04 if vy else W / 2 + 0.04), cy + vy * (D / 2 + 0.04 if vy else 0)
    if vx:
        by = cy
    b.cyl("Tap base", (bx, by, z + 0.02), 0.03, 0.03, t["chrome"], None)
    b.tube(
        "Gooseneck tap",
        [
            (bx, by, z),
            (bx, by, z + 0.30),
            (bx - vx * 0.16, by - vy * 0.16, z + 0.30),
            (bx - vx * 0.20, by - vy * 0.20, z + 0.22),
        ],
        0.018,
        t["chrome"],
        None,
    )
    b.box(
        "Dish sponge",
        (cx + W * 0.35, cy - D * 0.3, z + 0.02),
        (0.08, 0.05, 0.03),
        t["cushion"],
        None,
        0.01,
    )


def hob(it, t):
    cx, cy, W, D = world_box(it["bbox"])
    z = 0.556
    b.box("Black gas hob", (cx, cy, z), (W, D, 0.012), t["black_glass"], None, 0.01)
    r = min(W, D) * 0.18
    for sx in (-0.25, 0.25):
        for sy in (-0.25, 0.25):
            px, py = cx + sx * W, cy + sy * D
            b.cyl("Burner crown", (px, py, z + 0.012), r * 0.55, 0.018, t["iron"], None)
            b.cyl("Burner cap", (px, py, z + 0.024), r * 0.32, 0.01, t["black"], None)
            for a in range(4):
                ang = a * math.pi / 2 + math.pi / 4
                b.box(
                    "Pan support finger",
                    (px + math.cos(ang) * r * 0.9, py + math.sin(ang) * r * 0.9, z + 0.03),
                    (0.018, 0.018, 0.035),
                    t["iron"],
                    None,
                    0.004,
                ).rotation_euler.z = ang
            b.torus("Pan support ring", (px, py, z + 0.045), r * 1.05, 0.012, t["iron"], None)
    px, py = cx + 0.25 * W, cy + 0.25 * D
    b.lathe(
        "Enamel saucepan",
        [(z + 0.05, r * 0.95), (z + 0.20, r * 1.0), (z + 0.20, r * 0.9), (z + 0.07, r * 0.88)],
        t["pot"],
        None,
        (px, py, 0),
    )
    b.cyl("Saucepan soup", (px, py, z + 0.15), r * 0.87, 0.01, t["cushion"], None)
    b.box(
        "Saucepan handle",
        (px + r * 1.6, py, z + 0.19),
        (r * 1.4, 0.035, 0.025),
        t["black"],
        None,
        0.01,
    )


def appliance(it, t):
    cx, cy, W, D = world_box(it["bbox"])
    if it.get("embedded"):
        z = 0.556
        b.box("Countertop microwave", (cx, cy, z + 0.14), (W, D, 0.28), t["black"], None, 0.02)
        b.box(
            "Microwave top panel",
            (cx, cy, z + 0.285),
            (W * 0.96, D * 0.9, 0.008),
            t["iron"],
            None,
            0.01,
        )
        for j in range(5):
            b.box(
                "Microwave vent slot",
                (cx - W * 0.3 + j * W * 0.15, cy + D * 0.25, z + 0.29),
                (W * 0.08, D * 0.25, 0.004),
                t["black"],
                None,
                0,
            )
        return
    b.box("Kitchen pedal bin", (cx, cy, 0.30), (W, D, 0.60), t["steel"], None, 0.03)
    b.box("Bin lid", (cx, cy, 0.61), (W * 1.02, D * 1.02, 0.03), t["black"], None, 0.015)
    b.box("Lid hinge", (cx, cy + D * 0.4, 0.63), (W * 0.6, 0.03, 0.02), t["black"], None, 0.006)


def fridge(it, t):
    back = it.get("wall", "right")
    r, W, D = oriented("French-door fridge", it["bbox"], back)
    b.box("Fridge cabinet", (0, 0, 0.50), (W, D, 1.00), t["steel"], r, 0.03)
    b.box(
        "Fridge top panel",
        (0, 0.02, 1.005),
        (W * 0.96, D * 0.9, 0.012),
        t["black"],
        r,
        0.01,
    )
    b.box("Fridge door gap", (0, -D / 2 + 0.03, 1.005), (0.012, 0.06, 0.02), t["black"], r, 0)
    for s in (-1, 1):
        b.box(
            "Fridge door",
            (s * W / 4, -D / 2 - 0.015, 0.47),
            (W / 2 - 0.02, 0.03, 0.84),
            t["steel"],
            r,
            0.01,
        )
        b.box(
            "Fridge handle",
            (s * 0.06, -D / 2 - 0.07, 0.60),
            (0.03, 0.05, 0.50),
            t["chrome"],
            r,
            0.01,
        )
    b.box(
        "Fruit basket on fridge",
        (W * 0.15, 0.05, 1.04),
        (W * 0.35, D * 0.3, 0.06),
        t["oak"],
        r,
        0.02,
    )


def chopping_board(counters, avoid, t):
    for c in sorted(counters, key=lambda c: -c["bbox"][2] * c["bbox"][3]):
        x, y, w, h = c["bbox"]
        for f in (0.5, 0.3, 0.7, 0.15, 0.85):
            if w >= h:
                bb = [x + w * f - 22, y + h / 2 - 14, 44, 28]
            else:
                bb = [x + w / 2 - 14, y + h * f - 22, 28, 44]
            if all(not _overlap(bb, a, 4) for a in avoid):
                cx, cy, W, D = world_box(bb)
                b.box("Chopping board", (cx, cy, 0.565), (W, D, 0.02), t["oak"], None, 0.01)
                for j in range(3):
                    off = (j - 1) * min(W, D) * 0.25
                    b.sphere("Tomato", (cx + off, cy + off * 0.3, 0.60), 0.045, t["red"], None)
                b.box(
                    "Chef knife",
                    (cx - W * 0.1, cy - D * 0.32, 0.58),
                    (W * 0.7, 0.03, 0.01),
                    t["steel"],
                    None,
                    0.004,
                )
                return


def rug(it, t):
    cx, cy, W, D = world_box(it["bbox"])
    b.box("Rug border", (cx, cy, 0.036), (W, D, 0.012), t["rug_border"], None, 0.004)
    b.box("Woven rug", (cx, cy, 0.040), (W - 0.12, D - 0.12, 0.012), t["rug"], None, 0.004)


def sofa(it, t, seats=None):
    r, W, D = oriented("Sofa", it["bbox"], it.get("wall", "bottom"))
    seats = seats or it.get("seats", 3)
    arm = min(0.14, W * 0.12)
    back = min(0.16, D * 0.3)
    b.box("Sofa plinth", (0, 0, 0.10), (W, D, 0.20), t["sofa"], r, 0.03)
    b.box("Sofa backrest", (0, D / 2 - back / 2, 0.36), (W, back, 0.46), t["sofa"], r, 0.05)
    for s in (-1, 1):
        b.box("Sofa arm", (s * (W / 2 - arm / 2), -0.0, 0.29), (arm, D, 0.30), t["sofa"], r, 0.05)
    inner = W - 2 * arm
    sw = inner / seats
    for j in range(seats):
        sx = -inner / 2 + (j + 0.5) * sw
        b.box(
            "Seat cushion",
            (sx, -back / 2, 0.25),
            (sw - 0.02, D - back - 0.02, 0.12),
            t["sofa"],
            r,
            0.05,
        )
        b.box(
            "Back cushion",
            (sx, D / 2 - back - 0.06, 0.40),
            (sw - 0.03, 0.12, 0.30),
            t["sofa"],
            r,
            0.05,
        )
    if seats >= 2:
        for s in (-1, 1):
            c = b.box(
                "Throw pillow",
                (s * (inner / 2 - 0.14), D / 2 - back - 0.14, 0.42),
                (0.22, 0.10, 0.22),
                t["cushion"],
                r,
                0.04,
            )
            c.rotation_euler.x = -0.4


def bookshelf(it, t):
    back = it.get("wall", "left")
    r, W, D = oriented("Open bookcase", it["bbox"], back)
    n = max(3, it.get("shelves", 4))
    side = 0.03
    b.box("Bookcase back", (0, D / 2 - 0.015, 0.30), (W, 0.03, 0.60), t["walnut"], r, 0.005)
    b.box("Bookcase base", (0, 0, 0.02), (W, D, 0.04), t["walnut"], r, 0.005)
    colours = [
        (150, 44, 40),
        (40, 70, 120),
        (200, 170, 90),
        (60, 110, 80),
        (230, 225, 210),
        (90, 60, 110),
    ]
    for j in range(n + 1):
        x = -W / 2 + j * W / n
        b.box("Bookcase divider", (x, 0, 0.30), (side, D, 0.60), t["walnut"], r, 0.005)
    k = 0
    for j in range(n):
        x0 = -W / 2 + j * W / n + side
        cell = W / n - 2 * side
        nb = max(3, int(cell / 0.045))
        for q in range(nb):
            k += 1
            bw = cell / nb * 0.9
            hgt = 0.34 + 0.12 * ((k * 7) % 5) / 4
            col = colours[(k * 5 + j) % len(colours)]
            mat = _m(f"book{col}", lambda col=col: b.mat(f"Book cover {col}", col, 0.6))
            b.box(
                "Standing book",
                (x0 + (q + 0.5) * cell / nb, -0.02, 0.04 + hgt / 2),
                (bw, D * 0.8, hgt),
                mat,
                r,
                0.004,
            )


def tv_unit(it, t):
    back = it.get("wall", "top")
    r, W, D = oriented("TV unit", it["bbox"], back)
    b.box("TV cabinet", (0, 0, 0.16), (W, D, 0.32), t["oak"], r, 0.02)
    for s in (-1, 1):
        b.box(
            "TV cabinet drawer",
            (s * W / 4, -D / 2 - 0.01, 0.16),
            (W / 2 - 0.04, 0.02, 0.22),
            t["oak"],
            r,
            0.006,
        )
    b.box("TV stand foot", (0, D * 0.15, 0.33), (W * 0.35, D * 0.35, 0.02), t["black"], r, 0.006)
    b.box("TV neck", (0, D * 0.2, 0.40), (0.06, 0.04, 0.14), t["black"], r, 0.006)
    tv = b.box(
        "Flat-screen TV", (0, D * 0.22, 0.68), (W * 0.92, 0.07, 0.56), t["black_glass"], r, 0.01
    )
    tv.rotation_euler.x = -0.45  # tilted back so the screen faces the overhead view
    pic = b.box(
        "TV picture", (0, D * 0.22 - 0.036, 0.68), (W * 0.86, 0.004, 0.50), t["tv_picture"], r, 0
    )
    pic.rotation_euler.x = tv.rotation_euler.x
    # rotate the picture about the TV's centre so it stays on the screen face
    pic.location.y = D * 0.22 - 0.036 * math.cos(tv.rotation_euler.x)
    pic.location.z = 0.68 - 0.036 * math.sin(tv.rotation_euler.x)
    b.box("Soundbar", (0, -D * 0.2, 0.36), (W * 0.55, 0.08, 0.06), t["black"], r, 0.02)
    b.box("TV remote", (W * 0.35, -D * 0.2, 0.33), (0.05, 0.14, 0.015), t["black"], r, 0.006)


def dining(table, chairs, t):
    x, y, w, h = table["bbox"]
    if chairs:
        cxs = [c["bbox"][0] + c["bbox"][2] / 2 for c in chairs]
        cys = [c["bbox"][1] + c["bbox"][3] / 2 for c in chairs]
        ymid = sum(cys) / len(cys)
        top = [c for c in cys if c < ymid]
        bot = [c for c in cys if c >= ymid]
        x0, x1 = min(cxs) - 22, max(cxs) + 22
        y0 = (max(top) + 20) if top else y - 8
        y1 = (min(bot) - 20) if bot else y + h + 8
        y0, y1 = min(y0, y), max(y1, y + h)
        x0, x1 = min(x0, x), max(x1, x + w)
    else:
        x0, y0, x1, y1 = x, y, x + w, y + h
    cx, cy, W, D = world_box([x0, y0, x1 - x0, y1 - y0])
    top_z = 0.50
    b.box("Dining table top", (cx, cy, top_z), (W, D, 0.045), t["walnut"], None, 0.015)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.box(
                "Table leg",
                (cx + sx * (W / 2 - 0.07), cy + sy * (D / 2 - 0.07), top_z / 2),
                (0.05, 0.05, top_z),
                t["walnut"],
                None,
                0.01,
            )
    b.box(
        "Table runner", (cx, cy, top_z + 0.025), (W * 0.7, D * 0.25, 0.005), t["linen"], None, 0.002
    )
    ox, oy, _, _ = world_box(table["bbox"])
    b.lathe(
        "Fruit bowl",
        [(top_z + 0.03, 0.05), (top_z + 0.06, 0.12), (top_z + 0.10, 0.16)],
        t["ceramic"],
        None,
        (ox, oy, 0),
    )
    for j, col in enumerate(((200, 40, 30), (230, 170, 40), (120, 160, 50), (200, 40, 30))):
        mat = _m(f"fruit{col}", lambda col=col: b.mat(f"Fruit skin {col}", col, 0.35))
        a = j * math.pi / 2
        b.sphere(
            "Fruit",
            (ox + math.cos(a) * 0.06, oy + math.sin(a) * 0.06, top_z + 0.11),
            0.045,
            mat,
            None,
        )
    for c in chairs:
        px, py, _, _ = world_box(c["bbox"])
        # chair faces the table; its back is on the far side
        dy = 1 if py > cy else -1
        r = b.root("Dining chair", (px, py + dy * 0.04, 0))
        if dy < 0:
            r.rotation_euler.z = math.pi
        b.box("Chair seat", (0, 0, 0.30), (0.34, 0.32, 0.04), t["maple"], r, 0.012)
        b.box("Chair seat pad", (0, -0.01, 0.33), (0.29, 0.27, 0.03), t["cushion"], r, 0.012)
        b.box("Chair back rail", (0, 0.15, 0.52), (0.34, 0.03, 0.10), t["maple"], r, 0.01)
        for sx in (-1, 1):
            b.box(
                "Chair back post", (sx * 0.15, 0.15, 0.40), (0.03, 0.03, 0.30), t["maple"], r, 0.006
            )
            for sy in (-1, 1):
                b.box(
                    "Chair leg",
                    (sx * 0.14, sy * 0.13, 0.14),
                    (0.03, 0.03, 0.28),
                    t["maple"],
                    r,
                    0.006,
                )
        # a place setting in front of each chair
        b.cyl("Dinner plate", (0, -0.26, top_z + 0.03), 0.09, 0.012, t["ceramic"], r)


def bed(it, t):
    r, W, D = oriented("Bed", it["bbox"], it.get("head", "top"))
    hb = 0.07
    b.box("Bed frame", (0, 0, 0.12), (W, D, 0.24), t["walnut"], r, 0.02)
    b.box("Upholstered headboard", (0, D / 2 - hb / 2, 0.40), (W, hb, 0.80), t["walnut"], r, 0.02)
    b.box("Mattress", (0, -hb / 2, 0.31), (W - 0.06, D - hb - 0.04, 0.16), t["linen"], r, 0.05)
    dd = (D - hb) * 0.62
    b.box("Duvet", (0, -D / 2 + dd / 2 + 0.01, 0.42), (W - 0.02, dd, 0.08), t["duvet"], r, 0.04)
    b.box("Duvet fold", (0, -D / 2 + dd + 0.02, 0.44), (W - 0.02, 0.10, 0.08), t["linen"], r, 0.04)
    # a wide recovered bed footprint gets a pillow per ~0.6 units, not two giant ones
    n = max(it.get("pillows", 2), round((W - 0.16) / 0.6))
    pw = (W - 0.16) / n
    for j in range(n):
        px = -W / 2 + 0.08 + (j + 0.5) * pw
        b.box("Pillow", (px, D / 2 - hb - 0.16, 0.44), (pw - 0.06, 0.24, 0.10), t["linen"], r, 0.05)


def nightstand(it, t):
    cx, cy, W, D = world_box(it["bbox"])
    b.box("Nightstand", (cx, cy, 0.20), (W, D, 0.40), t["oak"], None, 0.02)
    b.box("Nightstand drawer line", (cx, cy, 0.403), (W * 0.9, 0.006, 0.004), t["walnut"], None, 0)
    if it.get("lamp", True):
        rr = min(W, D) * 0.32
        b.cyl("Lamp base", (cx, cy + D * 0.1, 0.44), rr * 0.4, 0.08, t["ceramic"], None)
        b.lathe(
            "Lamp shade", [(0.52, rr), (0.66, rr * 0.75)], t["shade"], None, (cx, cy + D * 0.1, 0)
        )
    b.box(
        "Bedside book",
        (cx - W * 0.18, cy - D * 0.2, 0.415),
        (W * 0.35, D * 0.3, 0.03),
        t["red"],
        None,
        0.006,
    )


def wardrobe(it, t):
    """Cut-away wardrobe (like the walls): open top shows the rail and hanging clothes."""
    back = it.get("wall", "right")
    r, W, D = oriented("Wardrobe", it["bbox"], back)
    th = 0.035
    b.box("Wardrobe back", (0, D / 2 - th / 2, 0.40), (W, th, 0.80), t["oak"], r, 0.006)
    for s in (-1, 1):
        b.box("Wardrobe side", (s * (W / 2 - th / 2), 0, 0.40), (th, D, 0.80), t["oak"], r, 0.006)
    b.box("Wardrobe floor", (0, 0, 0.04), (W, D, 0.08), t["oak"], r, 0.006)
    for s in (-1, 1):
        b.box(
            "Wardrobe door",
            (s * W / 4, -D / 2 + th / 2, 0.40),
            (W / 2 - 0.02, th, 0.80),
            t["oak"],
            r,
            0.006,
        )
        b.box(
            "Wardrobe knob",
            (s * 0.05, -D / 2 - 0.02, 0.45),
            (0.02, 0.03, 0.12),
            t["steel"],
            r,
            0.006,
        )
    b.cyl("Clothes rail", (0, 0.02, 0.70), 0.012, W - 2 * th, t["chrome"], r, axis="X")
    cols = [
        (40, 52, 80),
        (160, 40, 44),
        (226, 222, 210),
        (70, 110, 90),
        (190, 150, 90),
        (60, 60, 64),
    ]
    n = max(4, int((W - 2 * th) / 0.07))
    for k in range(n):
        px = -W / 2 + th + (k + 0.5) * (W - 2 * th) / n
        col = cols[(k * 7) % len(cols)]
        mat = _m(f"garment{col}", lambda col=col: surface(f"Garment {col}", col, 0.95, 160, 0.04))
        b.box("Hanger", (px, 0.02, 0.705), (0.012, D * 0.7, 0.02), t["walnut"], r, 0.004)
        b.box("Hanging garment", (px, 0.02, 0.45), (0.035, D * 0.66, 0.48), mat, r, 0.012)


def rack(it, t):
    x, y, w, h = it["bbox"]
    cx, cy, W, D = world_box(it["bbox"])
    z = 0.72
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.box(
                "Rack upright",
                (cx + sx * (W / 2 - 0.02), cy + sy * (D / 2 - 0.02), z / 2 + 0.02),
                (0.04, 0.04, z + 0.04),
                t["rack"],
                None,
                0.004,
            )
    for zz in (0.08, 0.36, z - 0.01):
        b.box("Rack shelf", (cx, cy, zz), (W, D, 0.02), t["rack"], None, 0.004)
        for sx in (-1, 1):
            b.box(
                "Shelf edge beam",
                (cx + sx * (W / 2 - 0.015), cy, zz + 0.02),
                (0.03, D, 0.03),
                t["rack"],
                None,
                0.004,
            )
    covered = []
    for bn in it.get("bins", []):
        if max(bn["rgb"]) < 110:
            continue  # an outline fragment, not a coloured bin
        bx, by, bw, bh = world_box(bn["bbox"])
        col = tuple(int(v) for v in bn["rgb"])
        sat = tuple(
            int(max(0, min(255, 128 + (v - sum(col) / 3) * 2.4 + (sum(col) / 3 - 128))))
            for v in col
        )
        mat = _m(f"bin{sat}", lambda sat=sat: b.mat(f"Plastic storage bin {sat}", sat, 0.4))
        b.box("Storage bin", (bx, by, z + 0.11), (bw - 0.01, bh - 0.01, 0.2), mat, None, 0.02)
        b.box("Bin lid", (bx, by, z + 0.215), (bw + 0.006, bh + 0.006, 0.02), mat, None, 0.008)
        b.box(
            "Bin label",
            (bx, by - bh * 0.25, z + 0.227),
            (bw * 0.5, bh * 0.18, 0.002),
            t["paper"],
            None,
            0,
        )
        covered.append(bn["bbox"])
    long_y = h >= w
    if long_y:
        start = max((q[1] + q[3] for q in covered), default=y)
        span = y + h - start
    else:
        start = max((q[0] + q[2] for q in covered), default=x)
        span = x + w - start
    n = max(1, round(span / 40))
    for j in range(n):
        seg = (span - 6) / n
        if long_y:
            bb = [x + 6, start + 3 + j * seg, w - 12, seg - 5]
        else:
            bb = [start + 3 + j * seg, y + 6, seg - 5, h - 12]
        if bb[2] < 10 or bb[3] < 10:
            continue
        bx, by, bw, bh = world_box(bb)
        b.box("Archive box", (bx, by, z + 0.10), (bw, bh, 0.19), t["kraft"], None, 0.008)
        b.box(
            "Archive box lid",
            (bx, by, z + 0.20),
            (bw + 0.012, bh + 0.012, 0.025),
            t["kraft"],
            None,
            0.006,
        )
        b.box(
            "Archive box label",
            (bx, by, z + 0.214),
            (bw * 0.45, bh * 0.35, 0.002),
            t["paper"],
            None,
            0,
        )


def _clip(a, c):
    """Largest part of box `a` left after cutting away box `c` along one side."""
    x0, y0, x1, y1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    cx0, cy0, cx1, cy1 = c[0], c[1], c[0] + c[2], c[1] + c[3]
    options = [
        [max(x0, cx1), y0, x1, y1],
        [x0, y0, min(x1, cx0), y1],
        [x0, max(y0, cy1), x1, y1],
        [x0, y0, x1, min(y1, cy0)],
    ]
    best = max(options, key=lambda q: max(0, q[2] - q[0]) * max(0, q[3] - q[1]))
    return [best[0], best[1], best[2] - best[0], best[3] - best[1]]


def _overlap(a, c, pad=0):
    return not (
        a[0] + a[2] + pad < c[0]
        or c[0] + c[2] + pad < a[0]
        or a[1] + a[3] + pad < c[1]
        or c[1] + c[3] + pad < a[1]
    )


FLOORS = dict(
    bathroom=lambda m: tiles(
        "Bathroom mosaic tiles", (236, 238, 238), (226, 230, 232), (150, 152, 150), 0.16
    ),
    kitchen=lambda m: tiles(
        "Kitchen floor tiles", (206, 200, 190), (196, 190, 180), (120, 116, 110), 0.34, 0.3
    ),
    storage=lambda m: _m("storage floor", lambda: b.pbr("Concrete048", (170, 168, 160), 1.2)),
    bedroom=lambda m: m["maple"],
    living=lambda m: m["maple"],
)


def furnish(room, t, m):
    kind = room["kind"]
    items = room["items"]
    by_type = {}
    for it in items:
        by_type.setdefault(it["type"], []).append(it)
    built = []

    def done(k, o):
        built.append(dict(type=k, bbox=o["bbox"]))

    if kind == "bathroom":
        mirror_bb = by_type.get("mirror", [{}])[0].get("bbox")
        for it in by_type.get("toilet", []):
            toilet(it, t)
            done("toilet", it)
        for it in by_type.get("bathtub", []):
            bathtub(it, t)
            done("bathtub", it)
            bath_mat(it, room, [o for o in items if o is not it], t)
        for it in by_type.get("basin", []):
            basin(it, room, t, mirror_bb)
            done("washbasin", it)
        for it in by_type.get("vanity", []):
            bath_cabinet(it, t)
            done("bathroom cabinet", it)
        if mirror_bb:
            mirror(mirror_bb, room, t)
            built.append(dict(type="wall mirror", bbox=mirror_bb))
        for it in by_type.get("towel_rail", []):
            towel_rail(it, room, t)
            done("towel rail", it)
    elif kind == "kitchen":
        counters = by_type.get("counter", [])
        for it in counters:
            counter(it, t, room)
            done("base cabinets + worktop", it)
        for it in by_type.get("sink", []):
            sink(it, t, counters)
            done("sink", it)
        for it in by_type.get("hob", []):
            for sk in by_type.get("sink", []):
                if _overlap(it["bbox"], sk["bbox"], -1):
                    # the source draws the sink over the hob's corner; keep them apart
                    it = dict(it, bbox=_clip(it["bbox"], sk["bbox"]))
            hob(it, t)
            done("gas hob", it)
        for it in by_type.get("appliance", []):
            appliance(it, t)
            done("microwave" if it.get("embedded") else "pedal bin", it)
        for it in by_type.get("fridge", []):
            fridge(it, t)
            done("fridge", it)
        avoid = [it["bbox"] for k in ("sink", "hob", "appliance") for it in by_type.get(k, [])]
        chopping_board(counters, avoid, t)
    elif kind == "living":
        for it in by_type.get("rug", []):
            rug(it, t)
            done("rug", it)
        for it in by_type.get("sofa", []):
            sofa(it, t)
            done("sofa", it)
        for it in by_type.get("armchair", []):
            sofa(it, t, seats=1)
            done("armchair", it)
        for it in by_type.get("bookshelf", []):
            bookshelf(it, t)
            done("bookcase", it)
        for it in by_type.get("tv_unit", []):
            tv_unit(it, t)
            done("TV unit", it)
        chairs = by_type.get("chair", [])
        for it in by_type.get("table", []):
            dining(it, chairs, t)
            done("dining table", it)
        for it in chairs:
            done("dining chair", it)
    elif kind == "bedroom":
        for it in by_type.get("bed", []):
            bed(it, t)
            done("bed", it)
        for it in by_type.get("nightstand", []):
            nightstand(it, t)
            done("nightstand + lamp" if it.get("lamp") else "nightstand", it)
        for it in by_type.get("wardrobe", []):
            wardrobe(it, t)
            done("wardrobe", it)
    elif kind == "storage":
        for it in by_type.get("rack", []):
            rack(it, t)
            done("steel rack + bins", it)
    return built


def floorplan_scene(P, m, api):
    rec = FURNITURE[P["source_sha256"]]
    assert rec["sample"] == P["sample"], (rec["sample"], P["sample"])
    assert [r["bbox"] for r in rec["rooms"]] == [r["bbox"] for r in P["rooms"]]
    t = mats(m)
    b.box(
        "Cutaway apartment foundation",
        (0, 0, -0.13),
        (12.4, 12.4, 0.26),
        m["pale_concrete"],
        bevel=0.03,
    )
    furnished = []
    for room in rec["rooms"]:
        cx, cy, ww, hh = world_box(room["bbox"])
        b.box("Room floor", (cx, cy, 0.016), (ww, hh, 0.03), FLOORS[room["kind"]](m), bevel=0)
        built = furnish(room, t, m)
        furnished.append(dict(kind=room["kind"], bbox=room["bbox"], objects=built))
    dark_icons = [
        it["bbox"]
        for room in rec["rooms"]
        for it in room["items"]
        if it["type"] in ("hob", "tv_unit", "appliance")
    ]
    dropped = []
    for x, y, w, h in P["wall_rects"]:
        if max(w, h) < 60:
            continue
        interior = any(
            x >= rx + 6 and y >= ry + 6 and x + w <= rx + rw - 6 and y + h <= ry + rh - 6
            for rx, ry, rw, rh in (r["bbox"] for r in P["rooms"])
        )
        if interior and any(_overlap([x, y, w, h], d) for d in dark_icons):
            dropped.append([x, y, w, h])
            continue
        cx, cy = xy((x + w / 2, y + h / 2))
        b.box(
            "Source floorplan partition",
            (cx, cy, WALL_H / 2),
            (w * S, h * S, WALL_H),
            m["cream_ptd"],
            bevel=0.012,
        )
    x, y, w, h = P["target_room_bbox"]
    cx, cy = xy((x + w / 2, y + h / 2))
    fade_line(
        "Green room selection",
        rectangle(cx, cy, w * S, h * S, 1.5),
        P["highlight_alpha"],
        api,
        (15, 180, 33),
        0.055,
    )
    return result(
        P["source_prompt"]
        + (
            " Use a detailed furnished cutaway apartment with recognizable functional "
            "fixtures in every room."
        ),
        rooms=P["rooms"],
        furnished_rooms=furnished,
        dropped_icon_partitions=dropped,
        target=P["target_room_type"],
        target_bbox=P["target_room_bbox"],
        frame_cache="all",
    )


BUILDERS = {"furnished_floorplan": floorplan_scene}
