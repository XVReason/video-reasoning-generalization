
from __future__ import annotations

import math
import random

import bpy
import numpy as np
import render_designs as b

TITLES = {
    "D1": "Heritage café dominoes",
    "D2": "Amber & teal acrylic dominoes",
    "D3": "Potter's cobalt dominoes",
    "D4": "Garden timber dominoes",
    "C1": "Uneven artisan chocolate tablets",
    "C2": "Chocolate-coated wafer fingers",
    "C3": "Sourdough & sea-salt chocolate",
    "C4": "Painted praline batons",
    "P1": "Refurbished keypad phones",
    "P2": "Modern refurbishment bench",
    "P3": "Transparent engineering phones",
    "P4": "Rugged field phones",
    "R1": "Film-set camera dolly",
    "R2": "Tracked pool cleaner",
    "R3": "Miniature street sweeper",
    "R4": "Canal narrowboat",
}

DETAILS = {
    "D1": "Layered cream faces and dark wood backs, recessed pips and brass pins on a café table.",
    "D2": "Polished translucent acrylic with opaque pip wells and coloured transmission on stone.",
    "D3": "Glazed cream stoneware, cobalt pip wells and exposed clay beside pottery tools.",
    "D4": "Oversized timber tiles with routed pips and visible grain in a garden setting.",
    "C1": "Asymmetric moulded segments, embossed emblems and folded foil on a packing bench.",
    "C2": "Rounded chocolate coating and exposed wafer layers on a pastry board.",
    "C3": "Moulded dark chocolate with sourdough inclusions and embedded salt crystals.",
    "C4": "Ridged filled pralines with cocoa-butter decoration beside their mould.",
    "P1": "Sculpted rubber keys, navigation pads, inset LCDs and worn removable shells.",
    "P2": "Slim devices with glass, metal frames, lens assemblies, ports and clear cases.",
    "P3": "Clear rear panels reveal coils, screws, flex circuits and layered internal covers.",
    "P4": "Rubber corner protection, ribbed grips, hardware buttons and recessed cameras.",
    "R1": "A detailed cinema camera rides a wheeled dolly along twin curved rails.",
    "R2": "An articulated tracked cleaner follows a tiled pool route under rippled water.",
    "R3": "A glazed-cab sweeper follows a curved curb with spinning bristle brushes.",
    "R4": "A painted narrowboat with cabin windows and fenders follows a landscaped canal.",
}

DIMS = {
    "D1": (0.80, 0.245, 1.60),
    "D2": (0.80, 0.25, 1.60),
    "D3": (0.86, 0.27, 1.60),
    "D4": (0.80, 0.27, 1.60),
    "C1": (0.83, 0.18, 1.60),
    "C2": (0.49, 0.34, 1.60),
    "C3": (0.95, 0.19, 1.60),
    "C4": (0.61, 0.52, 1.60),
    "P1": (0.69, 0.195, 1.60),
    "P2": (0.78, 0.116, 1.60),
    "P3": (0.755, 0.112, 1.60),
    "P4": (0.84, 0.205, 1.60),
}


def bevel(ob, radius=0.006, segments=3):
    mod = ob.modifiers.new("Fine manufactured edge", "BEVEL")
    mod.width, mod.segments = radius, segments
    ob.modifiers.new("Weighted face normals", "WEIGHTED_NORMAL")
    return ob


def rounded(name, loc, size, material, parent=None, radius=0.07, edge=0.003):
    """Extruded rounded XZ outline."""
    w, d, h = size
    r = min(radius, w * 0.48, h * 0.48)
    outline = []
    for x, z, start in [
        (w / 2 - r, h / 2 - r, 0),
        (-w / 2 + r, h / 2 - r, 90),
        (-w / 2 + r, -h / 2 + r, 180),
        (w / 2 - r, -h / 2 + r, 270),
    ]:
        for a in np.linspace(start, start + 90, 9):
            a = math.radians(a)
            outline.append((x + r * math.cos(a), z + r * math.sin(a)))
    n = len(outline)
    verts = [(x + loc[0], y + loc[1], z + loc[2]) for y in (-d / 2, d / 2) for x, z in outline]
    faces = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))]
    faces += [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)]
    ob = b.mesh(name, verts, faces, material, parent)
    if edge:
        bevel(ob, min(edge, d * 0.18))
    return ob


def surface(name, color, roughness, scale=80, strength=0.10, metal=0, transmission=0):
    mat = b.mat(name, color, roughness, metal, transmission)
    bs = mat.node_tree.nodes.get("Principled BSDF")
    n, links = mat.node_tree.nodes, mat.node_tree.links
    tex = n.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 3
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.18
    ramp.color_ramp.elements[0].color = b.rgba(tuple(int(v * 0.82) for v in color))
    ramp.color_ramp.elements[1].position = 0.84
    ramp.color_ramp.elements[1].color = b.rgba(color)
    links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bs.inputs["Base Color"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.006
    bump.inputs["Strength"].default_value = strength
    links.new(tex.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    return mat


def wood(name, color=(85, 49, 26), axis=(5, 5, 0.32), rough=0.42):
    mat = b.mat(name, color, rough)
    n, links = mat.node_tree.nodes, mat.node_tree.links
    tc = n.new("ShaderNodeTexCoord")
    scale = n.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = axis
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 5
    noise.inputs["Detail"].default_value = 4
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = b.rgba(tuple(int(v * 0.42) for v in color))
    ramp.color_ramp.elements[1].color = b.rgba(color)
    links.new(tc.outputs["Generated"], scale.inputs[0])
    links.new(scale.outputs["Vector"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], n.get("Principled BSDF").inputs["Base Color"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.13
    bump.inputs["Distance"].default_value = 0.009
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], n.get("Principled BSDF").inputs["Normal"])
    return mat


def screw(parent, x, y, z, mat, radius=0.014):
    b.cyl("Recessed screw head", (x, y, z), radius, 0.006, mat, parent, "Y", 16)
    b.box(
        "Screw slot",
        (x, y - 0.004, z),
        (radius * 1.25, 0.002, 0.0025),
        b.mat("Slot", (15, 18, 20)),
        parent,
        0,
    )


def pip_layout(n):
    return {
        0: [],
        1: [(0, 0)],
        2: [(-1, -1), (1, 1)],
        3: [(-1, -1), (0, 0), (1, 1)],
        4: [(-1, -1), (-1, 1), (1, -1), (1, 1)],
        5: [(-1, -1), (-1, 1), (0, 0), (1, -1), (1, 1)],
        6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)],
    }[n]


def recesses(body, spots, front, pipmat, parent, radius):
    """Cut actual spherical wells as a single Boolean, then add recessed dark cups."""
    cutters = []
    for x, z in spots:
        cut = b.sphere("Pip cutting tool", (x, front - 0.015, z), radius, None)
        cutters.append(cut)
    if not cutters:
        return
    bpy.ops.object.select_all(action="DESELECT")
    for ob in cutters:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = cutters[0]
    bpy.ops.object.join()
    cutter = bpy.context.object
    bpy.context.view_layer.objects.active = body
    mod = body.modifiers.new("Genuinely recessed pip wells", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)
    # Concave spherical cap sits behind the face, inside the cut.
    for x, z in spots:
        verts = [(x, front + radius - 0.017, z)]
        rings = 6
        for j in range(1, rings + 1):
            rr = radius * 0.91 * j / rings
            yy = front - 0.015 + math.sqrt(radius * radius - rr * rr) - 0.001
            for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                verts.append((x + rr * math.cos(a), yy, z + rr * math.sin(a)))
        faces = [(0, 1 + k, 1 + (k + 1) % 24) for k in range(24)]
        for j in range(rings - 1):
            for k in range(24):
                a = 1 + j * 24 + k
                aa = 1 + j * 24 + (k + 1) % 24
                faces.append((a, aa, aa + 24, a + 24))
        ob = b.mesh("Dark concave pip inlay", verts, faces, pipmat, parent)
        for face in ob.data.polygons:
            face.use_smooth = True


def domino(kind, index, parent):
    w, d, h = DIMS[kind]
    brass = b.mat("Aged brass", (165, 119, 54), 0.28, 0.8)
    black = b.mat("Pip enamel", (15, 18, 18), 0.32)
    if kind == "D1":
        back = wood(f"Ebony back {index}", (54 + index, 37 + index // 2, 25))
        rounded("Dark timber back", (0, 0.065, h / 2), (w, d - 0.13, h), back, parent, 0.035)
        face = surface(
            f"Aged cream {index}", (232 - index, 222 - index, 195 - index), 0.29, 35, 0.08
        )
        body = rounded("Cream domino face", (0, -0.055, h / 2), (w, 0.135, h), face, parent, 0.035)
        front = -0.1225
        b.tube(
            "Layer seam",
            [(-w / 2 - 0.001, 0.006, 0.06), (-w / 2 - 0.001, 0.006, h - 0.06)],
            0.004,
            black,
            parent,
        )
    elif kind == "D2":
        color = (204, 120, 45) if index % 3 != 1 else (31, 139, 142)
        acrylic = b.mat(f"Tinted optical acrylic {index % 3}", color, 0.12, transmission=0.78)
        acrylic.node_tree.nodes.get("Principled BSDF").inputs["IOR"].default_value = 1.49
        body = rounded(
            "Solid polished acrylic", (0, 0, h / 2), (w, d, h), acrylic, parent, 0.028, 0.004
        )
        front = -d / 2
        black = b.mat("Opaque cream pip infill", (246, 235, 204), 0.3)
    elif kind == "D3":
        clay = surface("Warm exposed stoneware", (182, 155, 113), 0.85, 120, 0.4)
        rounded("Unglazed clay body", (0, d * 0.19, h / 2), (w, d * 0.62, h), clay, parent, 0.04)
        glaze = surface(f"Pooled cream glaze {index}", (225, 223, 203), 0.22, 9, 0.1)
        body = rounded(
            "Glazed ceramic face",
            (0, -d * 0.32, h / 2),
            (w * 0.984, d * 0.4, h * 0.986),
            glaze,
            parent,
            0.035,
        )
        front = -d * 0.52
        black = b.mat("Cobalt glaze", (16, 46, 101), 0.2)
        # A restrained hand-painted edge, distinct from the centre divider.
        for side in (-1, 1):
            b.tube(
                "Cobalt edge brushstroke",
                [(side * w * 0.43, front - 0.001, z) for z in np.linspace(0.13, h - 0.13, 20)],
                0.008,
                black,
                parent,
            )
    else:
        timber = wood(
            f"Garden maple tile {index}",
            (193 - index * 2, 146 - index, 88),
            axis=(9, 7, 0.25),
            rough=0.58,
        )
        body = rounded("Solid garden timber", (0, 0, h / 2), (w, d, h), timber, parent, 0.03)
        front = -d / 2
        b.box(
            "Visible top endgrain",
            (0, 0, h - 0.005),
            (w - 0.065, d - 0.018, 0.014),
            wood("End grain", (172, 122, 68), axis=(5, 1, 5)),
            parent,
            0.004,
        )
    values = [(6, 3), (2, 5), (4, 1), (3, 6), (5, 4), (1, 2), (6, 5), (4, 3), (2, 6)]
    lo, hi = values[index]
    spots = []
    for n, zcenter in [(lo, h * 0.26), (hi, h * 0.74)]:
        spots += [(x * w * 0.235, zcenter + z * h * 0.105) for x, z in pip_layout(n)]
    # Apply front-face bevel before making the wells.
    bpy.context.view_layer.objects.active = body
    for mod in list(body.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    recesses(body, spots, front, black, parent, w * 0.065)
    b.box(
        "Centre engraved divider",
        (0, front + 0.003, h / 2),
        (w * 0.78, 0.008, 0.016),
        black,
        parent,
        0.002,
    )
    if kind == "D1":
        b.sphere("Brass spinner pin", (0, front - 0.006, h / 2), 0.024, brass, parent, (1, 0.34, 1))
    return w, d, h


def tablet_segment(parent, bounds, face, material, depth=0.05):
    x0, x1, z0, z1 = bounds
    # Sloped mould wall joins the backing; a small cap forms the satin highlight.
    mid = ((x0 + x1) / 2, face, (z0 + z1) / 2)
    rounded(
        "Moulded chocolate segment", mid, (x1 - x0, depth, z1 - z0), material, parent, 0.028, 0.008
    )


def chocolate(kind, index, parent):
    w, d, h = DIMS[kind]
    milk = surface(
        f"Milk couverture {index}", (110 - index % 3 * 3, 61 - index % 3, 32), 0.26, 130, 0.07
    )
    dark = surface(f"Dark couverture {index}", (66 + index % 4 * 2, 33, 20), 0.25, 160, 0.06)
    ivory = b.mat("White chocolate decoration", (230, 210, 165), 0.27)
    choc = milk if kind in ("C1", "C2") else dark
    if kind == "C1":
        rounded(
            "Solid chocolate backing",
            (0, 0.013, h / 2),
            (w, d - 0.026, h),
            choc,
            parent,
            0.026,
            0.008,
        )
        cuts = [0, 0.27, 0.64, 1.05, 1.60]
        for j in range(4):
            split = [-0.04, 0.12, -0.11, 0.06][j]
            for a, bb in [(-w / 2 + 0.013, split - 0.012), (split + 0.012, w / 2 - 0.013)]:
                tablet_segment(
                    parent,
                    (a, bb, cuts[j] + 0.018, cuts[j + 1] - 0.018),
                    -d / 2 + 0.007,
                    choc,
                    0.055,
                )
        b.text(
            "Embossed maker", "ATELIER", (-0.09, -d / 2 - 0.024, 0.85), 0.062, choc, parent, "XZ"
        )
        b.text("Cocoa percentage", "52%", (0.18, -d / 2 - 0.024, 0.18), 0.07, choc, parent, "XZ")
    elif kind == "C2":
        wafer = surface("Exposed wafer cross section", (204, 169, 110), 0.78, 180, 0.5)
        nodes, links = wafer.node_tree.nodes, wafer.node_tree.links
        tc = nodes.new("ShaderNodeTexCoord")
        waves = nodes.new("ShaderNodeTexWave")
        waves.bands_direction = "Y"
        waves.inputs["Scale"].default_value = 2.1
        waves.inputs["Distortion"].default_value = 0.12
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = b.rgba((103, 65, 31))
        ramp.color_ramp.elements[0].position = 0.18
        ramp.color_ramp.elements[1].color = b.rgba((212, 180, 121))
        ramp.color_ramp.elements[1].position = 0.38
        links.new(tc.outputs["Generated"], waves.inputs["Vector"])
        links.new(waves.outputs["Color"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], nodes.get("Principled BSDF").inputs["Base Color"])
        shell = rounded("Chocolate shell", (0, 0, h / 2), (w, d, h), choc, parent, 0.058, 0.012)
        shell.data.materials.append(wafer)
        cutter = b.box(
            "Snapped wafer end tool",
            (0, 0, h + 0.08),
            (w * 2, d * 2, 0.44),
            choc,
            None,
            0.0,
        )
        cutter.data.materials.append(wafer)
        for polygon in cutter.data.polygons:
            polygon.material_index = 1
        cutter.rotation_euler.y = 0.43 - 0.05 * (index % 3)
        bpy.context.view_layer.objects.active = shell
        mod = shell.modifiers.new("Exposed wafer end", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cutter
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cutter, do_unlink=True)
        for polygon in shell.data.polygons:
            if polygon.center.z > h - 0.32 and polygon.normal.z > 0.25:
                polygon.material_index = 1
        for z in np.linspace(0.18, 1.35, 8):
            b.tube(
                "Fine coating ripple",
                [
                    (-w * 0.40, -d / 2 - 0.001, z),
                    (-w * 0.1, -d / 2 - 0.006, z + 0.014),
                    (w * 0.37, -d / 2 - 0.002, z + 0.005),
                ],
                0.004,
                choc,
                parent,
            )
    elif kind == "C3":
        rounded("Dark chocolate tablet", (0, 0, h / 2), (w, d, h), choc, parent, 0.029, 0.007)
        for j in range(4):
            for k in range(2):
                tablet_segment(
                    parent,
                    (
                        -w / 2 + k * w / 2 + 0.018,
                        -w / 2 + (k + 1) * w / 2 - 0.018,
                        j * h / 4 + 0.018,
                        (j + 1) * h / 4 - 0.018,
                    ),
                    -d / 2 + 0.005,
                    choc,
                    0.04,
                )
        # Embedded inclusions remain attached to the same tracked object.
        crumb = surface("Sourdough toasted crumb", (186, 141, 78), 0.82, 36, 0.2)
        salt = b.mat("Sea salt crystals", (241, 231, 200), 0.33, transmission=0.1)
        for j in range(32):
            x = random.uniform(-w * 0.43, w * 0.43)
            z = random.uniform(0.065, h - 0.065)
            yy = -d / 2 - 0.023 if index % 2 == 0 else d / 2 + 0.01
            ob = b.sphere(
                "Embedded bread crumb",
                (x, yy, z),
                random.uniform(0.013, 0.026),
                crumb,
                parent,
                (1.3, 0.6, 0.8),
            )
            ob.rotation_euler.y = random.random() * 3
        for j in range(8):
            x = random.uniform(-w * 0.4, w * 0.4)
            z = random.uniform(0.12, h - 0.1)
            ob = b.box(
                "Embedded salt crystal",
                (x, -d / 2 - 0.025, z),
                (0.014, 0.009, 0.021),
                salt,
                parent,
                0.002,
            )
            ob.rotation_euler.y = random.random() * 3
    else:
        rounded("Praline shell", (0, 0, h / 2), (w, d, h), choc, parent, 0.08, 0.018)
        for j in range(5):
            z = 0.13 + j * 0.29
            b.tube(
                "Moulded diagonal ridge",
                [(-w * 0.38, -d / 2 - 0.002, z), (w * 0.38, -d / 2 - 0.002, z + 0.14)],
                0.013,
                choc,
                parent,
            )
        accent = b.mat(
            f"Cocoa butter colour {index % 3}",
            [(184, 80, 53), (189, 150, 67), (76, 129, 115)][index % 3],
            0.26,
        )
        for j in range(3):
            z = 0.65 + j * 0.07 + (index % 2) * 0.25
            pts = [
                (-w * 0.37 + t * w * 0.70, -d / 2 - 0.004, z + 0.1 * math.sin(t * 2.5))
                for t in np.linspace(0, 1, 25)
            ]
            b.tube("Painted cocoa-butter stroke", pts, 0.009 if j != 1 else 0.015, accent, parent)
        for j in range(18):
            x = random.uniform(-w * 0.38, w * 0.38)
            z = random.uniform(0.17, h - 0.12)
            b.sphere(
                "Cocoa butter fleck",
                (x, -d / 2 - 0.003, z),
                random.uniform(0.002, 0.007),
                ivory,
                parent,
                (1, 0.15, 1),
            )
    return w, d, h


def lens(parent, x, y, z, r, m):
    b.cyl("Camera machined ring", (x, y, z), r, 0.023, m["steel"], parent, "Y")
    b.cyl("Lens black surround", (x, y - 0.015, z), r * 0.83, 0.008, m["black"], parent, "Y")
    optic = b.mat("Coated camera optics", (17, 38, 51), 0.09, 0.45)
    b.cyl("Optical lens", (x, y - 0.021, z), r * 0.63, 0.004, optic, parent, "Y")
    b.sphere(
        "Lens coating reflection",
        (x - r * 0.18, y - 0.025, z + r * 0.17),
        r * 0.24,
        b.mat("Optical blue reflection", (85, 146, 177), 0.16, 0.5),
        parent,
        (1, 0.1, 1),
    )


def phone(kind, index, parent):
    w, d, h = DIMS[kind]
    m = b.common_mats()
    black = b.mat("Phone bezel black", (10, 13, 17), 0.27)
    steel = b.mat("Brushed aluminium edge", (156, 165, 169), 0.25, 0.82)
    colors = [(35, 53, 64), (79, 99, 106), (155, 128, 89), (45, 75, 58)]
    shellmat = surface(f"Phone shell {kind}-{index}", colors[index % 4], 0.38, 150, 0.06)
    if kind == "P1":
        rounded("Keypad handset shell", (0, 0, h / 2), (w, d, h), shellmat, parent, 0.095, 0.007)
        rounded(
            "Removable rear cover",
            (0, d / 2 - 0.003, h * 0.45),
            (w * 0.92, 0.015, h * 0.83),
            shellmat,
            parent,
            0.082,
        )
        front = -d / 2 - 0.007
        rounded(
            "Display bezel",
            (0, front, h * 0.715),
            (w * 0.78, 0.013, h * 0.36),
            black,
            parent,
            0.048,
        )
        lcd = b.mat("Reflective LCD", (140, 169, 127), 0.33)
        rounded(
            "Inset monochrome LCD",
            (0, front - 0.008, h * 0.72),
            (w * 0.66, 0.006, h * 0.27),
            lcd,
            parent,
            0.013,
        )
        ink = b.mat("LCD pixels", (35, 59, 37), 0.65)
        b.text("LCD signal", "•••  ▰", (0, front - 0.013, h * 0.815), 0.052, ink, parent, "XZ")
        b.text(
            "LCD time",
            f"12:{14 + index:02d}",
            (0, front - 0.014, h * 0.72),
            0.115,
            ink,
            parent,
            "XZ",
        )
        b.text("LCD menu", "Menu     Names", (0, front - 0.014, h * 0.63), 0.034, ink, parent, "XZ")
        for k in range(5):
            rounded(
                "Earpiece slot",
                ((k - 2) * 0.05, front - 0.003, h * 0.944),
                (0.031, 0.008, 0.009),
                black,
                parent,
                0.004,
            )
        b.text(
            "Handset maker", "NORD", (0, front - 0.01, h * 0.878), 0.038, m["white"], parent, "XZ"
        )
        rubber = b.mat("Polished rubber keypad", (66, 73, 75), 0.45)
        rounded(
            "Navigation rim",
            (0, front - 0.012, h * 0.49),
            (0.22, 0.029, 0.17),
            steel,
            parent,
            0.038,
        )
        rounded(
            "Navigation centre",
            (0, front - 0.03, h * 0.49),
            (0.14, 0.018, 0.095),
            rubber,
            parent,
            0.025,
        )
        for x in (-0.22, 0.22):
            rounded(
                "Call key", (x, front - 0.012, h * 0.49), (0.13, 0.025, 0.08), rubber, parent, 0.025
            )
            b.text(
                "Call key marking",
                "—",
                (x, front - 0.027, h * 0.493),
                0.068,
                m["green"] if x < 0 else m["red"],
                parent,
                "XZ",
            )
        labels = [
            ("1", ""),
            ("2", "abc"),
            ("3", "def"),
            ("4", "ghi"),
            ("5", "jkl"),
            ("6", "mno"),
            ("7", "pqrs"),
            ("8", "tuv"),
            ("9", "wxyz"),
            ("*", ""),
            ("0", "+"),
            ("#", ""),
        ]
        for k, (digit, letters) in enumerate(labels):
            x = (k % 3 - 1) * w * 0.255
            z = h * 0.37 - (k // 3) * 0.135
            rounded(
                "Sculpted rubber key",
                (x, front - 0.014, z),
                (w * 0.224, 0.032, 0.104),
                rubber,
                parent,
                0.025,
                0.004,
            )
            b.text(
                "Key legend", digit, (x, front - 0.033, z + 0.012), 0.061, m["white"], parent, "XZ"
            )
            if letters:
                b.text(
                    "Key letters",
                    letters,
                    (x, front - 0.034, z - 0.028),
                    0.019,
                    m["white"],
                    parent,
                    "XZ",
                )
        b.cyl("Charger socket", (0, 0, 0.018), 0.025, 0.012, black, parent)
    else:
        # P2 includes slim frame/case; P3 presents an optically clear rear panel.
        rounded(
            "Phone aluminium chassis", (0, 0, h / 2), (w, d * 0.83, h), steel, parent, 0.09, 0.004
        )
        front = -d * 0.44
        if kind == "P4":
            rugged = surface("Textured protective rubber", (42, 47, 41), 0.77, 170, 0.4)
            rounded("Rugged phone case", (0, 0, h / 2), (w, d, h), rugged, parent, 0.065, 0.008)
            for side in (-1, 1):
                for z in np.linspace(0.15, h - 0.15, 14):
                    b.box(
                        "Rubber grip rib",
                        (side * (w / 2 + 0.006), 0, z),
                        (0.024, d * 0.86, 0.031),
                        rugged,
                        parent,
                        0.008,
                    )
                for z in (0.08, h - 0.08):
                    rounded(
                        "Corner impact bumper",
                        (side * w * 0.4, -0.003, z),
                        (0.17, d + 0.03, 0.17),
                        rugged,
                        parent,
                        0.04,
                    )
            front = -d / 2 - 0.012
        if kind == "P3":
            backing = b.mat(
                "Ceramic internal cover", (195, 195, 177) if index % 2 else (52, 58, 59), 0.43
            )
            rounded(
                "Internal structural plate",
                (0, front, h / 2),
                (w * 0.94, 0.018, h * 0.955),
                backing,
                parent,
                0.074,
            )
            graphite = b.mat("Graphite shield", (56, 61, 61), 0.58, 0.2)
            rounded(
                "Battery protective cover",
                (0, front - 0.014, h * 0.38),
                (w * 0.69, 0.01, h * 0.43),
                graphite,
                parent,
                0.034,
            )
            coil = b.mat("NFC copper coil", (167, 102, 54), 0.32, 0.65)
            for r in np.linspace(0.185, 0.245, 6):
                pts = [
                    (r * math.cos(a), front - 0.024, h * 0.69 + r * math.sin(a))
                    for a in np.linspace(0, 2 * math.pi, 90)
                ]
                b.tube("Visible NFC winding", pts, 0.0024, coil, parent)
            for j in range(3):
                x = -w * 0.28 + j * 0.21
                b.tube(
                    "Flex circuit routing",
                    [
                        (x, front - 0.025, h * 0.17),
                        (x, front - 0.025, h * 0.31),
                        (x + 0.07, front - 0.025, h * 0.36),
                        (x + 0.07, front - 0.025, h * 0.52),
                    ],
                    0.013,
                    coil,
                    parent,
                )
            for x in (-w * 0.37, w * 0.37):
                for z in (0.16, 0.87, 1.46):
                    screw(parent, x, front - 0.021, z, steel)
            light = b.mat("Constant glyph diffuser", (226, 237, 217), 0.34, emission=0.4)
            for start, end, r in [(0.2, 2.4, 0.275), (3.35, 4.8, 0.275)]:
                b.tube(
                    "Curved white light strip",
                    [
                        (r * math.cos(a), front - 0.027, h * 0.69 + r * math.sin(a))
                        for a in np.linspace(start, end, 45)
                    ],
                    0.015,
                    light,
                    parent,
                )
            glass = b.mat("Clear rear glass", (224, 239, 233), 0.065, transmission=1)
            glass.node_tree.nodes.get("Principled BSDF").inputs["IOR"].default_value = 1.46
            rounded(
                "Transparent back cover",
                (0, front - 0.033, h / 2),
                (w * 0.96, 0.009, h * 0.965),
                glass,
                parent,
                0.079,
                0.001,
            )
            for x in (-0.105, 0.105):
                lens(parent, x, front - 0.045, h * 0.82, 0.082, m)
            b.text(
                "Internal product mark",
                "FORM / 02",
                (0, front - 0.022, 0.34),
                0.039,
                m["white"],
                parent,
                "XZ",
            )
        elif kind == "P2" and index % 3 == 1:
            rear = b.mat(
                f"Phone rear glass {index}",
                [(182, 181, 159), (94, 125, 137), (198, 174, 176)][index % 3],
                0.18,
                0.18,
            )
            rounded(
                "Satin glass back",
                (0, front - 0.002, h / 2),
                (w * 0.965, 0.014, h * 0.975),
                rear,
                parent,
                0.083,
            )
            rounded(
                "Raised camera island",
                (-w * 0.24, front - 0.018, h * 0.82),
                (0.285, 0.028, 0.41),
                rear,
                parent,
                0.065,
            )
            for z in (h * 0.755, h * 0.87):
                lens(parent, -w * 0.24, front - 0.043, z, 0.085, m)
            b.cyl(
                "Camera flash",
                (-w * 0.03, front - 0.021, h * 0.85),
                0.027,
                0.012,
                m["white"],
                parent,
                "Y",
            )
            b.text(
                "Subtle rear brand",
                "FIELD",
                (0, front - 0.013, h * 0.43),
                0.061,
                steel,
                parent,
                "XZ",
            )
        else:
            rounded(
                "Black glass bezel",
                (0, front - 0.004, h / 2),
                (w * 0.946, 0.018, h * 0.966),
                black,
                parent,
                0.077,
            )
            screen = b.mat(
                f"Display wallpaper {index}",
                [(18, 54, 67), (40, 37, 58), (49, 64, 49)][index % 3],
                0.16,
                0.14,
                emission=0.13,
            )
            rounded(
                "OLED cover glass",
                (0, front - 0.017, h * 0.506),
                (w * 0.885, 0.007, h * 0.903),
                screen,
                parent,
                0.065,
                0.001,
            )
            for j in range(4):
                tint = b.mat(
                    f"Wallpaper hue {index}-{j}",
                    [(32, 100, 113), (66, 92, 105), (87, 122, 116), (35, 67, 90)][j],
                    0.24,
                    emission=0.13,
                )
                pts = [
                    (
                        -w * 0.41 + t * w * 0.82,
                        front - 0.0207,
                        0.33 + 0.15 * j + 0.13 * math.sin(t * 3 + j),
                    )
                    for t in np.linspace(0, 1, 38)
                ]
                ribbon = [(x, y, z + offset) for x, y, z in pts for offset in (-0.013, 0.013)]
                faces = [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(len(pts) - 1)]
                b.mesh("Flat wallpaper contour", ribbon, faces, tint, parent)
            clock_text = b.text(
                "Screen time",
                f"10:{21 + index:02d}",
                (0, front - 0.0209, 1.17),
                0.17,
                m["white"],
                parent,
                "XZ",
            )
            clock_text.data.extrude = 0
            date_text = b.text(
                "Screen date",
                "THURSDAY, 17 SEPTEMBER",
                (0, front - 0.0209, 1.035),
                0.029,
                m["white"],
                parent,
                "XZ",
            )
            date_text.data.extrude = 0
            rounded(
                "Camera cutout",
                (0, front - 0.026, h * 0.935),
                (0.14, 0.008, 0.039),
                black,
                parent,
                0.019,
            )
            for j in range(4):
                x = (j - 1.5) * 0.125
                rounded(
                    "Dock application",
                    (x, front - 0.0209, 0.2),
                    (0.075, 0.0001, 0.075),
                    m["pale"],
                    parent,
                    0.018,
                    0.0005,
                )
            rounded(
                "Gesture indicator",
                (0, front - 0.0209, 0.098),
                (0.19, 0.0001, 0.009),
                m["white"],
                parent,
                0.004,
                0.0005,
            )
        # Ports, rails and button seams remain visible in profile.
        for side in (-1, 1):
            for z in (0.14, h - 0.14):
                b.box(
                    "Antenna break",
                    (side * (w / 2 + 0.001), 0, z),
                    (0.004, d * 0.79, 0.014),
                    m["pale"],
                    parent,
                    0.001,
                )
        b.box(
            "Power button",
            (w / 2 + 0.008, 0, h * 0.66),
            (0.018, d * 0.43, 0.13),
            steel,
            parent,
            0.005,
        )
        for z in (h * 0.62, h * 0.73):
            b.box(
                "Volume button",
                (-w / 2 - 0.007, 0, z),
                (0.015, d * 0.42, 0.094),
                steel,
                parent,
                0.004,
            )
        for x in (-0.21, -0.17, 0.17, 0.21):
            b.cyl("Bottom speaker port", (x, 0, 0.004), 0.008, 0.008, black, parent)
        b.box("USB-C port", (0, 0, 0.004), (0.067, 0.029, 0.009), black, parent, 0.004)
    return w, d, h


def cup(loc, parent=None, scale=1, color=(231, 224, 203)):
    p = b.root("Porcelain cup", loc, parent)
    p.scale = (scale,) * 3
    glaze = b.mat("Cup glaze", color, 0.2)
    b.lathe(
        "Cup wall",
        [(0, 0.18), (0.04, 0.21), (0.33, 0.27), (0.35, 0.27), (0.35, 0.24), (0.10, 0.19)],
        glaze,
        p,
    )
    b.cyl("Espresso", (0, 0, 0.292), 0.237, 0.008, b.mat("Espresso crema", (97, 49, 18), 0.23), p)
    b.torus("Cup handle", (0.27, 0, 0.2), 0.10, 0.027, glaze, p, "Y")
    b.lathe(
        "Saucer",
        [(0, 0.3), (0.014, 0.38), (0.028, 0.39), (0.042, 0.32)],
        glaze,
        p,
        center=(0, 0, -0.025),
    )
    return p


def tray(loc, size, material, parent=None, wall=0.09):
    w, d, h = size
    b.box("Tray base", loc, (w, d, h), material, parent, 0.02)
    for x in (-w / 2, w / 2):
        b.box(
            "Tray side",
            (loc[0] + x, loc[1], loc[2] + wall / 2),
            (0.035, d, wall),
            material,
            parent,
            0.01,
        )
    for y in (-d / 2, d / 2):
        b.box(
            "Tray end",
            (loc[0], loc[1] + y, loc[2] + wall / 2),
            (w, 0.035, wall),
            material,
            parent,
            0.01,
        )


def paper(loc, size, material, parent=None, angle=0):
    w, d = size
    vertices = []
    n = 14
    for j in range(n + 1):
        for i in range(n + 1):
            x = (i / n - 0.5) * w
            y = (j / n - 0.5) * d
            z = 0.003 + (0.012 * math.sin(i * 1.8 + j * 0.7) + 0.008 * math.cos(j * 2.2)) * (
                (abs(x) / (w / 2)) ** 5 + (abs(y) / (d / 2)) ** 5
            )
            vertices.append((x, y, z))
    faces = [
        (j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
        for j in range(n)
        for i in range(n)
    ]
    ob = b.mesh("Creased paper sheet", vertices, faces, material, parent)
    ob.location = loc
    ob.rotation_euler.z = angle
    return ob


def plant(loc, scale=1):
    p = b.root("Potted garden plant", loc)
    p.scale = (scale,) * 3
    terra = surface("Terracotta", (147, 77, 46), 0.8, 70, 0.3)
    b.lathe(
        "Terracotta pot",
        [
            (0, 0.3),
            (0.06, 0.31),
            (0.65, 0.42),
            (0.72, 0.44),
            (0.76, 0.44),
            (0.76, 0.38),
            (0.65, 0.36),
        ],
        terra,
        p,
    )
    b.cyl("Pot soil", (0, 0, 0.65), 0.36, 0.015, b.pbr("Ground033", (64, 46, 26), 3), p)
    leaf = surface("Garden leaves", (63, 95, 46), 0.53, 35, 0.1)
    for j in range(11):
        a = j * 2.399
        hh = 0.95 + 0.07 * (j % 5)
        xx = 0.42 * math.cos(a)
        yy = 0.42 * math.sin(a)
        b.tube(
            "Leaf stem",
            [(0, 0, 0.65), (xx * 0.5, yy * 0.5, hh * 0.86), (xx, yy, hh)],
            0.012,
            leaf,
            p,
        )
        ob = b.sphere("Long leaf", (xx, yy, hh), 0.3, leaf, p, (0.9, 0.24, 0.06))
        ob.rotation_euler.z = a
    return p


def contextual_scene(kind):
    m = b.common_mats()
    if kind in ("D1", "C1", "C2", "C3", "P1"):
        top = b.pbr("Wood048" if kind.startswith("C") else "Wood062", (134, 98, 58), 0.5)
    elif kind in ("D2", "C4"):
        top = b.pbr("Marble012", (204, 196, 174), 0.6)
    elif kind == "D3":
        top = b.pbr("Concrete033", (156, 145, 125), 0.85)
    elif kind == "D4":
        top = b.pbr("PavingStones037", (150, 149, 129), 0.6)
    else:
        top = b.pbr("Rubber004", (48, 68, 69), 1.5)
    b.box("Continuous working surface", (0, 0, -0.18), (16, 12, 0.36), top, bevel=0.01)
    wallcol = {
        "D1": (74, 100, 91),
        "D2": (189, 172, 148),
        "D3": (182, 166, 140),
        "C1": (92, 70, 54),
        "C2": (163, 146, 120),
        "C3": (169, 146, 109),
        "C4": (88, 115, 106),
        "P1": (110, 127, 119),
        "P2": (78, 99, 105),
        "P3": (110, 123, 128),
        "P4": (94, 102, 77),
    }
    if kind == "D4":
        b.box("Garden wall", (0, 5, 1.1), (22, 0.25, 2.2), b.pbr("Bricks031", (132, 100, 75), 0.5))
        plant((-4, 2.4, 0), 1.15)
        plant((4, 3.8, 0), 1.4)
        bag = b.box(
            "Canvas games bag",
            (2.8, 2.4, 0.22),
            (1.45, 0.85, 0.42),
            b.pbr("Fabric029", (179, 167, 138), 3),
            bevel=0.1,
        )
        b.text("Canvas bag print", "GARDEN GAMES", (2.8, 1.97, 0.28), 0.105, m["black"], plane="XZ")
        for x in (2.3, 3.3):
            b.tube(
                "Bag rope handle",
                [(x, 2.2, 0.44), (x, 2.0, 0.68), (x, 2.65, 0.68), (x, 2.7, 0.44)],
                0.025,
                m["pale"],
            )
    else:
        wall = surface(f"Room plaster {kind}", wallcol[kind], 0.95, 35, 0.08)
        b.box("Room back wall", (0, 4.4, 2), (24, 0.25, 6), wall, bevel=0)
        b.box(
            "Wall skirting",
            (0, 4.23, 0.12),
            (24, 0.08, 0.24),
            m["wood"] if kind.startswith("D") else m["pale"],
        )
        # Side window's physical frame casts setting-specific shadows.
        for x in (-7.6, -6.2):
            b.box("Window frame", (x, 1, 2.2), (0.06, 3, 3.8), m["pale"])
    if kind.startswith("D") and kind != "D4":
        if kind == "D1":
            tray((3.7, 2.15, 0.07), (1.6, 0.82, 0.12), wood("Domino box walnut", (117, 74, 39)))
            b.box(
                "Sliding case lid", (3.45, 2.55, 0.24), (1.55, 0.78, 0.055), m["wood"], bevel=0.015
            )
            b.text("Case embossed label", "DOUBLE SIX", (3.45, 2.5, 0.274), 0.11, m["brass"])
            cup((-3.5, 2.25, 0.035), scale=3.2)
            paper(
                (-1.9, 2.25, 0.02), (1.05, 0.85), b.pbr("Paper001", (222, 211, 183), 3), angle=-0.16
            )
            b.text(
                "Score slip",
                "HOME    AWAY\n  15       20\n  35       30",
                (-1.9, 2.25, 0.043),
                0.087,
                m["black"],
            )
            b.tube("Pencil", [(-2.55, 2.7, 0.045), (-1.8, 2.6, 0.045)], 0.02, m["brass"])
        elif kind == "D2":
            tray(
                (3.0, 2.5, 0.08),
                (2, 0.9, 0.15),
                b.mat("Acrylic case smoke", (95, 91, 83), 0.16, transmission=0.55),
            )
            b.box(
                "Case velvet insert",
                (3, 2.5, 0.18),
                (1.8, 0.72, 0.05),
                b.pbr("Fabric054", (73, 92, 90), 4),
            )
            b.lathe(
                "Brass decorative bowl",
                [(0, 0.25), (0.08, 0.42), (0.25, 0.55), (0.28, 0.55), (0.27, 0.51), (0.09, 0.38)],
                m["brass"],
                center=(-3.6, 2.2, 0),
            )
        else:
            for j, col in enumerate([(58, 72, 111), (201, 188, 152), (133, 76, 51)]):
                glaze = b.mat(f"Studio glaze vessel {j}", col, 0.27)
                b.lathe(
                    "Glaze jar",
                    [(0, 0.19), (0.04, 0.23), (0.44, 0.23), (0.5, 0.2), (0.5, 0.17), (0.39, 0.17)],
                    glaze,
                    center=(-3.5 + j * 0.52, 2.4, 0),
                )
                b.cyl("Glaze jar lid", (-3.5 + j * 0.52, 2.4, 0.53), 0.23, 0.055, m["wood"])
            paper((2.9, 2.2, 0.015), (1.75, 1.1), b.pbr("Paper004", (215, 203, 169), 3))
            for j in range(5):
                ob = b.box(
                    "Ceramic glaze test tile",
                    (2.35 + j * 0.27, 2.25, 0.045),
                    (0.22, 0.48, 0.05),
                    b.mat(
                        f"Test glaze {j}",
                        [
                            (221, 217, 188),
                            (38, 69, 116),
                            (102, 146, 142),
                            (193, 165, 112),
                            (82, 94, 66),
                        ][j],
                        0.2,
                    ),
                )
                ob.rotation_euler.z = 0.13
            b.tube("Glaze brush handle", [(2.2, 2.75, 0.04), (3.55, 2.58, 0.04)], 0.025, m["wood"])
    elif kind.startswith("C"):
        parchment = b.pbr("Paper001", (228, 215, 182), 2)
        paper((0.2, 0, 0.007), (10.8, 1.65), parchment)
        # Side props all lie beyond the chain's support strip.
        if kind == "C1":
            foil = surface("Folded aluminium foil", (189, 181, 159), 0.25, 40, 0.25, 0.8)
            paper((-3.3, 2.1, 0.06), (1.7, 1.1), foil, angle=0.18)
            paper(
                (2.6, 2.2, 0.018),
                (2.05, 1.1),
                b.mat("Burgundy paper wrapper", (105, 42, 44), 0.72),
                angle=-0.1,
            )
            b.text(
                "Wrapper label", "ATELIER\n52% MILK CHOCOLATE", (2.6, 2.2, 0.045), 0.12, m["white"]
            )
        elif kind == "C2":
            b.box(
                "Pastry board",
                (0, 0, -0.025),
                (11, 2.1, 0.06),
                b.pbr("Wood051", (174, 124, 68), 0.7),
                bevel=0.04,
            )
            paper(
                (-3.4, 2.05, 0.025),
                (1.7, 1),
                b.mat("Wafer wrapper", (163, 74, 43), 0.5),
                angle=0.11,
            )
            b.text("Wafer wrapper print", "HAZELNUT\nWAFERS", (-3.4, 2.05, 0.05), 0.13, m["white"])
            cup((3.15, 2.5, 0.04), scale=2.7)
            for j in range(13):
                b.sphere(
                    "Hazelnut ingredient",
                    (2.1 + random.random() * 0.6, 2 + random.random() * 0.5, 0.06),
                    0.055,
                    b.mat("Hazelnut shell", (141, 88, 39), 0.6),
                    scale=(1, 0.8, 0.8),
                )
        elif kind == "C3":
            crust = surface("Sourdough crust", (169, 109, 53), 0.86, 9, 0.55)
            b.sphere("Bread heel", (-3.4, 2.3, 0.32), 0.57, crust, scale=(1.25, 0.75, 0.61))
            for j in range(3):
                b.tube(
                    "Baker's scoring",
                    [(-3.9 + j * 0.32, 2.03, 0.63), (-3.65 + j * 0.32, 2.45, 0.58)],
                    0.022,
                    b.mat("Pale bread score", (216, 175, 101), 0.8),
                )
            b.lathe(
                "Salt bowl",
                [(0, 0.20), (0.06, 0.26), (0.22, 0.37), (0.25, 0.38), (0.25, 0.34), (0.07, 0.18)],
                m["pale"],
                center=(3.1, 2.2, 0),
            )
            for j in range(24):
                b.box(
                    "Flaked salt in bowl",
                    (
                        3.1 + random.uniform(-0.19, 0.19),
                        2.2 + random.uniform(-0.19, 0.19),
                        0.12 + random.random() * 0.04,
                    ),
                    (0.03, 0.022, 0.01),
                    m["white"],
                    bevel=0.002,
                )
        else:
            tray(
                (-3.0, 2.25, 0.04),
                (2.25, 1.1, 0.075),
                b.mat("Chocolate mould polycarbonate", (102, 116, 112), 0.2, 0.2),
            )
            for j in range(6):
                for k in range(2):
                    b.box(
                        "Praline mould cavity",
                        (-3.93 + j * 0.37, 2.05 + k * 0.43, 0.087),
                        (0.29, 0.34, 0.025),
                        m["black"],
                        bevel=0.02,
                    )
            # Tapered piping bag on the table.
            b.lathe(
                "Piping nozzle",
                [(0, 0.07), (0.08, 0.10), (0.28, 0.035)],
                m["steel"],
                center=(3.3, 2.3, 0),
            )
            bag = b.sphere(
                "Folded piping bag", (3.32, 2.65, 0.13), 0.4, parchment, scale=(0.55, 1.3, 0.35)
            )
            bag.rotation_euler.z = -0.3
    elif kind.startswith("P"):
        # Small repair details with meaningful scale cues.
        tray((-3.4, 2.3, 0.025), (1.65, 0.95, 0.04), m["steel"], wall=0.09)
        for j in range(3):
            x = -3.9 + j * 0.45
            b.cyl("Precision driver handle", (x, 2.34, 0.12), 0.045, 0.47, m["blue"], axis="Y")
            b.cyl("Precision driver shaft", (x, 1.94, 0.12), 0.011, 0.33, m["steel"], axis="Y")
        for j in range(7):
            b.cyl(
                "Spare screw in tray",
                (-3.8 + random.random(), 2.55 + random.random() * 0.11, 0.075),
                0.018,
                0.035,
                m["steel"],
            )
        if kind == "P1":
            for j in range(3):
                paper(
                    (2.8 + j * 0.27, 2.1 + j * 0.2, 0.025 + j * 0.004),
                    (0.7, 0.95),
                    b.mat("SIM paper envelope", (197, 180, 140), 0.86),
                    angle=0.1,
                )
            b.box(
                "Disconnected wall charger",
                (3.75, 2.1, 0.13),
                (0.44, 0.49, 0.25),
                m["black"],
                bevel=0.05,
            )
            b.tube(
                "Coiled disconnected cable",
                [
                    (2.9 + 0.34 * math.cos(a), 2.8 + 0.22 * math.sin(a), 0.025 + 0.005 * a)
                    for a in np.linspace(0, math.pi * 5, 100)
                ],
                0.015,
                m["black"],
            )
        elif kind == "P2":
            cloth = b.pbr("Fabric049", (92, 123, 121), 5)
            paper((3.05, 2.35, 0.04), (1.5, 1.0), cloth, angle=0.2)
            b.lathe(
                "Cleaning fluid bottle",
                [(0, 0.13), (0.4, 0.13), (0.45, 0.075), (0.6, 0.075)],
                m["pale"],
                center=(3.7, 2.4, 0.02),
            )
            b.cyl("Spray cap", (3.7, 2.4, 0.67), 0.075, 0.12, m["black"])
        elif kind == "P3":
            paper(
                (2.9, 2.3, 0.014),
                (2.3, 1.5),
                b.mat("Engineering drawing paper", (194, 214, 214), 0.9),
            )
            for j in range(7):
                b.tube(
                    "Drawing dimension line",
                    [(2.0, 1.8 + j * 0.15, 0.034), (3.6, 1.8 + j * 0.15, 0.034)],
                    0.002,
                    m["blue"],
                )
            b.box("Caliper beam", (3, 2.6, 0.06), (1.45, 0.075, 0.04), m["steel"])
            for x in (2.35, 2.8):
                b.box("Caliper jaw", (x, 2.4, 0.06), (0.06, 0.43, 0.04), m["steel"])
            b.box("Digital caliper readout", (2.85, 2.6, 0.1), (0.36, 0.19, 0.06), m["black"])
        else:
            case = b.mat("Field case polymer", (49, 64, 44), 0.72)
            b.box("Closed equipment case", (3.2, 2.6, 0.29), (2.2, 1.25, 0.58), case, bevel=0.09)
            for x in (2.6, 3.8):
                b.box("Case latch", (x, 1.94, 0.28), (0.19, 0.05, 0.19), m["black"])
            b.tube(
                "Equipment case handle",
                [(2.83, 1.93, 0.25), (2.83, 1.72, 0.25), (3.57, 1.72, 0.25), (3.57, 1.93, 0.25)],
                0.032,
                m["black"],
            )
    return top
