
from __future__ import annotations

import math

import bpy
import kits as K
import render_designs as b
import stage as st
from scene_objects import S, fade_line, result, surface, table, xy


def subtree(root):
    return [root, *root.children_recursive]


def show(root, on, frame, api):
    for ob in subtree(root):
        api.set_visible(ob, on, frame)


def color_mapper(table):
    """Map a recovered source colour to the albedo that renders as that colour."""
    if not table:
        return lambda rgb: rgb

    def lin(v):
        v = v / 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    def enc(v):
        v = max(0.0, min(1.0, v))
        return 255.0 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)

    keys = []
    for key, base in table.items():
        src = [float(v) for v in key.split(",")]
        gains = []
        for s_c, b_c in zip(src, base):
            ls, lb = lin(s_c), lin(float(b_c))
            gains.append(("gain", lb / ls) if ls > 0.002 else ("abs", lb))
        keys.append((src, gains))

    def apply(rgb):
        dists = sorted(
            (sum((a - c) ** 2 for a, c in zip(rgb, src)) ** 0.5, gains) for src, gains in keys
        )
        near = dists[:2]
        if near[0][0] < 1e-6 or len(near) == 1:
            weights = [(1.0, near[0][1])]
        else:
            w = [1.0 / d for d, _ in near]
            weights = [(wi / sum(w), g) for wi, (_, g) in zip(w, near)]
        out = []
        for c, value in enumerate(rgb):
            acc = 0.0
            for wi, gains in weights:
                kind, g = gains[c]
                acc += wi * (lin(value) * g if kind == "gain" else g)
            out.append(round(enc(acc), 2))
        return tuple(out)

    return apply


def animated_color(name, states, rough=0.45, emission=0, mapper=None, specular=None):
    mapper = mapper or (lambda rgb: rgb)
    mat = st.tint(name, mapper(states[0]["rgb"]), rough).copy()
    node = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    if specular is not None:
        node.inputs["Specular IOR Level"].default_value = specular
    for f, state in enumerate(states, 1):
        rgba = b.rgba(mapper(state["rgb"]))
        node.inputs["Base Color"].default_value = rgba
        node.inputs["Base Color"].keyframe_insert("default_value", frame=f)
        if emission:
            node.inputs["Emission Color"].default_value = rgba
            node.inputs["Emission Strength"].default_value = emission
            node.inputs["Emission Color"].keyframe_insert("default_value", frame=f)
    return mat


def bakery_props(m):
    linen = surface("Bakery checked linen", (188, 204, 208), 0.95, 130, 0.025)
    b.box("Folded kitchen tea towel", (-4.5, 5.4, 0.07), (2.5, 0.8, 0.13), linen, bevel=0.035)
    for x in [-5.5, -5.2, -4.9, -4.6, -4.3, -4.0, -3.7, -3.4]:
        b.tube("Tea towel woven stripe", [(x, 5.04, 0.14), (x, 5.76, 0.14)], 0.012, m["paperwhite"])
    b.cyl("Rolling pin barrel", (2.5, 5.5, 0.20), 0.20, 2.2, m["maple"], axis="X")
    for x in [1.13, 3.87]:
        b.cyl("Rolling pin handle", (x, 5.5, 0.20), 0.085, 0.5, m["walnut"], axis="X")
    bowl = b.root("Flour bowl")
    bowl.location = (5.2, 5.2, 0.02)
    K.annulus("Ceramic mixing bowl wall", 0.39, 0.45, 0, 0.42, m["cream_ptd"], bowl)
    b.cyl("Flour inside bowl", (0, 0, 0.22), 0.39, 0.10, m["paperwhite"], bowl)
    b.box("Pastry bench scraper", (-4.9, -5.4, 0.08), (1.3, 0.55, 0.025), m["steel"], bevel=0.025)
    b.cyl("Scraper wood grip", (-4.9, -5.65, 0.13), 0.08, 1.35, m["walnut"], axis="X")
    b.box(
        "Folded recipe sheet", (3.9, -5.4, 0.017), (2.1, 0.95, 0.02), m["paperwhite"], bevel=0.015
    )
    b.text("Recipe title", "PASTRY WORKSHOP", (3.9, -5.22, 0.033), 0.12, m["black"])
    for y in [-5.4, -5.52, -5.64]:
        b.tube("Recipe handwriting", [(3.1, y, 0.034), (4.7, y, 0.034)], 0.004, m["black"])


def soap_regions(P, m, api):
    b.box("Bathroom limestone vanity", (0, 0, -0.2), (15, 15, 0.4), m["pale_concrete"], bevel=0.06)
    for region in P["regions"]:
        pts = [xy(q) for q in region["polygon"]]
        K.prism("Wooden soap display tray", pts, 0.01, 0.10, m["walnut"])
        b.tube("Tray raised edge", [(*q, 0.13) for q in pts + [pts[0]]], 0.032, m["maple"])
    records = []
    for j, o in enumerate(P["objects"]):
        pts = [xy(q) for q in o["polygon"]]
        soap = surface("Handmade glycerin soap", o["rgb"], 0.74, 90, 0.018)
        K.prism("Solid handmade soap bar", pts, 0.115, 0.37, soap)
        cx, cy = xy(o["center"])
        b.text(
            "Embossed SOAP stamp",
            "SOAP",
            (cx, cy, 0.378),
            min(o["bbox"][2:]) * S * 0.17,
            st.tint("Soap stamp", [int(v * 0.7) for v in o["rgb"]]),
        )
        # A mold seam and small pore texture distinguish a real bar from a tile.
        b.tube("Soap mold seam", [(*q, 0.16) for q in pts + [pts[0]]], 0.008, soap)
        fade_line(
            "Selected soap perimeter " + str(j),
            [(*q, 0.395) for q in pts + [pts[0]]],
            o["highlight"],
            api,
            (18, 205, 56),
            0.025,
        )
        records.append(dict(polygon=o["polygon"], highlight=o["highlight"], rgb=o["rgb"]))
    for x, col in [(-4.5, (234, 230, 213)), (-3.1, (75, 109, 103))]:
        bottle = b.root("Bathroom pump bottle")
        bottle.location = (x, 4.7, 0.02)
        b.cyl(
            "Liquid soap bottle", (0, 0, 0.44), 0.30, 0.88, st.tint("Pump bottle body", col), bottle
        )
        b.cyl("Bottle pump neck", (0, 0, 0.94), 0.095, 0.14, m["steel"], bottle)
        b.box(
            "Bottle pump spout",
            (0.14, 0, 1.04),
            (0.45, 0.08, 0.07),
            m["steel"],
            bottle,
            bevel=0.025,
        )
        b.text("Bottle label", "HAND SOAP", (0, 0, 0.89), 0.10, m["black"], bottle)
    towel = surface("Bath towel terry weave", (226, 221, 204), 0.96, 200, 0.045)
    for i in range(3):
        b.cyl("Rolled guest towel", (2.5 + i * 0.65, 4.7, 0.32), 0.30, 1.15, towel, axis="Y")
        b.torus("Rolled towel end", (2.5 + i * 0.65, 4.11, 0.32), 0.20, 0.045, towel, axis="Y")
    b.box("Vanity wooden comb", (4.4, -4.5, 0.05), (1.6, 0.10, 0.06), m["walnut"], bevel=0.02)
    for i in range(18):
        b.box(
            "Comb tooth",
            (3.65 + i * 0.085, -4.64, 0.045),
            (0.027, 0.24, 0.045),
            m["walnut"],
            bevel=0.009,
        )
    return result(
        "On a limestone bathroom vanity, stamped handmade soap bars rest on square and circular wooden trays. Pump bottles, rolled terry towels and a wooden comb establish the setting. Add the green inspection border only to the bars selected by the original shape-and-region rule; keep every silhouette and tray membership unchanged.",
        soap_bars=records,
        regions=P["regions"],
        frame_cache="all",
    )


def analogy(P, m, api):
    family = P["family"]
    traffic = family == "O-11"
    lid = family == "O-12"
    if lid and P.get("view_transform"):
        import bpy

        bpy.context.scene.view_settings.view_transform = P["view_transform"]
        bpy.context.scene.view_settings.look = "None"
    table(m, "Signal maintenance bench" if traffic else "Baker pastry workbench")
    if traffic:
        b.box(
            "Traffic workshop rubber service mat",
            (0, 0, 0.012),
            (12.2, 9.6, 0.022),
            m["rubbermat"],
            bevel=0.06,
        )
        for x in [-5.8, 5.8]:
            for y in [-4, -3, -2, -1, 0, 1, 2, 3, 4]:
                b.box("Safety edge stripe", (x, y, 0.026), (0.1, 0.5, 0.01), m["yellow"], bevel=0)
        b.box("Multimeter", (-4.3, 5.5, 0.1), (1.3, 0.65, 0.2), m["yellow"], bevel=0.09)
        b.box("Multimeter readout", (-4.5, 5.5, 0.21), (0.48, 0.4, 0.018), m["black"], bevel=0.01)
        b.tube(
            "Meter red test lead",
            [(-3.8, 5.4, 0.1), (-2.9, 5.1, 0.06), (-2.5, 5.7, 0.05)],
            0.025,
            m["red"],
        )
        b.box("Service manual", (3.7, 5.5, 0.06), (2.4, 0.9, 0.1), m["paperwhite"], bevel=0.02)
        b.text("Manual title", "SIGNAL SERVICE", (3.7, 5.5, 0.12), 0.17, m["black"])
    else:
        bakery_props(m)
    cols = max(c["col"] for c in P["review_cells"]) + 1
    presets = {
        "O-10": [(0, 0, 1, 1), (0, 0, 1, 3), (0, 0, 1, 3), (0, 0, 3, 1), (0, 1, 1, 1)],
        "O-13": [(0, 0, 3, 1), (0, 0, 1, 3), (0, 0, 3, 1), (0, 1, 2, 2), (0, 1, 1, 1)],
        "O-14": [(1, 0, 1, 1), (0, 0, 1, 3), (0, 1, 2, 2), (0, 0, 1, 3), (1, 0, 1, 1)],
    }
    typ = presets.get(family, [(1, 1, 1, 1)] * 5)[int(P["sample"])]
    records = []
    # Source rows are separated to keep the real objects from intersecting.
    for ci, cell in enumerate(P["review_cells"]):
        row, col = cell["row"], cell["col"]
        states = cell["states"]
        root = b.root("Signal unit" if traffic else "Pastry tool assembly")
        initial = states[0]
        width, height = [v * S for v in initial["size"]]
        pts = [(q[0] * width, -q[1] * height) for q in cell["polygon"]]
        paint = animated_color(
            "Stable source color " + str(ci),
            states,
            rough=0.72 if lid else 0.45,
            specular=0.12 if lid else None,
            emission=0.6 if traffic else 0,
            mapper=color_mapper(P.get("base_color_map")) if lid else None,
        )
        if traffic:
            # A genuine signal housing, visor, lens, LED grid and mounting rail.
            w = max(width, 1.2)
            h = max(height, 1.1)
            b.box(
                "Signal weatherproof housing",
                (0, 0, 0.14),
                (w + 0.28, h + 0.28, 0.26),
                m["black_ptd"],
                root,
                bevel=0.10,
            )
            b.box(
                "Signal LED face backing",
                (0, 0, 0.285),
                (w + 0.12, h + 0.12, 0.035),
                m["black"],
                root,
                bevel=0.06,
            )
            K.prism("Source-shaped traffic signal lens", pts, 0.31, 0.34, paint, root)
            for xx in [-0.35, 0, 0.35]:
                for yy in [-0.25, 0, 0.25]:
                    b.sphere("Lens LED optic", (xx * w, yy * h, 0.35), 0.018, m["glassy"], root)
            b.box(
                "Signal visor lip",
                (0, h / 2 + 0.09, 0.43),
                (w + 0.28, 0.16, 0.28),
                m["black_ptd"],
                root,
                bevel=0.04,
            )
            for xx in [-w / 2 - 0.06, w / 2 + 0.06]:
                b.cyl(
                    "Signal fastening screw",
                    (xx, -h / 2 - 0.05, 0.29),
                    0.025,
                    0.025,
                    m["steel"],
                    root,
                )
        else:
            # Rolled metal pastry cutter walls, open all the way through.
            for i, a in enumerate(pts):
                c = pts[(i + 1) % len(pts)]
                b.mesh(
                    "Pastry cutter steel wall",
                    [
                        (a[0], a[1], 0.015),
                        (c[0], c[1], 0.015),
                        (c[0], c[1], 0.23),
                        (a[0], a[1], 0.23),
                    ],
                    [(0, 1, 2, 3)],
                    m["steel"],
                    root,
                )
            rim = b.tube(
                "Colored rolled cutter grip",
                [(q[0], q[1], 0.235) for q in pts + [pts[0]]],
                0.018,
                paint,
                root,
            )
            fill = K.prism(
                "Fitted silicone baking cover" if lid else "Removable fondant insert",
                pts,
                0.018,
                0.20 if lid else 0.09,
                paint,
                root,
            )
            if lid:
                handle = b.root("Spice grinder head")
                handle.parent = fill
                cap = min(width, height) * 0.22
                b.lathe(
                    "Grinder collar",
                    [(0.0, cap * 0.92), (0.05, cap * 0.98), (0.16, cap * 0.98),
                     (0.20, cap * 0.86)],
                    m["steel"],
                    handle,
                    center=(0, 0, 0.20),
                )
                b.lathe(
                    "Grinder dome",
                    [(0.0, cap * 0.86), (0.10, cap * 0.80), (0.19, cap * 0.52),
                     (0.24, cap * 0.20), (0.26, 0.0)],
                    m["steel"],
                    handle,
                    center=(0, 0, 0.40),
                )
                b.cyl("Grinder crank shaft", (0, 0, 0.70), cap * 0.07, 0.12, m["steel"], handle)
                b.tube(
                    "Grinder crank arm",
                    [(0, 0, 0.76), (cap * 1.15, 0, 0.78), (cap * 1.15, 0, 0.66)],
                    cap * 0.055,
                    m["steel"],
                    handle,
                )
                b.sphere("Grinder crank knob", (cap * 1.15, 0, 0.62), cap * 0.16,
                         m["black_ptd"], handle)
                # A glass belly so the contents — and therefore the colour — read as real.
                b.lathe(
                    "Grinder glass body",
                    [(0.0, cap * 0.74), (0.02, cap * 0.80), (0.16, cap * 0.80),
                     (0.18, cap * 0.74)],
                    b.mat("Grinder glass", (232, 236, 238), 0.08, transmission=0.84),
                    handle,
                    center=(0, 0, 0.02),
                )
            for f, state in enumerate(states):
                fill_state = 1 if lid else typ[0] if col == 0 else typ[1]
                weight = typ[2] if col == 0 else typ[3]
                if family == "O-14" and col == 1:
                    fill_state = typ[0]
                    weight = typ[2]
                if row == 1 and col > 0 and family in ["O-10", "O-13", "O-14"]:
                    birth = cell["birth"]
                    t = max(0, min(1, (f - birth) / 24))
                    if family == "O-14" and col == 1:
                        pass
                    elif family == "O-13" and col == 2 and typ[1] == 1:
                        fill_state = max(0, min(1, (f - 69) / 12))
                    elif f < birth + 24:
                        fill_state = (1 - t) * (
                            1 if family in ["O-13", "O-14"] else typ[0]
                        ) + t * typ[1]
                        weight = typ[2] + t * (typ[3] - typ[2])
                show(fill, bool(fill_state > 0.48 and state["visible"]), f + 1, api)
                # Full versus open is a removable insert, not a filled contour mesh.
                fill.scale.z = max(0.001, float(fill_state))
                fill.keyframe_insert("scale", frame=f + 1)
                rim.data.bevel_depth = 0.014 * weight
                rim.data.keyframe_insert("bevel_depth", frame=f + 1)
        x = (col - (cols - 1) / 2) * (3.65 if cols == 3 else 7.4)
        y = 2.25 if row == 0 else -1.6
        reference_y = (
            P["review_cells"][0]["states"][0]["center"][1]
            if row == 0
            else next(c for c in P["review_cells"] if c["row"] == 1 and c["col"] == 0)["states"][0][
                "center"
            ][1]
        )
        origin_x = initial["center"][0]
        for f, state in enumerate(states, 1):
            dy = -(state["center"][1] - reference_y) * S
            dx = (state["center"][0] - origin_x) * S
            root.location = (x + dx, y + dy, 0.03)
            sx = state["size"][0] / initial["size"][0]
            sy = state["size"][1] / initial["size"][1]
            root.scale = (sx, sy, (sx * sy) ** 0.5 if lid else 1)
            root.keyframe_insert("location", frame=f)
            root.keyframe_insert("scale", frame=f)
            # Visibility belongs to the whole object; the fitted insert has its own state.
            for ob in subtree(root):
                if not traffic and ob.name.startswith(
                    ("Removable fondant", "Fitted silicone", "Lid pull", "Lid handle")
                ):
                    continue
                api.set_visible(ob, state["visible"], f)
        if traffic and col == cols - 1:
            b.box(
                "Signal vertical adjustment rail",
                (x, y, 0.014),
                (0.12, 4, 0.025),
                m["steel"],
                bevel=0.01,
            )
        b.text(
            "Reference query label",
            "REFERENCE" if row == 0 else "MATCH THE CHANGE",
            (x, y - 1.65, 0.035),
            0.13,
            m["paperwhite"] if traffic else m["black"],
        )
        if col < cols - 1:
            ax = x + (1.84 if cols == 3 else 3.7)
            b.tube(
                "Bench instruction arrow",
                [(ax - 0.25, y, 0.04), (ax + 0.23, y, 0.04)],
                0.022,
                m["paperwhite"] if traffic else m["black"],
            )
            K.prism(
                "Instruction arrow tip",
                [(ax + 0.27, y), (ax + 0.09, y + 0.10), (ax + 0.09, y - 0.10)],
                0.03,
                0.045,
                m["paperwhite"] if traffic else m["black"],
            )
        records.append(
            dict(
                row=row,
                column=col,
                birth=cell["birth"],
                states=states,
                source_polygon=cell["polygon"],
            )
        )
    prompt = {
        "O-10": "Close view of a working bakery counter: rolled-steel pastry cutters with colored grips and removable fondant inserts. Show the demonstrated open, thick-edge or filled finish visibly appearing on the matching pastry tool at the native answer time. Include a rolling pin, flour bowl, folded towel and recipe sheet. Preserve each source silhouette and the exact demonstrated finish, including samples whose rule reverses the text prompt.",
        "O-11": "A traffic-signal maintenance bench holds recognizable weatherproof signal housings with visors, LED lenses, screws and metal adjustment rails. Demonstrate the source lens-color change, then physically slide the completed signal along its vertical rail by the demonstrated distance and direction. A multimeter, test leads and service manual establish the workshop. The top examples stay fixed while each lower answer appears in source order.",
        "O-12": "A baker compares fitted silicone covers for shaped pastry molds on a clean workbench. Each cover has a raised metal pull handle and a fitted rolled-steel perimeter. In a stop-motion sizing demonstration, reveal the new color first, then stretch or contract the same flexible cover and its sizing form by the source ratio. Keep its silhouette and handle identity stable. Surround the work area with a rolling pin, flour bowl, folded linen and recipe card.",
        "O-13": "On a detailed pastry workbench, compare real rolled-steel cookie cutters with colored grip rims and fitted fondant inserts. Remove or replace the insert to match the demonstrated open or filled state, then slide the same rigid cutter vertically by the reference displacement. Preserve any final refill shown by the native clip. Keep the cutter silhouette, color and rim consistent; baking tools stay outside the work area.",
        "O-14": "A bakery sizing demonstration compares shaped pastry cutters and their removable fondant inserts. First show the reference size change on the query cutter, then visibly remove or replace its insert and change rim weight to match the reference finish. Rolled metal walls, colored grips, flour, a rolling pin, a scraper and a folded recipe make a coherent pastry station. Maintain the same query silhouette and source stage order.",
    }[family]
    return result(
        prompt,
        analogy_cells=records,
        source_transform=P["review_transform"],
        physical_mapping="Stable manufactured pastry tools or signal housings; source shapes, colors and transformations remain tied to their original cells.",
        frame_cache="all",
    )


def stage_spots(P, m, api):
    floor = surface("Theater painted wood stage", (95, 96, 95), 0.85, 75, 0.008)
    b.box("Theater stage deck", (0, 0, -0.1), (15, 15, 0.2), floor, bevel=0)
    for x in range(-7, 8):
        b.tube("Stage floorboard seam", [(x, -7, 0.007), (x, 7, 0.007)], 0.009, m["black"])
    velvet = surface("Burgundy theater velvet", (80, 14, 23), 0.96, 100, 0.028)
    for x in [i * 0.24 for i in range(-30, 31)]:
        b.cyl("Pleated theater backdrop", (x, 6.8, 2.2), 0.18, 4.4, velvet)
    for y in [-6.4, 6.4]:
        b.box("Stage edge trim", (0, y, 0.07), (14, 0.10, 0.14), m["black_ptd"], bevel=0.02)
    mid = [sum(o["center"][k] for o in P["spots"]) / 2 for k in range(2)]
    records = []
    for i, o in enumerate(P["spots"]):
        root = b.root("Moving stage spotlight fixture " + str(i))
        b.cyl("Spotlight barrel", (0, 0, 0.23), 0.26, 0.50, m["black_ptd"], root)
        b.torus("Spotlight glass lens ring", (0, 0, -0.03), 0.23, 0.027, m["steel"], root)
        b.cyl(
            "Spotlight lens",
            (0, 0, -0.043),
            0.215,
            0.015,
            st.tint("Colored lamp lens", o["rgb"]),
            root,
        )
        for dx in [-0.33, 0.33]:
            b.box("Spotlight yoke", (dx, 0, 0.2), (0.055, 0.35, 0.6), m["steel"], root, bevel=0.01)
        for z in [0.09, 0.18, 0.27, 0.36]:
            b.torus("Lamp cooling fin", (0, 0, z), 0.275, 0.019, m["black"], root)
        light = bpy.data.lights.new("Actual additive theatrical spotlight", "SPOT")
        light.energy = 8500
        light.color = b.rgba(o["rgb"])[:3]
        light.spot_blend = 0.06
        light.shadow_soft_size = 0.01
        radius = min(o["size"]) * S / 2
        light.spot_size = 2 * math.atan(radius / 6)
        ob = bpy.data.objects.new("Gelled stage spotlight", light)
        bpy.context.collection.objects.link(ob)
        path = []
        for f in range(P["frames"]):
            # Native clips hold initially, then use a constant-speed 25-frame converge.
            t = max(0, min(1, (f - 5) / (P["frames"] - 6)))
            q = [o["center"][k] * (1 - t) + mid[k] * t for k in range(2)]
            path.append(q)
            pos = (*xy(q), 6)
            root.location = (pos[0], pos[1], 6.18)
            root.keyframe_insert("location", frame=f + 1)
            ob.location = pos
            ob.keyframe_insert("location", frame=f + 1)
        records.append(dict(rgb=o["rgb"], radius_px=min(o["size"]) / 2, path=path))
    output = result(
        "Inside a small theater, two visible gelled stage spotlights illuminate a plank stage beneath pleated velvet curtains. Their round pools move toward the original midpoint at equal speed. Actual additive light contributions create the brighter overlap and final mixed pool; no opaque discs or painted circles stand in for light.",
        spotlights=records,
        midpoint=mid,
        stage_lighting=True,
        frame_cache="all",
    )
    output[1]["camera_plane"] = "cake"
    return ((-7, -7, 7, 7, 2.3), *output[1:])


def _o2_paint(name, albedo, rough, specular, bump=0.0):
    mat = bpy.data.materials.new(f"O-2 {name} {tuple(round(v, 4) for v in albedo)}")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*albedo, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Specular IOR Level"].default_value = specular
    if bump:
        tex = nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 70
        tex.inputs["Detail"].default_value = 3
        bmp = nodes.new("ShaderNodeBump")
        bmp.inputs["Distance"].default_value = 0.006
        bmp.inputs["Strength"].default_value = bump
        links.new(tex.outputs["Fac"], bmp.inputs["Height"])
        links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def paint_mix(P, m, api):
    import o2_paint_colour as o2
    from scene_settings import art_props

    scene = bpy.context.scene
    for key, value in o2.VIEW.items():
        setattr(scene.view_settings, key, value)
    grey = o2.probe_grey(P["sample"])

    def solve(rgb, element):
        return (grey,) * 3 if grey is not None else o2.albedo(rgb, element)

    calibration = dict(view=o2.VIEW, response=o2.RESPONSE, probe_grey=grey, elements={})
    table(m, "Artist paint-mixing table")
    art_props(m)
    b.box(
        "White enamel mixing palette", (0, 0, 0.055), (10.5, 8.8, 0.11), m["cream_ptd"], bevel=0.18
    )
    for i, rgb in enumerate(P["pigments"]):
        x = -2.6 if i == 0 else 2.6
        side = "L" if i == 0 else "R"
        dollop_albedo = solve(rgb, "dollop_" + side)
        label_albedo = solve(rgb, "label_" + side)
        calibration["elements"]["dollop_" + side] = dict(target=list(rgb), albedo=dollop_albedo)
        calibration["elements"]["label_" + side] = dict(target=list(rgb), albedo=label_albedo)
        color = _o2_paint("thick source oil pigment", dollop_albedo, 0.5, 0.2, bump=0.018)
        b.sphere("Thick paint dollop", (x, 2.4, 0.18), 0.61, color)
        for k in range(4):
            b.tube(
                "Paint dollop knife ridges",
                [(x - 0.4 + k * 0.2, 2.1, 0.53), (x - 0.25 + k * 0.2, 2.6, 0.59)],
                0.028,
                color,
            )
        b.box("Metal paint tube", (x, 3.6, 0.18), (1.6, 0.5, 0.3), m["steel"], bevel=0.08)
        b.box(
            "Paint tube color label",
            (x, 3.6, 0.335),
            (0.9, 0.43, 0.016),
            _o2_paint("tube label", label_albedo, 0.7, 0.1),
            bevel=0.01,
        )
        b.cyl("Paint tube cap", (x + 1.0, 3.6, 0.18), 0.16, 0.27, m["black"], axis="X")
    for x in [-2.8, 2.8]:
        b.box(
            "White tape swatch side",
            (x, -1.3, 0.17),
            (0.16, 3.4, 0.022),
            m["paperwhite"],
            bevel=0.012,
        )
    for y in [-3.0, 0.4]:
        b.box(
            "White tape swatch end", (0, y, 0.17), (5.75, 0.16, 0.022), m["paperwhite"], bevel=0.012
        )
    mixture = [solve(rgb, "zone") for rgb in P["mixture"]]
    calibration["mixture_albedo"] = [[round(v, 5) for v in a] for a in mixture]
    paint = _o2_paint("benchmark pigment mixing proof", mixture[0], 0.7, 0.05)
    base = paint.node_tree.nodes.get("Principled BSDF").inputs["Base Color"]
    for f, a in enumerate(mixture, 1):
        base.default_value = (*a, 1)
        base.keyframe_insert("default_value", frame=f)
    for fc in paint.node_tree.animation_data.action.fcurves:
        for key in fc.keyframe_points:
            key.interpolation = "CONSTANT"
    swatch = b.box(
        "Wet pigment mixture inside tape", (0, -1.3, 0.175), (5.4, 3.2, 0.03), paint, bevel=0.01
    )
    for f in range(P["frames"]):
        api.set_visible(swatch, f >= 5, f + 1)
    knife = b.root("Palette knife")
    b.box("Palette knife blade", (0, 0, 0.06), (0.68, 0.29, 0.025), m["steel"], knife, bevel=0.06)
    b.cyl("Palette knife neck", (0.48, 0, 0.12), 0.025, 0.3, m["steel"], knife, axis="X")
    b.box(
        "Palette knife wood handle",
        (0.94, 0, 0.18),
        (0.7, 0.17, 0.13),
        m["walnut"],
        knife,
        bevel=0.05,
    )
    for f in range(P["frames"]):
        t = max(0, min(1, (f - 5) / 29))
        x = 1.8 * math.sin(t * math.tau * 2)
        y = -1.3 + 1.0 * math.cos(t * math.tau * 2)
        knife.location = (x, y, 0.17 if f < 35 else 0.45)
        knife.rotation_euler.z = -0.5
        knife.keyframe_insert("location", frame=f + 1)
    b.text("Swatch caption", "PIGMENT MIXING TEST", (0, -3.75, 0.15), 0.19, m["black"])
    return result(
        "A working artist table holds two thick paint dollops beside their labeled metal tubes and a white-taped rectangular test swatch on an enamel palette. A real palette knife visibly works the test mixture while both original pigments remain available for comparison. Preserve the benchmark mixture colors inside the marked rectangle. Bristle brushes, a brush pot, folded cloth and sketchbook complete the studio.",
        pigments=P["pigments"],
        mixture=P["mixture"],
        color_scope="Benchmark subtractive RGB proof rendered on paint; real pigment spectra are not inferred from RGB alone.",
        color_calibration=calibration,
        frame_cache="all",
    )

BUILDERS = {
    "soap_regions": soap_regions,
    "physical_analogy": analogy,
    "stage_spotlights": stage_spots,
    "paint_mixing": paint_mix,
}
