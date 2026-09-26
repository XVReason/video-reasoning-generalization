
from __future__ import annotations
import math
import random
import bpy
import numpy as np
import kits as K
import render_designs as b
import stage as st
from scene_objects import S, xy, table, result, surface, rectangle, alpha_material
from scene_new_scenes import show, bakery_props
from scene_settings import art_props, familiar_object


def finish(prompt, **audit):
    out = result(prompt, frame_cache="all", **audit)
    out[1]["camera_plane"] = "cake"
    return out


def ground(m):
    soil = surface("Garden soil", (137, 112, 77), 0.93, 100, 0.025)
    b.box("Garden bed", (0, 0, -0.12), (14, 14, 0.24), soil, bevel=0.03)
    for x in [-6.65, 6.65]:
        b.box("Garden timber edging", (x, 0, 0.09), (0.14, 13.3, 0.25), m["walnut"], bevel=0.02)
    for y in [-6.65, 6.65]:
        b.box("Garden timber edging", (0, y, 0.09), (13.3, 0.14, 0.25), m["walnut"], bevel=0.02)


def survey(P, m, api):
    ground(m)
    anchors = sorted(P["anchors"], key=lambda q: q["number"])
    for a in anchors:
        x, y = xy(a["center"])
        b.cyl("Survey stake", (x, y, 0.21), 0.10, 0.42, m["walnut"])
        b.cyl("Numbered blue survey cap", (x, y, 0.46), 0.30, 0.09, m["blue"])
        b.text("Large anchor number", str(a["number"]), (x, y, 0.511), 0.32, m["paperwhite"])
        b.cyl("Cord center fastening", (x, y, 0.52), 0.025, 0.035, m["steel"])
    segments = []
    for i, (a, c) in enumerate(zip(anchors, anchors[1:])):
        aa, cc = xy(a["center"]), xy(c["center"])
        line = b.tube("Red taut survey cord", [(*aa, 0.525), (*cc, 0.525)], 0.022, m["red"])
        values = []
        for f in range(P["frames"]):
            t = max(0, min(1, ((f - 5) / (P["frames"] - 11)) * 4 - i))
            line.data.bevel_factor_end = t
            line.data.keyframe_insert("bevel_factor_end", frame=f + 1)
            api.set_visible(line, t > 0, f + 1)
            values.append(t)
        segments.append(dict(start=a["number"], end=c["number"], growth=values))
    b.box("Survey notebook", (-4.4, 5.9, 0.06), (1.8, 0.75, 0.1), m["paperwhite"], bevel=0.02)
    b.text("Notebook title", "GARDEN SURVEY", (-4.4, 5.9, 0.12), 0.15, m["black"])
    for x, y in [(-4.1, 4.6), (3.9, 4.6), (-4.1, -4.4), (4.1, -4.4)]:
        b.cyl(
            "Terracotta garden planter",
            (x, y, 0.24),
            0.42,
            0.48,
            surface("Terracotta clay", (166, 86, 47), 0.89, 100, 0.02),
        )
        b.cyl("Potting soil", (x, y, 0.49), 0.37, 0.035, m["walnut"])
        for a in np.linspace(0, math.tau, 9, endpoint=False):
            b.sphere(
                "Herb leaves",
                (x + 0.22 * math.cos(a), y + 0.22 * math.sin(a), 0.65),
                0.23,
                m["green"],
                scale=(0.4, 1, 0.27),
            )
    out = finish(
        "A garden layout is measured between five blue numbered stake caps. Large readable numbers identify the original positions. Draw a taut red survey cord from the center of 1 to 2, then 2 to 3, 3 to 4 and 4 to 5. Soil, timber bed edging, herb planters and a survey notebook establish a real garden setting.",
        anchors=anchors,
        segments=segments,
    )
    return ((-4.7, -4.9, 4.7, 5.0, 0.9), *out[1:])


def transfer_grid(P, m, api):
    n = P["grid_n"]
    cell = 12 / n
    b.box("Warehouse transfer deck", (0, 0, -0.1), (14, 14, 0.2), m["concrete"], bevel=0.02)
    for i in range(n + 1):
        for axis in [0, 1]:
            pos = [0, 0, 0.012]
            size = [12.05, 0.045, 0.022]
            pos[axis] = -6 + i * cell
            if axis == 0:
                size = [0.045, 12.05, 0.022]
            b.box("Continuous painted grid line", pos, size, m["paperwhite"], bevel=0)
    for i in range(n):
        b.text("Grid column", str(i + 1), (-6 + (i + 0.5) * cell, -6.35, 0.016), 0.24, m["black"])
        b.text("Grid row", chr(65 + i), (-6.35, 6 - (i + 0.5) * cell, 0.016), 0.24, m["black"])
    for i, o in enumerate(P["pallets"]):
        root = b.root("Rigid parcel pallet " + str(i + 1))
        w = o["size"][0] * S
        for k in [-0.35, 0, 0.35]:
            b.box(
                "Pallet slat", (k * w, 0, 0.06), (w * 0.22, w, 0.12), m["maple"], root, bevel=0.018
            )
        paint = surface("Blue shipping crate", o["rgb"], 0.65, 100, 0.006)
        b.box(
            "Separate shipping crate",
            (0, 0, 0.34),
            (w * 0.88, w * 0.88, 0.48),
            paint,
            root,
            bevel=0.035,
        )
        b.box("Crate lid", (0, 0, 0.59), (w * 0.91, w * 0.91, 0.06), paint, root, bevel=0.03)
        for k in [-0.25, 0.25]:
            b.box("Packing strap", (k * w, 0, 0.625), (0.045, w * 0.91, 0.014), m["black"], root)
        b.box("Shipping label", (0, 0, 0.632), (w * 0.4, w * 0.23, 0.015), m["paperwhite"], root)
        b.text("Parcel index", str(i + 1), (0, 0, 0.646), w * 0.18, m["black"], root)
        for f, q in enumerate(o["path"], 1):
            root.location = (*xy(q), 0)
            root.keyframe_insert("location", frame=f)
    return finish(
        "On a concrete warehouse transfer deck, clear white lines mark every cell of the original grid. Blue shipping crates sit on separate wooden pallets with straps, lids and readable parcel labels. Move all pallets together by the exact source step count and direction, preserving the source paths and staying within the marked grid.",
        grid_n=n,
        pallets=P["pallets"],
        direction=P["direction"],
        step_count=P["step_count"],
    )


def footlights(P, m, api):
    table(m, "Stage service workbench")
    lamps = P["lamps"]
    b.box("Footlight mounting rail", (0, 0, 0.04), (11, 0.5, 0.08), m["black_ptd"], bevel=0.025)
    for i, o in enumerate(lamps):
        x = xy(o["center"])[0]
        b.box("Lamp mounting base", (x, 0, 0.10), (0.64, 0.64, 0.12), m["black_ptd"], bevel=0.06)
        b.cyl("Footlight stem", (x, 0, 0.30), 0.065, 0.34, m["steel"])
        b.cyl("Footlight aluminum reflector", (x, 0, 0.56), 0.35, 0.35, m["black_ptd"])
        b.torus("Footlight silver rim", (x, 0, 0.75), 0.32, 0.032, m["alu"])
        mat = st.tint("Footlight unique diffuser " + str(i), (90, 90, 90)).copy()
        node = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        for f, on in enumerate(o["on"], 1):
            rgb = (1, 0.30, 0.003, 1) if on else (0.055, 0.055, 0.055, 1)
            for name in ["Base Color", "Emission Color"]:
                node.inputs[name].default_value = rgb
                node.inputs[name].keyframe_insert("default_value", frame=f)
            node.inputs["Emission Strength"].default_value = 0.8 if on else 0
            node.inputs["Emission Strength"].keyframe_insert("default_value", frame=f)
        b.sphere("Frosted lamp lens", (x, 0, 0.745), 0.31, mat, scale=(1, 1, 0.24))
        b.text("Fixture index", str(i + 1), (x, -0.49, 0.025), 0.19, m["black"])
        b.tube(
            "Lamp power cable",
            [(x, 0.15, 0.09), (x, 0.9, 0.045), (x + 0.3, 1.1, 0.04)],
            0.022,
            m["black"],
        )
    b.box("Lighting controller", (0, 2.3, 0.15), (3.3, 1.15, 0.3), m["black_ptd"], bevel=0.07)
    for x in np.linspace(-1.25, 1.25, 10):
        b.box("Controller slider", (float(x), 2.3, 0.32), (0.10, 0.5, 0.04), m["alu"])
    b.text("Lighting service panel", "FOOTLIGHT SERVICE", (0, 3.15, 0.025), 0.24, m["black"])
    out = finish(
        "Ten recognizable stage footlights remain attached to their service rail on a workbench. Each has a reflector, frosted lens, numbered base and power cable. Switch only the specified fixtures between glowing gold and unlit gray at the exact native frames; no fixture moves, disappears or changes shape.",
        lamps=lamps,
    )
    return ((-5.8, -1.5, 5.8, 3.6, 0.9), *out[1:])


def sweets(P, m, api):
    table(m, "Confectioner packing counter")
    bakery_props(m)
    records = []
    for i, o in enumerate(P["initial_objects"]):
        if o.get("area", 0) < 150:
            continue
        x, y = xy(o["center"])
        w, h = [v * S for v in o["size"]]
        keep = math.dist(o["rgb"], P["majority_rgb"]) < 40
        alphas = [1] * P["frames"] if keep else P["fade_alpha"]
        root = b.root("Wrapped sweet " + str(i))
        mat = alpha_material("Foil wrapper " + str(i), o["rgb"], alphas, emission=0, rough=0.35)
        b.sphere(
            "Foil wrapped chocolate", (0, 0, 0.18), 0.5, mat, root, scale=(w * 0.72, h * 0.85, 0.34)
        )
        for side in [-1, 1]:
            for k in range(5):
                a = k * math.tau / 5
                b.mesh(
                    "Twisted wrapper foil",
                    [
                        (side * w * 0.30, 0, 0.18),
                        (side * w * 0.49, 0.17 * h * math.cos(a), 0.18 + 0.10 * math.sin(a)),
                        (
                            side * w * 0.49,
                            0.17 * h * math.cos(a + 0.9),
                            0.18 + 0.10 * math.sin(a + 0.9),
                        ),
                    ],
                    [(0, 1, 2)],
                    mat,
                    root,
                )
        root.location = (x, y, 0)
        for f, a in enumerate(alphas, 1):
            show(root, a > 0.001, f, api)
        records.append(dict(rgb=o["rgb"], center=o["center"], keep=keep, alpha=alphas))
    return finish(
        "On a confectioner counter, individually foil-wrapped sweets retain their original colors and positions. Keep all sweets of the most frequent color unchanged. Fade the other complete sweets, including wrapper ends and shadows, according to the native sequence until they are completely absent.",
        sweets=records,
        majority_rgb=P["majority_rgb"],
        category_counts=P["category_counts"],
    )


def farm_maze(P, m, api):
    ground(m)
    n = 15
    pitch = 12 / n
    leaf = surface("Farm corn leaves", (76, 111, 35), 0.9, 100, 0.018)
    stalk = surface("Corn stalk", (141, 155, 63), 0.9, 100, 0.01)

    def cell(rc):
        return (-6 + (rc[1] + 0.5) * pitch, 6 - (rc[0] + 0.5) * pitch)

    rng = random.Random(39)
    verts = []
    faces = []
    for c in P["cells"]:
        if not c["blocked"]:
            continue
        x, y = cell((c["row"], c["col"]))
        for dx in [-0.24, 0, 0.24]:
            for dy in [-0.24, 0, 0.24]:
                z = 0.74 + rng.random() * 0.15
                b.cyl("Corn plant stalk", (x + dx, y + dy, z / 2), 0.015, z, stalk, vertices=6)
                for k in range(4):
                    a = k * math.pi / 2
                    start = len(verts)
                    verts += [
                        (x + dx, y + dy, z * 0.4),
                        (
                            x + dx + 0.18 * math.cos(a) - 0.065 * math.sin(a),
                            y + dy + 0.18 * math.sin(a) + 0.065 * math.cos(a),
                            z * 0.7,
                        ),
                        (x + dx + 0.30 * math.cos(a), y + dy + 0.30 * math.sin(a), z * 0.43),
                        (
                            x + dx + 0.18 * math.cos(a) + 0.065 * math.sin(a),
                            y + dy + 0.18 * math.sin(a) - 0.065 * math.cos(a),
                            z * 0.7,
                        ),
                    ]
                    faces.append((start, start + 1, start + 2, start + 3))
                b.sphere(
                    "Golden corn tassel",
                    (x + dx, y + dy, z),
                    0.035,
                    m["yellow"],
                    scale=(0.5, 0.5, 2),
                )
    b.mesh("Corn field leaves", verts, faces, leaf)
    for x, y in [(-7, 5), (7, 4), (-7, -4), (7, -5)]:
        b.cyl("Farm tree trunk", (x, y, 0.8), 0.14, 1.6, m["walnut"])
        b.sphere("Farm tree crown", (x, y, 1.7), 0.65, leaf, scale=(1, 1, 1.25))
    for name, rc, color in [
        ("START", P["maze_start"], m["green"]),
        ("DESTINATION", P["maze_goal"], m["red"]),
    ]:
        x, y = cell(rc)
        b.tube(
            name + " marked ground ring",
            [
                (x + 0.27 * math.cos(t), y + 0.27 * math.sin(t), 0.021)
                for t in np.linspace(0, math.tau, 49)
            ],
            0.035,
            color,
        )
        b.cyl(name + " flagpole", (x - 0.3, y, 0.55), 0.025, 1.1, m["steel"])
        b.box(name + " flag", (x - 0.07, y, 0.97), (0.45, 0.025, 0.20), color, bevel=0.012)
        b.text(name + " label", name, (x, y - 0.29, 0.03), 0.09, m["black"])
    path = P["objects"][0]["path"]
    route = P["route"]
    root = b.root("Farm maze visitor")
    b.sphere(
        "Visitor head", (0, 0, 0.49), 0.085, surface("Visitor skin", (182, 139, 108), 0.8)
    ).parent = root
    b.box("Visitor jacket", (0, 0, 0.31), (0.18, 0.14, 0.22), m["blue"], root, bevel=0.05)
    for x in [-0.055, 0.055]:
        b.box("Visitor boot", (x, -0.035, 0.08), (0.075, 0.16, 0.09), m["black"], root, bevel=0.025)
    for f, q in enumerate(path, 1):
        root.location = (*xy(q), 0)
        root.keyframe_insert("location", frame=f)
    for j, rc in enumerate(route):
        x, y = cell(rc)
        mark = b.cyl("Visited dirt trail marker", (x, y, 0.025), 0.15, 0.015, m["yellow"])
        onset = round(j / max(1, len(route) - 1) * (P["frames"] - 1))
        for f in range(P["frames"]):
            api.set_visible(mark, f >= onset, f + 1)
    return finish(
        "A realistic corn maze has dirt walking lanes, rows of corn stalks with leaves and tassels, timber edging, grass and farm trees. A visitor follows the exact open-cell route from the clearly marked START to the red DESTINATION flag. Each visited cell stays marked on the dirt; the camera keeps every turn legible above the crops.",
        grid_n=15,
        cells=P["cells"],
        route=route,
        path=path,
        start=P["maze_start"],
        goal=P["maze_goal"],
    )


def craft_removal(P, m, api):
    table(m, "Craft workshop counter")
    art_props(m)
    records = []
    for i, o in enumerate(P["objects"]):
        root = b.root("Recognizable craft object " + str(i))
        w, h = o["bbox"][2:]
        ratio = o["area"] / (w * h)
        shape = "triangle" if ratio < 0.62 else "disc" if ratio < 0.87 else "square"
        oo = dict(
            o,
            review_shape=shape,
            review_size=[w, h],
            review_polygon=[
                [o["center"][0] + p[0], o["center"][1] + p[1]] for p in o["review_local_polygon"]
            ],
        )
        familiar_object(oo, root, m)
        root.location = (*xy(o["center"]), 0)
        alphas = [0 if a <= 0.02 else a for a in o["alpha"]]
        for ob in root.children_recursive:
            if ob.type != "MESH" and ob.type != "CURVE":
                continue
            for slot in ob.material_slots:
                base = slot.material
                if base:
                    nodes = base.node_tree.nodes
                    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
                    if bsdf:
                        col = bsdf.inputs["Base Color"].default_value
                        slot.material = alpha_material(
                            "Removed craft component " + str(i),
                            [round(v * 255) for v in col[:3]],
                            alphas,
                            emission=0,
                        )
        for f, a in enumerate(alphas, 1):
            show(root, a > 0, f, api)
        records.append(
            dict(id=o["id"], shape=shape, center=o["center"], rgb=o["rgb"], alpha=alphas)
        )
    return finish(
        "On a detailed craft table, source circles become molded rubber balls, triangles become triangular zippered pencil pouches, and squares become ribboned gift boxes. Preserve the original count, silhouette, orientation, positions and colors. Only the objects removed in the native clip fade out completely, including every attached detail.",
        objects=records,
        removed_ids=[r["id"] for r in records if r["alpha"][-1] == 0],
        source_exception="Native sample 00002 removes three objects; this observed behavior takes precedence over the generic one-object wording.",
    )


def pipes(P, m, api):
    table(m, "Pipe puzzle workshop")
    R = P["rotors"]
    angles = R["angles_image_clockwise_deg"]
    centers = [(-1.5, 1.5), (1.5, 1.5), (-1.5, -1.5), (1.5, -1.5)]
    b.box("Pipe puzzle hardwood base", (0, 0, 0.06), (6.6, 6.6, 0.12), m["walnut"], bevel=0.09)
    for i, (x, y) in enumerate(centers):
        root = b.root("Wooden square pipe tile " + str(i + 1))
        b.box(
            "Separate square puzzle tile",
            (0, 0, 0.19),
            (2.91, 2.91, 0.22),
            m["maple"],
            root,
            bevel=0.07,
        )
        b.tube(
            "Blue rigid elbow pipe",
            [(-1.5, 0, 0.46), (-0.3, 0, 0.46), (-0.09, 0.09, 0.46), (0, 0.3, 0.46), (0, 1.5, 0.46)],
            0.12,
            m["blue"],
            root,
        )
        for q in [(-0.8, 0, 0.46), (0, 0.8, 0.46)]:
            b.torus(
                "Pipe mounting clamp", q, 0.135, 0.022, m["steel"], root, axis="X" if q[0] else "Y"
            )
        for f, a in enumerate(angles):
            root.location = (x, y, 0)
            root.rotation_euler.z = -math.radians(a[i])
            root.keyframe_insert("rotation_euler", frame=f + 1)
        for dx, dy in [(-1.13, -1.13), (1.13, -1.13)]:
            b.cyl("Tile retaining screw", (dx, dy, 0.315), 0.045, 0.025, m["steel"], root)
    b.box("Puzzle assembly notes", (0, 4.3, 0.04), (4.0, 0.85, 0.08), m["paperwhite"], bevel=0.03)
    b.text("Puzzle title", "CONNECT ALL FOUR ELBOWS", (0, 4.3, 0.09), 0.23, m["black"])
    b.box("Workshop spare pipe", (-4.7, 0, 0.16), (0.25, 2.0, 0.25), m["steel"], bevel=0.10)
    return result(
        "A real wooden pipe-connection puzzle sits on a carpentry workbench. Four separate square wooden tiles carry rigid blue pipe elbows with metal mounting clamps. Reproduce the native quarter-turn sequence while keeping tile centers fixed. The pipe ends meet across neighboring tile edges in the solved continuous loop. Keep the overhead camera fixed.",
        frame_cache="all",
        centers=R["centres_px"],
        angles=angles,
        final_angles=angles[-1],
        mechanism="Stop-motion quarter-turns, as in native source; no interpolated square-tile intersection.",
    )


def palette(P, m, api):
    table(m, "Watercolor artist counter")
    before_props = set(bpy.data.objects)
    art_props(m)
    # Keep the art tools near the working palette, inside this family's close view.
    for ob in set(bpy.data.objects) - before_props:
        if ob.parent:
            continue
        from mathutils import Vector
        points = [q.matrix_world @ Vector(v) for q in [ob, *ob.children_recursive]
                  if q.type in {"MESH", "CURVE", "FONT"} for v in q.bound_box]
        if points:
            cy = (min(p.y for p in points) + max(p.y for p in points)) / 2
            if abs(cy) > 3.5:
                ob.location.y -= math.copysign(2.6, cy)
    b.box("Watercolor paper pad", (0, 2.8, .075), (3.4, 1.8, .15), m["paperwhite"], bevel=.035)
    b.text("Watercolor paper label", "WATERCOLOR STUDIES", (0, 3.33, .157), .16, m["black"])
    for i in range(4):
        b.tube("Paper deckle edge", [(-1.62, 2.03, .04 + i * .026), (1.62, 2.03, .04 + i * .026)], .004, m["cream_ptd"])
    obs = P["beads"]
    kind = P["sequence_kind"]
    xs = [xy(o["center"])[0] for o in obs]
    radii = [o["size"][0] * S / 2 for o in obs]
    footprint_scale = min([1.0] + [
        max(0.1, (abs(xs[i] - xs[j]) - 0.22) / (radii[i] + radii[j]))
        for i in range(len(obs)) for j in range(i)
    ])
    pan_records = []
    b.box(
        "Porcelain paint palette",
        ((min(xs) + max(xs)) / 2, 0, 0.10),
        (max(xs) - min(xs) + 1.8, 1.65, 0.20),
        m["paperwhite"],
        bevel=0.25,
    )
    for i, o in enumerate(obs):
        x = xy(o["center"])[0]
        r = radii[i] * footprint_scale
        pigment = surface("Watercolor cake pigment", o["rgb"], 0.77, 110, 0.012)
        if kind == "shape":
            # Square, triangle and diamond remain distinct physical paint cakes.
            root = b.root("Source-shaped watercolor pan")
            pts = [((q[0] - o["center"][0]) * S * footprint_scale,
                    (o["center"][1] - q[1]) * S * footprint_scale) for q in o["polygon"]]
            root.location = (x, xy(o["center"])[1], 0)
            rim = K.prism("Metal shaped paint pan", [(a * 1.06, c * 1.06) for a, c in pts], .20, .345, m["alu"], root)
            paint = K.prism("Shaped watercolor cake", pts, .34, .37, pigment, root)
            lip = b.tube("Rolled aluminum pan lip", [(a * 1.035, c * 1.035, .365) for a, c in pts + [pts[0]]], .018, m["alu"], root)
            moving = [rim, paint, lip]
        else:
            b.cyl("Aluminum watercolor pan", (x, 0, .28), r + .055, .16, m["alu"])
            b.torus("Rolled circular paint pan lip", (x, 0, .367), r + .032, .021, m["alu"])
            paint = b.cyl("Watercolor pigment", (x, 0, .335), r, .06, pigment)
            moving = [paint]
        if kind == "arithmetic":
            number = b.text("Paint batch number", str(o["number"]), (x, 0, .371), r * 1.05, m["black"])
            moving = [number]
        if i == P["answer_index"]:
            question = b.text("Missing sequence answer", "?", (x, 0, .38), r * 1.15, m["black"])
            for f in range(P["frames"]):
                for obj in moving:
                    api.set_visible(obj, f >= P["answer_birth"], f + 1)
                api.set_visible(question, f < P["answer_birth"], f + 1)
        pan_records.append(dict(center_x=x, outer_radius=r + .055, number=o.get("number"),
                                polygon=o.get("polygon") if kind == "shape" else None))
    labels = dict(color="REPEATING COLOR STUDY", shape="SHAPED WATERCOLOR CAKES", arithmetic="PAINT BATCH NUMBERS")
    b.text("Sequence study label", labels[kind], ((min(xs) + max(xs)) / 2, -1.5, 0.025), 0.27, m["black"])
    prompt = (
        "On an artist worktable, separate pans on a porcelain palette preserve the original repeating color sequence. Reveal only the missing pigment at the native answer frame."
        if kind == "color" else
        "On an artist worktable, metal watercolor pans contain source-shaped square, triangle and diamond paint cakes in the original repeating order. Replace the question mark with the correct shaped pan at the native answer frame; preserve all existing shapes and colors."
        if kind == "shape" else
        "On an artist worktable, separate watercolor mixing pans carry clearly printed paint-batch numbers. Keep the original arithmetic sequence and every existing number unchanged; replace only the question mark with the correct missing number at the native answer frame."
    ) + " Brushes, paper and art supplies provide the surrounding context."
    out = finish(
        prompt,
        beads=obs,
        sequence_kind=kind,
        pans=pan_records,
        footprint_scale=footprint_scale,
        answer_index=P["answer_index"],
        answer_birth=P["answer_birth"],
        perspective_elevation=52,
    )
    return ((min(xs) - 0.9, -3.5, max(xs) + 0.9, 3.8, 1.5), *out[1:])


def shaped_cake(root, pts, rgb, m):
    """An iced biscuit cut to the source silhouette."""
    dough = surface("Baked biscuit crumb", (198, 152, 90), 0.90, 170, 0.020)
    K.prism("Baked shaped biscuit", pts, 0.030, 0.105, dough, root)
    icing = surface("Colored royal icing", rgb, 0.42, 160, 0.005)
    K.prism("Flooded icing top", [(x * 0.90, y * 0.90) for x, y in pts], 0.104, 0.130, icing, root)
    b.tube(
        "Piped icing outline",
        [(x * 0.955, y * 0.955, 0.118) for x, y in pts + [pts[0]]],
        0.020,
        icing,
        root,
    )
    b.tube(
        "Baked edge",
        [(x, y, 0.066) for x, y in pts + [pts[0]]],
        0.016,
        dough,
        root,
    )


def cakes(P, m, api):
    table(m, "Bakery cake decorating counter")
    bakery_props(m)
    records = []
    for i, o in enumerate(P["objects"]):
        center = o["center"]
        pts = [((q[0] - center[0]) * S, (center[1] - q[1]) * S) for q in o["polygon"]]
        root = b.root("Separate source-shaped cake " + str(i))
        shaped_cake(root, pts, o["rgb"], m)
        dest = xy(o["path"][-1])
        tray = [(x * 1.16, y * 1.16) for x, y in pts]
        K.prism(
            "Destination tray recess " + str(i + 1),
            [(dest[0] + x, dest[1] + y) for x, y in tray],
            0.006,
            0.030,
            surface("Routed tray board", (206, 196, 176), 0.80, 150, 0.010),
        )
        K.prism(
            "Destination colour bed " + str(i + 1),
            [(dest[0] + x, dest[1] + y) for x, y in pts],
            0.031,
            0.040,
            st.tint("Destination identity", o["rgb"], 0.7, noise=0.1),
        )
        outline = [(dest[0] + x, dest[1] + y, 0.046) for x, y in tray + [tray[0]]]
        b.tube("Permanent destination outline", outline, 0.052, m["black"])
        b.text(
            "Destination label",
            "DESTINATION " + str(i + 1),
            (dest[0], min(y for x, y, z in outline) - 0.30, 0.034),
            0.21,
            m["black"],
        )
        paths = []
        for f, q in enumerate(o["path"]):
            moving = f > 0 and (
                math.dist(q, o["path"][f - 1]) > 0.3
                or (f + 1 < P["frames"] and math.dist(q, o["path"][f + 1]) > 0.3)
            )
            z = 0.46 if moving else 0
            root.location = (*xy(q), z)
            root.keyframe_insert("location", frame=f + 1)
            paths.append(list(root.location))
        records.append(
            dict(
                id=o["id"],
                polygon=o["polygon"],
                source_path=o["path"],
                world_path=paths,
                destination=o["path"][-1],
                rgb=o["rgb"],
            )
        )
    out = finish(
        "Iced biscuits on a bakery decorating counter, cut to the exact source silhouettes and iced in the source colors. Baked crumb edges, flooded royal icing and a piped outline identify them as biscuits, and their flatness keeps each silhouette readable from above. Every destination is marked from the first frame by its exact matching outline and label. Lift each moving cake above the board while following its native horizontal path, then lower it into its own destination without changing shape or merging with another cake.",
        cakes=records,
    )
    centers = [xy(q) for o in P["objects"] for q in o["path"]]
    xs, ys = zip(*centers)
    x0, x1 = min(xs) - 0.85, max(xs) + 0.85
    y0, y1 = min(ys) - 0.95, max(ys) + 0.95
    b.cyl(
        "Close-up rolling pin", (sum(xs) / len(xs), y1 + 0.2, 0.16), 0.15, 1.6, m["maple"], axis="X"
    )
    return ((x0, y0, x1, y1 + 0.6, 0.9), *out[1:])


def reversi(P, m, api):
    table(m, "Board game table")
    green = surface("Reversi green playing surface", (29, 105, 64), 0.80, 160, 0.005)
    b.box("Reversi wooden board", (0, 0, 0.10), (9.8, 9.8, 0.20), m["walnut"], bevel=0.14)
    b.box("Eight by eight green game board", (0, 0, 0.215), (8.8, 8.8, 0.03), green, bevel=0.025)
    pitch = 1.1
    for i in range(9):
        v = -4.4 + i * pitch
        b.box("Reversi grid line", (v, 0, 0.235), (0.017, 8.8, 0.018), m["black"], bevel=0)
        b.box("Reversi grid line", (0, v, 0.235), (8.8, 0.017, 0.018), m["black"], bevel=0)
    for i in range(8):
        b.text("Board column", chr(65 + i), (-3.85 + i * pitch, -4.65, 0.21), 0.17, m["paperwhite"])
        b.text("Board row", str(i + 1), (-4.65, 3.85 - i * pitch, 0.21), 0.17, m["paperwhite"])
    n = P["grid_shape"][0]
    pad = (8 - n) // 2
    for c in P["cells"]:
        if not any(c["on"]):
            continue
        x = -3.85 + (c["col"] + pad) * pitch
        y = 3.85 - (c["row"] + pad) * pitch
        root = b.root("Reversi disc " + str(c["row"]) + " " + str(c["col"]))
        b.cyl("White disc underside", (0, 0, 0.28), 0.42, 0.075, m["paperwhite"], root, vertices=64)
        b.cyl("Black disc face", (0, 0, 0.35), 0.42, 0.075, m["black"], root, vertices=64)
        birth = next(i for i, v in enumerate(c["on"]) if v)
        for f, on in enumerate(c["on"], 1):
            root.location = (x, y, max(0, (birth + 3 - f)) * 0.07 if birth else 0)
            root.keyframe_insert("location", frame=f)
            show(root, on, f, api)
    if n == 6:
        b.tube("Six by six exercise boundary", rectangle(0, 0, 6.6, 6.6, 0.25), 0.018, m["yellow"])
    b.text(
        "Game exercise placard", "REVERSI BOARD / MIRROR PATTERN", (0, 5.35, 0.02), 0.25, m["black"]
    )
    return result(
        "A real eight-by-eight Reversi board with a wooden frame, green grid, coordinates and black-and-white discs is used for a mirror-pattern exercise. Use the centered six-by-six area when the native pattern has six rows, otherwise use all eight rows. Preserve every existing disc. Add only the missing right-hand discs at their native frames until the pattern mirrors the left half. This is a pattern exercise using Reversi equipment, not a legal Reversi game sequence.",
        frame_cache="all",
        grid_shape=P["grid_shape"],
        active_board_offset=pad,
        cells=P["cells"],
        board="Reversi / Othello equipment",
        activity="mirror-pattern completion",
    )


BUILDERS = {
    "numbered_survey": survey,
    "marked_transfer_grid": transfer_grid,
    "real_footlights": footlights,
    "wrapped_sweet_filter": sweets,
    "corn_maze": farm_maze,
    "craft_removal": craft_removal,
    "wood_pipe_puzzle": pipes,
    "watercolor_palette": palette,
    "shaped_cake_targets": cakes,
    "reversi_mirror": reversi,
}
