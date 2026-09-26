
from __future__ import annotations

import math
import random

import kits as K
import render_designs as b
import stage as st
from scene_floorplan import floorplan_scene as furnished_floorplan_scene
from scene_objects import S, rectangle, result, surface, table, xy


CALIBRATED_BASE = {
    "G-47": {
        (0, 253, 0): (0, 118, 30),
        (250, 0, 0): (115, 0, 2),
        (253, 129, 0): (175, 100, 0),
        (0, 255, 252): (0, 110, 112),
        (251, 0, 252): (125, 0, 130),
        (0, 0, 251): (50, 0, 150),
    },
    "G-51": {
        (235, 66, 64): (140, 12, 12),
        (247, 114, 20): (170, 82, 0),
        (248, 203, 18): (140, 120, 0),
        (57, 129, 244): (12, 48, 150),
        (31, 195, 90): (0, 100, 48),
    },
}
CALIBRATED_FINISH = {"G-47": [0.7, 0.1], "G-51": [0.6, 0.08]}


def calibrated_mat(name, family, rgb, noise=0.0):
    """A material whose rendered colour matches the abstract ``rgb`` (G-47/G-51 only)."""
    palette = CALIBRATED_BASE[family]
    ref = min(palette, key=lambda c: sum((u - v) ** 2 for u, v in zip(c, rgb)))
    assert sum((u - v) ** 2 for u, v in zip(ref, rgb)) <= 60**2, (family, rgb)
    rough, spec = CALIBRATED_FINISH[family]
    m = b.mat(f"{name} {tuple(int(v) for v in rgb)} calibrated", palette[ref], rough, noise=noise)
    m.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = spec
    return m


# <<< G-47/G-51 rendered-colour calibration


def art_props(m):
    cloth = surface("Studio folded linen", (206, 201, 182), 0.96, 140, 0.025)
    b.box("Folded studio cloth", (-4.9, 5.4, 0.10), (1.5, 0.85, 0.18), cloth, bevel=0.06)
    for dy in (-0.30, -0.10, 0.10, 0.30):
        b.tube(
            "Folded cloth seam",
            [(-5.6, 5.4 + dy, 0.20), (-4.2, 5.4 + dy, 0.20)],
            0.009,
            m["paperwhite"],
        )
    for i in range(4):
        y = 5.05 + i * 0.19
        b.cyl("Paint brush handle", (4.3, y, 0.09), 0.035, 1.25, m["maple"], axis="X")
        b.box("Paint brush ferrule", (5.0, y, 0.09), (0.20, 0.11, 0.07), m["steel"], bevel=0.014)
        b.box("Paint brush bristles", (5.21, y, 0.09), (0.23, 0.10, 0.06), m["walnut"], bevel=0.012)
    b.box(
        "Sketchbook cream pages", (-4.8, -5.4, 0.13), (1.6, 0.9, 0.24), m["paperwhite"], bevel=0.025
    )
    for z in (0.02, 0.27):
        b.box(
            "Sketchbook hard cover", (-4.8, -5.4, z), (1.65, 0.96, 0.035), m["walnut"], bevel=0.02
        )
    b.text("Sketchbook label", "SKETCHBOOK", (-4.8, -5.4, 0.292), 0.15, m["paperwhite"])
    for i in range(8):
        b.torus(
            "Sketchbook wire binding",
            (-5.57, -5.76 + i * 0.10, 0.22),
            0.043,
            0.009,
            m["steel"],
            axis="X",
        )
    root = b.root("Studio brush pot")
    root.location = (4.9, -5.35, 0.03)
    K.annulus("Ceramic brush pot", 0.30, 0.36, 0, 0.70, m["cream_ptd"], root, n=48)
    for i in range(3):
        b.cyl("Upright brush", (-0.14 + i * 0.14, 0, 0.80), 0.022, 1.15, m["maple"], root)
        b.cyl("Brush ferrule", (-0.14 + i * 0.14, 0, 1.36), 0.025, 0.10, m["steel"], root)
    for dx in (0, 0.26):
        b.torus("Scissor handle", (3.25 + dx, -5.4, 0.07), 0.13, 0.035, m["steel"])
    for dx in (-0.10, 0.10):
        ob = b.box(
            "Scissor blade", (3.38 + dx, -4.85, 0.07), (0.05, 0.82, 0.025), m["steel"], bevel=0.015
        )
        ob.rotation_euler.z = dx


def familiar_object(o, root, m):
    shape = o["review_shape"]
    w, h = [v * S for v in o["review_size"]]
    paint = st.tint("Object main color", o["rgb"], 0.48)
    if shape == "disc":
        radius = min(w, h) / 2
        b.sphere(
            "Rubber play ball",
            (0, 0, radius),
            radius,
            surface("Rubber ball", o["rgb"], 0.65, 120, 0.012),
            root,
        )
        b.torus("Ball molded seam", (0, 0, radius), radius * 0.995, 0.009, paint, root)
        b.cyl("Ball valve", (0, 0, 2 * radius + 0.004), radius * 0.027, 0.012, m["black"], root)
        return radius * 2
    if shape == "triangle":
        poly = o["review_polygon"]
        cx, cy = o.get(
            "center",
            o.get(
                "path", [[sum(q[0] for q in poly) / len(poly), sum(q[1] for q in poly) / len(poly)]]
            )[0],
        )
        pts = [((q[0] - cx) * S, (cy - q[1]) * S) for q in poly]
        K.prism(
            "Triangular zip pencil pouch",
            pts,
            0.02,
            0.32,
            surface("Woven pencil pouch", o["rgb"], 0.88, 140, 0.018),
            root,
        )
        a, c = max(zip(pts, pts[1:] + pts[:1]), key=lambda ac: math.dist(*ac))
        b.tube(
            "Pencil pouch zipper tape",
            [(a[0] * 0.85, a[1] * 0.85, 0.335), (c[0] * 0.85, c[1] * 0.85, 0.335)],
            0.025,
            m["black"],
            root,
        )
        for factor in (
            0.1,
            0.15,
            0.2,
            0.25,
            0.3,
            0.35,
            0.4,
            0.45,
            0.5,
            0.55,
            0.6,
            0.65,
            0.7,
            0.75,
            0.8,
            0.85,
            0.9,
        ):
            x = a[0] + factor * (c[0] - a[0])
            y = a[1] + factor * (c[1] - a[1])
            b.cyl("Zipper tooth", (x * 0.85, y * 0.85, 0.335), 0.018, 0.025, m["steel"], root)
        b.box(
            "Zipper pull",
            (a[0] * 0.8, a[1] * 0.8, 0.35),
            (0.10, 0.06, 0.025),
            m["steel"],
            root,
            bevel=0.015,
        )
        return 0.36
    if shape == "rect":
        b.box(
            "Hardcover book pages",
            (0, 0, 0.16),
            (w * 0.96, h * 0.96, 0.24),
            m["paperwhite"],
            root,
            bevel=0.01,
        )
        for z in (0.025, 0.30):
            b.box("Book cover", (0, 0, z), (w, h, 0.045), paint, root, bevel=0.015)
        b.box(
            "Bound book spine", (-w / 2 + 0.02, 0, 0.16), (0.07, h, 0.31), paint, root, bevel=0.025
        )
        b.text("Book cover title", "SKETCH", (0, 0, 0.327), min(w, h) * 0.14, m["paperwhite"], root)
        return 0.33
    b.box("Square gift box", (0, 0, 0.25), (w, h, 0.5), paint, root, bevel=0.025)
    b.box("Gift box lid", (0, 0, 0.52), (w, h, 0.075), paint, root, bevel=0.022)
    ribbon = st.tint("Gift ribbon", [int(v * 0.7) for v in o["rgb"]], 0.6)
    b.box("Gift ribbon vertical", (0, 0, 0.563), (w * 0.09, h, 0.013), ribbon, root)
    b.box("Gift ribbon horizontal", (0, 0, 0.564), (w, h * 0.09, 0.013), ribbon, root)
    return 0.58


def placement_scene(P, m, api):
    table(m, "Craft room maple counter")
    art_props(m)
    records = []
    for o in P["objects"]:
        root = b.root("Familiar craft-room object")
        height = familiar_object(o, root, m)
        if P["family"] == "G-5":
            star = [xy(q) for q in o["star"]]
            K.prism(
                "Fixed color-matched star destination",
                star,
                0.008,
                0.018,
                st.tint("Destination star", o["rgb"], 0.65),
            )
            path = o["path"]
        else:
            path = o.get("path", [o["center"]] * P["frames"])
            if o["reference"]:
                x, y = xy(o["center"])
                points = []
                for i in range(10):
                    radius = 0.20 if i % 2 == 0 else 0.085
                    t = math.pi / 2 + i * math.pi / 5
                    points.append((x + radius * math.cos(t), y + radius * math.sin(t)))
                K.prism("Red reference star", points, height + 0.025, height + 0.04, m["red"])
            if o["moving"]:
                w, h = [v * S + 0.12 for v in o["review_size"]]
                b.tube(
                    "Green tracking rectangle",
                    rectangle(0, 0, w, h, height + 0.045),
                    0.027,
                    st.tint("Tracking green", P["tracking_color"], 0.5),
                    root,
                )
        for f, q in enumerate(path):
            root.location = (*xy(q), 0.025)
            root.keyframe_insert("location", frame=f + 1)
        records.append(
            dict(
                shape=o["review_shape"], rgb=o["rgb"], source_polygon=o["review_polygon"], path=path
            )
        )
    prompt = (
        (
            "Move each craft-room object straight to its matching colored star, aligning "
            "its center with the fixed star. Keep the real balls, books, gift boxes and zip"
            " pouches unchanged."
        )
        if P["family"] == "G-5"
        else P["source_prompt"]
        + (
            " Use real craft-room objects with the same source silhouettes, and keep the "
            "green rectangle attached to the moving object."
        )
    )
    output = result(prompt, objects=records, frame_cache="all")
    return (output[0], dict(output[1], camera_plane="tilt"), *output[2:])


def paint_scene(P, m, api):
    table(m, "Artist's paint-mixing workbench")
    art_props(m)
    records = []
    for i, o in enumerate(P["objects"]):
        x, y = xy(o["center"])
        radius = min(o["bbox"][2:]) * S * 0.40
        root = b.root("Open paint jar " + str(i))
        root.location = (x, y, 0.03)
        glass = b.mat("Paint jar glass", (204, 215, 216), 0.15, transmission=0.85)
        K.annulus("Open glass jar", radius * 0.91, radius, 0, 0.75, glass, root, n=64)
        b.cyl(
            "Opaque colored paint",
            (0, 0, 0.38),
            radius * 0.90,
            0.67,
            calibrated_mat("Paint", "G-51", o["rgb"]),
            root,
        )
        b.torus(
            "Paint meniscus",
            (0, 0, 0.72),
            radius * 0.86,
            0.018,
            calibrated_mat("Paint", "G-51", o["rgb"]),
            root,
        )
        b.torus("Glass screw lip", (0, 0, 0.77), radius * 0.95, 0.022, glass, root)
        for q in (0.58, 0.63, 0.68):
            b.torus("Jar screw thread", (0, 0, q), radius + 0.006, 0.008, glass, root)
        # The predicted next jar appears only at the original answer onset.
        for ob in [root] + list(root.children):
            api.set_visible(ob, False, 1)
            api.set_visible(ob, True, o.get("birth", 0) + 1)
        records.append(dict(center=o["center"], rgb=o["rgb"], birth=o.get("birth", 0)))
    output = result(
        (
            "Predict the next color in the row of open paint jars. Keep the existing jars "
            "fixed and reveal the next jar with the correct paint color at the original "
            "answer time."
        ),
        paint_jars=records,
        frame_cache="all",
    )
    return (output[0], dict(output[1], camera_plane="tilt"), *output[2:])


def thread_scene(P, m, api):
    from harness_tracks_a import HARNESS_TRACKS

    table(m, "Sewing worktable")
    linen = surface("Natural woven sewing linen", (209, 202, 179), 0.98, 170, 0.016)
    b.box("Linen fabric panel", (0, 0, 0.035), (12.1, 12.1, 0.07), linen, bevel=0.03)
    for o in P["objects"]:
        x, y = xy(o["center"])
        r = min(o["bbox"][2:]) * S * 0.43
        button = st.tint("Colored sewing button", o["rgb"], 0.36, noise=0.015)
        b.cyl("Real four-hole button", (x, y, 0.16), r, 0.17, button, vertices=64)
        b.torus("Button molded rim", (x, y, 0.255), r * 0.84, 0.026, button)
        for dx in (-0.15, 0.15):
            for dy in (-0.15, 0.15):
                b.cyl(
                    "Recessed button hole",
                    (x + dx * r, y + dy * r, 0.251),
                    r * 0.075,
                    0.016,
                    m["black"],
                )
    records = []
    for i, cable in enumerate(HARNESS_TRACKS[P["family"] + "/" + P["sample"]]):
        points = [(*xy(q), 0.09) for q in cable["path"]]
        thread = surface("Cotton embroidery thread", cable["rgb"], 0.9, 220, 0.01)
        line = b.tube("Laid matching embroidery thread", points, 0.033, thread)
        line.data.bevel_factor_mapping_end = "SPLINE"
        for f, progress in enumerate(cable["progress"]):
            line.data.bevel_factor_end = max(0.00001, progress)
            line.data.keyframe_insert("bevel_factor_end", frame=f + 1)
            api.set_visible(line, progress > 0, f + 1)
        records.append(cable)
    # Thread spools and real scissors stay outside the working region.
    for i in range(3):
        x = -5 + i * 0.65
        y = 5.45
        b.cyl("Wood thread spool", (x, y, 0.25), 0.17, 0.48, m["maple"])
        for z in (0.05, 0.47):
            b.cyl("Spool flange", (x, y, z), 0.24, 0.05, m["maple"])
        b.cyl("Spool cotton winding", (x, y, 0.25), 0.20, 0.34, m["paperwhite"])
    for dx in (0, 0.33):
        b.torus("Scissor finger handle", (4.1 + dx, -5.35, 0.11), 0.15, 0.04, m["steel"])
    for dx in (-0.1, 0.1):
        blade = b.box(
            "Scissor blade", (4.3 + dx, -4.72, 0.11), (0.07, 0.93, 0.035), m["steel"], bevel=0.02
        )
        blade.rotation_euler.z = dx
    return result(
        (
            "Connect each pair of matching colored sewing buttons with a smooth length of "
            "matching embroidery thread on the linen. Keep the threads from crossing any "
            "other button or thread."
        ),
        threads=records,
        frame_cache="all",
        inspiration=(
            "VIPE Visual Prompt Engineering: sewing buttons, embroidery and yarn-board "
            "connect-the-dots variants; adapted here with audited source routes and growth "
            "timing."
        ),
        research_url="https://visual-prompt-engineering.github.io/",
    )


def farm_scene(P, m, api):
    n = max(c["row"] for c in P["cells"]) + 1
    cell = 12 / n
    dirt = surface("Farm dry soil", (123, 93, 56), 0.99, 65, 0.045)
    b.box("Cornfield soil", (0, 0, -0.1), (14, 14, 0.2), dirt)
    leafmat = surface("Corn leaf green", (70, 103, 35), 0.89, 60, 0.016)
    stalkmat = st.tint("Corn stalk", (103, 130, 48), 0.8)
    rng = random.Random(47)
    verts = []
    faces = []
    for c in P["cells"]:
        if not c["blocked"]:
            continue
        x = -6 + (c["col"] + 0.5) * cell
        y = 6 - (c["row"] + 0.5) * cell
        for dx, dy in [(-0.22, -0.22), (0.22, 0.22), (-0.22, 0.22), (0.22, -0.22)]:
            px, py = x + dx * cell, y + dy * cell
            height = cell * (0.65 + rng.random() * 0.22)
            b.cyl("Corn stalk", (px, py, height / 2), 0.012, height, stalkmat, vertices=6)
            for k in range(6):
                t = k * 2.4
                z = height * (0.24 + k * 0.1)
                length = cell * 0.29
                vx, vy = math.cos(t), math.sin(t)
                idx = len(verts)
                verts.extend(
                    [
                        (px, py, z),
                        (
                            px + vx * length * 0.55 - vy * 0.055,
                            py + vy * length * 0.55 + vx * 0.055,
                            z + 0.10,
                        ),
                        (px + vx * length, py + vy * length, z - 0.07),
                        (
                            px + vx * length * 0.55 + vy * 0.055,
                            py + vy * length * 0.55 - vx * 0.055,
                            z + 0.10,
                        ),
                    ]
                )
                faces.append((idx, idx + 1, idx + 2, idx + 3))
            b.cyl(
                "Golden corn tassel",
                (px, py, height + 0.035),
                0.025,
                0.12,
                st.tint("Corn tassel", (177, 157, 77), 0.9),
                vertices=6,
            )
    b.mesh("Detailed corn leaves", verts, faces, leafmat)
    agent_paint = calibrated_mat("Tractor paint", "G-47", P["objects"][0]["rgb"], noise=0.3)
    root = b.root("Green farm tractor")
    s = cell
    b.box(
        "Tractor chassis",
        (0, 0, 0.19 * s),
        (0.42 * s, 0.64 * s, 0.20 * s),
        agent_paint,
        root,
        bevel=0.04 * s,
    )
    b.box(
        "Tractor engine hood",
        (0, 0.18 * s, 0.35 * s),
        (0.35 * s, 0.33 * s, 0.18 * s),
        agent_paint,
        root,
        bevel=0.035 * s,
    )
    b.box(
        "Tractor cab",
        (0, -0.14 * s, 0.44 * s),
        (0.35 * s, 0.26 * s, 0.35 * s),
        m["glassy"],
        root,
        bevel=0.025 * s,
    )
    b.box(
        "Tractor roof",
        (0, -0.14 * s, 0.64 * s),
        (0.43 * s, 0.35 * s, 0.055 * s),
        agent_paint,
        root,
        bevel=0.02 * s,
    )
    for dx in (-0.26, 0.26):
        for dy in (-0.21, 0.23):
            r = 0.17 * s if dy < 0 else 0.12 * s
            b.cyl(
                "Tractor tire",
                (dx * s, dy * s, r),
                r,
                0.11 * s,
                m["black"],
                root,
                axis="X",
                vertices=24,
            )
            b.cyl(
                "Tractor wheel hub",
                ((dx + (0.057 if dx > 0 else -0.057)) * s, dy * s, r),
                r * 0.48,
                0.018 * s,
                m["cream_ptd"],
                root,
                axis="X",
            )
    path = P["objects"][0]["path"]
    for f, q in enumerate(path):
        root.location = (*xy(q), 0.02)
        if f < len(path) - 1 and math.dist(q, path[f + 1]) > 2:
            dx = path[f + 1][0] - q[0]
            dy = -(path[f + 1][1] - q[1])
            root.rotation_euler.z = math.atan2(-dx, dy)
        root.keyframe_insert("location", frame=f + 1)
        root.keyframe_insert("rotation_euler", frame=f + 1)
    items = []
    for o in P["maze_items"]:
        if o["bbox"][2] > 200 or (
            o["kind"] == "key" and (min(o["bbox"][2:]) < 20 or o.get("pickup_frame") is None)
        ):
            continue  # Background or thin red door fragment, not a pickup.
        x, y = xy(o["center"])
        if o["kind"] == "door":
            gate_paint = calibrated_mat("Destination gate paint", "G-47", o["rgb"])
            for dx in (-0.32, 0.32):
                b.box(
                    "Farm destination gate post",
                    (x + dx * s, y, 0.32 * s),
                    (0.065 * s, 0.09 * s, 0.64 * s),
                    gate_paint,
                    bevel=0.01,
                )
            b.box(
                "Red farm gate crossbar",
                (x, y, 0.64 * s),
                (0.71 * s, 0.10 * s, 0.07 * s),
                gate_paint,
                bevel=0.01,
            )
            b.box(
                "Destination ground plaque",
                (x, y + 0.24 * s, 0.02),
                (0.82 * s, 0.23 * s, 0.03),
                m["paperwhite"],
                bevel=0.01,
            )
            b.text(
                "Marked destination", "DESTINATION", (x, y + 0.24 * s, 0.04), 0.09 * s, m["black"]
            )
        else:
            crate = b.root("Colored harvest crate")
            crate.location = (x, y, 0.01)
            color = calibrated_mat("Harvest crate color", "G-47", o["rgb"])
            for dx in (-0.19, 0.19):
                b.box(
                    "Crate side", (dx * s, 0, 0.16 * s), (0.04 * s, 0.40 * s, 0.3 * s), color, crate
                )
            for dy in (-0.19, 0.19):
                b.box(
                    "Crate end", (0, dy * s, 0.16 * s), (0.40 * s, 0.04 * s, 0.3 * s), color, crate
                )
            for j in range(3):
                b.sphere(
                    "Harvested corn",
                    ((j - 1) * 0.1 * s, 0, 0.17 * s),
                    0.10 * s,
                    st.tint("Corn kernels", (225, 183, 42), 0.6),
                    crate,
                    scale=(0.45, 1.3, 0.45),
                )
            for ob in [crate] + list(crate.children):
                api.set_visible(ob, True, 1)
                if o["pickup_frame"] is not None:
                    api.set_visible(ob, False, o["pickup_frame"] + 1)
        items.append(o)
    # Fence at the field edge supplies farm context without obstructing lanes.
    for x in [-6.5 + i * 0.65 for i in range(21)]:
        b.box("Field fence post", (x, -6.55, 0.30), (0.065, 0.065, 0.60), m["walnut"], bevel=0.009)
    for z in (0.22, 0.47):
        b.tube("Field fence rail", [(-6.6, -6.55, z), (6.6, -6.55, z)], 0.025, m["maple"])
    return result(
        (
            "Drive the green tractor through the cornfield lanes, collect both colored "
            "harvest crates in the optimal order, then reach the red gate marked "
            "DESTINATION along the shortest route. Keep the field layout fixed."
        ),
        grid_size=n,
        path=path,
        harvest_items=items,
        source_checks=P["checks"],
        frame_cache="all",
    )


BUILDERS = {
    "craft_placement": placement_scene,
    "paint_sequence": paint_scene,
    "sewing_connections": thread_scene,
    # G-43 lives in its own module: icon-by-icon furniture recovered from the source.
    "furnished_floorplan": furnished_floorplan_scene,
    "cornfield_vehicle": farm_scene,
}
