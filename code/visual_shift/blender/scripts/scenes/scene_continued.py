
from __future__ import annotations

import math
import random

import bpy
import numpy as np
import kits as K
import render_designs as b
import stage as st
from scene_objects import S, alpha_material, result, surface, table, xy
from scene_new_scenes import animated_color, show


def optics(P, m, api):
    table(m, "Aquarium optics demonstration bench")
    # The tank is contextual. The indexed specimen is separate glass, not water.
    aqua = (1.0, 6.7)
    aw, ad, ah = 9.5, 2.7, 2.2
    glass = b.mat("Aquarium clear glass", (210, 231, 230), 0.04, transmission=1)
    node = next(n for n in glass.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    node.inputs["IOR"].default_value = 1.5
    for x in [aqua[0] - aw / 2, aqua[0] + aw / 2]:
        b.box("Aquarium glass side", (x, aqua[1], ah / 2), (0.06, ad, ah), glass, bevel=0.01)
    for y in [aqua[1] - ad / 2, aqua[1] + ad / 2]:
        b.box("Aquarium glass front wall", (aqua[0], y, ah / 2), (aw, 0.06, ah), glass, bevel=0.01)
    b.box(
        "Aquarium black bottom frame",
        (aqua[0], aqua[1], 0.08),
        (aw + 0.10, ad + 0.10, 0.16),
        m["black_ptd"],
        bevel=0.035,
    )
    water = b.mat("Aquarium water", (184, 218, 218), 0.03, transmission=1)
    node = next(n for n in water.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    node.inputs["IOR"].default_value = 1.333
    b.box(
        "Aquarium water volume", (aqua[0], aqua[1], 1.0), (aw - 0.1, ad - 0.1, 1.75), water, bevel=0
    )
    gravel = surface("Aquarium fine gravel", (127, 114, 88), 0.93, 130, 0.035)
    b.box(
        "Aquarium gravel bed",
        (aqua[0], aqua[1], 0.23),
        (aw - 0.1, ad - 0.1, 0.25),
        gravel,
        bevel=0.04,
    )
    rng = random.Random(18)
    for j in range(60):
        b.sphere(
            "Rounded aquarium pebble",
            (
                aqua[0] + rng.uniform(-aw / 2 + 0.15, aw / 2 - 0.15),
                aqua[1] + rng.uniform(-ad / 2 + 0.15, ad / 2 - 0.15),
                0.37,
            ),
            rng.uniform(0.04, 0.11),
            m["pale_concrete"],
            scale=(1, 0.8, 0.5),
        )
    for x in [-2.7, 1.2, 4.5]:
        for k in range(5):
            z = 1.0 + k * 0.12
            b.tube(
                "Aquarium plant stem",
                [(x, 7.3, 0.35), (x + 0.12 * math.sin(k), 7.3, z)],
                0.018,
                m["green"],
            )
            b.sphere(
                "Aquarium plant leaf",
                (x + 0.12 * math.sin(k), 7.3, z),
                0.19,
                m["green"],
                scale=(0.45, 1, 0.23),
            )
    for x, y, z, col in [
        (-1.3, 6.6, 1.15, (221, 117, 35)),
        (2.5, 6.4, 1.05, (220, 167, 42)),
        (4.2, 6.9, 1.5, (111, 154, 181)),
    ]:
        mat = st.tint("Aquarium fish body", col, 0.46)
        b.sphere("Fish body", (x, y, z), 0.24, mat, scale=(1.6, 0.55, 1))
        b.mesh(
            "Fish tail fin",
            [(x - 0.35, y, z), (x - 0.65, y, z + 0.22), (x - 0.65, y, z - 0.22)],
            [(0, 1, 2)],
            mat,
        )
        b.sphere("Fish eye", (x + 0.24, y - 0.13, z + 0.055), 0.027, m["black"])
    b.box("Aquarium filter", (5.0, 7.3, 1.7), (0.35, 0.35, 1.0), m["black_ptd"], bevel=0.06)
    b.tube(
        "Filter hose",
        [(5, 7.3, 2.2), (5, 7.3, 2.45), (5.3, 7.3, 2.45), (5.3, 6.8, 1.7)],
        0.04,
        m["black"],
    )
    b.text("Aquarium context label", "AQUARIUM  /  OPTICS LAB", (1, 5.25, 0.04), 0.18, m["black"])
    qstart = np.array(xy(P["ray_start"]))
    hit = np.array(xy(P["ray_hit"]))
    coef = P["optical_coefficient"]
    incoming = (hit - qstart) / np.linalg.norm(hit - qstart)
    if P["family"] == "O-18":
        outgoing = np.array([incoming[0] / coef, -math.sqrt(1 - (incoming[0] / coef) ** 2)])
        pane = b.mat("Demonstration glass n " + str(coef), (218, 233, 232), 0.045, transmission=1)
        next(n for n in pane.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs[
            "IOR"
        ].default_value = coef
        next(n for n in pane.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs[
            "Specular IOR Level"
        ].default_value = 0.05
        b.box(
            "Separate thick glass demonstration panel",
            (0, (hit[1] - 6) / 2, 0.18),
            (12, hit[1] + 6, 0.32),
            pane,
            bevel=0.015,
        )
        b.text(
            "Glass index placard", "GLASS  n = " + str(coef), (-3.7, -5.65, 0.355), 0.22, m["black"]
        )
    else:
        outgoing = np.array([incoming[0], -incoming[1]])
        b.box(
            "Plane mirror strip",
            (0, hit[1], 0.19),
            (12, 0.075, 0.34),
            b.mat("Optical mirror", (int(255 * coef),) * 3, 0.035, 1),
            bevel=0.015,
        )
        b.text(
            "Mirror reflectivity placard",
            "MIRROR  R = " + str(coef),
            (-3.7, -5.65, 0.025),
            0.22,
            m["black"],
        )
    for x in [-5.8, 5.8]:
        b.box(
            "Optical specimen corner clamp",
            (x, hit[1], 0.23),
            (0.28, 0.40, 0.40),
            m["steel"],
            bevel=0.04,
        )
    bounds = [
        (edge - hit[k]) / outgoing[k]
        for k in range(2)
        if abs(outgoing[k]) > 1e-9
        for edge in [-6, 6]
        if (edge - hit[k]) / outgoing[k] > 0
    ]
    endpoint = hit + outgoing * min(bounds)
    incident = b.mat("Visible incident beam", (15, 63, 234), 0.3, emission=1.5)
    outgoingmat = b.mat(
        "Visible predicted beam",
        (235, 20, 22),
        0.3,
        emission=1.5 * (coef if P["family"] == "O-19" else 1),
    )
    b.tube("Incident collimated light trace", [(*qstart, 0.20), (*hit, 0.20)], 0.026, incident)
    beam_z = 0.355 if P["family"] == "O-18" else 0.20
    beam = b.tube("Growing outgoing ray", [(*hit, beam_z), (*endpoint, beam_z)], 0.038, outgoingmat)
    for f in range(P["frames"]):
        beam.data.bevel_factor_end = max(0, min(1, (f - 5) / (P["frames"] - 11)))
        beam.data.keyframe_insert("bevel_factor_end", frame=f + 1)
        api.set_visible(beam, f > 5, f + 1)
    for y in np.arange(hit[1] - 1.1, hit[1] + 1.2, 0.2):
        b.tube(
            "Dashed surface normal",
            [(hit[0], y, 0.375), (hit[0], y + 0.10, 0.375)],
            0.007,
            m["black"],
        )
    b.box("Laser source housing", (*qstart, 0.35), (0.55, 0.45, 0.45), m["black_ptd"], bevel=0.06)
    b.cyl("Laser source power switch", (qstart[0], qstart[1], 0.59), 0.07, 0.02, m["red"])
    output = result(
        "A detailed aquarium with glass walls, water, gravel, aquatic plants, fish and a filter stands behind an optics workbench. A separate clamped glass demonstration panel carries the original sample-specific refractive index. Show an incident beam entering its edge and the transmitted beam growing along the exact Snell-law direction. The tank water remains a distinct background medium; it is not assigned the glass index."
        if P["family"] == "O-18"
        else "Beside a detailed aquarium, a clamped plane mirror demonstrates reflection. Show the incident beam, dashed normal and progressively extended reflected beam with equal incidence and reflection angles. Keep the source reflectivity on the mirror placard and use it for the reflected beam strength.",
        optical_coefficient=coef,
        source_ray_start=P["ray_start"],
        source_ray_hit=P["ray_hit"],
        incident_direction=incoming.tolist(),
        outgoing_direction=outgoing.tolist(),
        outgoing_endpoint_world=endpoint.tolist(),
        medium="separate glass panel" if P["family"] == "O-18" else "plane mirror",
        law="Snell" if P["family"] == "O-18" else "reflection",
        frame_cache="all",
    )
    output[1]["camera_spec"] = dict(location=[0, -19, 25], target=[0, 1.3, 0.4], ortho_scale=16.5)
    return output


def cartons(P, m, api):
    table(m, "Archive sorting worktable")
    records = []
    obs = P["archive_cartons"]
    existing = [o for o in obs if not o["incoming"]]
    incoming = [o for o in obs if o["incoming"]]
    # Each source slot is retained; the sorting lane sits in front of the shelf.
    for y in [0.0, 2.6]:
        b.box("Archive shelf plank", (0, y, 0.045), (13, 0.65, 0.09), m["walnut"], bevel=0.025)
    for i, o in enumerate(obs):
        w = o["size"][0] * S * 0.86
        h = o["size"][1] * S
        depth = 0.33
        root = b.root("Separate archival carton " + str(i + 1))
        mat = surface("Archive carton board", o["rgb"], 0.83, 130, 0.007)
        b.box(
            "Rigid bar-shaped carton", (0, 0, h / 2 + 0.10), (w, depth, h), mat, root, bevel=0.012
        )
        for z in [0.1 + h * 0.08, 0.1 + h * 0.9]:
            b.box(
                "Carton end seam",
                (0, -depth / 2 - 0.006, z),
                (w * 0.92, 0.012, 0.012),
                m["walnut"],
                root,
                bevel=0,
            )
        b.box(
            "Archive spine label",
            (0, -depth / 2 - 0.014, h * 0.55 + 0.1),
            (w * 0.70, 0.012, 0.24),
            m["paperwhite"],
            root,
            bevel=0.006,
        )
        b.text(
            "Carton number",
            str(i + 1),
            (0, -depth / 2 - 0.025, h * 0.55 + 0.1),
            0.13,
            m["black"],
            root,
            plane="XZ",
        )
        path = []
        startx = xy(o["path"][0])[0]
        endx = xy(o["path"][-1])[0]
        ordinal = incoming.index(o) if o["incoming"] else 0
        for f in range(P["frames"]):
            if o["incoming"]:
                t = max(0, min(1, (f / P["frames"] * len(incoming) - ordinal) / 0.88))
                # First pull forward, then travel in an empty lane, then push into slot.
                if t < 0.18:
                    x = startx
                    y = -1.4 * t / 0.18
                elif t < 0.80:
                    x = startx + (endx - startx) * (t - 0.18) / 0.62
                    y = -1.4
                else:
                    x = endx
                    y = -1.4 * (1 - (t - 0.80) / 0.20)
            else:
                x = startx
                y = 0
            root.location = (x, y, 0.0)
            root.keyframe_insert("location", frame=f + 1)
            path.append([x, y])
        records.append(dict(size=o["size"], incoming=o["incoming"], destination_x=endx, path=path))
    b.box("Archive index clipboard", (-3.9, 3.7, 0.04), (3.2, 1.3, 0.08), m["kraft"], bevel=0.04)
    b.text("Archive index caption", "HEIGHT CLUSTERS", (-3.9, 3.7, 0.09), 0.20, m["black"])
    answer = b.text(
        "Insertion positions",
        "POSITIONS: " + ", ".join(map(str, P["insertion_positions"])),
        (0, -2.3, 0.04),
        0.21,
        m["black"],
    )
    for f in range(P["frames"]):
        api.set_visible(answer, f >= P["frames"] - 3, f + 1)
    output = result(
        "Separate upright archival cartons with folded seams and paper spine labels stand on a wood sorting shelf. Azure incoming cartons are moved one at a time into their assigned height-cluster slots. Pull each carton into a clear foreground lane, move horizontally without touching the others, then slide it into its gap. Preserve every carton height and final insertion index.",
        cartons=records,
        insertion_positions=P["insertion_positions"],
        rigid=True,
        frame_cache="all",
    )
    output[1]["camera_spec"] = dict(location=[0, -17, 11], target=[0, 0, 0.9], ortho_scale=13.8)
    return output


def putty_capture(P, m, api):
    table(m, "Clay modeling workbench")
    black = next(o for o in P["objects"] if max(o["rgb"]) < 30 and o["birth"] == 0)
    reds = [o for o in P["objects"] if o["birth"] == 0 and o["rgb"][0] > 150 and o["rgb"][1] < 100]
    material = surface("Black modeling putty", (24, 25, 25), 0.78, 95, 0.025)
    root = b.root("Black modeling putty ball")
    ball = b.sphere("Main putty ball", (0, 0, 0), 1, material, root)
    radii = []
    for f, q in enumerate(black["path"]):
        radius = min(black.get("sizes", [black["size"]] * P["frames"])[f]) * S / 2
        radii.append(radius)
        root.location = (*xy(q), radius + 0.02)
        root.scale = (radius, radius, radius)
        root.keyframe_insert("location", frame=f + 1)
        root.keyframe_insert("scale", frame=f + 1)
    targets = []
    for j, o in enumerate(reds):
        radius = min(o["size"]) * S / 2
        mat = surface("Red modeling putty", o["rgb"], 0.73, 95, 0.02)
        ball = b.sphere(
            "Red putty piece " + str(j + 1), (*xy(o["center"]), radius + 0.02), radius, mat
        )
        death = o["death"]
        positions = []
        for f in range(P["frames"]):
            # Draw the target into the approaching putty surface before hiding it.
            t = max(0, min(1, (f - (death - 5)) / 6))
            a = np.array(xy(o["center"]))
            c = np.array(xy(black["path"][f]))
            pos = a * (1 - t) + c * t
            ball.location = (*pos, radius + 0.02)
            ball.keyframe_insert("location", frame=f + 1)
            api.set_visible(ball, f <= death, f + 1)
            positions.append(list(pos))
        targets.append(dict(center=o["center"], radius=radius, death=death, capture_path=positions))
    b.cyl("Clay roller", (4.8, 4.9, 0.18), 0.17, 1.6, m["maple"], axis="Y")
    b.box("Clay sculpting scraper", (-4.8, 4.9, 0.04), (0.55, 1.2, 0.035), m["steel"], bevel=0.035)
    return result(
        "On a clay modeling workbench, a black putty ball visibly rolls into and envelops separate red putty pieces. Show each contact before the red piece disappears, then retain the source-specified increase of the black ball. A clay roller and sculpting scraper provide context. This is a stop-motion growth demonstration following the source rule, not a claim of mass-conserving clay physics.",
        black_path=black["path"],
        black_radii=radii,
        targets=targets,
        frame_cache="all",
    )


def backyard(P, m, api):
    path = P["bearing"]["path"]
    radius = P["bearing"]["radius_px"] * S
    pts = [xy(q) for q in path]
    x0 = min(q[0] for q in pts) - 1.3
    x1 = max(q[0] for q in pts) + 1.3
    y0 = min(q[1] for q in pts) - 1.3
    y1 = max(q[1] for q in pts) + 1.3
    grass = surface("Backyard close-cut lawn", (74, 111, 37), 0.96, 190, 0.09)
    b.box(
        "Garden lawn",
        ((x0 + x1) / 2, (y0 + y1) / 2, -0.06),
        (x1 - x0 + 3, y1 - y0 + 3, 0.12),
        grass,
        bevel=0.04,
    )
    # A continuous timber garden run supports the original trajectory.
    unique = []
    for p in pts:
        if not unique or math.dist(p, unique[-1]) > 0.025:
            unique.append(p)
    basez = 0.20
    for a, c in zip(unique, unique[1:]):
        dx, dy = c[0] - a[0], c[1] - a[1]
        length = math.hypot(dx, dy)
        plank = b.box(
            "Curved garden run plank",
            ((a[0] + c[0]) / 2, (a[1] + c[1]) / 2, basez),
            (length + 0.045, radius * 2.8, 0.12),
            m["maple"],
            bevel=0.015,
        )
        plank.rotation_euler.z = math.atan2(dy, dx)
    b.tube(
        "Visible trajectory stripe",
        [(x, y, basez + 0.067) for x, y in unique],
        0.018,
        m["paperwhite"],
    )
    for j in [0, -1]:
        x, y = pts[j]
        b.box(
            "Garden route platform",
            (x, y, basez - 0.01),
            (radius * 3.4, radius * 3.4, 0.15),
            m["walnut"],
            bevel=0.035,
        )
        b.text(
            "Garden route endpoint",
            "START" if j == 0 else "FINISH",
            (x, y - radius * 2.2, 0.025),
            0.13,
            m["paperwhite"],
        )
    ball = b.root("Rigid garden play ball")
    mat = surface("Rubber garden ball", (205, 63, 30), 0.58, 110, 0.008)
    b.sphere("Rubber play ball", (0, 0, 0), radius, mat, ball)
    b.torus("Ball molded seam", (0, 0, 0), radius * 0.995, 0.008, m["paperwhite"], ball, axis="X")
    distance = 0
    for f, (x, y) in enumerate(pts):
        if f:
            distance += math.dist(pts[f], pts[f - 1])
        ball.location = (x, y, basez + 0.065 + radius)
        ball.rotation_euler.x = distance / radius
        ball.keyframe_insert("location", frame=f + 1)
        ball.keyframe_insert("rotation_euler", frame=f + 1)
    for x in np.arange(x0 - 0.7, x1 + 0.8, 0.34):
        b.box(
            "Backyard picket fence",
            (x, y1 + 0.65, 0.45),
            (0.24, 0.07, 0.9),
            m["cream_ptd"],
            bevel=0.02,
        )
    for z in [0.22, 0.65]:
        b.box(
            "Fence cross rail",
            ((x0 + x1) / 2, y1 + 0.70, z),
            (x1 - x0 + 1.8, 0.08, 0.10),
            m["walnut"],
            bevel=0.01,
        )
    for x, y in [(x0 - 0.55, y0 + 0.3), (x1 + 0.55, y0 + 0.2), (x1 + 0.55, y1 - 0.15)]:
        pot = b.root("Terracotta garden planter")
        pot.location = (x, y, 0.02)
        K.annulus("Planter wall", 0.20, 0.25, 0, 0.35, st.tint("Terracotta", (167, 91, 57)), pot)
        b.cyl("Planter soil", (0, 0, 0.25), 0.20, 0.06, m["walnut"], pot)
        for k in range(4):
            angle = k * math.tau / 4
            b.sphere(
                "Planter leaf",
                (0.15 * math.cos(angle), 0.15 * math.sin(angle), 0.4),
                0.19,
                m["green"],
                pot,
                scale=(1, 0.5, 0.18),
            )
    output = result(
        "A rubber play ball follows a clearly visible continuous timber run through a detailed backyard. The curved route, start platform and finish platform remain fixed; the same ball rolls along the original path and rests at the end. Cut grass, picket fencing and terracotta planters make the setting recognizable.",
        trajectory=path,
        rigid_radius=radius,
        continuous_support=True,
        frame_cache="all",
    )
    output[1]["camera_plane"] = "cake"
    return ((x0 - 0.7, y0 - 0.5, x1 + 0.7, y1 + 0.9, 1), *output[1:])


def counting_lights(P, m, api):
    fixtures = [o for o in P["initial_objects"] if o["area"] > 150]
    b.box(
        "Warm plaster lighting showroom wall",
        (0, 0, -0.13),
        (15, 15, 0.26),
        surface("Warm plaster", (192, 184, 168), 0.9, 45, 0.015),
        bevel=0.02,
    )
    records = []
    for j, o in enumerate(fixtures):
        x, y = xy(o["center"])
        r = min(o["size"]) * S / 2
        # The yellow native count halo marks the current counted identity.
        hits = [
            k["birth"]
            for k in P["objects"]
            if k["birth"] >= 8
            and k["rgb"][0] > 220
            and k["rgb"][1] > 220
            and k["rgb"][2] < 70
            and math.dist(k["center"], o["center"]) < r / S * 0.4
        ]
        onset = min(hits) if hits else 10 + j * 5
        colors = [dict(rgb=o["rgb"] if f < onset else [252, 212, 85]) for f in range(P["frames"])]
        lens = animated_color("Counted lamp lens " + str(j), colors, 0.24, emission=0.7)
        K.annulus(
            "Brass wall light bezel", r * 0.96, r * 1.08, 0.02, 0.20, m["copper"]
        ).location = (x, y, 0)
        b.cyl("Frosted wall light diffuser", (x, y, 0.20), r, 0.03, lens)
        for angle in [0, math.pi]:
            b.cyl(
                "Lamp bezel screw",
                (x + r * 1.03 * math.cos(angle), y + r * 1.03 * math.sin(angle), 0.21),
                0.018,
                0.02,
                m["steel"],
            )
        mark = b.text("Counted fixture number", str(j + 1), (x, y, 0.231), r * 0.55, m["black"])
        for f in range(P["frames"]):
            api.set_visible(mark, f >= onset, f + 1)
        records.append(dict(center=o["center"], rgb=o["rgb"], onset=onset))
    for ob in list(bpy.data.objects):
        if ob.name.startswith("Counted fixture number"):
            pass
    order = sorted(range(len(records)), key=lambda j: records[j]["onset"])
    labels = sorted(
        [ob for ob in bpy.data.objects if ob.name.startswith("Counted fixture number")],
        key=lambda ob: ob.name,
    )
    for j, index in enumerate(order):
        labels[index].data.body = str(j + 1)
    board = b.box(
        "Showroom count display", (0, -5.55, 0.08), (3.3, 0.65, 0.16), m["black_ptd"], bevel=0.05
    )
    for count in range(len(fixtures) + 1):
        txt = b.text(
            "Total display digits", "TOTAL  " + str(count), (0, -5.55, 0.17), 0.30, m["paperwhite"]
        )
        for f in range(P["frames"]):
            api.set_visible(txt, sum(f >= r["onset"] for r in records) == count, f + 1)
    return result(
        "A lighting showroom displays real frosted wall lamps with brass bezels and mounting screws on warm plaster. Count each fixture once: its diffuser changes to warm yellow and its count number appears at the native count event. Keep all fixtures fixed and display the final total on the showroom counter.",
        lights=records,
        count_order=order,
        total=len(fixtures),
        frame_cache="all",
    )


BUILDERS = {
    "aquarium_optics": optics,
    "separate_cartons": cartons,
    "putty_capture": putty_capture,
    "backyard_trajectory": backyard,
    "counting_lights": counting_lights,
}
