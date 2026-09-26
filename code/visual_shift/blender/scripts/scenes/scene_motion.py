
from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Quaternion, Vector

import kits as K
import render_designs as b
import stage as st
from scene_new_scenes import show
from scene_objects import S, rectangle, result, surface, table, xy


def puzzle(P, m, api):
    table(m, "Wooden puzzle play table")
    main, gap, candidates = P["parquet_main"], P["parquet_gap"], P["parquet_candidates"]

    def grid(obs):
        pts = np.array([o["center"] for o in obs])
        delta = pts - pts.min(0)
        steps = [
            v for a in range(2) for v in np.diff(sorted(set(np.round(pts[:, a] / 2) * 2))) if v > 20
        ]
        return np.rint(delta / (min(steps) if steps else 60)).astype(int)

    sig = lambda pts: sorted(map(tuple, pts))
    matches = [j for j, obs in enumerate(candidates) if obs and sig(grid(obs)) == sig(grid(gap))]
    assert len(matches) == 1, matches
    chosen = matches[0]
    pitch = 0.82
    centers = np.array([o["center"] for o in main + gap])
    cx, cy = centers.mean(0)

    def pos(q):
        return ((q[0] - cx) / 70 * pitch, (cy - q[1]) / 70 * pitch + 1.6)

    xs, ys = zip(*(pos(o["center"]) for o in main + gap))
    boardcenter = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    b.box(
        "Recessed wooden puzzle board",
        (*boardcenter, 0.055),
        (max(xs) - min(xs) + pitch + 0.35, max(ys) - min(ys) + pitch + 0.35, 0.11),
        m["walnut"],
        bevel=0.08,
    )

    def brick(root, x, y, color):
        mat = st.tint("Puzzle LEGO plastic", color, 0.31)
        b.box(
            "Rigid LEGO puzzle cell",
            (x, y, 0.22),
            (pitch - 0.028, pitch - 0.028, 0.29),
            mat,
            root,
            bevel=0.02,
        )
        for dx in [-0.20, 0.20]:
            for dy in [-0.20, 0.20]:
                b.cyl("Molded LEGO stud", (x + dx, y + dy, 0.398), 0.095, 0.065, mat, root)

    for o in main:
        brick(None, *pos(o["center"]), o["rgb"])
    for o in gap:
        x, y = pos(o["center"])
        b.tube(
            "Highlighted empty puzzle socket",
            rectangle(x, y, pitch - 0.01, pitch - 0.01, 0.12),
            0.018,
            m["green"],
        )
    endpoint = np.mean([pos(o["center"]) for o in gap], 0)
    trajectories = []
    for j, obs in enumerate(candidates):
        pts = grid(obs).astype(float)
        pts -= pts.mean(0)
        root = b.root("Rigid candidate piece " + str(j + 1))
        start = np.array([(j - 1.5) * 2.8, -3.7, 0.0])
        for i, (x, y) in enumerate(pts):
            brick(root, x * pitch, -y * pitch, obs[i]["rgb"])
        b.text("Candidate number", str(j + 1), (start[0], -5.0, 0.03), 0.23, m["black"])
        path = []
        for f in range(P["frames"]):
            t = f / (P["frames"] - 1)
            p = start.copy()
            if j == chosen:
                if 0.30 < t < 0.42:
                    p[2] = 0.65 * (t - 0.30) / 0.12
                elif 0.42 <= t < 0.72:
                    k = (t - 0.42) / 0.30
                    p[:2] = start[:2] * (1 - k) + endpoint * k
                    p[2] = 0.65
                elif 0.72 <= t < 0.84:
                    p[:2] = endpoint
                    p[2] = 0.65 * (1 - (t - 0.72) / 0.12)
                elif t >= 0.84:
                    p[:2] = endpoint
            root.location = p
            root.keyframe_insert("location", frame=f + 1)
            path.append(list(p))
        trajectories.append(path)
    b.box(
        "Open puzzle instruction booklet",
        (-4.8, 5.2, 0.05),
        (2.1, 0.8, 0.09),
        m["paperwhite"],
        bevel=0.03,
    )
    b.text("Puzzle booklet title", "BUILD & FIT", (-4.8, 5.2, 0.10), 0.16, m["black"])
    return result(
        "On a wooden play table, a recessed puzzle board contains connected LEGO cells and one green-outlined empty socket. Four rigid candidate pieces rest below it, all built at the same stud pitch. Lift only the exact matching piece, move it over the board, and lower it into the socket without scaling, changing studs or merging parts. A build booklet gives realistic playroom context.",
        selected_candidate=chosen + 1,
        candidate_grid=[grid(q).tolist() for q in candidates],
        gap_grid=grid(gap).tolist(),
        rigid_candidate_paths=trajectories,
        cell_pitch=pitch,
        frame_cache="all",
    )


def contact_cascade(P, m, api):
    d = P["toppling"]
    ph = d["physics"]
    contract = d["source_contract"]
    w, depth, h = ph["collision_envelope_dimensions"]
    n = contract["object_count"]
    scene = bpy.context.scene
    positions = np.array(
        ph.get("initial_centres_xy", [[x, 0] for x in ph.get("initial_centres_x", [])]), float
    )
    yaws = ph.get("initial_yaws_rad", [-math.pi / 2] * n)
    ground = 0.012
    floor = b.box(
        "Temporary contact ground", (0, 0, ground - 0.1), (40, 40, 0.2), m["maple"], bevel=0
    )
    bpy.context.view_layer.objects.active = floor
    bpy.ops.rigidbody.object_add()
    floor.rigid_body.type = "PASSIVE"
    floor.rigid_body.friction = 0.76
    floor.rigid_body.restitution = 0.005
    bodies = []
    for j, (x, y) in enumerate(positions):
        ob = b.box(
            "Rigid collision envelope", (x, y, ground + h / 2), (w, depth, h), m["black"], bevel=0
        )
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = Quaternion((0, 0, 1), yaws[j])
        bpy.context.view_layer.objects.active = ob
        bpy.ops.rigidbody.object_add()
        rb = ob.rigid_body
        rb.type = "ACTIVE"
        rb.collision_shape = "BOX"
        rb.mass = 0.2
        rb.friction = 0.70
        rb.restitution = 0.005
        rb.linear_damping = 0.18
        rb.angular_damping = 0.24
        rb.use_margin = True
        rb.collision_margin = 0.0005
        rb.use_deactivation = True
        rb.deactivate_linear_velocity = 0.025
        rb.deactivate_angular_velocity = 0.04
        bodies.append(ob)
    world = scene.rigidbody_world
    world.substeps_per_frame = 48
    world.solver_iterations = 100
    world.point_cache.frame_start = 1
    world.point_cache.frame_end = P["frames"]
    world.time_scale = 1.4 if P["family"] == "O-23" else 1
    ob = bodies[0]
    shift = -8 if P["family"] == "O-23" else 0
    ob.rigid_body.kinematic = True
    for f in [1, 20 + shift]:
        ob.rigid_body.keyframe_insert("kinematic", frame=f)
    ob.rigid_body.kinematic = False
    ob.rigid_body.keyframe_insert("kinematic", frame=21 + shift)
    direction = np.array([-math.sin(yaws[0]), math.cos(yaws[0])])
    axis = Vector((-direction[1], direction[0], 0))
    initial = Quaternion((0, 0, 1), yaws[0])
    for f, theta in [(1, 0), (14, 0), (16, 0.06), (18, 0.16), (20, 0.34)]:
        f = max(1, f + shift)
        ob.rotation_quaternion = Quaternion(axis, theta) @ initial
        ob.keyframe_insert("rotation_quaternion", frame=f)
        pos = positions[0] + direction * (
            depth / 2 - depth / 2 * math.cos(theta) + h / 2 * math.sin(theta)
        )
        ob.location = (
            pos[0],
            pos[1],
            ground + depth / 2 * math.sin(theta) + h / 2 * math.cos(theta),
        )
        ob.keyframe_insert("location", frame=f)
    for ob in bodies:
        if ob.animation_data:
            for fc in ob.animation_data.action.fcurves:
                for k in fc.keyframe_points:
                    k.interpolation = "CONSTANT" if "kinematic" in fc.data_path else "LINEAR"
    poses = []
    for f in range(1, P["frames"] + 1):
        scene.frame_set(f)
        deps = bpy.context.evaluated_depsgraph_get()
        row = []
        for ob in bodies:
            loc, q, _ = ob.evaluated_get(deps).matrix_world.decompose()
            row.append((list(loc), list(q)))
        poses.append(row)
    angles = [
        math.degrees(math.acos(np.clip((Quaternion(q) @ Vector((0, 0, 1))).z, -1, 1)))
        for loc, q in poses[-1]
    ]
    fallen = [j + 1 for j, a in enumerate(angles) if a > 35]
    standing = [j + 1 for j, a in enumerate(angles) if a < 3]
    assert fallen == contract["fallen_expected"] and standing == contract["standing_expected"], (
        fallen,
        standing,
    )
    for ob in bodies + [floor]:
        bpy.data.objects.remove(ob, do_unlink=True)
    scene.frame_set(1)
    table(m, "Game room wood table")
    center = positions.mean(axis=0)
    for j in range(n):
        root = b.root(
            "Rigid cellphone " + str(j + 1)
            if P["family"] == "O-23"
            else "Ordinary domino " + str(j + 1)
        )
        if P["family"] == "O-23":
            color = st.tint(
                "Fixed phone case",
                [(41, 65, 82), (146, 53, 38), (72, 108, 75), (180, 133, 47)][j % 4],
                0.4,
            )
            b.box("Cellphone protective case", (0, 0, 0), (w, depth, h), color, root, bevel=0.07)
            screen = b.mat("Unchanging phone screen", (25, 35, 43), 0.25, emission=0.12)
            for side in [-1, 1]:
                b.box(
                    "Phone glass screen",
                    (0, side * (depth / 2 + 0.003), 0),
                    (w * 0.88, 0.012, h * 0.88),
                    screen,
                    root,
                    bevel=0.05,
                )
                b.text(
                    "Phone clock",
                    "10:24",
                    (0, side * (depth / 2 + 0.012), h * 0.22),
                    h * 0.16,
                    m["paperwhite"],
                    root,
                    plane="XZ",
                )
                b.box(
                    "Phone speaker slit",
                    (0, side * (depth / 2 + 0.012), h * 0.41),
                    (w * 0.22, 0.012, 0.024),
                    m["steel"],
                    root,
                    bevel=0.01,
                )
                for k in range(3):
                    b.box(
                        "Phone screen app icon",
                        ((k - 1) * w * 0.23, side * (depth / 2 + 0.014), -h * 0.26),
                        (w * 0.14, 0.012, w * 0.14),
                        color,
                        root,
                        bevel=0.025,
                    )
            b.box(
                "Phone side button",
                (w / 2 + 0.005, 0, h * 0.15),
                (0.018, depth * 0.45, h * 0.16),
                m["steel"],
                root,
                bevel=0.01,
            )
        else:
            ivory = surface("Ivory domino resin", (224, 215, 189), 0.40, 70, 0.004)
            b.box("Rigid ivory domino body", (0, 0, 0), (w, depth, h), ivory, root, bevel=0.045)
            for side in [-1, 1]:
                b.tube(
                    "Domino divider",
                    [
                        (-w * 0.41, side * (depth / 2 + 0.006), 0),
                        (w * 0.41, side * (depth / 2 + 0.006), 0),
                    ],
                    0.010,
                    m["black"],
                    root,
                )
                for half in [-1, 1]:
                    count = (j + half + 3) % 6 + 1
                    pips = [
                        (0, 0),
                        (-0.22, -0.17),
                        (0.22, 0.17),
                        (-0.22, 0.17),
                        (0.22, -0.17),
                        (0, 0.17),
                    ]
                    for px, pz in pips[:count]:
                        b.cyl(
                            "Domino inset pip",
                            (px * w, side * (depth / 2 + 0.007), half * h * 0.25 + pz * h * 0.5),
                            0.042,
                            0.008,
                            m["black"],
                            root,
                            axis="Y",
                        )
        root.rotation_mode = "QUATERNION"
        for f, row in enumerate(poses, 1):
            loc, q = row[j]
            root.location = (loc[0] - center[0], loc[1] - center[1], loc[2])
            root.rotation_quaternion = q
            root.keyframe_insert("location", frame=f)
            root.keyframe_insert("rotation_quaternion", frame=f)
    span = max(np.ptp(positions[:, 0]) + h * 2, np.ptp(positions[:, 1]) + h * 2, 9)
    b.text(
        "Start label",
        "START",
        (*(positions[0] - center - direction * 0.55), 0.02),
        0.18,
        m["black"],
    )
    # Relevant surroundings: a parts tray for phones, or a score pad for dominoes.
    b.box(
        "Game score pad",
        (span * 0.38, span * 0.34, 0.04),
        (1.6, 1.0, 0.08),
        m["paperwhite"],
        bevel=0.02,
    )
    b.text(
        "Score pad title",
        "CHAIN TEST" if P["family"] == "O-23" else "DOMINOES",
        (span * 0.38, span * 0.34, 0.09),
        0.15,
        m["black"],
    )
    output = result(
        "A close view of detailed cellphones standing in a branched chain on a wooden test table. A single initiating push starts a contact-driven cascade; each phone remains one rigid object with an unchanged case color, glass screen and interface as it tilts and falls. Preserve which branches finish and which objects stay upright."
        if P["family"] == "O-23"
        else "Ordinary ivory dominoes with black inset pips stand on a wood game table beside a score pad. Push the first once and show the physically simulated cascade stopping at the original gap. Every tile keeps its shape, pips and material throughout.",
        fallen_final=fallen,
        standing_final=standing,
        rigid_poses=poses,
        collision_dimensions=[w, depth, h],
        physics="Fresh Bullet contact simulation, validated against the source outcome",
        frame_cache="all",
    )
    output[1]["camera_spec"] = dict(location=[7, -11, 14], target=[0, 0, 0.5], ortho_scale=span + 2)
    return output


def lego_assembly(P, m, api):
    table(m, "LEGO worktable")
    d = P["modules"]
    scale = 0.53
    colors = {
        "red": (202, 29, 23),
        "blue": (27, 81, 175),
        "black": (29, 32, 35),
        "white": (221, 220, 207),
        "yellow": (239, 184, 21),
        "green": (36, 141, 66),
    }
    roots = []
    for part in d["static_parts"] + [d["incoming_part"]]:
        w, depth, h = part["size_studs"]
        w *= scale
        depth *= scale
        h *= 1.2 * scale
        mat = st.tint("Molded LEGO ABS", colors[part["colour_class"]], 0.28)
        root = b.root("Separate LEGO brick " + part["id"])
        # Open underside receives the lower brick's studs. Bodies never fuse.
        for x in [0.055, w - 0.055]:
            b.box(
                "LEGO side wall",
                (x, -depth / 2, h / 2),
                (0.09, depth - 0.025, h - 0.025),
                mat,
                root,
                bevel=0.012,
            )
        for y in [-0.055, -depth + 0.055]:
            b.box(
                "LEGO end wall",
                (w / 2, y, h / 2),
                (w - 0.18, 0.09, h - 0.025),
                mat,
                root,
                bevel=0.012,
            )
        b.box(
            "LEGO top plate",
            (w / 2, -depth / 2, h - 0.065),
            (w - 0.025, depth - 0.025, 0.11),
            mat,
            root,
            bevel=0.013,
        )
        for ix in range(part["size_studs"][0]):
            for iy in range(part["size_studs"][1]):
                b.cyl(
                    "Molded LEGO stud",
                    ((ix + 0.5) * scale, -(iy + 0.5) * scale, h + 0.035),
                    0.145,
                    0.085,
                    mat,
                    root,
                )
                b.text(
                    "Stud mold stamp",
                    "BRICK",
                    ((ix + 0.5) * scale, -(iy + 0.5) * scale, h + 0.080),
                    0.037,
                    mat,
                    root,
                )
        if part["id"] == d["incoming_part"]["id"]:
            for pose in d["trajectory"]["poses"]:
                x, y, z = pose["position_grid"]
                root.location = (x * scale, -y * scale, z * 1.2 * scale + 0.02)
                root.keyframe_insert("location", frame=pose["frame"] + 1)
                show(root, pose["visible"], pose["frame"] + 1, api)
        else:
            x, y, z = part["position_grid"]
            root.location = (x * scale, -y * scale, z * 1.2 * scale + 0.02)
        roots.append(part)
    fixture = d.get("fixture", {})
    for segment in fixture.get("rails", []) + fixture.get("uprights", []):
        a, c = segment["start_grid"], segment["end_grid"]
        b.tube(
            "Rear mounting rail",
            [
                (a[0] * scale, -a[1] * scale, a[2] * scale * 1.2 + 0.02),
                (c[0] * scale, -c[1] * scale, c[2] * scale * 1.2 + 0.02),
            ],
            0.018,
            m["steel"],
        )
    b.box(
        "Building instruction booklet",
        (-3.5, 2, 0.05),
        (2.3, 1.4, 0.10),
        m["paperwhite"],
        bevel=0.03,
    )
    b.text("Instruction cover", "BRICK ASSEMBLY", (-3.5, 2, 0.11), 0.14, m["black"])
    end = d["trajectory"]["poses"][-1]["position_grid"]
    w, depth, h = d["incoming_part"]["size_studs"]
    x = (end[0] + w / 2) * scale
    y = -(end[1] + depth / 2) * scale
    b.tube(
        "Assembly destination guide",
        rectangle(x, y, w * scale, depth * scale, 0.013),
        0.015,
        m["green"],
    )
    output = result(
        "Real molded LEGO bricks are assembled on a wood worktable beside an instruction booklet. Each brick has fixed side walls, an open underside, embossed studs and a thin visible seam. Preserve every source stud count, color and pose. Lower the incoming brick into the specified connection; its underside receives the studs without solid bodies merging.",
        parts=roots,
        source_poses=d["trajectory"]["poses"],
        open_undersides=True,
        frame_cache="all",
    )
    backward = np.array(d["camera"]["camera_backward_world"])
    target = np.array([0, -0.5, 2.0])
    output[1]["camera_spec"] = dict(
        location=list(target + backward * 20),
        target=list(target),
        ortho_scale=d["camera"]["orthographic_vertical_span_studs"] * scale,
    )
    return output


def air_hockey(P, m, api):
    b.box("Air hockey table cabinet", (0, 0, -0.46), (13.0, 13.0, 0.9), m["walnut"], bevel=0.14)
    play = surface("White air hockey laminate", (204, 220, 225), 0.37, 100, 0.002)
    b.box(
        "Perforated air hockey playing surface",
        (0, 0, 0.018),
        (12.0, 12.0, 0.035),
        play,
        bevel=0.06,
    )
    for x in np.arange(-5.8, 5.81, 0.23):
        for y in np.arange(-5.8, 5.81, 0.23):
            b.cyl("Air jet perforation", (x, y, 0.039), 0.009, 0.003, m["black"], vertices=8)
    for x in [-6.12, 6.12]:
        b.box("Cushion side rail", (x, 0, 0.16), (0.24, 12.5, 0.32), m["blue"], bevel=0.05)
    for y in [-6.12, 6.12]:
        for x in [-3.7, 3.7]:
            b.box("Hockey end rail", (x, y, 0.16), (4.8, 0.24, 0.32), m["blue"], bevel=0.05)
        b.box("Goal opening", (0, y, -0.02), (2.4, 0.46, 0.14), m["black"], bevel=0.03)
    b.tube("Air hockey center line", [(-6, 0, 0.042), (6, 0, 0.042)], 0.022, m["red"])
    b.torus("Air hockey center faceoff ring", (0, 0, 0.042), 1.12, 0.02, m["red"])
    records = []
    for i, o in enumerate(P["objects"]):
        radius = min(o["bbox"][2:]) * S / 2
        mat = st.tint("Air hockey puck", o["rgb"], 0.3)
        root = b.root("Rigid air hockey puck " + str(i + 1))
        b.cyl("Puck body", (0, 0, 0.105), radius, 0.13, mat, root)
        b.torus("Puck edge bevel", (0, 0, 0.17), radius * 0.96, 0.018, mat, root)
        for f, q in enumerate(o["path"], 1):
            root.location = (*xy(q), 0)
            root.keyframe_insert("location", frame=f)
        target = xy(o["path"][-1])
        rr = radius * 1.17
        for k in range(16):
            pts = [
                (target[0] + rr * math.cos(t), target[1] + rr * math.sin(t), 0.044)
                for t in np.linspace(k * math.tau / 16, (k + 0.62) * math.tau / 16, 5)
            ]
            b.tube("Permanent dashed puck destination", pts, 0.027, mat)
        b.text(
            "Destination number",
            "TARGET " + str(i + 1),
            (target[0], target[1] - rr - 0.16, 0.046),
            0.14,
            m["black"],
        )
        records.append(dict(path=o["path"], destination=o["path"][-1], radius=radius))
    for x in [-4.2, 4.2]:
        b.cyl("Air hockey mallet base", (x, -6.8, 0.17), 0.38, 0.16, m["red"])
        b.cyl("Air hockey mallet handle", (x, -6.8, 0.42), 0.15, 0.38, m["red"])
    b.box("Air hockey score display", (0, 6.8, 0.3), (2.3, 0.7, 0.4), m["black_ptd"], bevel=0.06)
    b.text("Score digits", "00  :  00", (0, 6.8, 0.515), 0.30, m["paperwhite"])
    return result(
        "A recognizable air-hockey table has a perforated laminate playing surface, padded rails, goal mouths, a center line, faceoff circle, score display and two parked mallets. Two rigid colored pucks slide smoothly along their source tracks into clearly labeled, color-matched dashed destination circles that remain visible from the start.",
        pucks=records,
        frame_cache="all",
    )


def collection(P, m, api):
    table(m, "Close-up parts collection workbench")
    batches = P["parcel_batches"]
    moving = next(o for o in batches if o["moving"])
    total = sum(o["count"] for o in batches)
    pitch = 0.28
    radius = 0.115
    cols = math.ceil(math.sqrt(total))
    rows = math.ceil(total / cols)
    red = st.tint("Collection cart A red", (200, 35, 30), 0.42)
    root = b.root("Red parts collection cart A")
    w = cols * pitch + 0.16
    h = rows * pitch + 0.18
    b.box("Cart tray floor", (0, 0, 0.22), (w, h, 0.055), red, root, bevel=0.025)
    for x in [-w / 2, w / 2]:
        b.box("Cart tray side", (x, 0, 0.32), (0.045, h, 0.20), red, root, bevel=0.015)
    for y in [-h / 2, h / 2]:
        b.box("Cart tray end", (0, y, 0.32), (w, 0.045, 0.20), red, root, bevel=0.015)
    for x in [-w * 0.35, w * 0.35]:
        for y in [-h * 0.35, h * 0.35]:
            b.cyl("Cart caster", (x, y, 0.12), 0.10, 0.05, m["black"], root, axis="X")
    for f, q in enumerate(moving["path"], 1):
        root.location = (*xy(q), 0.0)
        root.keyframe_insert("location", frame=f)
    neutral = b.mat("Steel bearing ball", (149, 160, 167), 0.19, 0.85)
    ordered = [moving] + sorted(
        [o for o in batches if not o["moving"]], key=lambda o: o["pickup_frame"]
    )
    offset = 0
    paths = []
    for bi, batch in enumerate(ordered):
        if bi:
            x, y = xy(batch["center"])
            labelmat = st.tint("Parts bin color", batch["rgb"])
            b.box(
                "Stationary parts pickup bin",
                (x, y, 0.025),
                (0.95, 0.95, 0.05),
                labelmat,
                bevel=0.025,
            )
            b.text(
                "Stationary bin count", str(batch["count"]), (x, y - 0.57, 0.06), 0.18, m["black"]
            )
        for j in range(batch["count"]):
            index = offset + j
            cx = (index % cols - (cols - 1) / 2) * pitch
            cy = (index // cols - (rows - 1) / 2) * pitch
            ball = b.sphere("Rigid steel bearing " + str(index + 1), (0, 0, 0), radius, neutral)
            path = []
            for f in range(P["frames"]):
                if bi == 0 or f >= batch["pickup_frame"]:
                    x, y = xy(moving["path"][f])
                    pos = (x + cx, y + cy, 0.37)
                else:
                    x, y = xy(batch["center"])
                    pos = (x + (j % 2 - 0.5) * pitch, y + (j // 2 - 0.5) * pitch, 0.15)
                    transfer = max(0, min(1, (f - batch["pickup_frame"] + 5) / 5))
                    if transfer:
                        dx, dy = xy(moving["path"][f])
                        destination = (dx + cx, dy + cy, 0.37)
                        pos = tuple(
                            (1 - transfer) * a + transfer * c for a, c in zip(pos, destination)
                        )
                        pos = (pos[0], pos[1], pos[2] + 0.40 * math.sin(math.pi * transfer))
                ball.location = pos
                ball.keyframe_insert("location", frame=f + 1)
                path.append(pos)
            paths.append(path)
        offset += batch["count"]
    for count in sorted(set(moving["counts"])):
        text = b.text(
            "Exact cart A count",
            "A  " + str(count),
            (0, h / 2 + 0.16, 0.33),
            0.18,
            m["paperwhite"],
            root,
        )
        for f, v in enumerate(moving["counts"], 1):
            api.set_visible(text, v == count, f)
    centers = [xy(q) for q in moving["path"]] + [xy(o["center"]) for o in batches]
    pad = max(w, h) / 2 + 0.6
    bounds = (
        min(q[0] for q in centers) - pad,
        min(q[1] for q in centers) - pad,
        max(q[0] for q in centers) + pad,
        max(q[1] for q in centers) + pad,
        0.5,
    )
    output = result(
        "Close-up of a red wheeled collection tray A and stationary colored parts bins on a wood workbench. Identical steel bearing balls retain their rigid shape and material. When A reaches a bin, transfer its complete batch into the red tray and update A to the exact cumulative count. Only the red tray travels between pickups; every bearing remains individually visible and the tray never changes size.",
        batches=[
            dict(count=o["count"], moving=o["moving"], pickup_frame=o["pickup_frame"])
            for o in batches
        ],
        cart_path=moving["path"],
        counts=moving["counts"],
        total_bearings=total,
        bearing_paths=paths,
        rigid_radius=radius,
        frame_cache="all",
    )
    return (bounds, *output[1:])


def consistent_crane(P, m, api):
    import render_handbuilt as pilot

    pilot.scene_o22(P)
    obs = P["objects"]
    ground = max(o["path"][0][1] + o["bbox"][3] / 2 for o in obs)
    scale = pilot.S
    side = lambda q: np.array([(q[0] - 512) * scale, 0, (ground - q[1]) * scale])
    events = []
    for o in obs:
        moving = [f for f in range(1, P["frames"]) if math.dist(o["path"][f], o["path"][f - 1]) > 3]
        groups = []
        for f in moving:
            if not groups or f - groups[-1][-1] > 3:
                groups.append([f])
            else:
                groups[-1].append(f)
        for group in groups:
            a, c = max(0, group[0] - 1), min(P["frames"] - 1, group[-1] + 1)
            if math.dist(o["path"][a], o["path"][c]) > 20:
                events.append(
                    dict(
                        id=o["id"],
                        source_frames=[a, c],
                        start=o["path"][a],
                        end=o["path"][c],
                        height=o["bbox"][3] * scale,
                    )
                )
    events.sort(key=lambda e: e["source_frames"][0])
    assert events
    roots = {o["id"]: bpy.data.objects["Container " + o["id"]] for o in obs}
    spreader = bpy.data.objects["Spreader"]
    trolley = bpy.data.objects["Trolley"]
    cables = [o for o in bpy.data.objects if o.name.startswith("Hoist cable")]
    for ob in list(roots.values()) + [spreader, trolley] + cables:
        ob.animation_data_clear()
    positions = {o["id"]: side(o["path"][0]) for o in obs}
    beam = 4.6
    travel_z = 3.8
    trace = []
    for f in range(P["frames"]):
        ef = min(len(events) - 1, int(f * len(events) / P["frames"]))
        event = events[ef]
        previous_x = side(events[ef - 1]["end"])[0] if ef else side(event["start"])[0]
        hook_previous = np.array([previous_x, 0, travel_z])
        t = (f * len(events) / P["frames"]) - ef
        a = side(event["start"])
        c = side(event["end"])
        height = event["height"]
        attach = False
        if t < 0.10:
            k = t / 0.10
            hook = hook_previous * (1 - k) + np.array([a[0], 0, travel_z]) * k
            pos = a
        elif t < 0.23:
            k = (t - 0.10) / 0.13
            hook = np.array([a[0], 0, travel_z * (1 - k) + (a[2] + height / 2) * k])
            pos = a
        elif t < 0.39:
            k = (t - 0.23) / 0.16
            pos = a.copy()
            pos[2] = a[2] * (1 - k) + (travel_z - height / 2) * k
            hook = pos + [0, 0, height / 2]
            attach = True
        elif t < 0.67:
            k = (t - 0.39) / 0.28
            pos = a * (1 - k) + c * k
            pos[2] = travel_z - height / 2
            hook = pos + [0, 0, height / 2]
            attach = True
        elif t < 0.84:
            k = (t - 0.67) / 0.17
            pos = c.copy()
            pos[2] = (travel_z - height / 2) * (1 - k) + c[2] * k
            hook = pos + [0, 0, height / 2]
            attach = True
        else:
            pos = c
            k = (t - 0.84) / 0.16
            hook = np.array([c[0], 0, (c[2] + height / 2) * (1 - k) + travel_z * k])
        for old in events[:ef]:
            positions[old["id"]] = side(old["end"])
        positions[event["id"]] = pos
        for ident, root in roots.items():
            root.location = positions[ident]
            root.keyframe_insert("location", frame=f + 1)
        spreader.location = hook
        spreader.keyframe_insert("location", frame=f + 1)
        trolley.location = (hook[0], 0, beam + 0.9)
        trolley.keyframe_insert("location", frame=f + 1)
        for k, cable in enumerate(cables):
            length = beam + 0.7 - (hook[2] + 0.15)
            cable.location = (hook[0] + (-0.35 if k == 0 else 0.35), 0, hook[2] + 0.15 + length / 2)
            cable.scale = (1, 1, max(length, 0.01))
            cable.keyframe_insert("location", frame=f + 1)
            cable.keyframe_insert("scale", frame=f + 1)
        trace.append(
            dict(
                active=event["id"],
                attached=attach,
                hook=list(hook),
                container=list(pos),
                height=height,
            )
        )
    output = result(
        "A container-yard gantry crane performs the original top-only stack moves with a consistent pickup sequence. Align the spreader, lower it onto the container corner castings, keep it rigidly attached while lifting and translating above adjacent stacks, then lower to support before releasing. The hoist cables stay taut and the empty spreader travels continuously to the next pickup.",
        logical_moves=events,
        hoist_trace=trace,
        retiming="Original logical move order and final stacks; each move receives a complete align, attach, lift, travel, lower, release cycle within the native duration.",
        frame_cache="all",
    )
    output[1]["camera_spec"] = dict(
        location=[-4.2, -14.5, 5], target=[0.2, 0.3, 2.2], ortho_scale=13.4
    )
    return output


BUILDERS = {
    "consistent_crane": consistent_crane,
    "lego_puzzle": puzzle,
    "rigid_cascade": contact_cascade,
    "lego_assembly": lego_assembly,
    "air_hockey_targets": air_hockey,
    "rigid_collection": collection,
}
