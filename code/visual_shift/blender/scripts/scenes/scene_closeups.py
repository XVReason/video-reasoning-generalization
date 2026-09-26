
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import bpy
import kits as K
import render_designs as b
import stage as st
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def close_camera(bounds, elevation, fill):
    """Fit all corners of the task in perspective, with a fixed camera for the clip."""
    x0, y0, x1, y1, top = bounds
    target = Vector(((x0 + x1) / 2, (y0 + y1) / 2, top / 2))
    cam = b.camera((0, -10, 10), target, 50)
    cam.data.sensor_width = 36
    angle = math.radians(elevation)
    direction = Vector((0, -math.cos(angle), math.sin(angle)))
    corners = [Vector((x, y, z)) for x in (x0, x1) for y in (y0, y1) for z in (0, top)]
    margin = (1 - fill) / 2

    def place(distance):
        cam.location = target + direction * distance
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        projected = [world_to_camera_view(bpy.context.scene, cam, q) for q in corners]
        return all(
            q.z > 0 and margin <= q.x <= 1 - margin and margin <= q.y <= 1 - margin
            for q in projected
        )

    low, high = 0.1, 200.0
    for _ in range(40):
        mid = (low + high) / 2
        if place(mid):
            high = mid
        else:
            low = mid
    place(high)
    cam.data.clip_end = 500
    return cam


def floor_bay(x, y, cell, rgb, label, m):
    """Outlined paint bay with an unobstructed label, never a canopy over the mover."""
    paint = st.tint(label + " paint", rgb, 0.6)
    for side in (-1, 1):
        b.box(
            label + " side",
            (x + side * cell * 0.46, y, 0.013),
            (cell * 0.045, cell * 0.92, 0.026),
            paint,
            bevel=0,
        )
        b.box(
            label + " end",
            (x, y + side * cell * 0.46, 0.013),
            (cell * 0.92, cell * 0.045, 0.026),
            paint,
            bevel=0,
        )
    b.box(
        label + " plaque",
        (x, y - cell * 0.33, 0.018),
        (cell * 0.86, cell * 0.21, 0.036),
        m["black_ptd"],
        bevel=0.008,
    )
    b.text(label, label, (x, y - cell * 0.33, 0.04), cell * 0.103, m["paperwhite"])


def route_scene(P, m, api):
    lat = api.lattice(P)
    if lat is None or lat["rows"] != 10 or lat["cols"] != 10:
        raise ValueError("G-18 requires a confirmed 10x10 lattice")
    roles = api.waypoint_roles(P, lat)
    assert sorted(v["role"] for v in roles.values()) == ["goal", "start"]
    scale = 12.0 / P["width"]

    def xy(q):
        return ((q[0] - P["width"] / 2) * scale, (P["height"] / 2 - q[1]) * scale)

    cell = lat["pw"] * scale
    # The full lattice is still built. Only irrelevant empty outer floor is cropped.
    b.box("Shipyard concrete apron", (0, 0, -0.12), (35, 35, 0.24), m["concrete"], bevel=0)
    paint = b.mat("Worn lane paint", (203, 202, 185), 0.8)
    for i in range(11):
        b.box("Lane", (-6 + i * cell, 0, 0.006), (0.018, 12, 0.012), paint, bevel=0)
        b.box("Lane", (0, -6 + i * cell, 0.006), (12, 0.018, 0.012), paint, bevel=0)
    endpoint_report = []
    for (row, col), role in roles.items():
        c = next(c for c in P["cells"] if (c["row"], c["col"]) == (row, col))
        q = [lat["x0"] + (col + 0.5) * lat["pw"], lat["y0"] + (row + 0.5) * lat["ph"]]
        x, y = xy(q)
        label = "START" if role["role"] == "start" else "DESTINATION"
        floor_bay(x, y, cell, c["rgb"], label, m)
        endpoint_report.append(dict(role=role["role"], label=label, cell=[row, col], rgb=c["rgb"]))
    # Detailed stock, crane runway and safety posts sit outside the legal grid.
    for side in (-1, 1):
        b.box("Runway rail", (side * 6.65, 0, 0.18), (0.12, 13.5, 0.18), m["steel"], bevel=0.015)
        for y in (-5, -2, 1, 4):
            b.box("Rail anchor", (side * 6.65, y, 0.055), (0.32, 0.35, 0.11), m["iron"])
    for j in range(4):
        b.box("Steel stock", (3.0, 7.3, 0.09 + j * 0.07), (3.6, 1.1, 0.07), m["steel"], bevel=0.01)
    for x in (-5.0, -3.0):
        b.cyl(
            "Safety bollard",
            (x, 7.0, 0.45),
            0.085,
            0.9,
            st.tint("Bollard enamel", [230, 178, 38], 0.4),
        )
        b.cyl("Bollard reflective band", (x, 7.0, 0.64), 0.088, 0.12, m["paperwhite"])
    root = b.root("Plate transfer trolley")
    rgb = P["objects"][0]["rgb"]
    body = st.tint("Trolley enamel", rgb, 0.34)
    w, h = cell * 0.58, cell * 0.43
    b.box("Trolley chassis", (0, 0, 0.14), (w, h, 0.16), body, root, bevel=0.035)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.cyl(
                "Rubber wheel",
                (sx * w * 0.37, sy * h * 0.46, 0.09),
                0.09,
                0.07,
                m["black_ptd"],
                root,
                axis="Y",
            )
            b.cyl(
                "Wheel hub",
                (sx * w * 0.37, sy * h * 0.55, 0.09),
                0.035,
                0.018,
                m["alu"],
                root,
                axis="Y",
            )
    for j in range(3):
        b.box(
            "Carried steel plate",
            (0, 0, 0.25 + j * 0.035),
            (w * 0.88, h * 0.80, 0.025),
            m["steel"],
            root,
            bevel=0.01,
        )
    for sx in (-1, 1):
        b.box("Retaining bracket", (sx * w * 0.42, 0, 0.30), (0.03, h * 0.90, 0.18), body, root)
    b.box("Color identity panel", (0, 0, 0.34), (w * 0.48, h * 0.44, 0.018), body, root)
    b.text("Load identity", "PLATE", (0, 0, 0.355), w * 0.105, m["paperwhite"], root)
    path = P["objects"][0]["path"]
    for f, q in enumerate(path):
        root.location = (*xy(q), 0)
        root.keyframe_insert("location", frame=f + 1)
    world_path = [xy(q) for q in path]
    minx, maxx = min(q[0] for q in world_path), max(q[0] for q in world_path)
    miny, maxy = min(q[1] for q in world_path), max(q[1] for q in world_path)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    halfx = max((maxx - minx) / 2 + cell * 1.1, cell * 2.35)
    halfy = max((maxy - miny) / 2 + cell * 1.1, cell * 2.35)
    bounds = (cx - halfx, cy - halfy, cx + halfx, cy + halfy, 0.40)
    prompt = (
        "In a shipyard, move the colored plate-transfer trolley from the bay labeled START "
        "to the bay labeled DESTINATION along the shortest route through the painted "
        "10 by 10 grid, moving to adjacent cells up, down, left or right."
    )
    return (
        bounds,
        dict(
            units_per_px=scale,
            endpoints=endpoint_report,
            grid_shape=[10, 10],
            world_path=[list(q) for q in world_path],
            source_path=path,
            mover_width=w,
            source_frame_count=P["frames"],
            rendered_prompt=prompt,
            fidelity_note="Exact source centers, colors, visited cells and timing; "
            "enlarged real trolley; static close-up crops only empty outer floor. "
            "Both endpoint labels stay visible.",
        ),
        "docklands_01_2k.hdr",
        1.0,
    )


def brick_scene(P, m, api):
    points = [o["center"] for o in P["objects"]]
    chosen = P["chosen_point"]
    half_width = max(abs(q[0] - chosen[0]) for q in points) + 60
    top_y, bottom_y = P["parallel_y"]
    cx, cy = chosen[0], (top_y + bottom_y) / 2
    scale = 11.5 / (2 * half_width)

    def xy(q):
        return ((q[0] - cx) * scale, (cy - q[1]) * scale)

    st.bench(m, size=(15.0, max(10.0, (bottom_y - top_y + 160) * scale)), top="maple")
    b.box("Workshop floor", (0, 0, -5.16), (40, 40, 0.24), m["concrete"])
    mat_depth = (bottom_y - top_y + 100) * scale
    b.box(
        "Assembly mat",
        (0, 0, -0.016),
        (12.5, mat_depth, 0.04),
        b.mat("Warm gray work mat", (201, 197, 183), 0.82),
        bevel=0.06,
    )
    rail_report = []
    for idx, y in enumerate((top_y, bottom_y)):
        xw, yw = xy([cx, y])
        b.box("Parallel aluminum guide", (xw, yw, 0.045), (11.7, 0.14, 0.09), m["alu"], bevel=0.013)
        b.box("Guide dark center", (xw, yw, 0.094), (11.65, 0.025, 0.01), m["black_ptd"], bevel=0)
        for xend in (-5.82, 5.82):
            b.box("Guide clamp", (xend, yw, 0.12), (0.24, 0.35, 0.24), m["black_ptd"], bevel=0.03)
            b.cyl("Clamp screw", (xend, yw, 0.27), 0.055, 0.08, m["steel"])
        rail_report.append(dict(source_y=y, world_y=yw))
    bricks = []
    target_height, target_half_y = 0.0, 0.0
    for i, o in enumerate(P["objects"]):
        q = o["center"]
        nearest = min(
            max(abs(q[0] - r[0]), abs(q[1] - r[1])) for j, r in enumerate(points) if i != j
        )
        side_px = min(44.0, nearest * 0.72, min(q[1] - top_y, bottom_y - q[1]) * 1.5)
        side = side_px * scale
        root = b.root("Blue assembly brick " + o["id"])
        height = K.lego(root, side, side, o["rgb"], m, seed=i)
        root.location = (*xy(q), 0.005)
        bricks.append(
            dict(
                id=o["id"],
                center=q,
                world_center=list(xy(q)),
                width_px=side_px,
                height=height,
                rgb=o["rgb"],
            )
        )
        if math.dist(q, chosen) < 1.0:
            target_height, target_half_y = 0.005 + side * 0.38 + 0.008, side * 0.48
    assert target_height > 0, "Designated middle point must be an existing brick"
    # A real ruler and parts tray explain the assembly setting outside the task area.
    prop_y = mat_depth / 2 + 0.40
    b.box("Steel ruler", (-2.8, prop_y, 0.025), (4.0, 0.34, 0.05), m["steel"], bevel=0.01)
    for i in range(41):
        x = -4.75 + i * 0.095
        b.box(
            "Ruler tick",
            (x, prop_y - 0.07, 0.053),
            (0.009, 0.16 if i % 5 == 0 else 0.08, 0.004),
            m["black_ptd"],
            bevel=0,
        )
    b.box("Parts tray base", (4.5, prop_y, 0.05), (1.65, 0.70, 0.1), m["cream_ptd"], bevel=0.04)
    for sx in (-1, 1):
        b.box("Tray rim", (4.5 + sx * 0.80, prop_y, 0.17), (0.07, 0.70, 0.26), m["cream_ptd"])
    for sy in (-1, 1):
        b.box("Tray rim", (4.5, prop_y + sy * 0.32, 0.17), (1.6, 0.07, 0.26), m["cream_ptd"])
    red = b.mat("Red alignment light", (235, 24, 20), 0.4, emission=1.3)
    trace = []
    for f, items in enumerate(P["red_annotations"]):
        for item in items or []:
            poly = item.get("polygon") or []
            if not poly:
                continue
            y0, y1 = min(p[1] for p in poly), max(p[1] for p in poly)
            x, a = xy([chosen[0], y0])
            _, z = xy([chosen[0], y1])
            _, middle_y = xy(chosen)
            intervals = [
                (z, min(a, middle_y - target_half_y), 0.025),
                (max(z, middle_y - target_half_y), min(a, middle_y + target_half_y), target_height),
                (max(z, middle_y + target_half_y), a, 0.025),
            ]
            for lo, hi, height in intervals:
                if hi <= lo:
                    continue
                line = b.tube(
                    "Growing red alignment guide",
                    [(x, lo, height), (x, hi, height)],
                    1.6 * scale,
                    red,
                )
                for frame in (1, f + 1, f + 2):
                    api.set_visible(line, frame == f + 1, frame)
            for edge in (middle_y - target_half_y, middle_y + target_half_y):
                if z <= edge <= a:
                    line = b.tube("Alignment light on brick side", [(x, edge, 0.025), (x, edge, target_height)], 1.6 * scale, red)
                    for frame in (1, f + 1, f + 2):
                        api.set_visible(line, frame == f + 1, frame)
            trace.append(dict(frame=f + 1, x=chosen[0], source_y=[y0, y1]))
    bounds = (-6.25, -mat_depth / 2 - 0.12, 6.25, prop_y + 0.60, max(bk["height"] for bk in bricks))
    prompt = (
        "On a LEGO assembly bench, grow the red perpendicular alignment guide from the "
        "middle blue brick until it reaches both parallel aluminum guides."
    )
    return (
        bounds,
        dict(
            units_per_px=scale,
            bricks=bricks,
            guides=rail_report,
            chosen_point=chosen,
            bench_center_source_x=cx,
            target_world_center=list(xy(chosen)),
            line_source_x=chosen[0],
            extracted_stroke_x=P["cross_x"],
            line_world_x=xy(chosen)[0],
            line_surface_height=target_height,
            annotation_frames=trace,
            rendered_prompt=prompt,
            fidelity_note="Exact candidate centers, count, colors, parallel-guide positions "
            "and recorded line-growth frames; brick footprints enlarged without overlap "
            "for readability.",
        ),
        "art_studio_2k.hdr",
        0.7,
    )


def render(args, P, card, api):
    scene, devices = api.configure(args, P)
    m = st.mats()
    m["yellow"] = b.mat("Review safety yellow", (232, 184, 32), 0.5)
    started = time.time()
    from scene_dynamics import BUILDERS as DYNAMIC_BUILDERS
    from scene_geometry import BUILDERS, inspection_camera
    from scene_objects import BUILDERS as OBJECT_BUILDERS
    from scene_settings import BUILDERS as SETTING_BUILDERS
    from scene_new_scenes import BUILDERS as NEW_BUILDERS
    from scene_motion import BUILDERS as MOTION_BUILDERS
    from scene_continued import BUILDERS as CONTINUED_BUILDERS
    from scene_final import BUILDERS as FINAL_BUILDERS
    from scene_latest import BUILDERS as LATEST_BUILDERS
    from scene_kitchen import BUILDERS as KITCHEN_BUILDERS
    from scene_rope import BUILDERS as ROPE_BUILDERS
    from scene_cookie_photos import BUILDERS as COOKIE_PHOTO_BUILDERS
    from scene_baking_outlines import BUILDERS as BAKING_OUTLINE_BUILDERS
    from scene_painting_studio import BUILDERS as PAINTING_BUILDERS
    from scene_billiards import BUILDERS as BILLIARDS_BUILDERS
    from scene_optics_lab import BUILDERS as OPTICS_BUILDERS
    from scene_die_studio import BUILDERS as DIE_BUILDERS
    from scene_pattern_projection import BUILDERS as PATTERN_BUILDERS
    from scene_backyard_irrigation import BUILDERS as BACKYARD_BUILDERS
    from scene_street_signals import BUILDERS as STREET_BUILDERS
    from scene_sequence_bakery import BUILDERS as SEQUENCE_BAKERY_BUILDERS
    from scene_climbing_sequence import BUILDERS as CLIMBING_BUILDERS
    from scene_kitchen_matrix import BUILDERS as KITCHEN_MATRIX_BUILDERS

    builder = {
        "route_closeup": route_scene,
        "brick_alignment": brick_scene,
        **BUILDERS,
        **OBJECT_BUILDERS,
        **DYNAMIC_BUILDERS,
        **SETTING_BUILDERS,
        **NEW_BUILDERS,
        **MOTION_BUILDERS,
        **CONTINUED_BUILDERS,
        **FINAL_BUILDERS,
        **LATEST_BUILDERS,
        **KITCHEN_BUILDERS,
        **ROPE_BUILDERS,
        **COOKIE_PHOTO_BUILDERS,
        **BAKING_OUTLINE_BUILDERS,
        **PAINTING_BUILDERS,
        **BILLIARDS_BUILDERS,
        **OPTICS_BUILDERS,
        **DIE_BUILDERS,
        **PATTERN_BUILDERS,
        **BACKYARD_BUILDERS,
        **STREET_BUILDERS,
        **SEQUENCE_BAKERY_BUILDERS,
        **CLIMBING_BUILDERS,
        **KITCHEN_MATRIX_BUILDERS,
    }[card["review_scene"]]
    if card.get("view_transform"):
        P = dict(P, view_transform=card["view_transform"])
    if card.get("base_color_map"):
        P = dict(P, base_color_map=card["base_color_map"])
    bounds, audit, hdri, power = builder(P, m, api)
    if P.get("base_color_map"):
        audit["base_color_map"] = P["base_color_map"]
    if P.get("view_transform"):
        audit["view_transform"] = P["view_transform"]
    if card["review_scene"] in ("physical_analogy", "soap_regions", "paint_mixing"):
        audit["camera_plane"] = "cake"
    if audit.get("perspective_elevation") is not None:
        cam = close_camera(bounds, audit["perspective_elevation"], card["fill"])
    elif audit.get("camera_spec"):
        spec = audit["camera_spec"]
        cam = b.camera(spec["location"], spec["target"], 50)
        cam.data.type = spec.get("projection", "ORTHO")
        if cam.data.type == "ORTHO":
            cam.data.ortho_scale = spec["ortho_scale"]
        cam.data.lens = spec.get("lens", 50)
    elif audit.get("camera_plane"):
        cam = inspection_camera(bounds, audit["camera_plane"], card["fill"])
    else:
        cam = close_camera(bounds, card["elevation"], card["fill"])
    if audit.get("camera_trace"):
        target = Vector(audit["camera_target"])
        for f, location in enumerate(audit["camera_trace"], 1):
            cam.location = location
            cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
            cam.keyframe_insert("location", frame=f)
            cam.keyframe_insert("rotation_euler", frame=f)
    b.studio(hdri, power)
    if audit.get('camera_background_rgb'):
        nodes=scene.world.node_tree.nodes;links=scene.world.node_tree.links
        output=next(n for n in nodes if n.type=='OUTPUT_WORLD');original=output.inputs['Surface'].links[0].from_socket
        path=nodes.new('ShaderNodeLightPath');sky=nodes.new('ShaderNodeBackground');sky.inputs['Color'].default_value=b.rgba(audit['camera_background_rgb']);sky.inputs['Strength'].default_value=.6
        mix=nodes.new('ShaderNodeMixShader');links.new(path.outputs['Is Camera Ray'],mix.inputs[0]);links.new(original,mix.inputs[1]);links.new(sky.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],output.inputs['Surface'])
    b.area("Close-up softbox", (0, -3, 10), 1500, 8, (0, 0, 0), (1, 0.97, 0.92))
    if audit.get('outdoor_landscape'):
        for light in list(scene.objects):
            if light.type == 'LIGHT':bpy.data.objects.remove(light,do_unlink=True)
        sun_data=bpy.data.lights.new('Alpine afternoon sunlight','SUN');sun_data.energy=2.0;sun_data.angle=math.radians(12)
        sun=bpy.data.objects.new('Alpine afternoon sunlight',sun_data);scene.collection.objects.link(sun)
        sun.rotation_euler=(math.radians(28),math.radians(-20),math.radians(-35))
    if audit.get("stage_lighting"):
        for ob in scene.objects:
            if ob.type == "LIGHT" and ob.data.type != "SPOT":
                ob.data.energy *= 0.12
        for node in scene.world.node_tree.nodes:
            if node.type == "BACKGROUND":
                node.inputs["Strength"].default_value = 0.14
    if audit.get('lighting_scale'):
        for light in scene.objects:
            if light.type == 'LIGHT':light.data.energy *= audit['lighting_scale']
    for ob in scene.objects:
        if ob.animation_data and ob.animation_data.action:
            for fc in ob.animation_data.action.fcurves:
                for key in fc.keyframe_points:
                    key.interpolation = (
                        "LINEAR"
                        if (card["review_scene"] in ("real_hoops", "cloth_mask", "bakeware_sort", "deep_pastry_cutters", "billiard_ball_groups", "leather_cutting_die_analogy")
                            and fc.data_path == "location") or
                            (card["review_scene"] == "kitchen_bowl_sort" and fc.data_path in ("location", "scale"))
                        else "CONSTANT"
                    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frames").mkdir(exist_ok=True)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    report = dict(
        schema="scenes/review-closeups-v1",
        design=args.design,
        family=args.family,
        sample=args.sample,
        environment=card["environment"],
        kit=card["kit"],
        source_prompt=P["source_prompt"],
        source_sha256=P["source_sha256"],
        frames=P["frames"],
        fps=P["fps"],
        width=args.size,
        height=args.size,
        renderer=bpy.app.version_string,
        engine="CYCLES",
        samples=args.samples,
        devices=devices,
        camera=dict(
            matrix_world=[list(row) for row in cam.matrix_world],
            lens_mm=50,
            sensor_width_mm=36,
            elevation_deg=card["elevation"],
            projection=cam.data.type,
            ortho_scale=cam.data.ortho_scale if cam.data.type == "ORTHO" else None,
            bounds=list(bounds),
        ),
        source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        **audit,
    )
    frames = (
        [1, round(P["frames"] * 0.45), P["frames"]] if args.probe else range(1, P["frames"] + 1)
    )
    cached = {}
    dissolve_cache = {}
    for f in frames:
        scene.frame_set(f)
        dest = args.out / "frames" / f"frame_{f:04d}.png"
        if audit.get("frame_cache") == "all":
            state = f
        elif card["review_scene"] in ("bakeware_sort", "craft_placement", "number_board"):
            state = json.dumps(
                [o.get("path", [o.get("center")] * P["frames"])[f - 1] for o in P["objects"]]
            )
        elif card["review_scene"] == "paint_sequence":
            state = tuple(f > o.get("birth", 0) for o in P["objects"])
        elif card["review_scene"] == "physical_charts":
            state = json.dumps(P["annotation"][f - 1])
        elif card["review_scene"] == "furnished_floorplan":
            state = P["highlight_alpha"][f - 1]
        elif card["review_scene"] == "soap_attention":
            state = tuple(mk["alpha"][f - 1] for mk in P["attention_boxes"])
        elif card["review_scene"] == "sewing_connections":
            state = tuple(t["progress"][f - 1] for t in audit["threads"])
        elif card["review_scene"] in ("route_closeup", "real_hoops"):
            state = tuple(tuple(o["path"][f - 1]) for o in P["objects"])
        elif card["review_scene"] == "cloth_mask":
            state = tuple(P["shield"]["path"][f - 1])
        elif card["review_scene"] in (
            "arrow_signs",
            "cheesecake_angle",
            "simple_mugs",
            "canvas_painting",
            "contact_balls",
        ):
            state = json.dumps([mk["path"][f - 1] for mk in P["markers"]], sort_keys=True)
        elif card["review_scene"] == "notebook_borders":
            state = tuple(o["border_alpha"][f - 1] for o in P["objects"])
        elif P.get("markers"):
            state = json.dumps([mk["path"][f - 1] for mk in P["markers"]], sort_keys=True)
        else:
            state = json.dumps(P["red_annotations"][f - 1], sort_keys=True)
        if audit.get("dissolve_objects"):
            from scene_sequence_dissolve import render as render_dissolve
            render_dissolve(scene, audit["dissolve_objects"], f, dest, dissolve_cache)
        elif state in cached:
            shutil.copy2(cached[state], dest)
        else:
            scene.render.filepath = str(dest)
            bpy.ops.render.render(write_still=True)
            cached[state] = dest
        print(f"CLOSEUP_FRAME {args.design} {args.sample} {f}/{P['frames']}", flush=True)
    if audit.get("dissolve_objects"):
        shutil.rmtree(args.out / "dissolve-passes", ignore_errors=True)
    report.update(
        status="probe" if args.probe else "frames_complete",
        elapsed_s=round(time.time() - started, 1),
    )
    (args.out / "render.json").write_text(json.dumps(report, indent=2) + "\n")
