"""G-21 as a small-theatre stage: a velvet drop curtain lowers slowly in front of props."""

from __future__ import annotations

import math
import random

import bpy
import render_designs as b
import stage as st
from mathutils import Vector

RES = 1024
SENSOR = 36.0
S = 0.0042  # metres per source pixel at the props' depth (props ~0.42 m)
CAM_D, CAM_H = 10.0, 3.2
LIP_Y = -2.40  # downstage edge of the stage deck
CURTAIN_Y = -2.62  # plane of the curtain (inside the slot)
RAIL_Y0, RAIL_Y1 = -2.86, -3.20  # orchestra rail, audience side of the slot
RAIL_TOP = 0.0
PROS_X = 1.36
CURTAIN_W = 2.52
PLEAT = 0.22
BATTEN_R = 0.034
PREROLL = 24
EASE_FRAMES = 7.0
TOP_MARGIN_PX = 26
HEM_MARGIN_PX = 24


def _camera():
    target = Vector((0.0, 0.0, 0.0))
    location = Vector((0.0, -CAM_D, CAM_H))
    return location, target


def project(p, location, target, lens):
    rot = (target - location).to_track_quat("-Z", "Y").to_matrix()
    q = rot.transposed() @ (Vector(p) - location)
    k = lens / SENSOR * RES
    return RES / 2 + k * q.x / -q.z, RES / 2 - k * q.y / -q.z


def _plane_z_for_py(py, y, location, target, lens):
    """Height on the vertical plane at depth `y` (x=0) that projects to image row `py`."""
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if project((0, y, mid), location, target, lens)[1] > py:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _principled(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    return mat, nodes, links, nodes.get("Principled BSDF")


def velvet_material():
    """Crimson velvet: dark where the pile faces the viewer, bright at grazing fold edges."""
    mat, n, links, bs = _principled("Crimson theatre velvet")
    tc = n.new("ShaderNodeTexCoord")
    facing = n.new("ShaderNodeLayerWeight")
    facing.inputs["Blend"].default_value = 0.35
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = b.rgba((52, 3, 10))
    ramp.color_ramp.elements[1].position = 0.9
    ramp.color_ramp.elements[1].color = b.rgba((158, 22, 38))
    links.new(facing.outputs["Facing"], ramp.inputs["Fac"])
    crush = n.new("ShaderNodeTexNoise")
    crush.inputs["Scale"].default_value = 14.0
    crush.inputs["Detail"].default_value = 4.0
    links.new(tc.outputs["UV"], crush.inputs["Vector"])
    shade = n.new("ShaderNodeMapRange")
    shade.inputs["To Min"].default_value = 0.88
    shade.inputs["To Max"].default_value = 1.0
    links.new(crush.outputs["Fac"], shade.inputs["Value"])
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    links.new(ramp.outputs["Color"], mix.inputs["A"])
    links.new(shade.outputs["Result"], mix.inputs["B"])
    links.new(mix.outputs["Result"], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 1.0
    bs.inputs["Sheen Weight"].default_value = 0.7
    bs.inputs["Sheen Roughness"].default_value = 0.35
    bs.inputs["Sheen Tint"].default_value = b.rgba((255, 150, 160))
    pile = n.new("ShaderNodeTexNoise")
    pile.inputs["Scale"].default_value = 900.0
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.04
    links.new(tc.outputs["UV"], pile.inputs["Vector"])
    links.new(pile.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    return mat


def gold_material(name, fringe=False):
    """Gold silk braid, or a hanging fringe whose strands are cut out with alpha."""
    mat, n, links, bs = _principled(name)
    bs.inputs["Base Color"].default_value = b.rgba((212, 156, 58) if fringe else (206, 150, 56))
    bs.inputs["Metallic"].default_value = 0.2 if fringe else 0.55
    bs.inputs["Roughness"].default_value = 0.5 if fringe else 0.42
    bs.inputs["Sheen Weight"].default_value = 0.5
    tc = n.new("ShaderNodeTexCoord")
    wave = n.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "X" if fringe else "DIAGONAL"
    wave.inputs["Scale"].default_value = 17.0 if fringe else 27.0
    wave.inputs["Distortion"].default_value = 1.5 if fringe else 0.0
    links.new(tc.outputs["UV"], wave.inputs["Vector"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    links.new(wave.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    if fringe:
        cut = n.new("ShaderNodeMath")
        cut.operation = "GREATER_THAN"
        cut.inputs[1].default_value = 0.42
        links.new(wave.outputs["Fac"], cut.inputs[0])
        links.new(cut.outputs[0], bs.inputs["Alpha"])
    return mat


def curtain_mesh(width, height, seed):
    """A pleated drop hanging from z=0 down to z=-height, with gold braid and fringe."""
    rng = random.Random(seed)
    nx = int(round(width / PLEAT * 12))
    ny = int(round(height / 0.024))
    phases = [rng.uniform(0, math.tau) for _ in range(3)]

    def amplitude(x, t):
        wobble = (
            1
            + 0.25 * math.sin(math.tau * x / 0.61 + phases[0])
            + 0.15 * math.sin(math.tau * x / 0.37 + phases[1])
        )
        gather = 0.55 + 0.45 * min(1.0, t * 5)  # tight sewn pleats at the heading
        return 0.066 * wobble * gather * (1 + 0.40 * t)

    def pleat_phase(x, t):
        # Irregular pleat spacing: real folds are neither equal nor straight.
        warp = 0.045 * math.sin(math.tau * x / 0.71 + phases[1]) + 0.02 * math.sin(
            math.tau * x / 0.23 + phases[0]
        )
        drift = 0.03 * t * math.sin(math.tau * x / 0.83 + phases[2])
        return math.tau * (x + warp + drift) / PLEAT

    verts, uvs = [], []
    for j in range(ny + 1):
        t = j / ny
        z = -height * t
        for i in range(nx + 1):
            x = -width / 2 + width * i / nx
            phase = pleat_phase(x, t)
            # Rounded crests and narrower troughs, like gathered heavy cloth.
            y = amplitude(x, t) * (math.sin(phase) + 0.18 * math.cos(2 * phase))
            verts.append((x, y, z))
            uvs.append((i / nx * width * 1.55, 1 - t * height))
    faces, material_index = [], []
    fringe_rows = max(3, int(round(0.10 / (height / ny))))
    braid_rows = max(1, int(round(0.03 / (height / ny))))
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
            from_bottom = ny - 1 - j
            material_index.append(
                2
                if from_bottom < fringe_rows
                else 1
                if from_bottom < fringe_rows + braid_rows
                else 0
            )
    return nx, ny, verts, faces, uvs, material_index, fringe_rows


def build_curtain(frames, top_track, width, height, seed):
    """Simulate the pinned drop, then replay it as per-frame shape keys (world space)."""
    nx, ny, verts, faces, uvs, material_index, fringe_rows = curtain_mesh(width, height, seed)
    me = bpy.data.meshes.new("Velvet stage curtain")
    me.from_pydata(verts, [], faces)
    me.update()
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        poly.use_smooth = True
        poly.material_index = material_index[poly.index]
        for li in poly.loop_indices:
            uv.data[li].uv = uvs[me.loops[li].vertex_index]
    ob = bpy.data.objects.new("Velvet stage curtain", me)
    bpy.context.collection.objects.link(ob)
    for mat in (
        velvet_material(),
        gold_material("Gold curtain braid"),
        gold_material("Gold curtain fringe", fringe=True),
    ):
        me.materials.append(mat)
    pin = ob.vertex_groups.new(name="Heading pinned to batten")
    pin.add(list(range(nx + 1)), 1.0, "REPLACE")
    for f in range(1 - PREROLL, frames + 3):
        ob.location = (0, CURTAIN_Y, top_track[max(1, min(frames + 2, f))])
        ob.keyframe_insert("location", frame=f)
    for fc in ob.animation_data.action.fcurves:
        for key in fc.keyframe_points:
            key.interpolation = "LINEAR"
    cloth = ob.modifiers.new("Heavy velvet cloth", "CLOTH")
    cs = cloth.settings
    cs.quality = 16
    cs.mass = 0.8
    cs.air_damping = 2.0
    cs.bending_model = "ANGULAR"
    cs.tension_stiffness = cs.compression_stiffness = 40
    cs.shear_stiffness = 30
    cs.bending_stiffness = 25.0
    cs.tension_damping = cs.compression_damping = cs.shear_damping = 5
    cs.bending_damping = 0.8
    cs.vertex_group_mass = pin.name
    cs.pin_stiffness = 1.0
    cloth.collision_settings.use_collision = False
    cloth.collision_settings.use_self_collision = False
    cloth.point_cache.frame_start = 1 - PREROLL
    cloth.point_cache.frame_end = frames
    # Gentle house air: the hanging folds sway as the drop travels.
    bpy.ops.object.effector_add(type="TURBULENCE", location=(0.3, CURTAIN_Y - 0.6, 1.0))
    air = bpy.context.object
    air.name = "Stage air draught"
    air.field.strength = 0.6
    air.field.size = 0.9
    air.field.flow = 0.0
    air.field.seed = 7 + seed
    scene = bpy.context.scene
    coords = {}
    for f in range(1 - PREROLL, frames + 1):
        scene.frame_set(f)
        if f >= 1:
            dg = bpy.context.evaluated_depsgraph_get()
            ev = ob.evaluated_get(dg)
            mw = ev.matrix_world.copy()
            tmp = ev.to_mesh()
            coords[f] = [tuple(mw @ v.co) for v in tmp.vertices]
            ev.to_mesh_clear()
    scene.frame_set(1)
    ob.modifiers.remove(cloth)
    ob.animation_data_clear()
    bpy.data.objects.remove(air, do_unlink=True)
    ob.location = (0, 0, 0)
    for v, c in zip(me.vertices, coords[1]):
        v.co = c
    ob.shape_key_add(name="Frame 1", from_mix=False)
    for f in range(2, frames + 1):
        key = ob.shape_key_add(name=f"Frame {f}", from_mix=False)
        for v, c in zip(key.data, coords[f]):
            v.co = c
        for frame, value in ((1, 0.0), (f - 1, 0.0), (f, 1.0), (f + 1, 0.0)):
            if frame >= 1:
                key.value = value
                key.keyframe_insert("value", frame=frame)
    for fc in me.shape_keys.animation_data.action.fcurves:
        for key in fc.keyframe_points:
            key.interpolation = "CONSTANT"
    solid = ob.modifiers.new("Velvet thickness", "SOLIDIFY")
    solid.thickness = 0.009
    solid.offset = 0
    sub = ob.modifiers.new("Soft folds", "SUBSURF")
    sub.levels = sub.render_levels = 1
    return ob, coords, dict(nx=nx, ny=ny, opaque_bottom_row=ny - fringe_rows)


def stage_vessel(root, kind, w, h, glaze, m):
    """Glazed ceramic props whose silhouettes follow the abstract shape class."""
    if kind == "square":
        b.box(
            "Lidded ceramic canister",
            (0, 0, h * 0.43),
            (w * 0.92, w * 0.80, h * 0.86),
            glaze,
            root,
            bevel=w * 0.07,
        )
        b.box(
            "Canister lid",
            (0, 0, h * 0.905),
            (w * 0.97, w * 0.85, h * 0.09),
            glaze,
            root,
            bevel=w * 0.035,
        )
        b.sphere("Lid knob", (0, 0, h * 0.975), w * 0.075, m["walnut"], root)
        return
    profiles = {
        "circle": [
            (0, 0.2),
            (0.03, 0.27),
            (0.14, 0.40),
            (0.32, 0.49),
            (0.5, 0.5),
            (0.68, 0.48),
            (0.84, 0.38),
            (0.93, 0.21),
            (0.965, 0.17),
            (1.0, 0.19),
            (1.0, 0.15),
            (0.9, 0.13),
        ],
        "triangle": [
            (0, 0.46),
            (0.02, 0.5),
            (0.06, 0.49),
            (0.3, 0.37),
            (0.55, 0.24),
            (0.78, 0.12),
            (0.88, 0.075),
            (0.96, 0.075),
            (1.0, 0.11),
            (1.0, 0.07),
            (0.9, 0.05),
        ],
        "diamond": [
            (0, 0.14),
            (0.05, 0.16),
            (0.09, 0.2),
            (0.3, 0.37),
            (0.5, 0.5),
            (0.7, 0.37),
            (0.88, 0.17),
            (0.94, 0.12),
            (1.0, 0.16),
            (1.0, 0.12),
            (0.9, 0.09),
        ],
    }[kind]
    b.lathe("Glazed ceramic vase", [(z * h, r * w) for z, r in profiles], glaze, root, n=72)


def theatre_scene(P, m, api):
    frames = P["frames"]
    objects = P["occluder_objects"]
    location, target = _camera()
    size_px = sum(max(o["bbox"][2], o["bbox"][3]) for o in objects) / len(objects)
    w = h = size_px * S
    target.z = h / 2
    dist = (target - location).length
    lens = SENSOR * dist / (RES * S)

    planks = b.pbr("Planks012", (112, 84, 58), 0.55)
    b.box("Stage deck", (0, (LIP_Y + 8.0) / 2, -0.6), (12.0, 8.0 - LIP_Y, 1.2), planks, bevel=0)
    deck_front = LIP_Y
    black = b.mat("Stage black paint", (18, 17, 17), 0.8)
    walnut = m["walnut"]
    b.cyl("Stage lip nosing", (0, deck_front + 0.02, -0.03), 0.045, 12.0, walnut, axis="X")
    b.box("Curtain slot upstage wall", (0, deck_front - 0.01, -1.8), (6, 0.04, 3.4), black, bevel=0)
    rail_mid = (RAIL_Y0 + RAIL_Y1) / 2
    plaster = st.a.surface("Proscenium painted plaster", (74, 22, 24), 0.62, 50, 0.04)
    upholstery = st.a.surface("Orchestra rail upholstery", (60, 13, 18), 0.95, 160, 0.05)
    b.box(
        "Orchestra rail",
        (0, rail_mid, RAIL_TOP - 1.5),
        (6.0, RAIL_Y0 - RAIL_Y1, 3.0),
        upholstery,
        bevel=0.01,
    )
    b.box("Curtain slot floor", (0, (LIP_Y + RAIL_Y0) / 2, -3.4), (6, 0.6, 0.1), black, bevel=0)
    brass = m["brass"]
    b.cyl("Padded rail cap", (0, rail_mid, RAIL_TOP), 0.07, 6.0, upholstery, axis="X").scale = (
        1,
        2.2,
        1,
    )
    b.cyl("Brass hand rail", (0, RAIL_Y1 + 0.02, RAIL_TOP - 0.10), 0.018, 6.0, brass, axis="X")
    trim = gold_material("Rail gilded moulding")
    for side in (-1, 1):
        for k in range(3):
            x = side * (0.35 + k * 0.62)
            for dx, dz, sx, sz in (
                (0, 0.27, 0.5, 0.02),
                (0, -0.27, 0.5, 0.02),
                (-0.24, 0, 0.02, 0.56),
                (0.24, 0, 0.02, 0.56),
            ):
                b.box(
                    "Rail panel gilded moulding",
                    (x + dx, RAIL_Y1 - 0.006, -0.52 + dz),
                    (sx, 0.012, sz),
                    trim,
                    bevel=0.004,
                )
    gold = gold_material("Proscenium gilding")
    steel = m["steel"]
    for side in (-1, 1):
        cx = side * (PROS_X + 0.35)
        b.box("Proscenium pilaster", (cx, -2.85, 0.5), (0.7, 0.9, 8.0), plaster, bevel=0.02)
        b.box(
            "Pilaster gilded fillet",
            (side * (PROS_X + 0.012), -3.29, 0.5),
            (0.03, 0.03, 8.0),
            gold,
            bevel=0.005,
        )
        # Steel U-channel guide track that carries the batten ends.
        for dy in (-0.06, 0.06):
            b.box(
                "Curtain guide track flange",
                (side * (PROS_X - 0.03), CURTAIN_Y + dy, 0.5),
                (0.06, 0.012, 8.0),
                steel,
                bevel=0.003,
            )
        b.box(
            "Curtain guide track web",
            (side * (PROS_X - 0.004), CURTAIN_Y, 0.5),
            (0.008, 0.13, 8.0),
            steel,
            bevel=0,
        )
    b.box("Proscenium header", (0, -2.85, 3.3), (4.2, 0.9, 1.0), plaster, bevel=0.02)
    # Upstage: black masking legs and a softly lit painted sky cloth.
    velvet_black = b.mat("Black masking velvet", (14, 13, 14), 0.95)
    for side in (-1, 1):
        for depth in (0.9, 2.6):
            b.box("Masking leg", (side * 2.2, depth, 2.0), (1.1, 0.05, 4.0), velvet_black, bevel=0)
    b.box("Masking border", (0, 1.5, 3.1), (6.0, 0.05, 0.8), velvet_black, bevel=0)
    sky = st.a.surface("Painted sky cloth", (52, 70, 104), 0.9, 6, 0.02)
    b.box("Sky cloth", (0, 4.2, 2.0), (8.0, 0.05, 4.4), sky, bevel=0)

    vessels = []
    for i, o in enumerate(objects):
        root = b.root(f"Stationary stage prop {i}")
        glaze = st.tint("Stage prop glaze", o["rgb"], 0.24)
        stage_vessel(root, o["shape"], w, h, glaze, m)
        x = (o["center"][0] - RES / 2) * S
        root.location = (x, 0, 0)
        px = project((x, 0, h / 2), location, target, lens)
        vessels.append(
            dict(
                shape=o["shape"],
                identity=o["identity"],
                rgb=o["rgb"],
                source_center=o["center"],
                world_center=[x, 0.0, h / 2],
                width=w,
                height=h,
                projected_center=[round(px[0], 2), round(px[1], 2)],
            )
        )

    assembly_top = BATTEN_R + 0.008 + 0.07
    top_z0 = _plane_z_for_py(TOP_MARGIN_PX, CURTAIN_Y, location, target, lens) - assembly_top
    prop_top_py = project((0, 0, h), location, target, lens)[1]
    hem_z = _plane_z_for_py(prop_top_py - HEM_MARGIN_PX, CURTAIN_Y, location, target, lens)
    height = top_z0 - hem_z
    cap = Vector((0, rail_mid, RAIL_TOP + 0.05))
    hide_z = cap.z - (location.z - cap.z) * (CURTAIN_Y - cap.y) / (cap.y - location.y)
    hide_frame = P["mask_last_visible_frame"] + 2  # first native frame with no mask (1-based)

    def travel(t):
        if t <= EASE_FRAMES:
            return t / 2 - EASE_FRAMES / (2 * math.pi) * math.sin(math.pi * t / EASE_FRAMES)
        return EASE_FRAMES / 2 + (t - EASE_FRAMES)

    speed = (top_z0 + assembly_top - (hide_z - 0.04)) / travel(hide_frame - 1)
    top_track = {f: top_z0 - speed * travel(f - 1) for f in range(1, frames + 3)}
    curtain, coords, grid = build_curtain(
        frames, top_track, CURTAIN_W, height, seed=int(P["sample"])
    )

    batten = b.root("Descending batten")
    b.cyl("Black steel batten", (0, 0, 0), BATTEN_R, 2 * PROS_X - 0.02, black, batten, axis="X")
    for side in (-1, 1):
        b.box(
            "Batten track carriage",
            (side * (PROS_X - 0.05), 0, 0),
            (0.07, 0.09, 0.14),
            steel,
            batten,
            bevel=0.01,
        )
        b.cyl(
            "Carriage roller", (side * (PROS_X - 0.05), 0, 0.04), 0.03, 0.1, black, batten, axis="Y"
        )
    for k in range(9):
        x = -CURTAIN_W / 2 + 0.06 + k * (CURTAIN_W - 0.12) / 8
        ring = b.torus("Curtain tie ring", (x, 0, -0.005), BATTEN_R + 0.012, 0.006, brass, batten)
        ring.rotation_euler = (0, math.pi / 2, 0)
    for f in range(1, frames + 1):
        batten.location = (0, CURTAIN_Y, top_track[f] + BATTEN_R + 0.008)
        batten.keyframe_insert("location", frame=f)

    def spot(name, loc, aim, energy, size_deg, blend, color):
        data = bpy.data.lights.new(name, "SPOT")
        data.energy, data.spot_size, data.spot_blend = energy, math.radians(size_deg), blend
        data.color, data.shadow_soft_size = color, 0.15
        ob = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(ob)
        ob.location = loc
        ob.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return ob

    warm = (1.0, 0.9, 0.78)
    house = [
        spot("Front-of-house key", (1.6, -9.5, 7.5), (0, 0, 0.3), 9000, 32, 0.45, warm),
        spot(
            "Front-of-house fill",
            (-2.4, -9.0, 6.0),
            (0, -1.2, 0.8),
            5000,
            38,
            0.6,
            (1.0, 0.93, 0.85),
        ),
        spot(
            "Curtain rake from stage right",
            (4.2, -3.6, 3.2),
            (-0.4, CURTAIN_Y, 0.8),
            2600,
            55,
            0.5,
            warm,
        ),
        spot(
            "Curtain rake from stage left",
            (-4.2, -3.4, 2.4),
            (0.4, CURTAIN_Y, 0.2),
            1400,
            55,
            0.5,
            warm,
        ),
    ]
    stage_lights = [
        spot("First electric key", (1.4, -2.25, 5.0), (0, 0.3, 0.2), 1900, 60, 0.5, warm),
        spot(
            "First electric fill",
            (-1.8, -2.25, 4.4),
            (0, 0.3, 0.3),
            1300,
            65,
            0.6,
            (1.0, 0.93, 0.85),
        ),
        spot("Sky cloth wash", (0, 1.2, 4.5), (0, 4.2, 1.0), 2600, 80, 0.8, (0.62, 0.75, 1.0)),
        spot("Prop top light", (0, -0.6, 4.2), (0, 0, 0), 1200, 45, 0.7, (1.0, 0.95, 0.88)),
    ]
    assert all(light.location.y > CURTAIN_Y + 0.3 for light in stage_lights)

    def top(ob):
        while ob.parent:
            ob = ob.parent
        return ob

    stage_names = (
        "Stage deck",
        "Masking leg",
        "Masking border",
        "Sky cloth",
        "Stationary stage prop",
    )
    stage_set = bpy.data.collections.new("Stage set light receivers")
    house_set = bpy.data.collections.new("Front-of-house light receivers")
    for ob in bpy.data.objects:
        if ob.type in ("MESH", "CURVE"):
            is_stage = top(ob).name.startswith(stage_names)
            (stage_set if is_stage else house_set).objects.link(ob)
    for light in house:
        light.light_linking.receiver_collection = house_set
    for light in stage_lights:
        light.light_linking.receiver_collection = stage_set

    def on_curtain(z):
        return z + (location.z - z) * (-CURTAIN_Y) / (-location.y)

    sight_top, sight_base = on_curtain(h * 1.07), on_curtain(0.0)
    row = grid["nx"] + 1
    frames_audit = []
    for f in range(1, frames + 1):
        c = coords[f]
        zs = [q[2] for q in c]
        heading = min(q[2] for q in c[:row])
        opaque_bottom = max(
            q[2] for q in c[grid["opaque_bottom_row"] * row : (grid["opaque_bottom_row"] + 1) * row]
        )
        frames_audit.append(
            dict(
                frame=f,
                batten_z=round(top_track[f] + BATTEN_R + 0.008, 4),
                assembly_top_z=round(top_track[f] + assembly_top, 4),
                assembly_top_py=round(
                    project((0, CURTAIN_Y, top_track[f] + assembly_top), location, target, lens)[1],
                    1,
                ),
                curtain_top_z=round(max(zs), 4),
                hem_z=round(min(zs), 4),
                hem_py=round(project((0, CURTAIN_Y, min(zs)), location, target, lens)[1], 1),
                objects_hidden=heading >= sight_top and opaque_bottom <= sight_base,
            )
        )
    return (
        (-2, -3, 2, 1, 1),
        dict(
            camera_spec=dict(
                location=list(location), target=list(target), projection="PERSP", lens=lens
            ),
            stage_lighting=True,
            frame_cache="all",
            theatre_curtain=True,
            opaque=True,
            units_per_px=S,
            vessels=vessels,
            curtain=dict(
                width_m=CURTAIN_W,
                height_m=round(height, 4),
                pleat_m=PLEAT,
                plane_y=CURTAIN_Y,
                cloth=(
                    "Blender cloth sim, top row pinned to the batten, "
                    "24-frame settle pre-roll, gentle turbulence"
                ),
                hide_z=round(hide_z, 4),
                hide_frame=hide_frame,
                ease_frames=EASE_FRAMES,
                speed_m_per_frame=round(speed, 5),
                prop_sightlines_on_curtain_z=[round(sight_base, 4), round(sight_top, 4)],
                prop_top_py=round(prop_top_py, 1),
            ),
            curtain_track=frames_audit,
            source_mask_path=P["shield"]["path"],
            source_mask_track=P["mask_track"],
            rendered_prompt=(
                "On the stage of a small theatre, ceramic props stand in a row. A heavy red "
                "velvet curtain on a steel batten lowers slowly in front of them, hiding them "
                "as it passes, and sinks into the slot at the front of the stage until it is "
                "gone. The props stay where they are, unchanged."
            ),
            fidelity_note=(
                "Object count, left-to-right order, source x-centres, shape class and colour "
                "are re-derived from the abstract first frame; identical shape+colour gives "
                "identical vessels. The rigid mask becomes a cloth-simulated drop pinned to a "
                "batten; it starts fully visible above the props, passes in front of them, and "
                "is fully hidden in the front-of-stage slot from the native mask's first empty "
                "frame. The native 6-frame hold is replaced by a 7-frame ease-in so the descent "
                "is continuous."
            ),
        ),
        "theater_01_2k.hdr",
        0.6,
    )


BUILDERS = {"theatre_curtain": theatre_scene}
