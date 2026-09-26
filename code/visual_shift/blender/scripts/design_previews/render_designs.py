
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

TITLES = {
    "A1": "Toy rally course",
    "A2": "Model railway maintenance run",
    "A3": "Handcrafted marble puzzle",
    "A4": "Warehouse delivery robot",
    "A5": "Tomato sorting line",
    "A6": "Miniature harbor tugboat",
    "A7": "Ladybird garden walkway",
    "A8": "Laboratory bead transport",
    "A9": "Magnetic chess sculpture",
    "A10": "Rooftop inspection drone",
    "B1": "Traditional domino evening",
    "B2": "LEGO tower cascade",
    "B3": "Library book cascade",
    "B4": "Phone durability experiment",
    "B5": "Chocolatier's chain reaction",
    "B6": "Breakfast-box tumble",
    "B7": "Gallery frame cascade",
    "B8": "Classroom eraser experiment",
    "B9": "Perfume-display accident",
    "B10": "Chess-rook chain",
}
MATS: dict = {}
ANIM = []
ASSETS = Path()
RED = (195, 32, 34)
BLUE = (40, 105, 170)
CREAM = (225, 214, 185)
DARK = (23, 28, 33)


def rgba(c):
    return tuple(v / 3294.6 if v <= 10.31475 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in c) + (
        1,
    )


def mat(name, color, rough=0.48, metal=0, transmission=0, noise=0, emission=0):
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes
    bs = n.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = rgba(color)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Transmission Weight"].default_value = transmission
    if emission:
        bs.inputs["Emission Color"].default_value = rgba(color)
        bs.inputs["Emission Strength"].default_value = emission
    if noise:
        tex = n.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 85
        tex.inputs["Detail"].default_value = 2
        bump = n.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = noise
        bump.inputs["Distance"].default_value = 0.018
        m.node_tree.links.new(tex.outputs["Fac"], bump.inputs["Height"])
        m.node_tree.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    MATS[name] = m
    return m


def pbr(key, fallback, scale=1):
    name = f"pbr_{key}_{scale}"
    m = mat(name, fallback, 0.65)
    base = ASSETS / "pbr" / key
    files = sorted(p for p in base.glob("*Color*") if not p.name.startswith("."))
    if not files:
        return m
    n, links = m.node_tree.nodes, m.node_tree.links
    tc = n.new("ShaderNodeTexCoord")
    mp = n.new("ShaderNodeVectorMath")
    mp.operation = "SCALE"
    mp.inputs[3].default_value = scale
    links.new(tc.outputs["Object"], mp.inputs[0])
    bs = n.get("Principled BSDF")
    for pattern, socket, kind in [
        ("*Color*", "Base Color", "color"),
        ("*Roughness*", "Roughness", "data"),
        ("*NormalGL*", "Normal", "normal"),
    ]:
        fs = sorted(p for p in base.glob(pattern) if not p.name.startswith("."))
        if not fs:
            continue
        tex = n.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(fs[0]), check_existing=True)
        tex.projection = "BOX"
        tex.projection_blend = 0.12
        if kind != "color":
            tex.image.colorspace_settings.name = "Non-Color"
        links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        if kind == "normal":
            nm = n.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 0.35
            links.new(tex.outputs["Color"], nm.inputs["Color"])
            links.new(nm.outputs["Normal"], bs.inputs[socket])
        else:
            links.new(tex.outputs["Color"], bs.inputs[socket])
    return m


def root(name, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.parent = parent
    return o


def finish(o, name, material, parent=None):
    o.name = name
    if material:
        o.data.materials.append(material)
    o.parent = parent
    return o


def box(name, loc, size, material, parent=None, bevel=0.025):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    o.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        b = o.modifiers.new("Manufactured edges", "BEVEL")
        b.width = min(bevel, min(size) * 0.2)
        b.segments = 3
        o.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
    return finish(o, name, material, parent)


def sphere(name, loc, radius, material, parent=None, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=radius, location=loc)
    o = bpy.context.object
    o.scale = scale
    for p in o.data.polygons:
        p.use_smooth = True
    return finish(o, name, material, parent)


def cyl(name, loc, radius, depth, material, parent=None, axis="Z", vertices=32):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc)
    o = bpy.context.object
    if axis == "Y":
        o.rotation_euler.x = math.pi / 2
    elif axis == "X":
        o.rotation_euler.y = math.pi / 2
    for p in o.data.polygons:
        p.use_smooth = len(p.vertices) == 4
    b = o.modifiers.new("Edge radius", "BEVEL")
    b.width = min(0.015, radius * 0.1, depth * 0.15)
    b.segments = 2
    return finish(o, name, material, parent)


def torus(name, loc, major, minor, material, parent=None, axis="Z"):
    bpy.ops.mesh.primitive_torus_add(
        major_segments=32, minor_segments=8, location=loc, major_radius=major, minor_radius=minor
    )
    o = bpy.context.object
    if axis == "Y":
        o.rotation_euler.x = math.pi / 2
    for p in o.data.polygons:
        p.use_smooth = True
    return finish(o, name, material, parent)


def mesh(name, verts, faces, material, parent=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    return finish(o, name, material, parent)


def tube(name, coords, radius, material, parent=None):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.resolution_u = 1
    cu.bevel_depth = radius
    cu.bevel_resolution = 3
    s = cu.splines.new("POLY")
    s.points.add(len(coords) - 1)
    for p, v in zip(s.points, coords):
        p.co = (*v, 1)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    return finish(ob, name, material, parent)


def text(name, body, loc, size, material, parent=None, plane="XY", align="CENTER"):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = str(body)
    cu.size = size
    cu.align_x = align
    cu.align_y = "CENTER"
    cu.extrude = 0.001
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    ob.location = loc
    if plane == "XZ":
        ob.rotation_euler.x = math.pi / 2
    return finish(ob, name, material, parent)


def lathe(name, profile, material, parent=None, center=(0, 0, 0), n=48):
    verts = [
        (
            center[0] + r * math.cos(2 * math.pi * j / n),
            center[1] + r * math.sin(2 * math.pi * j / n),
            center[2] + z,
        )
        for z, r in profile
        for j in range(n)
    ]
    faces = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(len(profile) - 1)
        for j in range(n)
    ]
    faces.extend(
        [tuple(reversed(range(n))), tuple(range((len(profile) - 1) * n, len(profile) * n))]
    )
    ob = mesh(name, verts, faces, material, parent)
    for p in ob.data.polygons:
        p.use_smooth = len(p.vertices) == 4
    return ob


def common_mats():
    return {
        "red": mat("Enamel red", RED, 0.28),
        "blue": mat("Blue enamel", BLUE, 0.32),
        "black": mat("Rubber", DARK, 0.7, noise=0.15),
        "white": mat("Warm white", (235, 233, 220), 0.45),
        "steel": mat("Satin steel", (155, 170, 178), 0.32, 0.75),
        "brass": mat("Brass", (166, 123, 55), 0.32, 0.65),
        "glass": mat("Smoked glazing", (35, 55, 65), 0.17, 0.3),
        "wood": pbr("Wood062", (113, 72, 34), 0.6),
        "pale": mat("Pale polymer", (196, 201, 197), 0.6),
        "green": mat("Leaf green", (53, 107, 25), 0.55, noise=0.3),
    }


def camera(loc, target, lens=48):
    bpy.ops.object.camera_add(location=loc)
    c = bpy.context.object
    c.rotation_euler = (Vector(target) - c.location).to_track_quat("-Z", "Y").to_euler()
    c.data.lens = lens
    bpy.context.scene.camera = c
    return c


def area(name, loc, energy, size, target=(0, 0, 0), color=(1, 1, 1)):
    dat = bpy.data.lights.new(name, "AREA")
    dat.energy, dat.shape, dat.size, dat.color = energy, "DISK", size, color
    ob = bpy.data.objects.new(name, dat)
    bpy.context.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


def studio(hdri="art_studio_2k.hdr", power=1):
    world = bpy.data.worlds.new("Environment")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.35, 0.4, 0.45, 1)
    bg.inputs["Strength"].default_value = 0.4 * power
    file = ASSETS / "hdri" / hdri
    if file.exists():
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(file), check_existing=True)
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    area("Large window", (-3, -4, 8), 1200 * power, 6)
    area("Soft fill", (4, 2, 6), 800 * power, 5)


def offset_path(path, distance, z):
    a = np.asarray(path)
    d = np.gradient(a[:, :2], axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return [(p[0] - v[1] * distance, p[1] + v[0] * distance, z) for p, v in zip(a, d)]


def ribbon(name, path, width, z, material):
    left, right = offset_path(path, width / 2, z), offset_path(path, -width / 2, z)
    verts = [v for pair in zip(left, right) for v in pair]
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(path) - 1)]
    return mesh(name, verts, faces, material)


def sign(label, loc, m, size=0.2, width=1.6):
    box("Sign backing", (loc[0], loc[1], loc[2]), (width, 0.55, 0.045), m["black"])
    text("Sign lettering", label, (loc[0], loc[1], loc[2] + 0.025), size, m["white"])


def wheel(parent, x, y, r, m):
    spin = root("Wheel axle", (x, y, r), parent)
    cyl("Tread", (0, 0, 0), r, 0.12, m["black"], spin, "Y")
    for s in (-1, 1):
        cyl("Wheel rim", (0, s * 0.065, 0), r * 0.58, 0.012, m["steel"], spin, "Y")
        for ang in np.linspace(0, 2 * math.pi, 6, endpoint=False):
            tube(
                "Rim spoke",
                [(0, s * 0.073, 0), (r * 0.5 * math.cos(ang), s * 0.073, r * 0.5 * math.sin(ang))],
                0.012,
                m["steel"],
                spin,
            )
    ANIM.append((spin, "wheel", r))


def car(parent, m, train=False):
    if train:
        box("Locomotive chassis", (0, 0, 0.16), (1.0, 0.52, 0.15), m["black"], parent)
        box("Engine housing", (0.23, 0, 0.4), (0.5, 0.48, 0.38), m["red"], parent, 0.06)
        box("Cab", (-0.22, 0, 0.55), (0.37, 0.47, 0.65), m["red"], parent)
        for y in (-0.239, 0.239):
            box("Cab glazing", (-0.22, y, 0.63), (0.27, 0.014, 0.24), m["glass"], parent)
        box("Cab roof", (-0.22, 0, 0.91), (0.46, 0.57, 0.06), m["black"], parent)
        for x in (-0.36, 0.36):
            wheel(parent, x, -0.27, 0.15, m)
            wheel(parent, x, 0.27, 0.15, m)
        cyl("Exhaust", (0.3, 0.12, 0.68), 0.06, 0.22, m["black"], parent)
        for x in (-0.61, 0.61):
            box("Coupler", (x, 0, 0.15), (0.18, 0.08, 0.07), m["steel"], parent)
    else:
        box("Car chassis", (0, 0, 0.18), (1.05, 0.47, 0.14), m["black"], parent, 0.05)
        box("Painted body", (0, 0, 0.3), (1.05, 0.46, 0.24), m["red"], parent, 0.08)
        box("Cabin glazing", (-0.04, 0, 0.49), (0.48, 0.38, 0.27), m["glass"], parent, 0.06)
        box("Roof", (-0.06, 0, 0.635), (0.37, 0.4, 0.035), m["red"], parent)
        for y in (-0.20, 0.20):
            box("B pillar", (-0.08, y, 0.5), (0.025, 0.02, 0.25), m["red"], parent)
        for x in (-0.34, 0.34):
            wheel(parent, x, -0.26, 0.145, m)
            wheel(parent, x, 0.26, 0.145, m)
        for y in (-0.15, 0.15):
            box("Headlamp", (0.535, y, 0.33), (0.024, 0.11, 0.065), m["white"], parent)
            box(
                "Tail lamp",
                (-0.535, y, 0.33),
                (0.024, 0.11, 0.065),
                mat("Tail red", (255, 60, 20), emission=0.3),
                parent,
            )
        box("Front grille", (0.54, 0, 0.23), (0.025, 0.23, 0.055), m["black"], parent)
        for y in (-0.09, 0.09):
            box("Rally stripe", (0.3, y, 0.427), (0.3, 0.045, 0.008), m["white"], parent, 0)


def knight(parent, m, scale=1):
    lathe(
        "Knight pedestal",
        [(0, 0.25), (0.07, 0.26), (0.13, 0.21), (0.2, 0.15), (0.31, 0.14), (0.38, 0.19)],
        m["red"],
        parent,
    )
    profile = [
        (-0.16, 0.35),
        (0.12, 0.35),
        (0.17, 0.52),
        (0.32, 0.65),
        (0.32, 0.78),
        (0.15, 0.84),
        (0.03, 1.04),
        (-0.08, 1.05),
        (-0.17, 0.88),
        (-0.21, 0.56),
    ]
    verts = [(x, y, z) for y in (-0.13, 0.13) for x, z in profile]
    n = len(profile)
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))] + [
        (i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)
    ]
    ob = mesh("Carved horse head", verts, faces, m["red"], parent)
    bevel = ob.modifiers.new("Carved soft edges", "BEVEL")
    bevel.width, bevel.segments = 0.035, 3
    for y in (-0.145, 0.145):
        sphere("Knight eye", (0.12, y, 0.83), 0.025, m["black"], parent)
    for z in np.linspace(0.55, 0.86, 6):
        tube(
            "Mane carving",
            [(-0.21, -0.132, z), (-0.13, -0.14, z + 0.04)],
            0.013,
            m["black"],
            parent,
        )


def route_scene(design, data):
    m = common_mats()
    source = np.asarray(data["xy_px"])
    _, fit_indices = np.unique(np.round(source[:, 0], 1), return_index=True)
    fit = np.polynomial.Polynomial.fit(source[fit_indices, 0], source[fit_indices, 1], 6)
    fit_error = np.abs(fit(source[:, 0]) - source[:, 1])
    if float(fit_error.max()) > 1.5:
        raise ValueError(f"Route smoothing exceeds 1.5 source pixels: {fit_error.max()}")
    xy = source.copy()
    xy[:, 0] = (source[:, 0] - (source[:, 0].min() + source[:, 0].max()) / 2) * 0.045
    xy[:, 1] = -(fit(source[:, 0]) - (source[:, 1].min() + source[:, 1].max()) / 2) * 0.045
    xs = np.linspace(source[:, 0].min(), source[:, 0].max(), 120)
    path = np.column_stack(
        (
            (xs - (source[:, 0].min() + source[:, 0].max()) / 2) * 0.045,
            -(fit(xs) - (source[:, 1].min() + source[:, 1].max()) / 2) * 0.045,
        )
    )
    # The extracted path has a final hold; one smooth centreline drives every design.
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    heading = -np.arctan(fit.deriv()(source[:, 0]))
    surface = pbr("Concrete048", (160, 161, 154), 0.65)
    if design in ("A2", "A3", "A9"):
        surface = m["wood"]
    if design == "A7":
        surface = pbr("Ground033", (76, 49, 23), 1.2)
    if design in ("A5", "A8"):
        surface = mat("Clean pale bench", (193, 210, 209), 0.45)
    if design == "A6":
        surface = pbr("Concrete033", (168, 167, 154), 0.8)
    box("Scene surface", (0, 0, -0.22), (12, 8, 0.44), surface, bevel=0.1)
    mover = root("Tracked subject")
    height = 0.03
    if design == "A1":
        ribbon("Asphalt roadway", path, 1.25, 0.025, pbr("Asphalt033", (64, 67, 69), 1.5))
        for side in (-1, 1):
            tube("Road edge", offset_path(path, side * 0.62, 0.04), 0.045, m["pale"])
        car(mover, m)
        for x in (-4.7, 4.7):
            for y in (-2.4, 2.4):
                torus("Spare tire barrier", (x, y, 0.14), 0.26, 0.085, m["black"])
        sign("RALLY / TEST LOOP", (0, -2.9, 0.035), m, 0.22, 3.2)
    elif design == "A2":
        ribbon("Ballast bed", path, 1.1, 0.03, pbr("Gravel022", (135, 128, 115), 2))
        for side in (-1, 1):
            tube("Steel rail", offset_path(path, side * 0.27, 0.17), 0.033, m["steel"])
        car(mover, m, True)
        height = 0.05
        box("Station platform", (0, 2.55, 0.12), (6.5, 0.8, 0.24), m["pale"])
        sign("MAINTENANCE SIDING", (-0.5, 2.5, 0.255), m, 0.2, 3.0)
        box("Rail shed", (4.6, 2.2, 0.65), (1.0, 1.1, 1.3), m["blue"])
        box("Shed roof", (4.6, 2.2, 1.35), (1.2, 1.3, 0.12), m["black"])
    elif design == "A3":
        ribbon("Channel floor", path, 0.85, 0.04, pbr("Wood048", (159, 117, 70), 0.8))
        for side in (-1, 1):
            tube("Carved channel wall", offset_path(path, side * 0.42, 0.17), 0.13, m["wood"])
        ball = sphere(
            "Red glass marble",
            (0, 0, 0.31),
            0.3,
            mat("Red glass", (190, 35, 28), 0.13, transmission=0.5),
            mover,
        )
        torus("Marble swirl", (0, 0, 0), 0.22, 0.035, m["white"], ball, "Y")
        ANIM.append((ball, "sphere", 0.3))
        for x in (-5.4, 5.4):
            box("Board frame", (x, 0, 0.14), (0.2, 6.6, 0.3), m["wood"])
        for y in (-3.2, 3.2):
            box("Board frame", (0, y, 0.14), (10.8, 0.2, 0.3), m["wood"])
        sign("HANDCRAFTED / MARBLE RUN", (0, -2.5, 0.035), m, 0.19, 3.8)
    elif design == "A4":
        ribbon("Robot lane", path, 1.3, 0.025, mat("Robot lane paint", (195, 198, 181), 0.7))
        box("Robot chassis", (0, 0, 0.2), (0.86, 0.66, 0.28), m["red"], mover, 0.07)
        box("Carrier deck", (0, 0, 0.37), (0.8, 0.62, 0.06), m["black"], mover)
        cardboard = mat("Parcel kraft", (157, 110, 61), 0.85, noise=0.25)
        box("Secured parcel", (-0.05, 0, 0.61), (0.48, 0.46, 0.42), cardboard, mover)
        box("Packing tape", (-0.05, 0, 0.826), (0.5, 0.055, 0.008), m["pale"], mover)
        for x in np.linspace(-0.2, 0.1, 9):
            box("Barcode", (x, -0.234, 0.62), (0.012, 0.008, 0.15), m["black"], mover, 0)
        cyl("Lidar", (0.29, 0, 0.43), 0.09, 0.07, m["black"], mover)
        for x in (-0.28, 0.28):
            wheel(mover, x, -0.32, 0.14, m)
            wheel(mover, x, 0.32, 0.14, m)
        for x in (-3.6, 0, 3.6):
            for z in (0.15, 0.85, 1.55):
                box("Rack shelf", (x, 2.75, z), (2.5, 0.75, 0.07), m["steel"])
            for xx in (x - 1.2, x + 1.2):
                box("Rack upright", (xx, 2.75, 0.8), (0.08, 0.08, 1.75), m["blue"])
            box("Stock carton", (x, 2.75, 1.15), (0.8, 0.55, 0.5), cardboard)
    elif design == "A5":
        height = 0.47
        ribbon("Conveyor backbone", path, 0.9, 0.25, m["steel"])
        for side in (-1, 1):
            tube("Conveyor side rail", offset_path(path, side * 0.51, 0.62), 0.035, m["steel"])
        for k in range(0, len(path), 2):
            p = path[k]
            yaw = math.atan2(*(np.gradient(path, axis=0)[k][::-1]))
            axle = root("Roller frame", (p[0], p[1], 0.41))
            axle.rotation_euler.z = yaw
            roller = cyl("Food grade roller", (0, 0, 0), 0.075, 0.9, m["blue"], axle, "Y")
            ANIM.append((roller, "roller", 0.075))
        tomato = sphere(
            "Cherry tomato",
            (0, 0, 0.3),
            0.3,
            mat("Tomato skin", (215, 33, 16), 0.28, noise=0.06),
            mover,
            (1, 0.94, 0.96),
        )
        for ang in np.linspace(0, 2 * math.pi, 5, endpoint=False):
            coords = [
                (0, 0, 0.295),
                (0.16 * math.cos(ang), 0.16 * math.sin(ang), 0.27),
                (0.07 * math.cos(ang + 0.35), 0.07 * math.sin(ang + 0.35), 0.3),
            ]
            mesh("Tomato calyx", coords, [(0, 1, 2)], m["green"], tomato)
        ANIM.append((tomato, "sphere", 0.3))
        for x in (-3, 0, 3):
            box("Conveyor foot", (x, 0.2, 0.1), (0.08, 0.7, 0.2), m["steel"])
        sign("PRODUCE / QUALITY LINE", (0, -2.6, 0.035), m, 0.2, 3.8)
    elif design == "A6":
        water = mat("Calm channel water", (33, 125, 142), 0.18, metal=0.25, noise=0.1)
        ribbon("Water channel", path, 1.5, 0.05, water)
        for side in (-1, 1):
            tube("Canal bank", offset_path(path, side * 0.78, 0.12), 0.12, m["pale"])
        hullverts = [
            (-0.48, -0.23, 0.06),
            (0.28, -0.23, 0.06),
            (0.58, 0, 0.06),
            (0.28, 0.23, 0.06),
            (-0.48, 0.23, 0.06),
        ]
        hullverts += [(x * 0.9, y * 0.75, 0.34) for x, y, z in hullverts]
        mesh(
            "Tugboat hull",
            hullverts,
            [(0, 4, 3, 2, 1), (5, 6, 7, 8, 9)]
            + [(i, (i + 1) % 5, (i + 1) % 5 + 5, i + 5) for i in range(5)],
            m["red"],
            mover,
        )
        box("Wheelhouse", (-0.12, 0, 0.5), (0.4, 0.34, 0.35), m["white"], mover)
        box("Cab roof", (-0.12, 0, 0.7), (0.48, 0.4, 0.055), m["blue"], mover)
        for y in (-0.176, 0.176):
            box("Cab windows", (-0.1, y, 0.57), (0.29, 0.01, 0.13), m["glass"], mover)
            for x in (-0.36, 0.2):
                torus("Hull fender", (x, y * 1.6, 0.22), 0.075, 0.025, m["black"], mover, "Y")
        cyl("Funnel", (-0.37, 0, 0.53), 0.06, 0.25, m["black"], mover)
        for x in (-3.5, 0, 3.5):
            box("Timber jetty", (x, 2.3, 0.13), (1.6, 0.9, 0.18), m["wood"])
            for dx in (-0.6, 0.6):
                cyl("Mooring post", (x + dx, 1.98, 0.25), 0.07, 0.5, m["wood"])
    elif design == "A7":
        height = 0.27
        tube("Supporting stem", [(x, y, 0.18) for x, y in path], 0.12, m["green"])
        for k in range(0, len(path), 4):
            x, y = path[k]
            sphere("Leaf bridge", (x, y, 0.22), 0.45, m["green"], scale=(1, 0.62, 0.08))
            tube(
                "Leaf midrib",
                [(x - 0.35, y, 0.26), (x + 0.35, y, 0.26)],
                0.012,
                mat("Leaf vein", (137, 164, 64)),
            )
        sphere("Ladybird body", (0, 0, 0.17), 0.31, m["black"], mover, (1.15, 0.85, 0.65))
        for y in (-0.12, 0.12):
            sphere("Red wing case", (-0.02, y, 0.23), 0.25, m["red"], mover, (1.1, 0.53, 0.75))
        sphere("Ladybird head", (0.3, 0, 0.19), 0.13, m["black"], mover)
        for x, y in [(-0.16, -0.17), (0.04, -0.16), (-0.16, 0.17), (0.04, 0.16)]:
            sphere("Wing spot", (x, y, 0.378), 0.043, m["black"], mover, (1, 1, 0.16))
        for y in (-0.075, 0.075):
            sphere("Eye", (0.4, y, 0.24), 0.028, m["white"], mover)
            tube("Antenna", [(0.36, y, 0.27), (0.49, y * 1.5, 0.32)], 0.014, m["black"], mover)
        for j, x in enumerate((-0.19, 0, 0.19)):
            for side in (-1, 1):
                leg = root("Articulated leg", (x, side * 0.16, 0.12), mover)
                tube(
                    "Insect leg",
                    [(0, 0, 0), (-0.05, side * 0.16, 0.02), (0.04, side * 0.25, -0.1)],
                    0.02,
                    m["black"],
                    leg,
                )
                ANIM.append((leg, "leg", (j + side) % 2))
        for x, y in [(-4.5, 2), (-2.4, -2.3), (1, 2.6), (4.5, -2.3)]:
            sphere("Garden leaf", (x, y, 0.18), 0.75, m["green"], scale=(1, 0.5, 0.08))
            sphere(
                "Dew", (x, y, 0.25), 0.06, mat("Dew glass", (210, 230, 210), 0.1, transmission=0.8)
            )
    elif design == "A8":
        height = 0.2
        box(
            "Glass chip substrate",
            (0, 0, 0.04),
            (10.3, 4.2, 0.08),
            mat("Glass chip", (177, 208, 211), 0.19, metal=0.1),
        )
        ribbon("Fluid channel", path, 0.7, 0.095, mat("Channel fluid", (174, 211, 216), 0.2))
        for side in (-1, 1):
            tube(
                "Transparent channel wall",
                offset_path(path, side * 0.37, 0.24),
                0.085,
                mat("Optical polymer", (203, 226, 224), 0.18, transmission=0.5),
            )
        sphere(
            "Hydrogel bead",
            (0, 0, 0.2),
            0.21,
            mat("Dyed hydrogel", (220, 48, 60), 0.16, transmission=0.25),
            mover,
        )
        for x in np.linspace(-4.8, 4.8, 17):
            box("Etched tick", (x, -1.7, 0.087), (0.013, 0.14, 0.004), m["steel"], bevel=0)
        for p in (path[0], path[-1]):
            cyl("Inlet port", (p[0], p[1] + 0.8, 0.2), 0.13, 0.32, m["steel"])
            tube(
                "Supply tube",
                [(p[0], p[1] + 0.8, 0.35), (p[0], 2.7, 0.5), (p[0] * 0.8, 3, 0.5)],
                0.07,
                m["blue"],
            )
        sign("MICROFLUIDICS / BEAD TRANSPORT", (0, -2.6, 0.035), m, 0.17, 4.7)
    elif design == "A9":
        box(
            "Inlaid exhibition panel",
            (0, 0, 0.015),
            (10.2, 4.5, 0.03),
            pbr("Wood048", (155, 98, 49), 0.8),
        )
        knight(mover, m)
        for y in (-2.3, 2.3):
            box("Brass table inlay", (0, y, 0.035), (10.3, 0.035, 0.015), m["brass"])
        # A peripheral cutaway exposes a drive belt, without a second task subject.
        box("Mechanism viewing recess", (0, -2.85, 0.01), (3, 0.6, 0.02), m["black"])
        for x in (-1.2, 1.2):
            cyl("Drive pulley", (x, -2.85, 0.055), 0.21, 0.08, m["brass"])
        for y in (-2.69, -3.01):
            box("Drive belt", (0, y, 0.08), (2.4, 0.035, 0.035), m["black"])
        sign("MAGNETIC CHESS / KINETIC STUDY", (0, 2.85, 0.035), m, 0.18, 4.5)
    elif design == "A10":
        height = 1.05
        box("Drone fuselage", (0, 0, 0.06), (0.4, 0.25, 0.16), m["red"], mover, 0.06)
        for x in (-0.35, 0.35):
            for y in (-0.35, 0.35):
                tube("Rotor arm", [(0, 0, 0.03), (x, y, 0.03)], 0.035, m["black"], mover)
                cyl("Rotor motor", (x, y, 0.075), 0.055, 0.1, m["steel"], mover)
                rotor = root("Rotor", (x, y, 0.14), mover)
                box("Propeller", (0, 0, 0), (0.44, 0.045, 0.015), m["black"], rotor, 0.015)
                ANIM.append((rotor, "rotor", 1))
        for y in (-0.18, 0.18):
            tube("Landing skid", [(-0.25, y, -0.12), (0.25, y, -0.12)], 0.02, m["black"], mover)
            tube("Skid strut", [(0, y, -0.12), (0, y, 0.02)], 0.015, m["black"], mover)
        sphere("Gimbal camera", (0.15, 0, -0.12), 0.075, m["black"], mover)
        for x in (-3.6, 0, 3.6):
            box(
                "Solar panel",
                (x, 2.5, 0.2),
                (2.6, 1.0, 0.09),
                mat("Solar cells", (19, 40, 64), 0.28, 0.3),
            )
            for xx in np.linspace(x - 1.2, x + 1.2, 9):
                box("Panel conductor", (xx, 2.5, 0.249), (0.012, 0.94, 0.008), m["steel"], bevel=0)
        box("Roof vent", (-4.6, -2.4, 0.45), (0.75, 0.65, 0.9), m["steel"])
        for z in np.linspace(0.12, 0.8, 8):
            box("Vent louver", (-4.6, -2.735, z), (0.64, 0.03, 0.025), m["black"])
    # Task route markers use measured initial segment centres where available.
    marker_source = data.get("markers_px", [])
    if marker_source:
        centers = [
            (
                (p[0] - (source[:, 0].min() + source[:, 0].max()) / 2) * 0.045,
                -(p[1] - (source[:, 1].min() + source[:, 1].max()) / 2) * 0.045,
            )
            for p in marker_source
        ]
    else:
        centers = path[np.linspace(1, len(path) - 2, 13, dtype=int)]
    if design not in ("A5", "A7"):
        for k, p in enumerate(centers):
            closest = int(np.argmin(np.linalg.norm(path - np.asarray(p), axis=1)))
            dv = np.gradient(path, axis=0)[closest]
            yaw = math.atan2(dv[1], dv[0])
            z = 0.07 if design not in ("A2", "A8") else (0.11 if design == "A2" else 0.1)
            size = (0.14, 0.17, 0.015)
            if design == "A2":
                size = (0.16, 0.9, 0.07)
            ob = box("Route segment", (p[0], p[1], z), size, m["blue"], bevel=0.01)
            ob.rotation_euler.z = yaw
    camera((2.2, -8.8, 11.8), (0, 0, 0.12), 48)
    studio(
        "farmland_overcast_2k.hdr" if design in ("A1", "A6", "A7", "A10") else "art_studio_2k.hdr"
    )
    for f, (p, yaw, distance) in enumerate(zip(xy, heading, distances), 1):
        mover.location = (p[0], p[1], height)
        mover.rotation_euler.z = float(yaw)
        mover.keyframe_insert("location", frame=f)
        mover.keyframe_insert("rotation_euler", frame=f)
        for ob, kind, value in ANIM:
            if kind in ("wheel", "sphere"):
                ob.rotation_euler.y = float(distance / value)
            elif kind == "roller":
                ob.rotation_euler.y = float(f * 0.22)
            elif kind == "leg":
                ob.rotation_euler.z = math.sin(distance * 8 + value * math.pi) * 0.3
            elif kind == "rotor":
                ob.rotation_euler.z = f * 1.9
            ob.keyframe_insert("rotation_euler", frame=f)
    return {
        "world_xy": xy.tolist(),
        "source_xy": source.tolist(),
        "subject": "Tracked subject",
        "motion": "measured centre replay with subpixel route smoothing; articulated parts added",
        "smoothing_max_error_source_px": float(fit_error.max()),
        "framing": "uniform scale and crop; fixed perspective camera",
        "object_count": 1,
    }


def face_label(parent, label, w, d, z, m, size=0.15):
    text("Object identifier", label, (-w / 2, -d / 2 - 0.015, z), size, m["white"], parent, "XZ")


def toppler(kind, index, width, height, m):
    w, h = width, height
    d = 0.5
    p = root(f"Object {index}")
    cx = -w / 2
    ivory = mat("Ivory domino", (223, 216, 194), 0.33)
    colors = [(28, 75, 118), (170, 57, 37), (185, 135, 47), (42, 110, 83), (116, 63, 106)]
    c = mat(f"Object color {index}", colors[(index - 1) % len(colors)], 0.42)
    if kind == "B1":
        box("Domino tile", (cx, 0, h / 2), (w, d, h), ivory, p, 0.055)
        box(
            "Domino centre groove",
            (cx, -d / 2 - 0.004, h / 2),
            (w * 0.85, 0.012, 0.017),
            m["black"],
            p,
            0,
        )
        for row in (-1, 1):
            n = (index + row) % 6 + 1
            spots = [(0, 0), (-0.16, -0.13), (0.16, 0.13), (-0.16, 0.13), (0.16, -0.13), (0, 0.18)]
            for x, z in spots[:n]:
                cyl(
                    "Recessed pip",
                    (cx + x * w, -d / 2 - 0.008, h / 2 + row * h * 0.23 + z),
                    0.035,
                    0.008,
                    m["black"],
                    p,
                    "Y",
                )
    elif kind == "B2":
        for j in range(5):
            hh = h / 5
            blockmat = mat(
                f"Lego plastic {j}",
                [(34, 108, 177), (233, 170, 38), (173, 41, 35), (45, 129, 71), (224, 226, 206)][j],
                0.32,
            )
            box("LEGO brick", (cx, 0, j * hh + hh / 2), (w, 0.5, hh - 0.012), blockmat, p, 0.018)
            for x in (cx - w * 0.23, cx + w * 0.23):
                for y in (-0.125, 0.125):
                    cyl("LEGO stud", (x, y, (j + 1) * hh + 0.019), 0.075, 0.038, blockmat, p)
    elif kind == "B3":
        pages = mat("Book pages", (224, 211, 175), 0.85, noise=0.12)
        box("Book page block", (cx, 0.012, h / 2), (w - 0.055, d - 0.07, h - 0.09), pages, p, 0.01)
        for y in (-d / 2, d / 2):
            box("Cloth book cover", (cx, y, h / 2), (w, 0.045, h), c, p, 0.02)
        box("Book spine", (-w + 0.022, 0, h / 2), (0.045, d, h), c, p)
        for z in np.linspace(0.1, h - 0.1, 24):
            box(
                "Page edge",
                (cx, d / 2 - 0.034, z),
                (w - 0.08, 0.005, 0.007),
                mat("Page edge ink", (156, 146, 125), 0.9),
                p,
                0,
            )
        text(
            "Book title",
            ["FIELD\nNOTES", "ATLAS", "DESIGN", "BOTANY", "VOYAGES"][(index - 1) % 5],
            (cx, -d / 2 - 0.03, h * 0.63),
            0.115,
            m["white"],
            p,
            "XZ",
        )
        box(
            "Title rule", (cx, -d / 2 - 0.031, h * 0.38), (w * 0.65, 0.005, 0.014), m["brass"], p, 0
        )
    elif kind == "B4":
        d = 0.24
        box("Protective phone case", (cx, 0, h / 2), (w, d, h), c, p, 0.07)
        box(
            "Phone bezel",
            (cx, -d / 2 - 0.011, h / 2),
            (w * 0.92, 0.025, h * 0.95),
            m["black"],
            p,
            0.04,
        )
        screen = mat("Phone display", (30, 61, 91), 0.3, emission=0.12)
        box(
            "Phone display",
            (cx, -d / 2 - 0.027, h * 0.51),
            (w * 0.82, 0.01, h * 0.81),
            screen,
            p,
            0.025,
        )
        text("Static clock", "09:41", (cx, -d / 2 - 0.035, h * 0.7), 0.14, m["white"], p, "XZ")
        for j in range(3):
            box(
                "Display widget",
                (cx, -d / 2 - 0.034, h * (0.25 + j * 0.12)),
                (w * 0.63, 0.008, 0.1),
                m["blue"],
                p,
                0.025,
            )
        cyl("Front camera", (cx, -d / 2 - 0.032, h * 0.95), 0.025, 0.012, m["glass"], p, "Y")
        box("Side button", (0.01, 0, h * 0.65), (0.025, 0.08, 0.18), m["steel"], p)
    elif kind == "B5":
        chocolate = mat("Dark chocolate", (69, 32, 19), 0.34, noise=0.08)
        box("Chocolate bar", (cx, 0, h / 2), (w, d * 0.55, h), chocolate, p, 0.035)
        d *= 0.55
        for j in range(6):
            for x in (cx - w * 0.24, cx + w * 0.24):
                box(
                    "Raised chocolate square",
                    (x, -d / 2 - 0.03, (j + 0.5) * h / 6),
                    (w * 0.43, 0.055, h / 6 * 0.88),
                    chocolate,
                    p,
                    0.025,
                )
        text(
            "Chocolate emboss",
            "CACAO",
            (cx, -d / 2 - 0.062, h * 0.47),
            0.085,
            mat("Cacao lettering", (117, 69, 43), 0.48),
            p,
            "XZ",
        )
    elif kind == "B6":
        carton = mat(
            f"Cereal carton {index}",
            [(208, 158, 52), (64, 121, 132), (178, 61, 39)][index % 3],
            0.65,
            noise=0.08,
        )
        box("Cereal carton", (cx, 0, h / 2), (w, d, h), carton, p, 0.025)
        text(
            "Cereal brand",
            "MORNING\nOATS",
            (cx, -d / 2 - 0.006, h * 0.75),
            0.12,
            m["white"],
            p,
            "XZ",
        )
        sphere(
            "Printed cereal bowl",
            (cx, -d / 2 - 0.012, h * 0.35),
            0.24,
            m["white"],
            p,
            (1, 0.06, 0.48),
        )
        for k in range(8):
            x = cx + (k % 4 - 1.5) * 0.075
            z = h * 0.38 + (k // 4) * 0.06
            torus("Printed cereal loop", (x, -d / 2 - 0.03, z), 0.023, 0.006, m["brass"], p, "Y")
        box("Carton top seam", (cx, 0, h + 0.004), (0.018, d * 0.9, 0.012), m["pale"], p, 0)
    elif kind == "B7":
        d = 0.28
        for x in (-w + 0.045, -0.045):
            box("Frame stile", (x, 0, h / 2), (0.09, d, h), m["wood"], p, 0.018)
        for z in (0.045, h - 0.045):
            box("Frame rail", (cx, 0, z), (w, d, 0.09), m["wood"], p, 0.018)
        box("Photo mat", (cx, 0, h / 2), (w - 0.12, 0.035, h - 0.12), m["white"], p)
        sky = mat(
            f"Photo sky {index}", [(109, 154, 171), (177, 166, 128), (109, 134, 151)][index % 3]
        )
        box("Photograph sky", (cx, -0.023, h / 2), (w - 0.22, 0.008, h - 0.3), sky, p, 0)
        # Each print has a physical landscape illustration with a distinct skyline.
        for k in range(3):
            verts = [
                (-w + 0.115, -0.03 - k * 0.001, 0.16 + k * 0.08),
                (-w * 0.45, -0.03 - k * 0.001, h * (0.45 + 0.1 * k)),
                (-0.11, -0.03 - k * 0.001, 0.16 + k * 0.08),
            ]
            mesh(
                "Photograph mountain",
                verts,
                [(0, 1, 2)],
                mat(f"Mountain shade {k}", [(62, 87, 85), (88, 110, 106), (110, 130, 125)][k]),
                p,
            )
    elif kind == "B8":
        rubber = mat("Eraser rubber", (206, 129, 121), 0.9, noise=0.25)
        box("Rubber eraser", (cx, 0, h / 2), (w, d, h), rubber, p, 0.045)
        sleeve = mat("Paper eraser sleeve", (36, 85, 105), 0.75, noise=0.1)
        box("Paper sleeve", (cx, -0.012, h * 0.5), (w + 0.01, d + 0.015, h * 0.55), sleeve, p, 0.01)
        text(
            "Eraser label",
            "SOFT\nERASER",
            (cx, -d / 2 - 0.025, h * 0.53),
            0.12,
            m["white"],
            p,
            "XZ",
        )
        for j in range(3):
            box(
                "Sleeve rule",
                (cx, -d / 2 - 0.026, h * 0.31 + j * 0.04),
                (w * 0.72, 0.008, 0.012),
                m["white"],
                p,
                0,
            )
    elif kind == "B9":
        d = 0.44
        glass = mat("Perfume frosted glass", (149, 184, 169), 0.22, transmission=0.45)
        box("Perfume flacon", (cx, 0, h * 0.43), (w, d, h * 0.86), glass, p, 0.05)
        box(
            "Perfume liquid",
            (cx, 0, h * 0.38),
            (w * 0.77, d * 0.7, h * 0.68),
            mat("Amber perfume", (173, 120, 43), 0.2, transmission=0.35),
            p,
            0.03,
        )
        box("Bottle cap", (cx, 0, h * 0.93), (w * 0.62, d * 0.9, h * 0.14), m["brass"], p, 0.03)
        box(
            "Perfume paper label",
            (cx, -d / 2 - 0.008, h * 0.47),
            (w * 0.75, 0.012, h * 0.37),
            m["white"],
            p,
        )
        text(
            "Perfume house",
            "ATELIER\nNo. " + str(index),
            (cx, -d / 2 - 0.02, h * 0.48),
            0.1,
            m["black"],
            p,
            "XZ",
        )
    elif kind == "B10":
        profile = [
            (0, w * 0.49),
            (0.12, w * 0.5),
            (0.2, w * 0.42),
            (0.3, w * 0.35),
            (0.44, w * 0.29),
            (h * 0.7, w * 0.24),
            (h * 0.78, w * 0.4),
            (h * 0.85, w * 0.42),
            (h * 0.91, w * 0.42),
        ]
        lathe("Turned rook", profile, m["wood"] if index % 2 else ivory, p, (cx, 0, 0))
        for k in range(6):
            a = k * math.pi / 3
            ob = box(
                "Rook battlement",
                (cx + math.cos(a) * w * 0.3, math.sin(a) * w * 0.3, h * 0.945),
                (w * 0.22, w * 0.22, h * 0.11),
                m["wood"] if index % 2 else ivory,
                p,
                0.02,
            )
            ob.rotation_euler.z = a
        d = w
    # Every object carries a persistent number on a small physical tag near its foot.
    box(
        "Number tag",
        (cx, -d / 2 - 0.04, 0.18),
        (min(w * 0.5, 0.3), 0.035, 0.19),
        m["black"],
        p,
        0.015,
    )
    face_label(p, str(index), w, d + 0.09, 0.18, m, 0.12)
    return p


def transform_proxy(local, pivot, angle):
    c, s = math.cos(angle), math.sin(angle)
    return local @ np.array([[c, -s], [s, c]]) + [pivot, 0]


def contact_parts(design, width, height):
    """Convex strips follow narrowed bottle caps and the rook's turned profile."""
    w, h = width, height
    if design == "B10":
        profile = [
            (0, w * 0.49),
            (0.12, w * 0.5),
            (0.2, w * 0.42),
            (0.3, w * 0.35),
            (0.44, w * 0.29),
            (h * 0.7, w * 0.24),
            (h * 0.78, w * 0.4),
            (h * 0.85, w * 0.42),
            (h * 0.91, w * 0.42),
        ]
        parts = [
            np.array([[-w / 2 - r0, z0], [-w / 2 + r0, z0], [-w / 2 + r1, z1], [-w / 2 - r1, z1]])
            for (z0, r0), (z1, r1) in zip(profile, profile[1:])
        ]
        # Projection of the two front/back battlements that make actual contact.
        parts.extend(
            [
                np.array(
                    [
                        [x - w * 0.11, h * 0.89],
                        [x + w * 0.11, h * 0.89],
                        [x + w * 0.11, h],
                        [x - w * 0.11, h],
                    ]
                )
                for x in (-w * 0.8, -w * 0.2)
            ]
        )
        return parts
    if design == "B9":
        return [
            np.array([[-w, 0], [0, 0], [0, h * 0.86], [-w, h * 0.86]]),
            np.array(
                [[-w * 0.81, h * 0.86], [-w * 0.19, h * 0.86], [-w * 0.19, h], [-w * 0.81, h]]
            ),
        ]
    return [np.array([[-w, 0], [0, 0], [0, h], [-w, h]])]


def bodies_intersect(parts, pivot, angle, next_pivot, next_angle):
    a = [transform_proxy(p, pivot, angle) for p in parts]
    b = [transform_proxy(p, next_pivot, next_angle) for p in parts]
    return any(intersects(p, q) for p in a for q in b)


def intersects(a, b):
    if np.any(a.max(axis=0) <= b.min(axis=0) + 1e-5) or np.any(
        b.max(axis=0) <= a.min(axis=0) + 1e-5
    ):
        return False
    for poly in (a, b):
        for v in np.roll(poly, -1, axis=0) - poly:
            axis = np.array([-v[1], v[0]])
            p, q = a @ axis, b @ axis
            if p.max() <= q.min() + 1e-5 or q.max() <= p.min() + 1e-5:
                return False
    return True


def contact_limit(parts, pivot, next_pivot, next_angle, desired):
    prev = 0.0
    for angle in np.linspace(0, desired, max(2, int(math.degrees(desired) * 2) + 1)):
        if bodies_intersect(parts, pivot, angle, next_pivot, next_angle):
            lo, hi = prev, angle
            for _ in range(16):
                mid = (lo + hi) / 2
                if bodies_intersect(parts, pivot, mid, next_pivot, next_angle):
                    hi = mid
                else:
                    lo = mid
            return lo
        prev = angle
    return desired


def domino_scene(design, data):
    m = common_mats()
    objects = sorted(data["objects"], key=lambda v: v["index"])
    pivots = np.array([o["pivot_px"][0] + o["size_px"][0] for o in objects], float) * 0.026
    pivots -= float((pivots.min() + pivots.max()) / 2)
    w = 0.68 if design not in ("B3", "B4", "B6", "B7") else 0.74
    h = 1.75
    grounds = {
        "B1": ("Wood062", (101, 70, 43)),
        "B2": ("Wood048", (176, 139, 90)),
        "B3": ("Wood062", (110, 65, 32)),
        "B4": ("Rubber004", (60, 77, 83)),
        "B5": ("Marble012", (208, 201, 181)),
        "B6": ("Wood048", (166, 125, 80)),
        "B7": ("Concrete048", (177, 170, 157)),
        "B8": ("Wood048", (180, 137, 82)),
        "B9": ("Marble012", (212, 211, 199)),
        "B10": ("Wood062", (96, 61, 30)),
    }
    key, color = grounds[design]
    ground = pbr(key, color, 0.8)
    box("Tabletop", (0, 0, -0.2), (14, 6, 0.4), ground, bevel=0.08)
    box(
        "Backdrop",
        (0, 3.5, 2.4),
        (18, 0.2, 6),
        mat("Backdrop", (120, 138, 142) if design == "B4" else (177, 177, 168), 0.95),
    )
    # Side details establish the world without entering the contact chain.
    if design == "B1":
        box("Domino storage case", (-4.5, 2, 0.15), (2, 1, 0.3), m["wood"])
        text("Case label", "DOMINO", (-4.5, 2, 0.31), 0.23, m["brass"])
    elif design == "B2":
        for j in range(9):
            x = -4.5 + j * 1.08
            y = 2.1 + random.uniform(-0.2, 0.2)
            box("Spare LEGO", (x, y, 0.13), (0.55, 0.4, 0.25), m["blue"] if j % 2 else m["red"])
            for dx in (-0.14, 0.14):
                cyl("Spare stud", (x + dx, y, 0.29), 0.085, 0.055, m["blue"] if j % 2 else m["red"])
    elif design == "B3":
        for j in range(3):
            box(
                "Stacked book",
                (-4, 2, 0.12 + j * 0.19),
                (2.0, 0.9, 0.16),
                m["blue"] if j % 2 else m["red"],
            )
    elif design == "B4":
        box("Repair parts tray", (-4.2, 2, 0.1), (2.2, 1, 0.2), m["steel"])
        for x in (-4.6, -4.2, -3.8):
            cyl("Precision screwdriver", (x, 2, 0.24), 0.055, 0.8, m["blue"], axis="Y")
        sign("DEVICE LAB / TIP TEST", (2.5, 2.1, 0.03), m, 0.19, 3.8)
    elif design == "B5":
        box(
            "Parchment sheet",
            (0, 0, 0.007),
            (12, 2.2, 0.014),
            mat("Parchment", (218, 203, 170), 0.9),
            bevel=0,
        )
        box(
            "Chocolate gift box",
            (-4.6, 2.1, 0.18),
            (2, 0.9, 0.36),
            mat("Cocoa box", (67, 27, 29), 0.6),
        )
        text("Gift lettering", "CACAO / 72%", (-4.6, 2.1, 0.37), 0.16, m["brass"])
    elif design == "B6":
        lathe(
            "Breakfast bowl",
            [(0, 0.35), (0.05, 0.45), (0.3, 0.62), (0.33, 0.64), (0.35, 0.60), (0.1, 0.35)],
            m["white"],
            center=(-4.3, 2.1, 0),
        )
        tube("Spoon handle", [(-2.9, 1.7, 0.05), (-2.9, 2.6, 0.05)], 0.035, m["steel"])
        sphere("Spoon bowl", (-2.9, 2.6, 0.055), 0.17, m["steel"], scale=(0.7, 1.1, 0.13))
    elif design == "B7":
        for j in range(3):
            box("Print portfolio", (-4.4, 2, 0.035 + j * 0.04), (2.1, 1.1, 0.03), m["pale"])
        text("Gallery label", "GALLERY / EDITIONS", (2.5, 2.1, 0.02), 0.24, m["black"])
    elif design == "B8":
        box("Ruler", (0, 2, 0.04), (5.5, 0.35, 0.08), m["wood"])
        for x in np.linspace(-2.6, 2.6, 27):
            box("Ruler tick", (x, 1.94, 0.085), (0.013, 0.14, 0.009), m["black"], bevel=0)
        for j in range(4):
            cyl("Pencil", (-4 + j * 0.18, 2, 0.07), 0.04, 1.3, m["brass"], axis="Y", vertices=6)
    elif design == "B9":
        box("Perfume presentation tray", (0, 0, 0.008), (12, 2.1, 0.016), m["pale"])
        sign("ATELIER / PARFUMS", (-3.7, 2.1, 0.035), m, 0.22, 3)
    elif design == "B10":
        for ix in range(16):
            for iy in range(4):
                if (ix + iy) % 2:
                    box(
                        "Chessboard inlay",
                        (-5.625 + ix * 0.75, -1.125 + iy * 0.75, 0.004),
                        (0.75, 0.75, 0.008),
                        mat("Pale chess square", (169, 132, 82), 0.6),
                        bevel=0,
                    )
    roots = [toppler(design, i + 1, w, h, m) for i in range(len(objects))]
    parts = contact_parts(design, w, h)
    onsets = data["diagnostics"]["red_from"]
    frames = data["frames"]
    angles = np.zeros((frames, len(objects)))
    hit_angles = [
        contact_limit(parts, pivots[i], pivots[i + 1], 0, math.pi / 2)
        if i + 1 < len(objects)
        else math.pi / 2
        for i in range(len(objects))
    ]
    for f in range(frames):
        for i in range(len(objects) - 1, -1, -1):
            onset = onsets[i]
            if onset is None or f < onset:
                continue
            elapsed = f - onset
            # Contact at the source's next onset; then gravity carries the stack down.
            hit = hit_angles[i]
            delay = (
                (onsets[i + 1] - onset) if i + 1 < len(objects) and onsets[i + 1] is not None else 7
            )
            if elapsed <= delay:
                desired = hit * (elapsed / delay) ** 2
            else:
                t = min(1, (elapsed - delay) / 12)
                desired = hit + (math.pi / 2 - hit) * (1 - (1 - t) ** 2)
            if i + 1 < len(objects):
                desired = contact_limit(parts, pivots[i], pivots[i + 1], angles[f, i + 1], desired)
            angles[f, i] = desired
    for i, ob in enumerate(roots):
        ob.location = (float(pivots[i]), 0, 0.025)
        for f in range(frames):
            ob.rotation_euler.y = float(angles[f, i])
            ob.keyframe_insert("rotation_euler", frame=f + 1)
    camera((1.0, -14.7, 7.0), (0, 0, 0.65), 48)
    studio("art_studio_2k.hdr")
    final = [int(i + 1) for i, a in enumerate(angles[-1]) if a > 0.2]
    assert final == [1, 2, 3, 4, 5], final
    collisions = []
    for f in range(frames):
        for i in range(len(objects) - 1):
            if bodies_intersect(parts, pivots[i], angles[f, i], pivots[i + 1], angles[f, i + 1]):
                collisions.append([f, i + 1, i + 2])
    assert not collisions, collisions[:3]
    return {
        "source_onsets": onsets,
        "angles_deg": np.degrees(angles).tolist(),
        "pivots_world": pivots.tolist(),
        "object_count": len(objects),
        "fallen_final": final,
        "standing_final": [6, 7, 8, 9],
        "motion": "source onset schedule with contact-constrained silhouette tipping",
        "proxy_intersections": len(collisions),
        "contact_proxy": {"width": w, "height": h, "convex_parts": [p.tolist() for p in parts]},
        "not_pixel_exact": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, choices=TITLES)
    ap.add_argument("--motion", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--size", type=int, default=960)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu", "metal"])
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    global ASSETS
    ASSETS = args.assets
    random.seed(482)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    scene.cycles.samples = args.samples
    scene.cycles.use_animated_seed = False
    scene.cycles.use_denoising = True
    scene.cycles.adaptive_threshold = 0.035
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 6
    scene.render.resolution_x = args.size
    scene.render.resolution_y = round(args.size * 2 / 3 / 2) * 2
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.use_file_extension = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    devices = []
    if args.device != "cpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ["METAL"] if args.device == "metal" else ["OPTIX", "CUDA"]:
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                for d in prefs.devices:
                    d.use = d.type != "CPU"
                devices = [d.name for d in prefs.devices if d.use]
                if devices:
                    scene.cycles.device = "GPU"
                    if backend == "OPTIX":
                        scene.cycles.denoiser = "OPTIX"
                    break
            except Exception:
                pass
        if not devices:
            raise RuntimeError("Requested GPU unavailable")
    data = json.loads(args.motion.read_text())["O-32" if args.id[0] == "A" else "O-24"]
    scene.render.fps = round(data["fps"])
    scene.frame_start = 1
    scene.frame_end = data["frames"]
    started = time.time()
    record = route_scene(args.id, data) if args.id[0] == "A" else domino_scene(args.id, data)
    for ob in scene.objects:
        if ob.animation_data and ob.animation_data.action:
            for fc in ob.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
    args.out.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.out / "frames" / "frame_")
    (args.out / "frames").mkdir(exist_ok=True)
    metadata = {
        "id": args.id,
        "title": TITLES[args.id],
        "schema": "design-preview/v1",
        "family": "O-32" if args.id[0] == "A" else "O-24",
        "source_sample": data["sample"],
        "source": data["source"],
        "source_frames": data["frames"],
        "fps": data["fps"],
        "width": scene.render.resolution_x,
        "height": scene.render.resolution_y,
        "renderer": bpy.app.version_string,
        "engine": "CYCLES",
        "samples": args.samples,
        "denoiser": scene.cycles.denoiser,
        "devices": devices or ["CPU"],
        "release_certified": False,
        "camera": {
            "matrix_world": [list(x) for x in scene.camera.matrix_world],
            "lens": scene.camera.data.lens,
        },
        "motion_validation": record,
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.out / "render.json").write_text(json.dumps(metadata, indent=2))
    frames = (
        [1, round(data["frames"] * 0.45), data["frames"]]
        if args.probe
        else range(1, data["frames"] + 1)
    )
    pose_cache = {}
    reused_frames = 0
    animated = [ob for ob in scene.objects if ob.animation_data]
    for f in frames:
        scene.frame_set(f)
        scene.render.filepath = str(args.out / "frames" / f"frame_{f:04d}.png")
        pose = tuple(
            tuple(ob.location) + tuple(ob.rotation_euler) + tuple(ob.scale) for ob in animated
        )
        if not Path(scene.render.filepath).exists():
            if pose in pose_cache:
                shutil.copy2(pose_cache[pose], scene.render.filepath)
                reused_frames += 1
            else:
                bpy.ops.render.render(write_still=True)
        pose_cache[pose] = scene.render.filepath
        print(f"PREVIEW_FRAME {args.id} {f}/{data['frames']}", flush=True)
    metadata["identical_pose_frames_reused"] = reused_frames
    metadata["elapsed_s"] = time.time() - started
    metadata["status"] = "probe" if args.probe else "frames_complete"
    (args.out / "render.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
