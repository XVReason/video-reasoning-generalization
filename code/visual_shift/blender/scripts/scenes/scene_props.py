"""Reusable physical props with complete-object visibility and rigid geometry."""

import math
import bpy
import numpy as np
import kits as K
import render_designs as b
from scene_objects import surface
from scene_new_scenes import show


def cutout(name, points, holes, low, high, material, root=None):
    obj = K.prism(name, points, low, high, material, root)
    for hole in holes:
        if len(hole) < 3:
            continue
        cutter = K.prism("Temporary physical cutout", hole, low - 0.1, high + 0.1, material, root)
        bpy.context.view_layer.update()
        mod = obj.modifiers.new("Open physical hole", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "EXACT"
        mod.object = cutter
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cutter, do_unlink=True)
    return obj


def fade_tree(root, alphas, api):
    materials = {}
    for ob in [root, *root.children_recursive]:
        if not hasattr(ob.data, "materials"):
            continue
        for slot in ob.material_slots:
            if slot.material is None:
                continue
            key = slot.material.as_pointer()
            if key not in materials:
                mat = slot.material.copy()
                nodes = mat.node_tree.nodes
                links = mat.node_tree.links
                out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
                shader = out.inputs["Surface"].links[0].from_socket
                mix = nodes.new("ShaderNodeMixShader")
                clear = nodes.new("ShaderNodeBsdfTransparent")
                links.new(clear.outputs[0], mix.inputs[1])
                links.new(shader, mix.inputs[2])
                links.new(mix.outputs[0], out.inputs["Surface"])
                for f, a in enumerate(alphas, 1):
                    mix.inputs[0].default_value = a
                    mix.inputs[0].keyframe_insert("default_value", frame=f)
                materials[key] = mat
            slot.material = materials[key]
    for f, a in enumerate(alphas, 1):
        show(root, a > 0.015, f, api)


def pastry(root, pts, holes, rgb, m):
    dough = surface("Golden flaky pastry", (194, 132, 64), 0.83, 150, 0.025)
    cutout("Baked pastry body", pts, holes, 0.025, 0.22, dough, root)
    for z in [0.075, 0.12, 0.165]:
        b.tube(
            "Laminated pastry flaky layer",
            [(x, y, z) for x, y in pts + [pts[0]]],
            0.009,
            m["walnut"],
            root,
        )
    glaze = surface("Colored sugar glaze", rgb, 0.34, 150, 0.004)
    cutout(
        "Pastry sugar glaze",
        [(x * 0.92, y * 0.92) for x, y in pts],
        [[(x * 1.06, y * 1.06) for x, y in hole] for hole in holes],
        0.22,
        0.245,
        glaze,
        root,
    )


def carpentry_props(m):
    b.box("Carpenter folded plan", (-4, 3.5, 0.025), (2.6, 1.6, 0.045), m["paperwhite"], bevel=0.02)
    for x in [-4.8, -4.4, -4.0, -3.6]:
        b.tube("Plan drawing line", [(x, 3, 0.052), (x, 4, 0.052)], 0.008, m["blue"])
    b.box("Carpenter steel ruler", (2, 3.7, 0.04), (3.2, 0.22, 0.04), m["steel"], bevel=0.01)
    for i in range(32):
        b.box(
            "Ruler graduation",
            (0.45 + i * 0.1, 3.7, 0.063),
            (0.015, 0.15 if i % 5 == 0 else 0.075, 0.005),
            m["black"],
            bevel=0,
        )
    b.cyl("Woodworking chisel handle", (4.5, 1.6, 0.13), 0.11, 1.2, m["walnut"], axis="Y")
    b.box("Chisel blade", (4.5, 2.55, 0.13), (0.18, 0.8, 0.05), m["steel"], bevel=0.01)
    for j in range(7):
        pts = [
            (-3 + j * 0.3 + 0.14 * math.cos(t), -3.5 + 0.14 * math.sin(t), 0.04 + 0.02 * t)
            for t in np.linspace(0, math.pi * 3, 30)
        ]
        b.tube("Curled wood shaving", pts, 0.018, m["maple"])


def toy_piece(root, pts, holes, rgb, m):
    mat = surface("Painted wooden learning toy", rgb, 0.70, 130, 0.012)
    obj = cutout("Wooden shape-sorter piece", pts, holes, 0.025, 0.22, mat, root)
    b.tube(
        "Toy rounded edge seam",
        [(x * 0.95, y * 0.95, 0.22) for x, y in pts + [pts[0]]],
        0.009,
        mat,
        root,
    )
    if not holes:
        # The visible grasping peg identifies a real children's puzzle piece.
        xs, ys = zip(*pts)
        w = min(max(xs) - min(xs), max(ys) - min(ys))
        b.cyl("Puzzle grasping peg", (0, 0, 0.30), w * 0.07, 0.18, m["maple"], root)
        b.sphere("Rounded peg grip", (0, 0, 0.39), w * 0.10, m["maple"], root, scale=(1, 1, 0.65))
    return obj
