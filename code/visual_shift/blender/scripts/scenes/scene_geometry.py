
from __future__ import annotations

import hashlib
import json
import math

import bpy
import kits as K
import render_designs as b
import stage as st
from mathutils import Vector


def inspection_camera(bounds, plane, fill):
    x0, y0, x1, y1, top = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    target = Vector((cx, 0, cy)) if plane == "front" else Vector((cx, cy, top / 2))
    if plane == "front":
        location = target + Vector((0, -30, 0))
    elif plane == "tilt":
        location = target + Vector((0, -5.2, 29.5))
    elif plane == "cake":
        location = target + Vector((0, -15, 26))
    else:
        location = target + Vector((0, 0, 30))
    cam = b.camera(location, target, 50)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = max(x1 - x0, y1 - y0 + top * 0.18) / fill
    cam.data.clip_end = 300
    bpy.context.view_layer.update()
    return cam


def fade_ring(name, center, radius, path, api, plane="XY"):
    """Inspection annotation, with opacity taken from the existing source timeline."""
    material = b.mat(name + " red", (220, 18, 15), 0.5, emission=0.8)
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    output = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(bsdf.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], output.inputs["Surface"])
    ring = b.torus(name, center, radius, 0.026, material, axis="Y" if plane == "XZ" else "Z")
    for f, value in enumerate(path):
        opacity = float(value.get("alpha", 1))
        mix.inputs[0].default_value = opacity
        mix.inputs[0].keyframe_insert("default_value", frame=f + 1)
        api.set_visible(ring, opacity > 0.02, f + 1)
    return ring


def hoops_scene(P, m, api):
    assert len(P["objects"]) == 2
    scale = 10.0 / max(2 * o["radius"] for o in P["objects"])

    def xy(q):
        return ((q[0] - 512) * scale, (512 - q[1]) * scale)

    extents = []
    for o in P["objects"]:
        radius = o["radius"] * scale
        for q in o["path"]:
            x, y = xy(q)
            extents.extend(
                [(x - radius - 0.35, y - radius - 0.35), (x + radius + 0.35, y + radius + 0.35)]
            )
    x0, y0 = min(q[0] for q in extents), min(q[1] for q in extents)
    x1, y1 = max(q[0] for q in extents), max(q[1] for q in extents)
    b.box(
        "Maple sewing table",
        ((x0 + x1) / 2, (y0 + y1) / 2, -0.20),
        (x1 - x0 + 1.5, y1 - y0 + 1.5, 0.40),
        m["maple"],
        bevel=0.07,
    )
    fabric = st.a.surface("Linen table mat", (209, 204, 182), 0.9, 140, 0.02)
    b.box(
        "Linen mat",
        ((x0 + x1) / 2, (y0 + y1) / 2, -0.012),
        (x1 - x0 + 0.5, y1 - y0 + 0.5, 0.024),
        fabric,
        bevel=0.025,
    )
    records = []
    for i, o in enumerate(P["objects"]):
        r = o["radius"] * scale
        root = b.root(f"Embroidery hoop {i}")
        z = 0.08 + i * 0.27
        band = 0.07
        painted = st.tint("Hoop painted rim", o["rgb"], 0.48, noise=0.08)
        K.annulus(
            "Bentwood inner hoop", r - band * 2, r - band, z, z + 0.14, m["maple"], root, n=128
        )
        K.annulus("Colored outer hoop", r - band, r, z, z + 0.15, painted, root, n=128)
        # Separate clamp tabs, threaded brass screw, nut and slotted head.
        for side in (-1, 1):
            b.box(
                "Clamp tab",
                (side * 0.14, r + 0.07, z + 0.09),
                (0.12, 0.25, 0.20),
                m["alu"],
                root,
                bevel=0.015,
            )
        b.cyl(
            "Brass tension screw", (0, r + 0.13, z + 0.12), 0.032, 0.49, m["brass"], root, axis="X"
        )
        b.cyl(
            "Knurled screw head", (0.29, r + 0.13, z + 0.12), 0.08, 0.09, m["brass"], root, axis="X"
        )
        for k in range(8):
            b.cyl(
                "Screw thread",
                (-0.20 + k * 0.055, r + 0.13, z + 0.12),
                0.041,
                0.014,
                m["brass"],
                root,
                axis="X",
            )
        other = P["objects"][1 - i]
        candidates = []
        for deg in range(0, 360, 10):
            angle = math.radians(deg)
            if all(
                abs(
                    math.dist(
                        (
                            q[0] + o["radius"] * math.cos(angle),
                            q[1] - o["radius"] * math.sin(angle),
                        ),
                        oq,
                    )
                    - other["radius"]
                )
                * scale
                > 0.20
                for q, oq in zip(o["path"], other["path"])
            ):
                candidates.append(angle)
        chosen = []
        for angle in candidates:
            if all(abs(math.atan2(math.sin(angle - a), math.cos(angle - a))) > 0.6 for a in chosen):
                chosen.append(angle)
            if len(chosen) == 3:
                break
        for angle in chosen:
            x, y = (r - 0.05) * math.cos(angle), (r - 0.05) * math.sin(angle)
            b.cyl("Registration slider", (x, y, z / 2), 0.09, z, m["cream_ptd"], root)
            b.cyl("Felt skid", (x, y, 0.01), 0.10, 0.02, m["felt"], root)
        for f, q in enumerate(o["path"]):
            root.location = (*xy(q), 0)
            root.keyframe_insert("location", frame=f + 1)
        records.append(
            dict(
                radius=o["radius"],
                world_radius=r,
                source_path=o["path"],
                rgb=o["rgb"],
                height=z,
                support_count=len(chosen),
            )
        )
    # A seam gauge gives scale without adding another circular candidate.
    b.box("Seam gauge", (x1 - 0.9, y0 - 0.12, 0.045), (1.5, 0.25, 0.055), m["steel"], bevel=0.01)
    return (
        (x0, y0 - 0.35, x1, y1 + 0.25, 0.6),
        dict(
            camera_plane="top",
            hoops=records,
            units_per_px=scale,
            rendered_prompt="Move both same-colored embroidery hoops together until their circular "
            "rims share the same center. Keep each hoop rigid and its opening clear.",
            fidelity_note="Exact recorded radii, colors, centers and motion; real open "
            "bentwood hoops "
            "with tension screws and separate support heights. Orthographic plan view "
            "keeps both circular intersections and final concentricity legible.",
        ),
        "art_studio_2k.hdr",
        0.7,
    )


def clay_scene(P, m, api):
    from scene_landscape import mountain_scene
    return mountain_scene(P,m,api)


def ceramic_vessel(root, w, h, rgb, m, kind):
    glaze = st.tint("Ceramic glaze", rgb, 0.25)
    if kind == "square":
        b.box(
            "Canister body",
            (0, 0, h * 0.43),
            (w * 0.78, w * 0.65, h * 0.86),
            glaze,
            root,
            bevel=w * 0.09,
        )
        b.box(
            "Canister lid",
            (0, 0, h * 0.89),
            (w * 0.84, w * 0.71, h * 0.08),
            glaze,
            root,
            bevel=w * 0.04,
        )
        b.sphere("Lid knob", (0, 0, h * 0.97), w * 0.06, m["walnut"], root)
    else:
        b.lathe(
            "Glazed vessel",
            [
                (0, w * 0.29),
                (h * 0.04, w * 0.33),
                (h * 0.78, w * 0.36),
                (h * 0.88, w * 0.34),
                (h * 0.88, w * 0.29),
                (h * 0.09, w * 0.27),
            ],
            glaze,
            root,
            n=64,
        )
        handle = b.torus(
            "Ceramic handle", (w * 0.34, 0, h * 0.48), h * 0.24, w * 0.045, glaze, root, axis="Y"
        )
        handle.scale.x = 0.55
        if kind == "triangle":
            b.box(
                "Pitcher spout",
                (-w * 0.35, 0, h * 0.82),
                (w * 0.24, w * 0.24, h * 0.10),
                glaze,
                root,
                bevel=w * 0.04,
            )


def cloth_scene(P, m, api):
    scale = 12 / 1024

    def xz(q):
        return ((q[0] - 512) * scale, (512 - q[1]) * scale + 3.5)

    shelf_z = min(xz(o["center"])[1] - o["bbox"][3] * scale / 2 for o in P["objects"])
    b.box(
        "Ceramics display shelf",
        (0, 0.15, shelf_z - 0.10),
        (8.8, 1.8, 0.20),
        m["maple"],
        bevel=0.035,
    )
    b.box(
        "Studio backing",
        (0, 1.1, 3.5),
        (16, 0.14, 18),
        b.mat("Ceramics studio wall", (219, 210, 192), 0.85),
    )
    vessels = []
    for i, o in enumerate(P["objects"]):
        root = b.root(f"Stationary ceramic {i}")
        w, h = o["bbox"][2] * scale, o["bbox"][3] * scale
        ceramic_vessel(root, w, h, o["rgb"], m, o["shape"])
        x, z = xz(o["center"])
        root.location = (x, 0, z - h / 2)
        vessels.append(dict(center=o["center"], rgb=o["rgb"], width=w, height=h))
    shield = P["shield"]
    w, h = shield["bbox"][2] * scale, shield["bbox"][3] * scale
    root = b.root("Passing opaque cloth curtain")
    verts = []
    faces = []
    nx, ny = 96, 10
    for j in range(ny + 1):
        for i in range(nx + 1):
            x = -w / 2 + w * i / nx
            z = -h / 2 + h * j / ny
            y = 0.07 * math.cos(i / nx * math.tau * 14) * math.sin(math.pi * i / nx)
            verts.append((x, y, z))
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
    cloth = st.a.surface("Opaque charcoal woven canvas", (54, 62, 70), 0.96, 180, 0.025)
    panel = b.mesh("Pleated cloth", verts, faces, cloth, root)
    panel.modifiers.new("Cloth thickness", "SOLIDIFY").thickness = 0.016
    for side in (-1, 1):
        b.tube(
            "Stitched curtain hem",
            [(-w / 2, -0.09, side * h / 2), (w / 2, -0.09, side * h / 2)],
            0.026,
            cloth,
            root,
        )
        b.cyl("Curtain guide rail", (side * (w / 2 + 0.10), -0.9, 3.5), 0.032, 15, m["steel"])
    for f, q in enumerate(shield["path"]):
        x, z = xz(q)
        root.location = (x, -1.35, z)
        root.keyframe_insert("location", frame=f + 1)
    return (
        (-6, -2.5, 6, 9.5, 0),
        dict(
            camera_plane="front",
            units_per_px=scale,
            vessels=vessels,
            curtain_path=shield["path"],
            curtain_size=[shield["bbox"][2], shield["bbox"][3]],
            opaque=True,
            rendered_prompt="An opaque charcoal cloth curtain moves continuously "
            "downward in front of "
            "the ceramic vessels, temporarily covering them before leaving the frame. "
            "All vessels remain stationary and unchanged.",
            fidelity_note="Exact recovered mask width, height and per-frame centers in "
            "an orthographic "
            "front view. Pleats vary only in depth, preserving the rectangular occluding "
            "boundary. Real vessels remain stationary behind the opaque fabric.",
        ),
        "art_studio_2k.hdr",
        0.8,
    )


def arrows_scene(P, m, api):
    scale = 0.014
    center = P["circle_center"]

    def xy(q):
        return ((q[0] - center[0]) * scale, (center[1] - q[1]) * scale)

    radius = P["circle_radius"] * scale
    b.box("Road training model base", (0, 0, -0.15), (13.7, 13.7, 0.3), m["maple"], bevel=0.08)
    b.cyl("Roundabout road", (0, 0, 0.025), radius + 0.85, 0.05, m["asphalt"], vertices=128)
    b.cyl(
        "Planted center",
        (0, 0, 0.10),
        radius - 0.85,
        0.15,
        b.mat("Model grass", (73, 100, 57), 0.92, noise=0.2),
        vertices=128,
    )
    K.annulus(
        "Concrete island curb", radius - 0.9, radius - 0.80, 0.05, 0.15, m["pale_concrete"], n=128
    )
    signs = []
    for i, o in enumerate(P["objects"]):
        root = b.root(f"Direction sign {i}")
        root.location = (*xy(o["center"]), 0.06)
        rotation = -o["angle"] - math.pi / 2 + (math.pi if o["direction"] < 0 else 0)
        root.rotation_euler.z = rotation
        nearest = min(
            math.dist(o["center"], other["center"]) * scale
            for j, other in enumerate(P["objects"])
            if j != i
        )
        length = min(1.35, nearest * 0.77)
        width = length * 0.61
        b.box(
            "Aluminum sign plate", (0, 0, 0.055), (length, width, 0.11), m["alu"], root, bevel=0.045
        )
        b.box(
            "Reflective yellow face",
            (0, 0, 0.116),
            (length * 0.95, width * 0.91, 0.012),
            st.tint("Sign yellow", o["rgb"], 0.37),
            root,
            bevel=0.027,
        )
        arrow = [
            (-0.39, -0.10),
            (0.06, -0.10),
            (0.06, -0.24),
            (0.40, 0),
            (0.06, 0.24),
            (0.06, 0.10),
            (-0.39, 0.10),
        ]
        K.prism(
            "Bold black direction arrow",
            [(x * length, y * length) for x, y in arrow],
            0.125,
            0.135,
            m["black_ptd"],
            root,
        )
        for x in (-length * 0.44, length * 0.44):
            b.cyl("Sign mounting rivet", (x, 0, 0.134), 0.025, 0.014, m["steel"], root)
        signs.append(
            dict(
                id=o["id"],
                center=o["center"],
                direction=o["direction"],
                angle=o["angle"],
                world_rotation=rotation,
                length=length,
                width=width,
            )
        )
    target = signs[P["exception"]]
    x, y = xy(target["center"])
    radius_mark = math.hypot(target["length"], target["width"]) / 2 + 0.16
    fade_ring("Direction exception circle", (x, y, 0.25), radius_mark, P["markers"][0]["path"], api)
    extent = radius + 1.2
    return (
        (-extent, -extent, extent, extent, 0.3),
        dict(
            camera_plane="top",
            signs=signs,
            exception=P["exception"],
            units_per_px=scale,
            rendered_prompt="Inspect the real direction signs arranged around the model roundabout. "
            "Circle the single arrow pointing against the common direction.",
            fidelity_note="Recorded candidate centers, angles and exception identity retained. "
            "Existing recovery normalizes common circulation to clockwise; this is "
            "predicate preservation, not a new claim of original glyph recovery. "
            "The answer ring follows source opacity timing and encloses the actual sign.",
        ),
        "art_studio_2k.hdr",
        0.8,
    )


def cheesecake_scene(P, m, api):
    polygon = P["objects"][0]["polygon"]
    assert len(polygon) == 3
    angles = []
    for i, q in enumerate(polygon):
        a = Vector(polygon[(i - 1) % 3]) - Vector(q)
        c = Vector(polygon[(i + 1) % 3]) - Vector(q)
        angles.append(math.degrees(math.acos(max(-1, min(1, a.dot(c) / (a.length * c.length))))))
    target = max(range(3), key=lambda i: angles[i])
    xs, ys = [q[0] for q in polygon], [q[1] for q in polygon]
    scale = 8.8 / max(max(xs) - min(xs), max(ys) - min(ys))
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2

    def xy(q):
        return ((q[0] - cx) * scale, (cy - q[1]) * scale)

    pts = [xy(q) for q in polygon]
    b.box("Bakery marble counter", (0, 0, -0.2), (18, 17, 0.4), b.pbr("Marble012", (203, 197, 184), .42), bevel=0.04)
    w, h = (max(xs) - min(xs)) * scale + 1.8, (max(ys) - min(ys)) * scale + 1.8
    porcelain=b.mat("Glazed porcelain dessert plate",(232,238,234),.19)
    plate=b.lathe("Oval porcelain serving platter",[(.035,0),(.035,.86),(.08,1),(.16,1.02),(.22,.985),(.18,.89),(.135,.80),(.135,0)],porcelain,n=96)
    plate.scale=(w*.56,h*.56,1)
    crumbs = st.a.surface("Biscuit crumb base", (132, 84, 39), 0.93, 52, 0.55)
    filling = st.a.surface("Dense cheesecake filling", (247, 231, 193), 0.72, 38, 0.32)
    top = b.mat("Naturally browned baked cheesecake top", (223, 179, 110), .49)
    nodes,links=top.node_tree.nodes,top.node_tree.links
    noise=nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=5.2;noise.inputs['Detail'].default_value=5
    ramp=nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.30;ramp.color_ramp.elements[0].color=b.rgba((141,77,28))
    ramp.color_ramp.elements[1].position=.73;ramp.color_ramp.elements[1].color=b.rgba((246,219,159))
    links.new(noise.outputs['Fac'],ramp.inputs['Fac']);links.new(ramp.outputs['Color'],nodes.get('Principled BSDF').inputs['Base Color'])
    bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.22;bump.inputs['Distance'].default_value=.025
    links.new(noise.outputs['Fac'],bump.inputs['Height']);links.new(bump.outputs['Normal'],nodes.get('Principled BSDF').inputs['Normal'])
    filling.node_tree.nodes.get('Principled BSDF').inputs['Subsurface Weight'].default_value=.07
    K.prism("Baked biscuit base", pts, 0.17, 0.40, crumbs)
    body=K.prism("Cream cheese filling", pts, 0.40, 1.64, filling)
    edge=body.modifiers.new('Soft cut cream edge','BEVEL');edge.width=.017;edge.segments=3
    K.prism("Sour cream top layer", pts, 1.64, 1.70, top)
    # Fruit made of individual drupelets, sized to the slice's actual interior.
    import random
    rng=random.Random(218)
    gx=sum(v[0] for v in pts)/3;gy=sum(v[1] for v in pts)/3
    gap=min(abs((c[0]-a[0])*(a[1]-gy)-(a[0]-gx)*(c[1]-a[1]))/math.dist(a,c) for a,c in zip(pts,pts[1:]+pts[:1]))
    radius=min(.37,gap*.72)
    berry=st.a.surface('Fresh raspberry skin',(151,16,31),.46,38,.22)
    for layer in range(4):
        for j in range(11):
            t=math.tau*(j+.45*(layer%2))/11;r=radius*(.84-.16*abs(layer-1.5))
            b.sphere('Raspberry drupelet',(gx+r*math.cos(t),gy+r*math.sin(t),1.78+layer*radius*.36),radius*.27,berry)
    b.sphere('Raspberry fleshy center',(gx,gy,1.86+radius*.42),radius*.56,berry)
    for edge_i,(a,c) in enumerate(zip(pts,pts[1:]+pts[:1])):
        dx,dy=c[0]-a[0],c[1]-a[1];length=math.hypot(dx,dy)
        for j in range(75):
            t=rng.random();x=a[0]+dx*t;y=a[1]+dy*t
            b.sphere('Embedded irregular biscuit crumb',(x,y,rng.uniform(.19,.39)),rng.uniform(.013,.036),crumbs,scale=(1.3,.75,.6))
        pores=st.a.surface('Cut cheesecake pores '+str(edge_i),(208,188,145),.9,80,.1)
        for j in range(45):
            t=rng.uniform(.025,.975);x=a[0]+dx*t;y=a[1]+dy*t
            b.sphere('Tiny cream air pocket',(x,y,rng.uniform(.47,1.59)),rng.uniform(.010,.024),pores,scale=(1,.8,.45))
    # A few crumbs at the platter edge and a fork outside the cake supply context.
    for i in range(12):
        b.sphere(
            "Loose biscuit crumb",
            (-w / 2 + 0.25 + i * 0.12, -h / 2 + 0.25, 0.18),
            0.023 + (i % 3) * 0.008,
            crumbs,
            scale=(1, 0.7, 0.55),
        )
    b.box(
        "Dessert fork handle",
        (w / 2 + 0.50, -0.5, 0.09),
        (0.13, 2.0, 0.055),
        m["steel"],
        bevel=0.05,
    )
    for i in range(4):
        b.box(
            "Fork tine",
            (w / 2 + 0.38 + i * 0.08, 0.80, 0.09),
            (0.035, 0.7, 0.055),
            m["steel"],
            bevel=0.012,
        )
    mark = P["markers"][0]
    q = polygon[target]
    x, y = xy(q)
    mark_radius = max(mark["size"]) * scale / 2
    fade_ring("Exact largest-angle circle", (x, y, 1.72), mark_radius, mark["path"], api)
    return (
        (-w / 2 - 0.2, -h / 2 - 0.2, w / 2 + 1.0, h / 2 + 0.2, 1.75),
        dict(
            camera_plane="cake",
            perspective_elevation=50,
            lighting_scale=.62,
            polygon=polygon,
            angles_deg=angles,
            largest_angle_vertex=target,
            marker_source_center=q,
            marker_world_center=[x, y, 1.72],
            cake_top_z=1.70,
            units_per_px=scale,
            rendered_prompt="On a porcelain plate in a bakery, a real baked cheesecake slice has a crumbly biscuit base, creamy cut faces, a mottled golden surface and fresh raspberry garnish. Circle the corner with the "
            "largest, obtuse angle. "
            "Keep the slice stationary and center the red circle exactly on that corner.",
            fidelity_note="Exact source triangular outline in all three edible layers. "
            "The marker is "
            "anchored to the measured largest-angle vertex at the cake's top surface, "
            "correcting source raster offsets and the previous floor-level parallax.",
        ),
        "art_studio_2k.hdr",
        0.75,
    )


def mugs_scene(P, m, api):
    objects = P["objects"]
    scale = 0.012
    xs = [o["center"][0] for o in objects]
    ys = [o["center"][1] for o in objects]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2

    def xy(q):
        return ((q[0] - cx) * scale, (cy - q[1]) * scale)

    ext = []
    records = []
    for i, o in enumerate(objects):
        w = o["bbox"][2] * scale
        h = o["bbox"][3] * scale
        x, y = xy(o["center"])
        root = b.root(f"Colored coffee mug {i}")
        root.location = (x, y, 0)
        glaze = st.tint("Mug glaze", o["rgb"], 0.22)
        radius = min(w, h) * 0.36
        height = radius * 1.6
        b.lathe(
            "Ceramic mug body",
            [
                (0, radius * 0.8),
                (0.04, radius),
                (height, radius),
                (height, radius * 0.86),
                (0.07, radius * 0.83),
            ],
            glaze,
            root,
            n=64,
        )
        b.cyl(
            "Coffee",
            (0, 0, height * 0.83),
            radius * 0.84,
            0.015,
            b.mat("Coffee", (48, 28, 16), 0.25),
            root,
        )
        handle = b.torus(
            "Recognizable mug handle",
            (radius * 0.97, 0, height * 0.54),
            radius * 0.47,
            radius * 0.11,
            glaze,
            root,
            axis="Y",
        )
        handle.scale.x = 0.8
        ext.extend([(x - w * 0.58, y - h * 0.58), (x + w * 0.58, y + h * 0.58)])
        records.append(dict(id=o["id"], center=o["center"], rgb=o["rgb"], width=w, height=height))
    x0, y0 = min(q[0] for q in ext) - 0.4, min(q[1] for q in ext) - 0.4
    x1, y1 = max(q[0] for q in ext) + 0.4, max(q[1] for q in ext) + 0.4
    b.box(
        "Kitchen maple worktop",
        ((x0 + x1) / 2, (y0 + y1) / 2, -0.17),
        (x1 - x0 + 1, y1 - y0 + 1, 0.34),
        m["maple"],
        bevel=0.05,
    )
    mark = P["markers"][0]
    target = min(range(len(objects)), key=lambda i: math.dist(objects[i]["center"], mark["center"]))
    x, y = xy(objects[target]["center"])
    radius = max(max(mark["size"]) * scale / 2, records[target]["width"] * 0.64)
    fade_ring(
        "Leftmost mug circle",
        (x, y, max(v["height"] for v in records) + 0.04),
        radius,
        mark["path"],
        api,
    )
    return (
        (x0, y0, x1, y1, 1.5),
        dict(
            camera_plane="top",
            mugs=records,
            target=target,
            units_per_px=scale,
            rendered_prompt="Several real coffee mugs in different colors sit on the "
            "kitchen counter. "
            "Circle the leftmost mug, leaving every mug in place.",
            fidelity_note="Simple identical object category replaces unclear tool meshes. Counts, "
            "source centers, color identities and selected leftmost identity retained. "
            "Orthographic view preserves left-to-right order without height parallax.",
        ),
        "art_studio_2k.hdr",
        0.7,
    )


def theatre_curtain_scene(P, m, api):
    from scene_theatre_curtain import theatre_scene

    return theatre_scene(P, m, api)


BUILDERS = {
    "real_hoops": hoops_scene,
    "clay_peaks": clay_scene,
    "cloth_mask": cloth_scene,
    "theatre_curtain": theatre_curtain_scene,
    "arrow_signs": arrows_scene,
    "cheesecake_angle": cheesecake_scene,
    "simple_mugs": mugs_scene,
}
