
from __future__ import annotations

import base64
import math
import tempfile

import bpy
import numpy as np
import render_designs as b
from mathutils import Vector
from scene_objects import S, table, xy

GATED = {("G-29", "00001"): "cake", ("G-29", "00004"): "pins"}

PIE_TEXT = {
    "00001": dict(
        title="Product Category Sales Share 2024",
        wedges={"42.1%": (530, 828), "30.1%": (290, 396), "27.8%": (720, 380)},
    )
}


def wants(P: dict) -> str | None:
    """Return the r3 scene kind for this clip, or None to keep the original scene."""
    return GATED.get((P.get("family"), P.get("sample")))


def _mask(P: dict) -> np.ndarray:
    """Source label/axis ink as a float alpha array, row 0 = top of the source frame."""
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        f.write(base64.b64decode(P["print_alpha_png"]))
        f.flush()
        image = bpy.data.images.load(f.name)
        w, h = image.size
        px = np.empty(w * h * 4, dtype=np.float32)
        image.pixels.foreach_get(px)
        bpy.data.images.remove(image)
    return px.reshape(h, w, 4)[::-1, :, 3].copy()


def _ink_image(name: str, alpha: np.ndarray) -> bpy.types.Image:
    h, w = alpha.shape
    image = bpy.data.images.new(name, w, h, alpha=True)
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    rgba[..., 3] = alpha
    image.pixels.foreach_set(rgba[::-1].ravel())
    return image


def _dilate(alpha: np.ndarray, r: int) -> np.ndarray:
    out = alpha.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out = np.maximum(out, np.roll(np.roll(alpha, dy, 0), dx, 1))
    return out


def _bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def _material(name, rgb, rough=0.5, *, sss=0.0, coat=0.0, bump=0.0, bump_scale=8.0,
              metal=0.0, emission=0.0, speckle=None, rings=None):
    """Principled material with optional buttercream bump or two-tone speckle (cork)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bs = nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = b.rgba(rgb)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if sss:
        bs.inputs["Subsurface Weight"].default_value = sss
        bs.inputs["Subsurface Radius"].default_value = (0.9, 0.6, 0.4)
        bs.inputs["Subsurface Scale"].default_value = 0.05
    if coat:
        bs.inputs["Coat Weight"].default_value = coat
        bs.inputs["Coat Roughness"].default_value = 0.08
    if emission:
        bs.inputs["Emission Color"].default_value = b.rgba(rgb)
        bs.inputs["Emission Strength"].default_value = emission
    if speckle is not None:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = speckle[1]
        noise.inputs["Detail"].default_value = 6
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.42
        ramp.color_ramp.elements[0].color = b.rgba(speckle[0])
        ramp.color_ramp.elements[1].position = 0.62
        ramp.color_ramp.elements[1].color = b.rgba(rgb)
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bs.inputs["Base Color"])
    if rings is not None:  # turntable spatula rings around the cake centre
        coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Location"].default_value = (-rings[0], -rings[1], 0)
        wave = nodes.new("ShaderNodeTexWave")
        wave.wave_type = "RINGS"
        wave.rings_direction = "Z"
        wave.inputs["Scale"].default_value = 1.2
        wave.inputs["Distortion"].default_value = 2.5
        wave.inputs["Detail"].default_value = 4.0
        wave.inputs["Detail Scale"].default_value = 1.5
        node = nodes.new("ShaderNodeBump")
        node.inputs["Strength"].default_value = 0.35
        node.inputs["Distance"].default_value = 0.03
        links.new(coord.outputs["Object"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], wave.inputs["Vector"])
        links.new(wave.outputs["Fac"], node.inputs["Height"])
        links.new(node.outputs["Normal"], bs.inputs["Normal"])
    elif bump:
        tex = nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = bump_scale
        tex.inputs["Detail"].default_value = 3
        tex.inputs["Distortion"].default_value = 1.5
        node = nodes.new("ShaderNodeBump")
        node.inputs["Strength"].default_value = bump
        node.inputs["Distance"].default_value = 0.02
        links.new(tex.outputs["Fac"], node.inputs["Height"])
        links.new(node.outputs["Normal"], bs.inputs["Normal"])
    return m


def _prism(name, pts, z0, z1, material):
    n = len(pts)
    verts = [(x, y, z0) for x, y in pts] + [(x, y, z1) for x, y in pts]
    faces = [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    ob = b.mesh(name, verts, faces, material)
    return ob


def _ink_plane(name, image, z, rgb=(8, 8, 10)):
    """Source ink printed on a surface at height z (alpha-cut, exact source layout)."""
    m = _material(name + " ink", rgb, 0.7)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Cubic"
    mix = nodes.new("ShaderNodeMixShader")
    clear = nodes.new("ShaderNodeBsdfTransparent")
    links.new(tex.outputs["Alpha"], mix.inputs[0])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(nodes.get("Principled BSDF").outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes.get("Material Output").inputs["Surface"])
    coords = [(-6, -6, z), (6, -6, z), (6, 6, z), (-6, 6, z)]
    ob = b.mesh(name, coords, [(0, 1, 2, 3)], m)
    uv = ob.data.uv_layers.new()
    for i, q in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[i].uv = q
    return ob


def _world_bbox(ob):
    bpy.context.view_layer.update()
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    pts = [ob.matrix_world @ Vector(c) for c in ev.bound_box]
    return (min(p.x for p in pts), min(p.y for p in pts), max(p.x for p in pts), max(p.y for p in pts))


def _piped_text(name, body, bbox_px, z, material):
    """Cream icing lettering fitted to the source label's measured bounding box."""
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.size = 1.0
    cu.extrude = 0.012
    cu.bevel_depth = 0.014
    cu.bevel_resolution = 3
    cu.offset = 0.0
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(material)
    x, y, w, h = bbox_px
    tw, th = w * S, h * S
    cx, cy = xy((x + w / 2, y + h / 2))
    ob.location = (cx, cy, z)
    for _ in range(3):  # bevel adds a constant width, so refine the size twice
        x0, y0, x1, y1 = _world_bbox(ob)
        cu.size *= min(tw / (x1 - x0), 1.12 * th / (y1 - y0))
    x0, y0, x1, y1 = _world_bbox(ob)
    ob.location.x += cx - (x0 + x1) / 2
    ob.location.y += cy - (y0 + y1) / 2
    x0, y0, x1, y1 = _world_bbox(ob)
    return ob, dict(
        text=body,
        source_bbox=bbox_px,
        rendered_bbox_px=[round(512 + x0 / S, 1), round(512 - y1 / S, 1),
                          round((x1 - x0) / S, 1), round((y1 - y0) / S, 1)],
    )


def _mark_timeline(ob, P, api):
    """Visible exactly on the frames whose source annotation is non-empty."""
    shown = []
    for f, contours in enumerate(P["annotation"], 1):
        on = any(contours)
        api.set_visible(ob, on, f)
        if on:
            shown.append(f)
    return shown


def pie_fit(P: dict) -> dict:
    """Refit the pie centre, radius and wedge boundary angles from recovered polygons."""
    polys = [np.array(o.get("review_pie_polygon", o["polygon"]), float) for o in P["objects"]]
    allv = np.concatenate(polys)
    apex = []
    for i, p in enumerate(polys):
        others = [q for j, q in enumerate(polys) if j != i]
        score = [max(np.min(np.hypot(*(q - v).T)) for q in others) for v in p]
        apex.append(p[int(np.argmin(score))])
    c0 = np.mean(apex, 0)
    d = np.hypot(*(allv - c0).T)
    arc = allv[d > 0.85 * d.max()]
    A = np.c_[2 * arc, np.ones(len(arc))]
    sol = np.linalg.lstsq(A, (arc**2).sum(1), rcond=None)[0]
    c = sol[:2]
    R = float(math.sqrt(sol[2] + c @ c))
    spans = []
    for p in polys:
        v = p[np.hypot(*(p - c).T) > 0.3 * R]
        ang = np.degrees(np.arctan2(-(v[:, 1] - c[1]), v[:, 0] - c[0]))
        mid = math.degrees(math.atan2(np.sin(np.radians(ang)).mean(), np.cos(np.radians(ang)).mean()))
        u = (ang - mid + 180) % 360 - 180 + mid
        spans.append([float(u.min()), float(u.max())])
    order = sorted(range(len(spans)), key=lambda i: spans[i][0] % 360)
    bounds = {}
    for k, i in enumerate(order):  # shared boundary = mean of neighbouring edges
        j = order[(k + 1) % len(order)]
        end, start = spans[i][1], spans[j][0]
        gap = (start - end + 180) % 360 - 180
        bounds[(i, j)] = end + gap / 2
    wedges = []
    for k, i in enumerate(order):
        prev = order[k - 1]
        a0 = bounds[(prev, i)]
        a1 = bounds[(i, order[(k + 1) % len(order)])]
        a1 = a0 + ((a1 - a0) % 360)
        wedges.append(dict(index=i, a0=a0, a1=a1, share=(a1 - a0) / 360))
    wedges.sort(key=lambda w: w["index"])
    return dict(center_px=[float(c[0]), float(c[1])], radius_px=R, wedges=wedges)


def _wedge_pts(cx, cy, R, a0, a1, gap=0.0, step=1.0):
    """Wedge outline (world units) with its radial cut faces inset by ``gap``."""
    half = math.radians(a1 - a0) / 2
    bis = math.radians(a0) + half
    apex_r = gap / math.sin(half) if gap else 0.0
    da = math.degrees(math.asin(min(1.0, gap / R))) if gap else 0.0
    n = max(8, int((a1 - a0 - 2 * da) / step))
    arc = [
        (cx + R * math.cos(math.radians(t)), cy + R * math.sin(math.radians(t)))
        for t in np.linspace(a0 + da, a1 - da, n)
    ]
    return [(cx + apex_r * math.cos(bis), cy + apex_r * math.sin(bis))] + arc


def _colour_true_film():
    """Keep the recovered segment/point colours saturated (AgX washes pastels to grey)."""
    scene = bpy.context.scene
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -2.0


def _key_light(energy=2.0, elevation=40, azimuth=-35):
    """A low sun so piping, rims and pins cast short readable shadows."""
    sun = bpy.data.lights.new("Low window sun", "SUN")
    sun.energy, sun.angle = energy, math.radians(5)
    ob = bpy.data.objects.new("Low window sun", sun)
    bpy.context.collection.objects.link(ob)
    ob.rotation_euler = (math.radians(90 - elevation), 0, math.radians(azimuth))
    return ob


def cake_scene(P, m, api):
    _colour_true_film()
    _key_light(1.6, 42, -40)
    fit = pie_fit(P)
    cx, cy = xy(fit["center_px"])
    R = fit["radius_px"] * S
    text = PIE_TEXT[P["sample"]]
    alpha = _mask(P)
    H, W = alpha.shape
    yy, xx = np.mgrid[0:H, 0:W]
    ccx, ccy = fit["center_px"]
    dist = np.hypot(xx - ccx, yy - ccy)
    ang = np.degrees(np.arctan2(-(yy - ccy), xx - ccx))
    ink = alpha > 0.35
    title_box = _bbox(ink & (yy < ccy - fit["radius_px"] - 12))
    label_boxes = {}
    for w in fit["wedges"]:
        a = (ang - w["a0"]) % 360
        inside = ink & (dist < fit["radius_px"] - 14) & (dist > 20)
        inside &= (a > 4) & (a < (w["a1"] - w["a0"]) - 4)
        # drop pixels hugging the radial boundary lines
        for edge in (w["a0"], w["a1"]):
            e = math.radians(edge)
            perp = np.abs(-(xx - ccx) * math.sin(e) - (yy - ccy) * math.cos(e))
            along = (xx - ccx) * math.cos(e) - (yy - ccy) * math.sin(e)
            inside &= (perp > 8) | (along < 0)
        label_boxes[w["index"]] = _bbox(inside)
    wedge_text = {}
    for body, (px, py) in text["wedges"].items():
        i = min(
            label_boxes,
            key=lambda k: math.hypot(
                label_boxes[k][0] + label_boxes[k][2] / 2 - px,
                label_boxes[k][1] + label_boxes[k][3] / 2 - py,
            ),
        )
        wedge_text[i] = body
        share = next(w["share"] for w in fit["wedges"] if w["index"] == i)
        assert abs(100 * share - float(body.rstrip("%"))) < 0.6, (body, share)
    assert sorted(wedge_text) == sorted(label_boxes)

    table(m)
    slate = _material("Slate serving board", (38, 40, 44), 0.62, bump=0.25, bump_scale=3)
    b.box("Slate serving board", (0, 0, 0.06), (12.4, 12.4, 0.12), slate, bevel=0.05)
    top = 0.12
    drum = _material("Gold foil cake drum", (206, 164, 86), 0.32, metal=0.85, bump=0.1, bump_scale=40)
    b.cyl("Gold foil cake drum", (cx, cy, top + 0.015), R + 0.32, 0.03, drum, vertices=128)
    base = top + 0.03
    sponge = _material("Vanilla sponge crumb", (231, 196, 128), 0.85, bump=0.6, bump_scale=60)
    cake_top = base + 0.95
    wedge_report = []
    for w in fit["wedges"]:
        o = P["objects"][w["index"]]
        rgb = tuple(o["rgb"])
        frost = _material(f"Buttercream {rgb}", rgb, 0.45, rings=(cx, cy))
        filling = _material(f"Buttercream filling {rgb}", rgb, 0.5, sss=0.1)
        pts = _wedge_pts(cx, cy, R, w["a0"], w["a1"], gap=0.03)
        inner = _wedge_pts(cx, cy, R - 0.06, w["a0"], w["a1"], gap=0.03)
        z = base
        for label, height, mat_ in (
            ("sponge", 0.30, sponge), ("filling", 0.07, filling),
            ("sponge", 0.30, sponge), ("filling", 0.07, filling),
        ):
            _prism(f"Cake slice {w['index']} {label}", inner, z, z + height, mat_)
            z += height
        # coloured frosting coat: top layer plus the outer side of the slice
        _prism(f"Cake slice {w['index']} frosting top", pts, z, cake_top, frost)
        ring = pts[1:] + [
            (cx + (R - 0.06) * (px - cx) / R, cy + (R - 0.06) * (py - cy) / R) for px, py in pts[1:][::-1]
        ]
        _prism(f"Cake slice {w['index']} frosting side", ring, base, z, frost)
        # piped rosette border along the slice's rim, in its own colour
        rr = R - 0.2
        n = max(3, int(math.radians(w["a1"] - w["a0"]) * rr / 0.2))
        for t in np.linspace(w["a0"] + 2.6, w["a1"] - 2.6, n):
            b.sphere(
                f"Cake slice {w['index']} piped rosette",
                (cx + rr * math.cos(math.radians(t)), cy + rr * math.sin(math.radians(t)), cake_top + 0.02),
                0.1, frost, scale=(1, 1, 0.75),
            )
        # piped bead border around the base of the slice's outer side
        nb = max(3, int(math.radians(w["a1"] - w["a0"]) * (R + 0.03) / 0.19))
        for t in np.linspace(w["a0"] + 1.5, w["a1"] - 1.5, nb):
            b.sphere(
                f"Cake slice {w['index']} base border",
                (cx + (R + 0.03) * math.cos(math.radians(t)), cy + (R + 0.03) * math.sin(math.radians(t)), base + 0.07),
                0.095, frost, scale=(1, 1, 0.8),
            )
        wedge_report.append(dict(
            index=w["index"], rgb=list(rgb), text=wedge_text[w["index"]],
            angles_deg=[round(w["a0"], 2), round(w["a1"], 2)], share_pct=round(100 * w["share"], 2),
        ))
    cream = _material("Cream-white piping icing", (252, 248, 236), 0.38, bump=0.12, bump_scale=30, emission=0.35)
    lettering = []
    for i, body in sorted(wedge_text.items()):
        _, rep = _piped_text(f"Piped slice label {body}", body, label_boxes[i], cake_top + 0.005, cream)
        lettering.append(rep)
    _, rep = _piped_text("Piped title", text["title"], title_box, top + 0.002, cream)
    lettering.append(rep)

    silver = _material("Stainless cake server", (168, 170, 175), 0.38, metal=1.0)
    blade = b.box("Cake server blade", (4.35, -5.45, top + 0.012), (1.5, 0.62, 0.02), silver, bevel=0.01)
    blade.rotation_euler.z = math.radians(8)
    handle = _material("Walnut server handle", (92, 60, 38), 0.5)
    ob = b.box("Cake server handle", (2.55, -5.66, top + 0.07), (1.9, 0.24, 0.14), handle, bevel=0.06)
    ob.rotation_euler.z = math.radians(8)
    ob = b.box("Cake server neck", (3.5, -5.55, top + 0.04), (0.35, 0.1, 0.05), silver, bevel=0.02)
    ob.rotation_euler.z = math.radians(8)

    contours = [c for frame in P["annotation"] for c in frame if c]
    ann = np.array(contours[0], float)
    votes = {}
    for w in fit["wedges"]:
        a = (np.degrees(np.arctan2(-(ann[:, 1] - ccy), ann[:, 0] - ccx)) - w["a0"]) % 360
        votes[w["index"]] = int(((a <= (w["a1"] - w["a0"]) + 3) | (a >= 357)).sum())
    answer = max(votes, key=votes.get)
    wa = next(w for w in fit["wedges"] if w["index"] == answer)
    outline = _wedge_pts(cx, cy, R + 0.01, wa["a0"], wa["a1"], gap=0.0, step=0.5)
    red = _material("Red piping icing", (225, 8, 10), 0.3, emission=0.25)
    line = b.tube("Red icing answer outline", [(px, py, cake_top + 0.045) for px, py in outline + outline[:1]], 0.08, red)
    shown = _mark_timeline(line, P, api)
    largest = max(fit["wedges"], key=lambda w: w["share"])["index"]

    audit = dict(
        camera_spec=dict(
            location=(0.0, 0.15 - 30 * math.sin(math.radians(18)), 0.6 + 30 * math.cos(math.radians(18))),
            target=(0.0, 0.15, 0.6), projection="ORTHO", ortho_scale=12.2
        ),
        camera_tilt_deg=18.0,
        units_per_px=S,
        rendered_prompt=P["source_prompt"].replace("pie chart", "pie chart made as a sliced layer cake"),
        chart_type=P["chart_type"],
        source_objects=P["objects"],
        pie_fit=dict(center_px=[round(v, 2) for v in fit["center_px"]], radius_px=round(fit["radius_px"], 2)),
        cake_slices=wedge_report,
        piped_lettering=lettering,
        answer=dict(
            wedge_index=answer, text=wedge_text[answer], largest_share_wedge=largest,
            mark="red icing line tracing the wedge outline (two radial cuts + outer arc)",
            visible_frames=shown, annotation_votes=votes,
        ),
        typography="Cream icing lettering fitted to the source label boxes (no mesh over text)",
        scene_revision="g29-r3-cake",
    )
    return (-6.25, -6.25, 6.25, 6.25, 1.1), audit, "art_studio_2k.hdr", 0.65


def pins_scene(P, m, api):
    alpha = _mask(P)
    H, W = alpha.shape
    yy, xx = np.mgrid[0:H, 0:W]
    erased = []
    for o in P["objects"]:
        (px, py), (bw, bh) = o["center"], o["bbox"][2:]
        r = max(bw, bh) / 2 + 9
        alpha[np.hypot(xx - px, yy - py) < r] = 0
        erased.append(round(r, 1))
    alpha = _dilate(alpha, 1)
    ink = _ink_image("Scatter chart print", alpha)
    tilt_deg = 30.0
    tilt = math.radians(tilt_deg)

    b.box("Maple workbench", (0, 0, -0.2), (34, 34, 0.4), m["maple"], bevel=0.06)
    wood = _material("Oak board frame", (132, 92, 56), 0.55, bump=0.3, bump_scale=6)
    cork = _material("Corkboard", (184, 138, 92), 0.9, bump=0.9, bump_scale=120, speckle=((120, 82, 50), 90))
    b.box("Corkboard", (0, 0, 0.2), (12.9, 12.9, 0.4), cork, bevel=0.02)
    for sx, sy, w_, h_ in ((0, 6.62, 13.6, 0.36), (0, -6.62, 13.6, 0.36), (6.62, 0, 0.36, 13.6), (-6.62, 0, 0.36, 13.6)):
        b.box("Oak board frame", (sx, sy, 0.24), (w_, h_, 0.48), wood, bevel=0.04)
    paper_z = 0.4 + 0.004
    paper = _material("Printed chart paper", (246, 245, 240), 0.8, bump=0.05, bump_scale=200)
    b.box("Printed chart paper", (0, 0, 0.402), (12.0, 12.0, 0.004), paper, bevel=0)
    _ink_plane("Printed chart labels and axes", ink, paper_z + 0.0015)
    tape = _material("Masking tape", (226, 212, 170), 0.7)
    for tx, ty in ((-6.02, 6.02), (6.02, 6.02), (-6.02, -6.02), (6.02, -6.02)):
        ob = b.box("Masking tape corner", (tx, ty, paper_z + 0.002), (0.62, 0.24, 0.004), tape, bevel=0)
        ob.rotation_euler.z = math.radians(45 if tx * ty > 0 else -45)

    steel = _material("Pin needle steel", (120, 123, 130), 0.28, metal=1.0)
    needle_r, head_r, head_z = 0.03, 0.17, 0.72
    lean = head_z * math.tan(tilt)
    hole = _material("Pierced paper shadow", (70, 64, 58), 0.9)
    pins = []
    for i, o in enumerate(P["objects"]):
        x, y = xy(o["center"])
        head = _material(f"Map pin head {tuple(o['rgb'])}", o["rgb"], 0.18, coat=1.0)
        b.cyl(f"Map pin needle {i}", (x, y - lean, paper_z + (head_z - 0.25) / 2), needle_r, head_z + 0.25, steel, vertices=16)
        b.cyl(f"Map pin needle hole {i}", (x, y - lean, paper_z + 0.004), needle_r * 1.8, 0.008, hole, vertices=16)
        b.sphere(f"Map pin head {i}", (x, y - lean, paper_z + head_z), head_r, head)
        pins.append(dict(index=i, source_center=o["center"], head_on_ray_through_world_xy=[round(x, 4), round(y, 4)],
                         needle_entry_world_xy=[round(x, 4), round(y - lean, 4)], rgb=o["rgb"],
                         head_radius=head_r, needle_visible_length=round(head_z - head_r, 3)))

    red = _material("Red marker ink", (210, 16, 20), 0.55, emission=0.1)
    marks = []
    for contour in (c for frame in P["annotation"] for c in frame if c):
        xs, ys = [q[0] for q in contour], [q[1] for q in contour]
        box = [min(xs), min(ys), max(xs), max(ys)]
        if box in marks:
            continue
        marks.append(box)
    assert len(marks) == 1, marks
    x0, y0, x1, y1 = marks[0]
    (wx0, wy1), (wx1, wy0) = xy((x0, y0)), xy((x1, y1))
    t = 0.05
    parts = []
    for cxy, size in (
        (((wx0 + wx1) / 2, wy1), (wx1 - wx0 + t, t)),
        (((wx0 + wx1) / 2, wy0), (wx1 - wx0 + t, t)),
        ((wx0, (wy0 + wy1) / 2), (t, wy1 - wy0 + t)),
        ((wx1, (wy0 + wy1) / 2), (t, wy1 - wy0 + t)),
    ):
        parts.append(b.box("Red marker rectangle", (*cxy, paper_z + 0.0025), (*size, 0.002), red, bevel=0))
    for ob in parts:
        shown = _mark_timeline(ob, P, api)
    target_center = ((x0 + x1) / 2, (y0 + y1) / 2)
    answer = min(range(len(P["objects"])), key=lambda i: math.hypot(
        P["objects"][i]["center"][0] - target_center[0], P["objects"][i]["center"][1] - target_center[1]))
    highest = min(range(len(P["objects"])), key=lambda i: P["objects"][i]["center"][1])

    target = (0.0, xy((512, 452))[1], paper_z)
    loc = (0.0, target[1] - 30 * math.sin(tilt), paper_z + 30 * math.cos(tilt))
    _colour_true_film()
    _key_light(2.0, 50, -35)
    audit = dict(
        camera_spec=dict(location=loc, target=target, projection="ORTHO", ortho_scale=12.4),
        camera_tilt_deg=tilt_deg,
        units_per_px=S,
        rendered_prompt=P["source_prompt"].replace("scatter chart", "map-pin scatter chart on a corkboard"),
        chart_type=P["chart_type"],
        source_objects=P["objects"],
        pins=pins,
        printed_point_circles_erased_px=erased,
        answer=dict(
            object_index=answer, highest_physics_point=highest, source_rectangle_px=marks[0],
            mark="red marker rectangle on the paper at the source extents", visible_frames=shown,
        ),
        typography="Exact source label/axis mask, 1 px bolder, black ink on paper",
        scene_revision="g29-r3-pins",
    )
    return (-6.25, -6.25, 6.25, 6.25, 1.0), audit, "art_studio_2k.hdr", 0.65


BUILDERS = {"cake": cake_scene, "pins": pins_scene}
