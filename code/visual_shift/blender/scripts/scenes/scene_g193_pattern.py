"""G-193 (draw the next sized shape): the row, the designated area and the added piece."""

from __future__ import annotations

import render_designs as b
from scene_g193_state import STATE

AREA_LINE_RADIUS = 0.04
OUTLINE_RGB = (44, 29, 22)  # dark tempered chocolate, close to the abstract's black line


def shape_class(piece: dict) -> str:
    """Disc vs triangle from the fill of the recovered silhouette (pi/4=0.785 vs 0.5)."""
    return "disc" if float(piece["fill_fraction"]) > 0.68 else "triangle"


def prepare(P: dict) -> dict:
    """Replace the tracked objects with the six recovered pieces and attach the area."""
    rec = STATE.get(P.get("source_sha256"))
    if rec is None:
        raise KeyError(f"G-193 state has no entry for source {P.get('source_sha256')}")
    frames = int(P["frames"])
    assert rec["frames"] == frames, (rec["frames"], frames)
    ax0, ay0, ax1, ay1 = rec["area_px"]
    pieces = sorted(P["icing_pieces"], key=lambda q: q["center"][0])
    row = [q for q in pieces if q["center"][0] < ax0]
    added = [q for q in pieces if ax0 < q["center"][0] < ax1 and ay0 < q["center"][1] < ay1]
    assert len(row) == 5 and len(added) == 1, (len(row), len(added))
    classes = {shape_class(q) for q in pieces}
    assert len(classes) == 1, classes
    shape = classes.pop()
    rgb = list(P["source_palette"][1])  # the one shape colour of the source
    scale = rec["added_scale"]
    objects = []
    for i, q in enumerate(row):
        objects.append(
            {
                "id": f"row{i}",
                "shape": shape,
                "rgb": rgb,
                "center": q["center"],
                "size": q["size"],
                "polygon": q["polygon"],
                "visible": [True] * frames,
            }
        )
    q = added[0]
    objects.append(
        {
            "id": "added",
            "shape": shape,
            "rgb": rgb,
            "center": q["center"],
            "size": q["size"],
            "polygon": q["polygon"],
            "visible": [s > 0 for s in scale],
        }
    )
    P = dict(P)
    P["objects"] = objects
    P["designated_area"] = [ax0, ay0, ax1, ay1]
    sizes = [max(o["size"]) for o in objects]
    big = max(sizes[:5])

    def size_class(s: float) -> str:
        r = s / big  # the source uses 1.0 : 0.75 : 0.5
        return "large" if r > 0.875 else "medium" if r > 0.625 else "small"

    P["g193"] = {
        "shape_class": shape,
        "rgb": rgb,
        "row_sizes_px": sizes[:5],
        "row_pattern": [size_class(s) for s in sizes[:5]],
        "added_size_px": sizes[5],
        "added_size_class": size_class(sizes[5]),
        "added_centre_px": q["center"],
        "area_px": [ax0, ay0, ax1, ay1],
        "area_right_edge_in_source": False,
        "added_first_visible_frame": rec["added"]["first_visible_frame"],
        "added_full_size_frame": rec["added"]["full_size_frame"],
        "added_scale": scale,
        "area_style": "piped dark-chocolate outline on the bench",
    }
    return P


def bind(P: dict, card: dict, m: dict, api) -> list:
    """Draw the designated area and grow the added piece uniformly on the GT timing."""
    import bpy

    built = []
    ax0, ay0, ax1, ay1 = P["designated_area"]
    corners = [api.px(c) for c in ((ax0, ay0), (ax1, ay0), (ax1, ay1), (ax0, ay1))]
    z = AREA_LINE_RADIUS
    pts = [(x, y, z) for x, y in corners] + [(corners[0][0], corners[0][1], z)]
    choc = b.mat("Piped chocolate outline", OUTLINE_RGB, 0.32)
    built.append(b.tube("Designated area outline", pts, AREA_LINE_RADIUS, choc))
    idx = next(i for i, o in enumerate(P["objects"]) if o["id"] == "added")
    root = bpy.data.objects[f"Element {idx}"]
    for f, s in enumerate(P["g193"]["added_scale"]):
        k = max(float(s), 1e-3)
        root.scale = (k, k, k)
        root.keyframe_insert("scale", frame=f + 1)
    try:  # bookkeeping for validation only; never let it cost a render
        P["g193"]["screen"] = screen_boxes(P, api, corners)
    except Exception as exc:  # noqa: BLE001
        P["g193"]["screen_error"] = repr(exc)
    return built


def screen_boxes(P: dict, api, corners: list) -> dict:
    """Projected pixel boxes of every piece (at full size) and of the area outline."""
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    scene = bpy.context.scene
    cam = scene.camera
    res = scene.render.resolution_x, scene.render.resolution_y
    scene.frame_set(P["frames"])  # last frame: the added piece is at full size
    bpy.context.view_layer.update()

    def to_px(v) -> tuple[float, float]:
        c = world_to_camera_view(scene, cam, Vector(v))
        return c.x * res[0], (1 - c.y) * res[1]

    out = {"pieces": []}
    for i, o in enumerate(P["objects"]):
        root = bpy.data.objects[f"Element {i}"]
        pts = []
        for ch in root.children_recursive:
            if ch.type == "MESH":
                pts += [to_px(ch.matrix_world @ Vector(c)) for c in ch.bound_box]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        out["pieces"].append(
            {
                "id": o["id"],
                "bbox_px": [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))],
            }
        )
    quad = [to_px((x, y, 0.0)) for x, y in corners]
    out["area_quad_px"] = [[round(x, 1), round(y, 1)] for x, y in quad]
    scene.frame_set(1)
    return out
