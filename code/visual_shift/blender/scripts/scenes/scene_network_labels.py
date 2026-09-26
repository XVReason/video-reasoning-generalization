"""G-31 marked_network: collision-free endpoint labels and source-faithful endpoint colours."""

from __future__ import annotations

import math

DIRECTIONS = (
    ("top", 0, 1),
    ("right", 1, 0),
    ("bottom", 0, -1),
    ("left", -1, 0),
    ("top_right", 1, 1),
    ("bottom_right", 1, -1),
    ("bottom_left", -1, -1),
    ("top_left", -1, 1),
)
GAPS = (0.10, 0.22, 0.38, 0.60)
MARGIN = 0.07
BOARD_HALF = 6.15  # the 12.3-unit road-network base
BOARD_INSET = 0.12

GOAL_RGB = (160, 6, 18)
START_RGB = (14, 118, 22)
AGENT_RGB = (40, 16, 140)
ENDPOINT_RADIUS = 0.33
LABEL_SIZE = 0.30
CART_HALF = (0.255, 0.195)


def point_rect_dist(p, rect):
    x0, y0, x1, y1 = rect
    dx = max(x0 - p[0], 0.0, p[0] - x1)
    dy = max(y0 - p[1], 0.0, p[1] - y1)
    return math.hypot(dx, dy)


def point_seg_dist(p, a, c):
    ax, ay = a
    dx, dy = c[0] - ax, c[1] - ay
    dd = dx * dx + dy * dy
    t = 0.0 if dd == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / dd))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def _cross(o, a, c):
    return (a[0] - o[0]) * (c[1] - o[1]) - (a[1] - o[1]) * (c[0] - o[0])


def _segments_cross(p1, p2, q1, q2):
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)


def seg_rect_dist(a, c, rect):
    x0, y0, x1, y1 = rect
    if point_rect_dist(a, rect) == 0 or point_rect_dist(c, rect) == 0:
        return 0.0
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for i in range(4):
        if _segments_cross(a, c, corners[i], corners[(i + 1) % 4]):
            return 0.0
    return min(
        point_rect_dist(a, rect),
        point_rect_dist(c, rect),
        *(point_seg_dist(q, a, c) for q in corners),
    )


def rect_rect_dist(r, q):
    dx = max(q[0] - r[2], 0.0, r[0] - q[2])
    dy = max(q[1] - r[3], 0.0, r[1] - q[3])
    return math.hypot(dx, dy)


def clearance(rect, obstacles):
    """Smallest (distance - radius) from `rect` to any obstacle, with the obstacle's name."""
    best, who = math.inf, None
    for ob in obstacles:
        kind = ob["kind"]
        if kind == "segment":
            d = seg_rect_dist(ob["a"], ob["b"], rect) - ob["radius"]
        elif kind == "circle":
            d = point_rect_dist(ob["center"], rect) - ob["radius"]
        else:
            d = rect_rect_dist(rect, ob["rect"])
        if d < best:
            best, who = d, ob["name"]
    return best, who


def board_ok(rect):
    lim = BOARD_HALF - BOARD_INSET
    return rect[0] >= -lim and rect[2] <= lim and rect[1] >= -lim and rect[3] <= lim


def candidate_rect(center, radius, extent, direction, gap):
    """Axis-aligned label box beside a disc: nearest box edge/corner sits `gap` off the rim."""
    _, sx, sy = direction
    w, h = extent[1] - extent[0], extent[3] - extent[2]
    cx, cy = center
    if sx and sy:
        k = (radius + gap) / math.sqrt(2)
        x0 = cx + k if sx > 0 else cx - k - w
        y0 = cy + k if sy > 0 else cy - k - h
    elif sx:
        x0 = cx + radius + gap if sx > 0 else cx - radius - gap - w
        y0 = cy - h / 2
    else:
        x0 = cx - w / 2
        y0 = cy + radius + gap if sy > 0 else cy - radius - gap - h
    return (x0, y0, x0 + w, y0 + h)


def shifted(rect, center, radius, side, step=0.08):
    """Slide a top/bottom box sideways (or a left/right box up/down) along the disc rim."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    limit = w / 2 if side in ("top", "bottom") else h / 2 + radius
    out = []
    k = 1
    while k * step <= limit + 1e-9:
        d = k * step
        if side in ("top", "bottom"):
            out += [
                (f"{side}_leftward", (x0 - d, y0, x1 - d, y1), d),
                (f"{side}_rightward", (x0 + d, y0, x1 + d, y1), d),
            ]
        else:
            out += [
                (f"{side}_upper", (x0, y0 + d, x1, y1 + d), d),
                (f"{side}_lower", (x0, y0 - d, x1, y1 - d), d),
            ]
        k += 1
    return out


def candidates(center, radius, extent, gap):
    base = [(d[0], candidate_rect(center, radius, extent, d, gap)) for d in DIRECTIONS]
    slides = [row for side, rect in base[:4] for row in shifted(rect, center, radius, side)]
    slides.sort(key=lambda row: row[2])
    return base + [(side, rect) for side, rect, _ in slides]


def place(center, radius, extent, obstacles):
    tried = []
    for gap in GAPS:
        for side, rect in candidates(center, radius, extent, gap):
            clear, who = clearance(rect, obstacles)
            on_board = board_ok(rect)
            row = dict(
                side=side,
                gap=gap,
                rect=rect,
                clearance=clear,
                nearest=who,
                on_board=on_board,
                clear=on_board and clear >= MARGIN,
            )
            tried.append(row)
            if row["clear"]:
                return row, tried
    fallback = max((t for t in tried if t["on_board"]), key=lambda t: t["clearance"])
    return fallback, tried


def obstacles_for(nodes, radii, edges, path, extra=()):
    """World-space obstacles: rods+arrowheads, discs, every trolley pose, the trail."""
    obs = []
    for e in edges:
        obs.append(
            dict(
                kind="segment",
                a=nodes[e["a"]],
                b=nodes[e["b"]],
                radius=0.15,
                name=f"rod {e['a']}->{e['b']}",
            )
        )
    for i, (c, r) in enumerate(zip(nodes, radii)):
        obs.append(dict(kind="circle", center=c, radius=r, name=f"disc {i}"))
    hx, hy = CART_HALF
    for f, q in enumerate(path):
        obs.append(
            dict(
                kind="rect",
                rect=(q[0] - hx, q[1] - hy, q[0] + hx, q[1] + hy),
                name=f"trolley frame {f + 1}",
            )
        )
        if f and math.dist(q, path[f - 1]) > 1e-6:
            obs.append(dict(kind="segment", a=path[f - 1], b=q, radius=0.06, name=f"trail {f}"))
    obs.extend(extra)
    return obs


def layout_labels(nodes, radii, edges, path, labels):
    """Place `labels` = [(node_index, text, local_extent)] without overlaps, in order."""
    placed = []
    for node, text, extent in labels:
        own = [o for o in obstacles_for(nodes, radii, edges, path) if o["name"] != f"disc {node}"]
        others = [dict(kind="rect", rect=p["rect"], name=f"label {p['text']}") for p in placed]
        row, tried = place(nodes[node], radii[node], extent, own + others)
        placed.append(dict(row, node=node, text=text, candidates_tried=len(tried)))
    return placed


def matte(name, rgb, rough=0.7, specular=0.04):
    """Principled matte paint with a weak specular lobe (the enamel reflected the softbox)."""
    import render_designs as b

    material = b.mat(name, rgb, rough)
    bsdf = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Specular IOR Level"].default_value = specular
    return material


def text_extent(ob):
    """Local XY bounds of an evaluated text object (location at its origin, no rotation)."""
    import bpy

    bpy.context.view_layer.update()
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    ev.to_mesh_clear()
    return (min(xs), max(xs), min(ys), max(ys))


def build_labels(P, xy, material):
    """Create START / DESTINATION text, place each clear of everything, return the audit."""
    import render_designs as b

    ends = (P["start_node"], P["goal_node"])
    nodes = [xy(q) for q in P["nodes"]]
    radii = [ENDPOINT_RADIUS if i in ends else 0.24 for i in range(len(nodes))]
    path = [xy(q) for q in P["objects"][0]["path"]]
    objects, specs = [], []
    for node, word in zip(ends, ("START", "DESTINATION")):
        ob = b.text("Route endpoint", word, (0, 0, 0.075), LABEL_SIZE, material)
        ob.data.offset = 0.010  # heavier strokes for legibility from the top camera
        objects.append(ob)
        specs.append((node, word, text_extent(ob)))
    placed = layout_labels(nodes, radii, P["edges"], path, specs)
    audit = []
    for ob, row, (_, _, ext) in zip(objects, placed, specs):
        ob.location = (row["rect"][0] - ext[0], row["rect"][1] - ext[2], 0.075)
        audit.append(
            dict(
                text=row["text"],
                node=row["node"],
                side=row["side"],
                gap=row["gap"],
                rect_world=[round(v, 4) for v in row["rect"]],
                clearance_world=round(row["clearance"], 4),
                nearest=row["nearest"],
                clear=row["clear"],
                candidates_tried=row["candidates_tried"],
            )
        )
    return audit
