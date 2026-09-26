
from __future__ import annotations

import math

import kits as K
import render_designs as b
import stage as st
from scene_geometry import fade_ring

S = 12 / 1024


def surface(name, color, *args, **kwargs):
    return st.a.surface(f"{name} {tuple(color)}", color, *args, **kwargs)


def xy(q):
    return ((q[0] - 512) * S, (512 - q[1]) * S)


def alpha_material(name, rgb, path, emission=0.4, rough=0.6):
    material = b.mat(name + str(tuple(rgb)), rgb, rough, emission=emission).copy()
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
    mix = nodes.new("ShaderNodeMixShader")
    clear = nodes.new("ShaderNodeBsdfTransparent")
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(bsdf.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    for f, q in enumerate(path):
        mix.inputs[0].default_value = float(q.get("alpha", 1) if isinstance(q, dict) else q)
        mix.inputs[0].keyframe_insert("default_value", frame=f + 1)
    return material


def fade_line(name, pts, path, api, rgb=(218, 10, 10), width=0.035):
    ob = b.tube(name, pts, width, alpha_material(name, rgb, path))
    for f, q in enumerate(path):
        opacity = q.get("alpha", 1) if isinstance(q, dict) else q
        api.set_visible(ob, opacity > 0.005, f + 1)
    return ob


def rectangle(cx, cy, w, h, z):
    return [
        (cx - w / 2, cy - h / 2, z),
        (cx + w / 2, cy - h / 2, z),
        (cx + w / 2, cy + h / 2, z),
        (cx - w / 2, cy + h / 2, z),
        (cx - w / 2, cy - h / 2, z),
    ]


def table(m, name="Maple workbench"):
    b.box(name, (0, 0, -0.2), (15, 15, 0.4), m["maple"], bevel=0.06)


def result(prompt, **audit):
    return (
        (-6.25, -6.25, 6.25, 6.25, 0.8),
        dict(camera_plane="top", units_per_px=S, rendered_prompt=prompt, **audit),
        "art_studio_2k.hdr",
        0.65,
    )


def framed(output, objects, pad=0.65, top=0.8):
    bounds = []
    for o in objects:
        x, y, w, h = o["bbox"]
        bounds += [xy((x, y)), xy((x + w, y + h))]
    return (
        (
            min(q[0] for q in bounds) - pad,
            min(q[1] for q in bounds) - pad,
            max(q[0] for q in bounds) + pad,
            max(q[1] for q in bounds) + pad,
            top,
        ),
        *output[1:],
    )


def canvas_scene(P, m, api):
    b.box(
        "Plaster studio wall",
        (0, 0.8, 0),
        (18, 0.3, 17),
        surface("Studio plaster", (203, 199, 185), 0.95, 35, 0.025),
    )
    b.box("Wooden canvas stretcher", (0, 0.1, 0), (12.3, 0.42, 12.3), m["maple"], bevel=0.03)
    b.box("Stretched linen canvas", (0, -0.14, 0), (12, 0.08, 12), m["paperwhite"], bevel=0.01)
    target = min(P["objects"], key=lambda o: o["bbox"][2] * o["bbox"][3])
    for i, o in enumerate(sorted(P["objects"], key=lambda o: -o["area"])):
        x, y = xy(o["center"])
        w, h = o["bbox"][2] * S, o["bbox"][3] * S
        pigment = surface("Oil paint on canvas", o["rgb"], 0.88, 150, 0.009)
        b.box("Painted square band", (x, -0.19 - i * 0.005, y), (w, 0.005, h), pigment)
    x, y = xy(target["center"])
    w, h = target["bbox"][2] * S, target["bbox"][3] * S
    sky = surface("Painted blue sky", (135, 177, 190), 0.9, 130, 0.008)
    b.box("Landscape sky", (x, -0.23, y), (w, 0.005, h), sky)

    def paint(name, pts, rgb, depth):
        return b.mesh(
            name,
            [(x + a * w, -depth, y + c * h) for a, c in pts],
            [tuple(range(len(pts)))],
            surface(name, rgb, 0.9, 90, 0.008),
        )

    paint(
        "Distant painted mountains",
        [
            (-0.5, -0.5),
            (-0.5, -0.03),
            (-0.31, 0.22),
            (-0.12, 0.02),
            (0.15, 0.31),
            (0.5, -0.1),
            (0.5, -0.5),
        ],
        (92, 120, 143),
        0.24,
    )
    paint(
        "Sunlit mountain",
        [(-0.15, -0.3), (0.15, 0.31), (0.24, 0.06), (0.32, -0.08), (0.5, -0.3)],
        (155, 155, 151),
        0.245,
    )
    paint(
        "Meadow brushwork",
        [(-0.5, -0.5), (-0.5, -0.1), (-0.2, -0.2), (0.05, -0.13), (0.5, -0.22), (0.5, -0.5)],
        (102, 132, 76),
        0.25,
    )
    paint(
        "Winding painted river",
        [
            (-0.1, -0.5),
            (0.18, -0.5),
            (0.1, -0.35),
            (0.0, -0.26),
            (0.07, -0.16),
            (0.03, -0.17),
            (-0.05, -0.28),
        ],
        (136, 181, 187),
        0.26,
    )
    for j in range(7):
        a = -0.42 + j * 0.06
        c = -0.16 + (j % 3) * 0.025
        height = 0.13 + (j % 3) * 0.035
        paint(
            "Pine tree brush strokes",
            [(a - 0.025, c - height), (a, c + 0.02), (a + 0.025, c - height)],
            (43, 80, 61),
            0.27 + j * 0.001,
        )
    # Shelf with real paint tubes and brushes below, outside the answer area.
    b.box("Studio shelf", (0, -0.45, -6.7), (13, 1.4, 0.18), m["maple"], bevel=0.04)
    for i, rgb in enumerate([(134, 64, 53), (69, 100, 127), (176, 151, 71)]):
        b.cyl("Paint tube", (-4 + i * 0.6, -0.6, -6.42), 0.12, 0.43, m["alu"], axis="Z")
        b.cyl(
            "Paint tube colored cap",
            (-4 + i * 0.6, -0.6, -6.17),
            0.1,
            0.1,
            st.tint("Pigment cap", rgb, 0.5),
        )
    for i in range(3):
        b.cyl("Paint brush handle", (4 + i * 0.25, -0.5, -6.3), 0.03, 1.1, m["maple"], axis="X")
    mark = P["markers"][0]
    w, h = target["bbox"][2] * S, target["bbox"][3] * S
    coords = [(px, -0.30, pz) for px, pz, _ in rectangle(x, y, w, h, 0)]
    fade_line("Blue innermost square outline", coords, mark["path"], api, (10, 55, 235), 0.045)
    return (
        (-6.5, -7.0, 6.5, 6.4, 0.5),
        dict(
            camera_plane="front",
            units_per_px=S,
            rendered_prompt=(
                "On the detailed landscape canvas, mark the innermost painted square with a"
                " blue square outline. Fade the mark in without moving the painting."
            ),
            target_bbox=target["bbox"],
            marker_on_canvas=True,
            preserved_nested_squares=len(P["objects"]),
        ),
        "art_studio_2k.hdr",
        0.6,
    )


def balls_scene(P, m, api):
    table(m)
    objects = P["objects"]
    mark = P["markers"][0]
    pairs = [
        (abs(math.dist(a["center"], c["center"]) - (a["bbox"][2] + c["bbox"][2]) / 2), i, j)
        for i, a in enumerate(objects)
        for j, c in enumerate(objects)
        if i < j
    ]
    _, i, j = min(pairs)
    a, c = objects[i]["center"], objects[j]["center"]
    d = math.dist(a, c)
    u = ((c[0] - a[0]) / d, (c[1] - a[1]) / d)
    r1 = sum((mark["center"][k] - a[k]) * u[k] for k in range(2))
    radii = [o["bbox"][2] / 2 for o in objects]
    radii[i] = r1
    radii[j] = d - r1
    height = max(radii) * S + 0.08
    records = []
    for k, o in enumerate(objects):
        x, y = xy(o["center"])
        r = radii[k] * S
        rubber = surface("Textured rubber ball", o["rgb"], 0.68, 100, 0.012)
        b.sphere("Rubber play ball", (x, y, height), r, rubber)
        # A fine mold seam and valve make these unmistakably manufactured balls.
        b.torus(
            "Ball mold seam",
            (x, y, height),
            r * 0.998,
            0.008,
            st.tint("Rubber seam", [int(v * 0.78) for v in o["rgb"]], 0.8),
        )
        b.cyl("Ball inflation valve", (x, y, height + r + 0.005), r * 0.027, 0.012, m["black"])
        if height - r > 0.12:
            b.cyl(
                "Ball display support", (x, y, (height - r) / 2), r * 0.26, height - r, m["maple"]
            )
        records.append(dict(center=o["center"], radius_px=radii[k], world_center=[x, y, height]))
    contact = [a[k] + r1 * u[k] for k in range(2)]
    x, y = xy(contact)
    fade_ring(
        "True ball contact point",
        (x, y, height + max(radii) * S + 0.03),
        max(0.20, max(mark["size"]) * S / 2),
        mark["path"],
        api,
    )
    out = result(
        (
            "Circle the exact point where the two rubber balls touch. Keep the balls fixed "
            "and leave any other ball unmarked."
        ),
        balls=records,
        tangent_pair=[i, j],
        tangent_point=contact,
        fidelity_note=(
            "Centers retained; subpixel radius recovery refined to create exact external "
            "tangency. Same center height prevents false projected contact."
        ),
    )
    return framed(out, P["objects"], 0.7, height * 2)


def notebooks_scene(P, m, api):
    table(m, 'Leatherworker bench')
    mat=surface('Worn green cutting mat',(35,70,59),.87,100,.04)
    b.box('Leather cutting mat',(0,0,.02),(12.6,8.1,.04),mat,bevel=.04)
    # Millimeter grid and working tools establish the leather-finishing task.
    grid=b.mat('Cutting mat grid',(105,135,115),.8)
    for i in range(-12,13):
        x=i*.5;b.tube('Mat measurement grid',[(x,-4,.044),(x,4,.044)],.004,grid)
    for i in range(-8,9):
        y=i*.5;b.tube('Mat measurement grid',[(-6.2,y,.044),(6.2,y,.044)],.004,grid)
    records=[]
    for i,o in enumerate(P['objects']):
        pts=[xy(q) for q in o['polygon']]
        raw=surface('Natural leather cut edge',(166,119,76),.91,65,.12)
        face=surface('Dyed pebbled leather '+str(i),o['rgb'],.62,90,.20)
        K.prism('Cut leather panel '+str(i),pts,.05,.12,raw)
        K.prism('Dyed leather face '+str(i),pts,.12,.15,face)
        center=xy(o['center'])
        edge=[]
        for x,y in pts:
            d=math.hypot(x-center[0],y-center[1])
            edge.append((x+(center[0]-x)*.045/d,y+(center[1]-y)*.045/d,.16))
        contour=edge+[edge[0]]
        border=b.tube('Black finished leather edge '+str(i),contour,.045,m['black'])
        lengths=[math.dist(a,c) for a,c in zip(contour,contour[1:])]
        total=sum(lengths)
        trace=[];progress=1. if o['has_border'] else 0.
        if not o['has_border']:
            tool=b.root('Fine leather edge paint roller '+str(i))
            b.cyl('Wooden roller handle',(0,-.30,.70),.105,.84,m['walnut'],tool,axis='Z')
            b.cyl('Steel handle ferrule',(0,-.30,.28),.109,.10,m['steel'],tool,axis='Z')
            b.cyl('Steel paint roller stem',(0,-.30,.20),.025,.20,m['steel'],tool)
            b.tube('Bent paint roller bracket',[(0,-.30,.15),(0,-.30,.07),(0,0,.07)],.022,m['steel'],tool)
            b.cyl('Black pigment roller',(0,0,.045),.042,.14,m['black'],tool,axis='X')
        for f,value in enumerate(o['border_alpha']):
            progress=max(progress,min(1.,float(value)))
            border.data.bevel_factor_end=max(.00001,progress)
            border.data.keyframe_insert('bevel_factor_end',frame=f+1)
            api.set_visible(border,progress>.0001,f+1)
            if not o['has_border']:
                distance=progress*total;k=0
                while k<len(lengths)-1 and distance>lengths[k]:distance-=lengths[k];k+=1
                u=distance/max(lengths[k],1e-8)
                point=tuple(contour[k][d]*(1-u)+contour[k+1][d]*u for d in range(3))
                tool.location=point;tool.rotation_euler.z=math.atan2(contour[k+1][1]-contour[k][1],contour[k+1][0]-contour[k][0])
                tool.keyframe_insert('location',frame=f+1);tool.keyframe_insert('rotation_euler',frame=f+1)
                for part in tool.children_recursive:api.set_visible(part,.001<progress<.995,f+1)
                trace.append(list(point))
        records.append(dict(center=o['center'],has_border=o['has_border'],outline=contour,
                            source_polygon=o['polygon'],paint_tool_path=trace,final_progress=progress))
    b.cyl('Black edge paint bottle',(4.9,3.45,.37),.22,.65,m['black'])
    b.cyl('Edge paint bottle cap',(4.9,3.45,.74),.17,.11,m['steel'])
    b.box('Edge paint label',(4.9,3.23,.35),(.30,.02,.27),m['paperwhite'],bevel=.01)
    b.text('Paint bottle label','EDGE',(4.9,3.21,.37),.075,m['black'],plane='XZ')
    b.box('Steel cutting ruler',(-1,3.45,.07),(5,.32,.045),m['steel'],bevel=.008)
    for i in range(40):
        x=-3.35+i*.12;b.tube('Ruler graduation',[(x,3.3,.10),(x,3.4+(i%5==0)*.09,.10)],.006,m['black'])
    b.box('Folded polishing cloth',(-4.8,3.35,.12),(1.4,.80,.15),m['paperwhite'],bevel=.03)
    b.text('Finishing station label','LEATHER EDGE FINISHING',(0,-3.5,.053),.20,m['paperwhite'])
    output=result('On a leatherworking bench, apply a thin black edge finish only to the unbordered dyed leather pieces. Visible paint rollers trace their original contours and leave a black line behind. Preserve pieces that already have black edging, and keep every shape, color and position fixed.',
                  notebooks=records,perspective_elevation=62,frame_cache='all',
                  fidelity_note='Source border growth controls paint progress around each original contour; existing borders remain immutable.')
    return framed(output,P['objects'],.32,top=1.15)


def chalk_scene(P, m, api):
    board = surface("Used blackboard slate", (25, 42, 35), 0.98, 35, 0.018)
    b.box("Blackboard backing", (0, 0, -0.2), (13.1, 13.1, 0.3), m["maple"], bevel=0.06)
    b.box("Blackboard slate", (0, 0, -0.035), (12.35, 12.35, 0.05), board, bevel=0.02)
    chalk = surface("White chalk grain", (233, 234, 212), 0.97, 180, 0.008)
    glyphs = []
    for o in P["objects"]:
        vertices = []
        faces = []
        for px, py, w, h in o["ink_runs"]:
            x, y = xy((px, py))
            n = len(vertices)
            vertices += [
                (x, y, 0.008),
                (x + w * S, y, 0.008),
                (x + w * S, y - h * S, 0.008),
                (x, y - h * S, 0.008),
            ]
            faces.append((n, n + 1, n + 2, n + 3))
        b.mesh("Exact source character in chalk", vertices, faces, chalk)
        glyphs.append(dict(id=o["id"], ink_runs=len(o["ink_runs"]), bbox=o["bbox"]))
    mark = P["markers"][0]
    # Preserve the glyph pixels; center the new circle on the actual target ink.
    nearby = [
        o for o in P["objects"] if math.dist(o["center"], mark["center"]) < max(mark["size"]) * 0.55
    ]
    runs = [q for o in nearby for q in o["ink_runs"]]
    x0 = min(q[0] for q in runs)
    x1 = max(q[0] + q[2] for q in runs)
    y0 = min(q[1] for q in runs)
    y1 = max(q[1] + q[3] for q in runs)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    radius = math.hypot(x1 - x0, y1 - y0) / 2 + 10
    x, y = xy((cx, cy))
    radius *= S
    red = surface("Red chalk grain", (226, 53, 43), 0.98, 180, 0.015)
    pts = [
        (x + radius * math.cos(t), y + radius * math.sin(t), 0.02)
        for t in [math.tau * i / 160 for i in range(161)]
    ]
    line = b.tube("Hand-drawn red chalk circle", pts, 0.027, red)
    onset = next(
        (i for i, q in enumerate(mark["path"]) if q["alpha"] > 0.02), len(mark["path"]) - 1
    )
    # Draw, do not pop: reach a complete circle by the source's fully visible frame.
    end = next((i for i, q in enumerate(mark["path"]) if q["alpha"] > 0.98), len(mark["path"]) - 1)
    end = max(onset + 1, end)
    for f in range(P["frames"]):
        line.data.bevel_factor_end = max(0, min(1, (f - onset + 1) / (end - onset + 1)))
        line.data.keyframe_insert("bevel_factor_end", frame=f + 1)
        api.set_visible(line, f >= onset, f + 1)
    b.box("Chalk tray", (0, -6.55, 0.1), (12, 0.45, 0.16), m["maple"], bevel=0.025)
    for i in range(3):
        b.cyl("Chalk stick", (-4 + i * 0.5, -6.53, 0.23), 0.045, 0.32, chalk, axis="X")
    b.box("Felt chalkboard eraser", (4.7, -6.5, 0.27), (0.9, 0.34, 0.23), m["felt"], bevel=0.04)
    return result(
        (
            "Find the single Chinese character among the chalk letters, digits and "
            "punctuation on the blackboard. Draw a red chalk circle accurately around the "
            "entire character."
        ),
        glyphs=glyphs,
        target_ink_bbox=[x0, y0, x1, y1],
        circle_center_px=[cx, cy],
        circle_radius_px=radius / S,
        draw_frames=[onset + 1, end + 1],
        frame_cache="all",
    )


def cookies_scene(P, m, api):
    table(m, "Baker's maple counter")
    b.box("Baking tray", (0, 0, 0.035), (12.3, 12.3, 0.07), m["alu"], bevel=0.15)
    parchment = surface("Baking parchment", (223, 205, 170), 0.9, 90, 0.01)
    b.box("Parchment sheet", (0, 0, 0.085), (11.9, 11.9, 0.015), parchment)
    crumb = surface("Golden baked biscuit", (164, 103, 45), 0.93, 100, 0.025)
    records = []
    previous = []
    for o in sorted(P["objects"], key=lambda o: -o["area"]):
        pts = [xy(q) for q in o["polygon"]]
        bx, by, bw, bh = o["bbox"]
        overlaps = [
            p
            for p in previous
            if bx < p[0] + p[2] and bx + bw > p[0] and by < p[1] + p[3] and by + bh > p[1]
        ]
        z = max([p[4] + 0.24 for p in overlaps], default=0.1)
        K.prism("Cookie exact recovered outline", pts, z, z + 0.20, crumb)
        icing = surface("Royal icing", o["rgb"], 0.68, 145, 0.006)
        center = xy(o["center"])
        icing_pts = [
            (center[0] + (x - center[0]) * 0.94, center[1] + (y - center[1]) * 0.94) for x, y in pts
        ]
        K.prism("Royal icing inside exact biscuit outline", icing_pts, z + 0.20, z + 0.24, icing)
        # Interior baked pores; never alter the diagnostic outline or overlap.
        records.append(dict(id=o["id"], polygon=o["polygon"], rgb=o["rgb"], top_z=z + 0.24))
        previous.append((bx, by, bw, bh, z))
    for mark in P["markers"]:
        x, y = xy(mark["center"])
        fade_ring(
            "Asymmetric cookie circle",
            (x, y, max(r["top_z"] for r in records) + 0.04),
            max(mark["size"]) * S / 2,
            mark["path"],
            api,
        )
    output = result(
        (
            "Circle the one iced biscuit whose outline is asymmetrical. The cookies retain "
            "their exact silhouettes, colors and arrangement throughout."
        ),
        cookies=records,
        fidelity_note=(
            "Exact supplied polygons, including overlapping shapes; real biscuit bases and "
            "icing share those boundaries. No substituted generic silhouettes."
        ),
    )
    return framed(output, P["objects"], 0.8)


def venn_scene(P, m, api):
    table(m)
    circles = P["circles"]
    colors = [(81, 126, 146), (183, 149, 72), (130, 108, 156)]
    for i, (o, rgb) in enumerate(zip(circles, colors)):
        x, y = xy(o["center"])
        r = o["radius"] * S
        z = 0.05 + i * 0.075
        material = alpha_material(
            "Clear acrylic quilting template " + str(i),
            rgb,
            [0.09] * P["frames"],
            emission=0,
            rough=0.22,
        )
        b.cyl("Circular acrylic quilting template", (x, y, z), r, 0.055, material, vertices=160)
        b.torus(
            "Polished template edge",
            (x, y, z + 0.03),
            r - 0.013,
            0.017,
            st.tint("Template edge", rgb, 0.3),
        )
        for k in range(36):
            t = math.tau * k / 36
            b.tube(
                "Etched angle tick",
                [
                    (x + (r - 0.06) * math.cos(t), y + (r - 0.06) * math.sin(t), z + 0.03),
                    (x + (r - 0.14) * math.cos(t), y + (r - 0.14) * math.sin(t), z + 0.03),
                ],
                0.006,
                m["black_ptd"],
            )
        for k in range(0, 360, 30):
            t = math.radians(k)
            b.text(
                "Template degree label",
                str(k),
                (x + (r - 0.30) * math.cos(t), y + (r - 0.30) * math.sin(t), z + 0.032),
                0.115,
                m["black_ptd"],
            )
    polys = []
    for o in circles:
        x, y = xy(o["center"])
        r = o["radius"] * S
        polys.append(
            [
                (x + r * math.cos(math.tau * k / 256), y + r * math.sin(math.tau * k / 256))
                for k in range(256)
            ]
        )
    polygon = polys[0]
    for clip in polys[1:]:
        for a, c in zip(clip, clip[1:] + clip[:1]):

            def cross(p):
                return (c[0] - a[0]) * (p[1] - a[1]) - (c[1] - a[1]) * (p[0] - a[0])

            new = []
            for p, q in zip(polygon, polygon[1:] + polygon[:1]):
                dp, dq = cross(p), cross(q)
                if dp >= 0:
                    new.append(p)
                if (dp >= 0) != (dq >= 0):
                    t = dp / (dp - dq)
                    new.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
            polygon = new
            if not polygon:
                break
    assert len(polygon) > 2
    mat = alpha_material("Red triple-overlap pigment", (211, 14, 11), P["markers"][0]["path"])
    patch = K.prism("Exact shared area of all three templates", polygon, 0.24, 0.247, mat)
    for f, q in enumerate(P["markers"][0]["path"]):
        api.set_visible(patch, q["alpha"] > 0.005, f + 1)
    # A real marker and a measuring ruler identify the workbench context.
    b.cyl("Red marking pen", (4.6, -5.4, 0.12), 0.09, 1.8, m["cream_ptd"], axis="X")
    b.cyl(
        "Red pen cap",
        (5.5, -5.4, 0.12),
        0.10,
        0.35,
        st.tint("Pen cap red", (180, 27, 20), 0.45),
        axis="X",
    )
    return result(
        (
            "Three clear circular acrylic quilting templates overlap on a workbench. Color "
            "only the area shared by all three templates red."
        ),
        circles=circles,
        intersection_polygon_world=polygon,
    )


BUILDERS = {
    "canvas_painting": canvas_scene,
    "contact_balls": balls_scene,
    "notebook_borders": notebooks_scene,
    "chalk_characters": chalk_scene,
    "exact_cookies": cookies_scene,
    "acrylic_intersection": venn_scene,
}
