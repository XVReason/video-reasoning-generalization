
from __future__ import annotations

import base64
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path

import bpy
import kits as K
import render_designs as b
import stage as st
from scene_objects import S, alpha_material, fade_line, rectangle, result, surface, table, xy


def card_options(api) -> dict:
    """Return this render's staging card; scene builders receive only (P, m, api)."""
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []

    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv[:-1] else None

    design = value("--design")
    default = Path(getattr(api, "ROOT", ".")) / "configs/scenes/cards.json"
    cards = Path(value("--cards") or default)
    if design is None or not cards.exists():
        return {}
    return json.loads(cards.read_text())["cards"].get(design, {})


TOOL_Z = {0: (0.01, 0.296), 1: (-0.005, 0.216), 2: (0.03, 0.20)}


def tool(root, size, rgb, kind, m, stamp=True):
    paint = st.tint("Tool handle", rgb, 0.45, noise=0.03)
    if kind == 0:
        # A carpenter's hammer, including ferrule, steel striking face and claw.
        pts = [
            (-0.12, -0.50),
            (0.12, -0.50),
            (0.10, 0.29),
            (0.40, 0.29),
            (0.40, 0.48),
            (-0.38, 0.48),
            (-0.30, 0.29),
            (-0.10, 0.29),
        ]
        b.box("Hammer wood handle", (0, -0.1, 0.10), (0.20, 0.8, 0.17), paint, root, bevel=0.045)
        b.box(
            "Hammer steel head", (0, 0.37, 0.15), (0.74, 0.21, 0.25), m["steel"], root, bevel=0.04
        )
        b.box(
            "Hammer striking face",
            (0.38, 0.37, 0.15),
            (0.08, 0.25, 0.28),
            m["steel"],
            root,
            bevel=0.02,
        )
        b.box("Hammer claw slot", (-0.29, 0.41, 0.29), (0.18, 0.045, 0.012), m["black"], root)
    elif kind == 1:
        pts = [
            (-0.13, -0.5),
            (0.13, -0.5),
            (0.15, -0.06),
            (0.035, 0.01),
            (0.035, 0.42),
            (0.09, 0.5),
            (-0.09, 0.5),
            (-0.035, 0.42),
            (-0.035, 0.01),
            (-0.15, -0.06),
        ]
        b.box(
            "Screwdriver molded grip", (0, -0.29, 0.1), (0.27, 0.44, 0.21), paint, root, bevel=0.07
        )
        b.cyl("Screwdriver steel shaft", (0, 0.20, 0.10), 0.037, 0.54, m["steel"], root, axis="Y")
        b.box(
            "Slotted screwdriver blade",
            (0, 0.47, 0.10),
            (0.12, 0.10, 0.03),
            m["steel"],
            root,
            bevel=0.008,
        )
        for x in (-0.08, 0, 0.08):
            b.box(
                "Grip flute", (x, -0.29, 0.21), (0.014, 0.30, 0.012), m["black"], root, bevel=0.005
            )
    else:
        pts = [
            (-0.09, -0.5),
            (0.09, -0.5),
            (0.10, 0.24),
            (0.25, 0.31),
            (0.25, 0.49),
            (0.10, 0.49),
            (0.10, 0.37),
            (-0.10, 0.37),
            (-0.10, 0.49),
            (-0.25, 0.49),
            (-0.25, 0.31),
            (-0.10, 0.24),
        ]
        K.prism("Open-ended steel wrench", pts, 0.04, 0.16, m["steel"], root)
        b.box("Wrench colored grip", (0, -0.22, 0.115), (0.16, 0.45, 0.17), paint, root, bevel=0.03)
        if stamp:
            b.text("Forged tool size", "12", (0, 0.03, 0.165), 0.10, m["black"], root)
    root.scale = (size, size, size)
    return [(x * size, y * size) for x, y in pts]


def tools_scene(P, m, api):
    table(m)
    rubber = surface("Dark mechanic's mat", (41, 51, 56), 0.93, 120, 0.02)
    b.box("Tool layout mat", (0, 0, 0.015), (12.2, 12.2, 0.03), rubber, bevel=0.04)
    outline_only = bool(card_options(api).get("outline_only_destinations"))
    records = []
    roots, footprints = [], []
    for i, o in enumerate(P["objects"]):
        size = min(o["bbox"][2:]) * S * 0.83
        root = b.root("Real hand tool " + str(i))
        outline = tool(root, size, o["rgb"], i % 3, m, stamp=not outline_only)
        roots.append(root)
        footprints.append(outline)
        symmetry = 3 if o["shape"] == "triangle" else 4 if o["shape"] == "square" else 1
        angles = []
        for a in o["angles"]:
            previous = angles[-1] if angles else a
            period = math.tau / symmetry
            angles.append(a + round((previous - a) / period) * period)
        angles = [a - angles[0] for a in angles]
        if P["family"] == "G-24":
            angles = [0] * len(angles)
        final = angles[-1]
        path = [list(q) for q in o["path"]]
        if P["family"] == "G-25":
            start = path[0]
            shift = next((f for f, q in enumerate(path) if q[0] > start[0] + 45), len(path) - 1)
            anchor = path[max(0, shift - 1)]
            for f in range(shift):
                path[f] = anchor[:]
        for f, (q, a) in enumerate(zip(path, angles)):
            root.location = (*xy(q), 0.05)
            root.rotation_euler.z = -a
            root.keyframe_insert("location", frame=f + 1)
            root.keyframe_insert("rotation_euler", frame=f + 1)
        x, y = xy(path[-1])
        a = -final
        rotated = [
            (x + px * math.cos(a) - py * math.sin(a), y + px * math.sin(a) + py * math.cos(a))
            for px, py in outline
        ]
        target = st.tint("Destination paint", (246, 217, 84), 0.7, noise=0.02)
        for p, q in zip(rotated, rotated[1:] + rotated[:1]):
            length = math.dist(p, q)
            n = max(1, math.ceil(length / 0.10))
            for j in range(n):
                a = j / n
                c = min(1, (j + 0.62) / n)
                b.tube(
                    "Dashed tool destination",
                    [
                        (p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a, 0.042),
                        (p[0] + (q[0] - p[0]) * c, p[1] + (q[1] - p[1]) * c, 0.042),
                    ],
                    0.018,
                    target,
                )
        if not outline_only:
            b.text(
                "Destination label",
                "DESTINATION " + str(i + 1),
                (x, y - size * 0.69, 0.042),
                min(0.18, size * 0.17),
                target,
            )
            b.text(
                "Tool start label",
                str(i + 1),
                (*xy(path[0]), 0.04),
                min(0.18, size * 0.17),
                m["paperwhite"],
            )
        records.append(
            dict(
                tool=["hammer", "screwdriver", "wrench"][i % 3],
                size=size,
                source_path=o["path"],
                rendered_path=path,
                unwrapped_angles=angles,
                destination=path[-1],
                destination_outline=rotated,
            )
        )
    for pair in P.get("occlusion", []):
        assert P["family"] == "G-24"
        u, low = pair["upper"], pair["lower"]

        def extent(i, q):
            x, y = xy(q)
            xs, ys = [x + p[0] for p in footprints[i]], [y + p[1] for p in footprints[i]]
            return min(xs), min(ys), max(xs), max(ys)

        pu, pl = records[u]["rendered_path"], records[low]["rendered_path"]
        near = []
        for f in range(len(pu)):
            a, c = extent(u, pu[f]), extent(low, pl[f])
            if (
                a[0] < c[2] + 0.05
                and c[0] < a[2] + 0.05
                and a[1] < c[3] + 0.05
                and c[1] < a[3] + 0.05
            ):
                near.append(f)
        height = (
            records[low]["size"] * TOOL_Z[low % 3][1] - records[u]["size"] * TOOL_Z[u % 3][0] + 0.04
        )
        lift = []
        for f, q in enumerate(pu):
            s = max(0.0, 1 - min(abs(f - g) for g in near) / 4) if near else 0.0
            lift.append(round(height * s * s * (3 - 2 * s), 4))
            roots[u].location = (*xy(q), 0.05 + lift[-1])
            roots[u].keyframe_insert("location", frame=f + 1)
        records[u].update(lift=lift, lifted_over=low, footprint_overlap_frames=near)
    output = result(
        "Place each real hand tool in its stationary dashed destination. "
        + (
            (
                "First rotate each tool in place to match its outline, then slide it "
                "horizontally right."
            )
            if P["family"] == "G-25"
            else "Slide every tool horizontally right without rotating it."
        ),
        tools=records,
        frame_cache="all",
        # Recorded only when set, so ungated families (G-25) keep an identical audit.
        **({"outline_only_destinations": True} if outline_only else {}),
    )
    points = [xy(q) for o in P["objects"] for q in [o["path"][0], o["path"][-1]]]
    margin = max(r["size"] for r in records) * 0.8
    bounds = (
        min(x for x, y in points) - margin,
        min(y for x, y in points) - margin,
        max(x for x, y in points) + margin,
        max(y for x, y in points) + margin,
        0.6,
    )
    return (bounds, *output[1:])


def sort_bakeware_scene(P, m, api):
    from scene_bakeware_motion import plan
    motion = plan(P)
    table(m, "Bakery preparation counter")
    records = []
    for i, o in enumerate(P["objects"]):
        root = b.root("Enamel baking dish " + o["id"])
        w, h = [v * S for v in o["size"]]
        K.tin(root, w, h, o["rgb"], m, o["shape"])
        for f, q in enumerate(motion['dish_paths'][i]):
            root.location = q
            root.keyframe_insert("location", frame=f + 1)
        # Fine white countertop guides remain visible until each dish is placed.
        target = xy(o['path'][-1])
        outline = K.outline(w*1.10, h*1.10, o['shape'])
        b.tube('Chalk destination for '+o['id'],
               [(target[0]+x,target[1]+y,.014) for x,y in outline+[outline[0]]],
               .012,m['paperwhite'])
        records.append(dict(id=o['id'],shape=o['shape'],size=o['size'],rgb=o['rgb'],
                            path=o['path'],rendered_path=motion['dish_paths'][i]))
    b.box('Tiled bakery wall',(0,7.5,2.7),(22,.18,6),m['tile'])
    b.box('Countertop bakery oven',(-3.8,6.55,1.05),(3,.95,1.8),m['cream_ptd'],bevel=.09)
    b.box('Oven glass door',(-3.8,6.055,.89),(2.55,.055,1.10),m['glass'],bevel=.035)
    b.box('Oven door handle',(-3.8,5.97,1.43),(1.9,.11,.085),m['steel'],bevel=.03)
    for k in range(3):b.cyl('Oven control dial',(-4.6+k*.8,6.03,1.76),.09,.06,m['black'],axis='Y')
    b.text('Oven temperature',"180 C",(-3.8,5.99,1.77),.12,m['paperwhite'],plane='XZ')
    for x,label in ((3.0,'FLOUR'),(4.3,'SUGAR')):
        b.cyl('Baking ingredient canister',(x,6.5,.64),.48,1.23,m['cream_ptd'])
        b.cyl('Canister maple lid',(x,6.5,1.28),.50,.09,m['maple'])
        b.text('Ingredient canister label',label,(x,6.015,.69),.14,m['black'],plane='XZ')
    for x in (-6.25,6.25):
        for y in (-5.4,5.4):
            b.box('Pan sorter support column',(x,y,2.15),(.16,.16,4.3),m['steel'],bevel=.03)
        b.box('Longitudinal gantry rail',(x,0,4.27),(.17,11.0,.18),m['steel'],bevel=.025)
    bridge=b.box('Moving cross rail',(0,0,4.30),(12.6,.16,.16),m['steel'],bevel=.02)
    carriage=b.box('Motorized lifting carriage',(0,0,4.44),(.4,.34,.25),m['black'],bevel=.04)
    stem=b.cyl('Telescoping gripper rod',(0,0,3),.045,1,m['steel'])
    grip=b.root('Adjustable padded pan gripper')
    bar=b.box('Gripper crossbar',(0,0,0),(1,.12,.12),m['steel'],grip,bevel=.025)
    jaws=[b.box('Heatproof rubber jaw',(0,0,-.14),(.065,.16,.35),m['black'],grip,bevel=.016) for _ in range(2)]
    for f, state in enumerate(motion['arm']):
        o=P['objects'][state['dish']];w,h=[v*S for v in o['size']]
        x,y,z=state['position']
        if o['shape']=='triangle':y-=.4*h
        span=w*(.46 if o['shape']=='triangle' else .515)+.025
        grip.location=(x,y,z);grip.keyframe_insert('location',frame=f+1)
        bar.scale.x=2*span;bar.keyframe_insert('scale',frame=f+1)
        for sign,jaw in zip((-1,1),jaws):
            jaw.location.x=sign*(span+(.09 if not state['engaged'] else 0))
            jaw.keyframe_insert('location',frame=f+1)
        bridge.location.y=y;bridge.keyframe_insert('location',frame=f+1)
        carriage.location=(x,y,4.44);carriage.keyframe_insert('location',frame=f+1)
        stem.location=(x,y,(4.30+z)/2);stem.scale.z=4.30-z
        stem.keyframe_insert('location',frame=f+1);stem.keyframe_insert('scale',frame=f+1)
    b.box("Folded baker's linen",(-4.8,-5.4,.12),(1.6,.7,.20),m['paperwhite'],bevel=.05)
    b.cyl('Rolling pin body',(3.7,5.4,.15),.15,2.1,m['maple'],axis='X')
    for x in (2.4,5.0):b.cyl('Rolling pin handle',(x,5.4,.15),.07,.5,m['maple'],axis='X')
    b.text('Bakery sorter plate','BAKERY / PAN SORTER',(0,5.5,.016),.20,m['black'])
    return ((-6.6,-6.0,6.6,6.0,4.6),dict(
        camera_plane='cake',perspective_elevation=52,units_per_px=S,baking_dishes=records,
        collision_plan=motion,frame_cache='all',
        rendered_prompt="A bakery's pick-and-place gantry sorts six enamel baking dishes by footprint, then from smallest to largest in each group. Its padded gripper lifts one dish clear of the others, carries it along the original straight route, and sets it onto the marked countertop destination. Every dish keeps its shape, color and size; the completed row has clear gaps between dishes."),
        'art_studio_2k.hdr',.65)


def soap_scene(P, m, api):
    table(m, "Soap maker's counter")
    b.box(
        "Linen drying cloth",
        (0, 0, 0.016),
        (12.2, 8, 0.032),
        surface("Woven linen", (219, 207, 178), 0.95, 150, 0.02),
        bevel=0.04,
    )
    records = []
    for o in P["objects"]:
        pts = [xy(q) for q in o["polygon"]]
        soap = surface("Colored hand-poured soap", o["rgb"], 0.63, 120, 0.01)
        if o["shape"] in ("circle", "disc"):
            x, y = xy(o["center"])
            b.cyl(
                "Circular hand-poured soap",
                (x, y, 0.28),
                min(o["bbox"][2:]) * S / 2,
                0.44,
                soap,
                vertices=96,
            )
        else:
            K.prism("Soap exact source silhouette", pts, 0.06, 0.50, soap)
        x, y = xy(o["center"])
        w, h = o["bbox"][2] * S, o["bbox"][3] * S
        b.text(
            "Embossed soap stamp",
            "SOAP",
            (x, y, 0.507),
            min(w, h) * 0.14,
            st.tint("Soap emboss", [max(0, int(v * 0.77)) for v in o["rgb"]], 0.7),
        )
        records.append(dict(shape=o["shape"], polygon=o["polygon"], center=o["center"]))
    for mark in P["attention_boxes"]:
        x, y, w, h = mark["bbox"]
        cx, cy = xy((x + w / 2, y + h / 2))
        fade_line(
            "Green attention rectangle",
            rectangle(cx, cy, w * S, h * S, 0.56),
            mark["alpha"],
            api,
            (13, 178, 38),
            0.04,
        )
    out = result(
        (
            "Keep both handmade soaps stationary. Transfer the green attention rectangle "
            "from the initially marked soap to the other soap, following the original "
            "timing."
        ),
        soaps=records,
        attention_boxes=P["attention_boxes"],
        frame_cache="all",
    )
    return ((-6, -3.2, 6, 3.2, 0.6), *out[1:])


def tanks_scene(P, m, api):
    plaster = surface("Laboratory wall plaster", (206, 211, 207), 0.95, 28, 0.02)
    b.box("Lab wall", (0, 2, 0), (18, 0.3, 17), plaster)
    b.box(
        "Laboratory stone countertop", (0, 0, -5.25), (15, 4, 0.3), m["pale_concrete"], bevel=0.05
    )
    glass = alpha_material(
        "Clear laboratory tank glass",
        (222, 242, 241),
        [0.035] * P["frames"],
        emission=0,
        rough=0.12,
    )
    records = []
    for o in P["liquids"]:
        x, y, w, h = o["bbox"]
        cx, z = xy((x + w / 2, y + h / 2))
        ww = w * S
        hh = h * S
        bottom = (512 - (y + h)) * S
        top = (512 - 104) * S
        height = top - bottom
        # Front glass is only 0.018 thick, so the view remains undistorted.
        for dx in (-ww / 2, ww / 2):
            b.box(
                "Straight tank side", (cx + dx, 0, (top + bottom) / 2), (0.028, 1.45, height), glass
            )
        for yy in (-0.73, 0.73):
            b.box(
                "Straight tank front/back glass",
                (cx, yy, (top + bottom) / 2),
                (ww, 0.018, height),
                glass,
            )
        b.box("Tank base", (cx, 0, bottom), (ww, 1.5, 0.06), glass, bevel=0.008)
        for dx in (-ww / 2, ww / 2):
            b.tube(
                "Glass edge highlight",
                [(cx + dx, -0.75, bottom), (cx + dx, -0.75, top)],
                0.014,
                m["steel"],
            )
        liquid = alpha_material(
            "Dyed density-test liquid " + str(o["rgb"]),
            o["rgb"],
            [0.16] * P["frames"],
            emission=0,
            rough=0.14,
        )
        b.box("Liquid volume", (cx, 0.05, z), (ww - 0.055, 1.35, hh), liquid, bevel=0.008)
        b.box(
            "Still liquid meniscus",
            (cx, 0.05, z + hh / 2),
            (ww - 0.055, 1.35, 0.017),
            st.tint("Water surface", o["rgb"], 0.18),
            bevel=0.009,
        )
        for k in range(1, 9):
            zz = bottom + height * k / 10
            b.tube(
                "Tank measurement tick",
                [(cx - ww / 2 + 0.06, -0.76, zz), (cx - ww / 2 + 0.20, -0.76, zz)],
                0.009,
                m["black"],
            )
        records.append(dict(bbox=[x, 104, w, y + h - 104], liquid_bbox=o["bbox"], rgb=o["rgb"]))
    blocks = []
    for o in P["objects"]:
        side = statistics.median(q[0] for q in o["sizes"]) * S
        root = b.root("Identical square buoyancy specimen")
        b.box(
            "Yellow square specimen",
            (0, 0, 0),
            (side, 0.65, side),
            st.tint("Yellow specimen", o["rgb"], 0.45),
            root,
            bevel=0.018,
        )
        for f, q in enumerate(o["path"]):
            sz = o["sizes"][f]
            qy = q[1] - (side / S - sz[1]) / 2 if q[1] - sz[1] / 2 < 2 else q[1]
            x, z = xy((q[0], qy))
            root.location = (x, -0.15, z)
            root.keyframe_insert("location", frame=f + 1)
        blocks.append(dict(side_px=side / S, source_path=o["path"]))
    for mark in P["markers"]:
        x, z = xy(mark["center"])
        w, h = [v * S for v in mark["size"]]
        pts = [(px, -0.80, pz) for px, pz, _ in rectangle(x, z, w, h, 0)]
        fade_line(
            "Final higher-floating block rectangle", pts, mark["path"], api, (221, 10, 10), 0.035
        )
    # Background equipment stays outside and behind the two test containers.
    b.box("Lab shelf", (0, 1.3, 5.3), (12, 0.8, 0.13), m["steel"], bevel=0.015)
    for i in range(4):
        b.cyl("Background sample bottle", (-4 + i * 0.65, 1.2, 5.7), 0.15, 0.65, m["glassy"])
        b.cyl("Bottle screw cap", (-4 + i * 0.65, 1.2, 6.06), 0.155, 0.10, m["cream_ptd"])
    return (
        (-6, -5.6, 6, 6.35, 0.8),
        dict(
            camera_plane="front",
            frame_cache="all",
            tanks=records,
            blocks=blocks,
            rendered_prompt=P["source_prompt"].replace(
                "Two identical square objects", "Two identical yellow square test blocks"
            )
            + (
                " Use the same straight-sided transparent tanks, realistic glass and "
                "liquid, and a detailed laboratory background."
            ),
            fidelity_note=(
                "Source container silhouette, liquid level, colors and recorded float "
                "motion retained; identical rigid blocks replace clipped-frame size "
                "estimates."
            ),
        ),
        "art_studio_2k.hdr",
        0.55,
    )


def chart_print(P, z, front=False):
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        f.write(base64.b64decode(P["print_alpha_png"]))
        f.flush()
        image = bpy.data.images.load(f.name)
        image.pack()
    material = b.mat("Original chart labels and axes", (15, 18, 20), 0.8)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    mix = nodes.new("ShaderNodeMixShader")
    clear = nodes.new("ShaderNodeBsdfTransparent")
    links.new(tex.outputs["Alpha"], mix.inputs[0])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(nodes.get("Principled BSDF").outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes.get("Material Output").inputs["Surface"])
    coords = [(-6, -6, z), (6, -6, z), (6, 6, z), (-6, 6, z)]
    if front:
        coords = [(x, -z, y) for x, y, _ in coords]
    ob = b.mesh("Printed labels and axes", coords, [(0, 1, 2, 3)], material)
    uv = ob.data.uv_layers.new()
    for i, q in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[i].uv = q


def chart_scene(P, m, api):
    import scene_chart_props

    if scene_chart_props.wants(P):
        return scene_chart_props.BUILDERS[scene_chart_props.wants(P)](P, m, api)
    kind = P["chart_type"]
    front = kind == "bar"
    if not front:
        table(m)
    else:
        b.box("Chart display shelf", (0, 0, -6.45), (14, 2, 0.25), m["maple"], bevel=0.04)
    if front:
        b.box(
            "Chart exhibit backing", (0, 0.55, 0), (12.3, 0.18, 12.3), m["paperwhite"], bevel=0.04
        )
    else:
        b.box(
            "Chart presentation board",
            (0, 0, 0.02),
            (12.3, 12.3, 0.04),
            m["paperwhite"],
            bevel=0.04,
        )
    for o in P["objects"]:
        x, y = xy(o["center"])
        w, h = [v * S for v in o["bbox"][2:]]
        color = st.tint("Chart material", o["rgb"], 0.42)
        if front:
            bottom = (512 - o["bbox"][1] - o["bbox"][3]) * S
            count = max(2, math.ceil(h / (w * 0.42)))
            brick_h = h / count
            for j in range(count):
                b.box(
                    "Stacked LEGO chart brick",
                    (x, 0, bottom + (j + 0.5) * brick_h),
                    (w, 0.55, brick_h - 0.014),
                    color,
                    bevel=0.015,
                )
                for dx in (-0.25, 0.25):
                    b.cyl(
                        "LEGO stud",
                        (x + w * dx, 0, bottom + (j + 1) * brick_h + 0.024),
                        w * 0.15,
                        0.055,
                        color,
                    )
            b.box(
                "Tower support shelf",
                (x, 0, bottom - 0.045),
                (w + 0.08, 0.7, 0.07),
                m["maple"],
                bevel=0.01,
            )
        elif kind == "pie":
            pts = [xy(q) for q in o.get("review_pie_polygon", o["polygon"])]
            pastry = surface("Baked pie crust", (176, 114, 54), 0.87, 90, 0.027)
            K.prism("Pie slice shortcrust", pts, 0.07, 0.22, pastry)
            K.prism(
                "Pie slice fruit filling",
                pts,
                0.22,
                0.50,
                surface("Fruit pie filling", o["rgb"], 0.5, 110, 0.016),
            )
            # Exact source wedge silhouette; small fork marks sit inside the rim.
            b.tube(
                "Baked pie slice edge",
                [(px, py, 0.505) for px, py in pts + [pts[0]]],
                0.022,
                pastry,
            )

            def inside(px, py):
                hit = False
                for a, c in zip(pts, pts[1:] + pts[:1]):
                    if (a[1] > py) != (c[1] > py) and px < (c[0] - a[0]) * (py - a[1]) / (
                        c[1] - a[1]
                    ) + a[0]:
                        hit = not hit
                return hit

            for direction in (1, -1):
                for offset in range(-18, 19):
                    run = []
                    for step in range(241):
                        px = -6 + step * 0.05
                        py = direction * px + offset * 0.48
                        if inside(px, py):
                            run.append((px, py, 0.54))
                        elif run:
                            if len(run) > 2:
                                b.tube("Baked lattice pastry strip", run, 0.035, pastry)
                            run = []
                    if len(run) > 2:
                        b.tube("Baked lattice pastry strip", run, 0.035, pastry)
        else:
            r = max(0.06, w * 0.46)
            b.cyl("Colored map pin head", (x, y, 0.20), r, 0.13, color)
            b.cyl("Map pin stem", (x, y, 0.10), r * 0.22, 0.16, m["steel"])
    chart_print(P, 0.65 if front else 0.56, front)
    for f, contours in enumerate(P["annotation"]):
        for contour in contours:
            if not contour:
                continue
            xs = [q[0] for q in contour]
            ys = [q[1] for q in contour]
            x, y = xy(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2))
            pts = rectangle(x, y, (max(xs) - min(xs)) * S, (max(ys) - min(ys)) * S, 0.70)
            if front:
                pts = [(px, -zz, py) for px, py, zz in pts]
            ob = b.tube("Red chart target rectangle", pts, 0.035, m["red"])
            for at in (1, f + 1, f + 2):
                api.set_visible(ob, at == f + 1, at)
    out = result(
        P["source_prompt"]
        .replace("bar chart", "physical LEGO tower chart")
        .replace("pie chart", "real sliced fruit pie chart")
        .replace("scatter chart", "physical map-pin scatter chart"),
        chart_type=kind,
        source_objects=P["objects"],
        frame_cache="all",
        typography="Exact packed original label mask",
    )
    if front:
        out = (out[0], dict(out[1], camera_plane="front"), *out[2:])
    return out


def network_scene(P, m, api):
    table(m, "Routing demonstration workbench")
    b.box(
        "Road network model base", (0, 0, 0.035), (12.3, 12.3, 0.07), m["pale_concrete"], bevel=0.04
    )
    for e in P["edges"]:
        a, c = xy(P["nodes"][e["a"]]), xy(P["nodes"][e["b"]])
        dx, dy = c[0] - a[0], c[1] - a[1]
        d = math.hypot(dx, dy)
        ux, uy = dx / d, dy / d
        b.tube("Directed road", [(*a, 0.09), (*c, 0.09)], 0.095, m["black_ptd"])
        x, y = a[0] + dx * 0.73, a[1] + dy * 0.73
        pts = [
            (x + ux * 0.18, y + uy * 0.18),
            (x - ux * 0.12 - uy * 0.12, y - uy * 0.12 + ux * 0.12),
            (x - ux * 0.12 + uy * 0.12, y - uy * 0.12 - ux * 0.12),
        ]
        K.prism("Clear white direction arrow", pts, 0.18, 0.19, m["paperwhite"])
    g31 = P.get("family") == "G-31"
    if g31:
        import scene_network_labels as NL

        endpoint_mats = {
            P["start_node"]: NL.matte("G-31 start green", NL.START_RGB),
            P["goal_node"]: NL.matte("G-31 goal red", NL.GOAL_RGB),
        }
    for i, q in enumerate(P["nodes"]):
        x, y = xy(q)
        color = (
            m["green"]
            if i == P["start_node"]
            else m["red"]
            if i == P["goal_node"]
            else m["cream_ptd"]
        )
        if g31 and i in endpoint_mats:
            b.cyl("Road junction", (x, y, 0.13), NL.ENDPOINT_RADIUS, 0.18, endpoint_mats[i])
            continue
        b.cyl("Road junction", (x, y, 0.13), 0.24, 0.18, color)
        if i in (P["start_node"], P["goal_node"]):
            b.text(
                "Route endpoint",
                "START" if i == P["start_node"] else "DESTINATION",
                (x, y - 0.42, 0.075),
                0.16,
                m["black"],
            )
    g31_audit = {}
    if g31:
        g31_audit = dict(
            label_layout=NL.build_labels(P, xy, m["black"]),
            endpoint_paint=dict(
                start_rgb=NL.START_RGB, goal_rgb=NL.GOAL_RGB, trolley_rgb=NL.AGENT_RGB,
                endpoint_radius=NL.ENDPOINT_RADIUS, label_size=NL.LABEL_SIZE,
            ),
        )
    root = b.root("Blue delivery trolley")
    b.box(
        "Blue cargo body", (0, 0, 0.24), (0.30, 0.38, 0.22),
        NL.matte("G-31 trolley blue", NL.AGENT_RGB) if g31 else m["blue"],
        root, bevel=0.04,
    )
    for dx in (-0.18, 0.18):
        for dy in (-0.12, 0.12):
            b.sphere("Trolley wheel", (dx, dy, 0.12), 0.075, m["black"], root)
    path = P["objects"][0]["path"]
    for f, q in enumerate(path):
        root.location = (*xy(q), 0.08)
        root.keyframe_insert("location", frame=f + 1)
        if f and math.dist(q, path[f - 1]) > 2:
            ob = b.tube(
                "Persistent blue trajectory",
                [(*xy(path[f - 1]), 0.205), (*xy(q), 0.205)],
                0.037,
                b.mat("Trajectory cyan", (12, 163, 248), 0.5, emission=0.6),
            )
            api.set_visible(ob, False, 1)
            api.set_visible(ob, True, f + 1)
    return result(
        (
            "Move the blue delivery trolley from START to DESTINATION using the fewest "
            "directed road segments. Keep the road directions visible and leave a blue "
            "trajectory showing the route travelled."
        ),
        nodes=P["nodes"],
        edges=P["edges"],
        node_route=P["node_route"],
        trajectory=path,
        frame_cache="all",
        **g31_audit,
    )


def number_board_scene(P, m, api):
    table(m)
    b.box("Walnut puzzle board frame", (0, 0, 0.1), (12.7, 12.7, 0.2), m["walnut"], bevel=0.07)
    for r, row in enumerate(P["costs"]):
        for c, value in enumerate(row):
            x, y = -4.5 + c * 3, 4.5 - r * 3
            color = (
                st.tint("Start tile green", (130, 186, 112), 0.6)
                if (r, c) == (0, 0)
                else st.tint("Goal tile red", (204, 115, 96), 0.6)
                if (r, c) == (3, 3)
                else m["cream_ptd"]
            )
            b.box("Numbered puzzle tile", (x, y, 0.24), (2.91, 2.91, 0.22), color, bevel=0.045)
            b.text("Engraved cost number", str(value), (x, y + 0.65, 0.357), 0.72, m["black"])
            if (r, c) in [(0, 0), (3, 3)]:
                b.text(
                    "Board endpoint",
                    "START" if r == 0 else "GOAL",
                    (x, y + 1.15, 0.357),
                    0.24,
                    m["black"],
                )
    root = b.root("Yellow puzzle pawn")
    b.cyl("Pawn foot", (0, 0, 0.08), 0.33, 0.12, st.tint("Pawn yellow", (247, 200, 28), 0.4), root)
    b.lathe(
        "Turned wooden pawn",
        [(0.10, 0.24), (0.20, 0.20), (0.50, 0.15), (0.61, 0.21)],
        st.tint("Yellow pawn wood", (247, 200, 28), 0.45),
        root,
    )
    b.sphere("Pawn head", (0, 0, 0.71), 0.24, st.tint("Yellow pawn top", (247, 200, 28), 0.4), root)
    visited = []
    for f, q in enumerate(P["objects"][0]["path"]):
        r = min(3, max(0, int(q[1] / 256)))
        c = min(3, max(0, int(q[0] / 256)))
        # Keep the number visible above the pawn within each tile.
        root.location = (-4.5 + c * 3, 4.5 - r * 3 - 0.45, 0.36)
        root.keyframe_insert("location", frame=f + 1)
        if not visited or visited[-1] != [r, c]:
            visited.append([r, c])
    return result(
        (
            "On the wooden numbered puzzle board, move the yellow pawn from START to GOAL "
            "along the path with the highest total cost, visiting each cell at most once. "
            "Show each move and pause clearly; the numbers stay visible."
        ),
        costs=P["costs"],
        route=visited,
        source_route=P["route"],
        source_checks=P["checks"],
        frame_cache="all",
    )


BUILDERS = {
    "spaced_tools": tools_scene,
    "bakeware_sort": sort_bakeware_scene,
    "soap_attention": soap_scene,
    "source_tanks": tanks_scene,
    "physical_charts": chart_scene,
    "marked_network": network_scene,
    "number_board": number_board_scene,
}
