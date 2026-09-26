
import math
import bpy
import numpy as np
import kits as K
import render_designs as b
import stage as st
from mathutils import Vector
from scene_objects import S, xy, table, result, rectangle, surface
from scene_new_scenes import show, bakery_props
from scene_final import finish
from scene_props import cutout, fade_tree, pastry, toy_piece, carpentry_props


def sequence(P, m, api):
    family = P["family"]
    baked = family in ["O-59", "O-60"]
    stone = family == "O-61"
    table(
        m,
        "Bakery pastry counter"
        if baked
        else "Garden stone sorting bench"
        if stone
        else "Wooden toy play table",
    )
    if baked:
        bakery_props(m)
    elif not stone:
        carpentry_props(m)
    records = []
    extents = []
    factor = 1 if family == "O-5" else 1.45
    for i, o in enumerate(P["objects"]):
        root = b.root(
            "Stone token" if stone else "Shaped pastry" if baked else "Wooden learning toy"
        )
        pts = [(x * S * factor, -y * S * factor) for x, y in o["review_local_polygon"]]
        holes = [[(x * S * factor, -y * S * factor) for x, y in h] for h in o["review_holes"]]
        # Tiny compression holes are not real cutouts.
        holes = [
            h for h in holes if len(h) >= 3 and max(x for x, y in h) - min(x for x, y in h) > 0.05
        ]
        if stone:
            w = max(max(abs(x) for x, y in pts), max(abs(y) for x, y in pts)) * 0.95 + 0.14
            material = surface(
                "River stone " + str(i),
                (114 + i % 3 * 18, 113 + i % 3 * 15, 106 + i % 3 * 13),
                0.92,
                95,
                0.033,
            )
            b.sphere(
                "Rounded river stone", (0, 0, 0.14), w, material, root, scale=(1.1, 0.90, 0.38)
            )
            cutout(
                "Painted source glyph on stone",
                [(x * 0.8, y * 0.8) for x, y in pts],
                [[(x * 0.8, y * 0.8) for x, y in h] for h in holes],
                0.145 + w * 0.38,
                0.15 + w * 0.38,
                st.tint("Stone symbol paint", o["rgb"]),
                root,
            )
        elif baked:
            pastry(root, pts, holes, o["rgb"], m)
        else:
            toy_piece(root, pts, holes, o["rgb"], m)
        alphas = [0 if a < 0.025 else min(1, a) for a in o["alpha"]]
        fade_tree(root, alphas, api)
        for f, q in enumerate(o["path"], 1):
            root.location = (*xy(q), 0)
            root.keyframe_insert("location", frame=f)
            extents.append(xy(q))
        records.append(
            dict(
                id=o["id"],
                rgb=o["rgb"],
                source_polygon=o["review_local_polygon"],
                holes=o["review_holes"],
                path=o["path"],
                alpha=alphas,
                geometry_scale=factor,
            )
        )
    if family == "O-5":
        removed = next(o for o in P["objects"] if o["alpha"][-1] < 0.1)
        frame = min(
            P["initial_red_frames"], key=lambda q: math.dist(q["center"], removed["path"][0])
        )
        x, y = xy(frame["center"])
        w, h = [v * S for v in frame["bbox"][2:]]
        mark = b.tube("Red target frame", rectangle(x, y, w, h, 0.018), 0.03, m["red"])
        for f in range(P["frames"]):
            api.set_visible(mark, f <= removed["death"], f + 1)
    xs, ys = zip(*extents)
    x0, x1 = min(xs) - 0.85, max(xs) + 0.85
    y0, y1 = min(ys) - 0.8, max(ys) + 0.8
    if baked:
        b.cyl("Nearby rolling pin", (x0 + 0.9, y1 + 0.48, 0.16), 0.16, 1.45, m["maple"], axis="X")
        for x in [x0 - 0.05, x0 + 1.85]:
            b.cyl("Rolling pin grip", (x, y1 + 0.48, 0.16), 0.06, 0.4, m["walnut"], axis="X")
        b.box(
            "Bakery linen",
            (x1 - 0.6, y0 - 0.6, 0.065),
            (1.4, 0.6, 0.12),
            m["paperwhite"],
            bevel=0.06,
        )
    elif stone:
        b.box(
            "Stone sorting tray",
            (sum(xs) / len(xs), -0.4, -0.005),
            (x1 - x0, 2.5, 0.04),
            m["walnut"],
            bevel=0.07,
        )
        b.cyl("Garden brush handle", (x1 - 0.7, y1 + 0.45, 0.07), 0.06, 1.2, m["maple"], axis="X")
        b.box(
            "Stiff brush bristles",
            (x1 - 1.4, y1 + 0.45, 0.07),
            (0.32, 0.28, 0.11),
            m["black"],
            bevel=0.02,
        )
    else:
        b.box(
            "Toy storage box",
            (x1 - 0.7, y1 + 0.6, 0.12),
            (1.4, 0.65, 0.24),
            m["walnut"],
            bevel=0.06,
        )
        b.text("Toy box label", "SHAPE TOYS", (x1 - 0.7, y1 + 0.6, 0.25), 0.15, m["paperwhite"])
    prompt = (
        "Close view of source-shaped flaky pastries with baked edges, visible laminated layers and colored sugar glaze on a real bakery counter. Preserve every original filled or hollow silhouette, color, count and identity. Follow the abstract insertion or replacement sequence exactly: appearance, fading, descent and neighboring shifts. Each pastry stays rigid; never morph one pastry into another."
        if baked
        else "Close view of smooth river stones on a wooden garden sorting bench. Each real stone carries a clearly painted source glyph, retaining its filled or hollow form and color. Follow the exact native insertion sequence and count constraint; inserted stones are separate tokens and all original stones remain unchanged."
        if stone
        else "Close view of painted wooden shape-sorter toys on a play table, with visible wood grain, rounded edges and grasping pegs. Preserve filled and hollow source silhouettes, colors and exact object counts. Reproduce the native fade, removal and remaining-object shifts without changing the rigid geometry. For the marked-deletion task, the red frame identifies precisely the toy that disappears."
    )
    out = finish(
        prompt,
        objects=records,
        initial_count=sum(r["alpha"][0] > 0.02 for r in records),
        final_count=sum(r["alpha"][-1] > 0.02 for r in records),
        native_prompt=P["source_prompt"],
        visibility_note="The source fade is an editing overlay; physical object meshes remain rigid.",
    )
    return ((x0, y0 - 0.8, x1, y1 + 1.0, 0.8), *out[1:])


def pivot_piece(P, m, api):
    table(m, "Metalwork assembly bench")
    o = P["objects"][0]
    pivot = np.array(P["pivot"])
    center = np.array(o["path"][0])
    angle = np.unwrap([math.atan2(q[1] - pivot[1], q[0] - pivot[0]) for q in o["path"]])
    angle -= angle[0]
    pts = [
        ((center[0] + q[0] - pivot[0]) * S, (pivot[1] - center[1] - q[1]) * S)
        for q in o["review_local_polygon"]
    ]
    root = b.root("Rigid machined bracket on rotation fixture")
    metal = surface("Painted machined bracket", o["rgb"], 0.43, 130, 0.008)
    K.prism("Source-shaped metal bracket", pts, 0.12, 0.32, metal, root)
    centroid = np.mean(pts, axis=0)
    b.cyl("Bracket attachment washer", (*centroid, .335), .13, .035, m["steel"], root)
    b.cyl("Bracket hex socket bolt", (*centroid, .365), .085, .04, m["steel"], root, vertices=6)
    b.cyl("Bolt recessed socket", (*centroid, .387), .031, .006, m["black"], root, vertices=6)
    b.tube("Machined bracket edge chamfer", [(x, y, .30) for x, y in pts + [pts[0]]], .014, m["steel"], root)
    b.tube("Fixture radial support", [(0, 0, 0.09), (*centroid, 0.09)], 0.035, m["steel"], root)
    origin = xy(pivot)
    b.cyl("Fixture spindle base", (*origin, .06), .25, .12, m["steel"])
    b.torus("Spindle bearing ring", (*origin, .14), .15, .025, m["steel"])
    for f, a in enumerate(angle, 1):
        root.location = (*origin, 0)
        root.rotation_euler.z = -float(a)
        root.keyframe_insert("rotation_euler", frame=f)
    b.cyl("Clearly marked pivot", (*origin, 0.38), 0.075, 0.09, m["red"])
    a = -float(angle[-1])
    c, s = math.cos(a), math.sin(a)
    target = [(origin[0] + c * x - s * y, origin[1] + s * x + c * y, 0.022) for x, y in pts]
    b.tube("Permanent matching destination outline", target + [target[0]], 0.027, m["paperwhite"])
    b.text(
        "Pivot destination label",
        "DESTINATION",
        (sum(q[0] for q in target) / len(target), min(q[1] for q in target) - 0.28, 0.025),
        0.17,
        m["paperwhite"],
    )
    out = finish(
        "A rigid painted metal bracket is bolted to a rotating inspection fixture on a detailed metalwork bench. Its outline matches the native polygon exactly. Rotate the unchanged bracket around the clearly marked red pivot until it aligns with the permanent destination outline. The bracket never changes mesh, scale or color.",
        source_polygon=o["review_local_polygon"],
        pivot=P["pivot"],
        rotation_radians=angle.tolist(),
        destination=target,
        source_path=o["path"],
    )
    q = [xy(v) for v in o["path"]]
    xs, ys = zip(*q)
    x0, x1, y0, y1 = min(xs) - 2, max(xs) + 2, min(ys) - 2, max(ys) + 2
    b.box("Rubber mechanic work mat", ((x0+x1)/2, (y0+y1)/2, .005),
          (x1-x0+.2, y1-y0+.2, .02), m["rubbermat"], bevel=.06)
    # Recognizable tools sit outside the complete swept bracket footprint.
    tx, ty = (x0+x1)/2, y1+.43
    b.box("Steel vernier caliper beam", (tx, ty, .055), (2.4, .19, .075), m["steel"], bevel=.012)
    for xx in [tx-1.04, tx-.22]:
        b.box("Caliper measuring jaw", (xx, ty-.21, .065), (.13, .57, .095), m["steel"], bevel=.015)
    b.box("Caliper sliding display", (tx-.22, ty, .12), (.51, .33, .065), m["black_ptd"], bevel=.035)
    b.text("Caliper display digits", "24.80", (tx-.22, ty, .159), .12, m["paperwhite"])
    for i in range(21):
        b.box("Caliper scale tick", (tx-.98+i*.095, ty+.03, .096), (.008, .07, .005), m["black"], bevel=0)
    out[1]["perspective_elevation"] = 58
    return ((x0, y0, x1, y1+.85, .65), *out[1:])


def hardware_matrix(P, m, api):
    table(m, "Metal hardware sorting workbench")
    carpentry_props(m)
    b.box(
        "Nine compartment wooden sorting tray",
        (0, 0, 0.03),
        (12.1, 12.1, 0.06),
        m["walnut"],
        bevel=0.06,
    )
    b.box(
        "Tray felt lining",
        (0, 0, 0.075),
        (11.9, 11.9, 0.03),
        surface("Natural felt", (197, 190, 164), 0.98, 190, 0.02),
        bevel=0.02,
    )
    for axis in [0, 1]:
        for p in [-6, -2, 2, 6]:
            b.box(
                "Compartment divider",
                (p, 0, 0.14) if axis == 0 else (0, p, 0.14),
                (0.075, 12, 0.16) if axis == 0 else (12, 0.075, 0.16),
                m["maple"],
                bevel=0.015,
            )
    records = []
    for i, o in enumerate(P["matrix"]):
        root = b.root("Metal hardware pattern component " + str(i))
        pts = [(x * S, -y * S) for x, y in o["review_local_polygon"]]
        holes = [[(x * S, -y * S) for x, y in h] for h in o["review_holes"]]
        cutout("Bent steel fitting", pts, holes, 0.11, 0.22, m["steel"], root)
        root.location = (*xy(o["center"]), 0)
        fade_tree(root, o["alpha"], api)
        records.append(
            dict(
                center=o["center"],
                row=o["row"],
                col=o["col"],
                polygon=o["review_local_polygon"],
                holes=o["review_holes"],
                alpha=o["alpha"],
            )
        )
    return result(
        "A carpenter sorts real bent-steel rings, triangular loops, square frames or cross fittings into nine felt-lined compartments of a wooden tray. Match the exact shape, size and item-count relationships of the native matrix. Keep all eight reference compartments unchanged while the missing fittings appear only in the final compartment at the source reveal frames.",
        frame_cache="all",
        components=records,
    )


def wall_clock(P, m, api):
    plaster = surface("Warm classroom plaster", (202, 198, 184), 0.95, 100, 0.022)
    b.box("Clock room wall", (0, 0.5, 0), (14, 0.25, 14), plaster, bevel=0)
    b.cyl("Wall clock wood case", (0, 0, 0), 3.3, 0.35, m["walnut"], axis="Y", vertices=96)
    b.cyl("Cream clock dial", (0, -0.20, 0), 3.08, 0.065, m["paperwhite"], axis="Y", vertices=96)
    for h in range(1, 13):
        a = math.radians(h * 30)
        b.text(
            "Clock number",
            str(h),
            (2.65 * math.sin(a), -0.25, 2.65 * math.cos(a)),
            0.35,
            m["black"],
            plane="XZ",
        )
    for i in range(60):
        a = math.radians(i * 6)
        r = 2.95
        b.tube(
            "Clock minute tick",
            [
                (r * math.sin(a), -0.255, r * math.cos(a)),
                ((r - 0.12) * math.sin(a), -0.255, (r - 0.12) * math.cos(a)),
            ],
            0.017,
            m["black"],
        )
    hand = b.root("Rigid clock hour hand")
    b.box("Hour hand", (1.03, -0.32, 0), (2.06, 0.07, 0.13), m["black"], hand, bevel=0.04)
    for f, a in enumerate(P["hour_angles"], 1):
        hand.rotation_euler.y = -a
        hand.keyframe_insert("rotation_euler", frame=f)
    b.cyl("Clock center spindle", (0, -0.38, 0), 0.11, 0.12, m["brass"], axis="Y")
    b.box("Classroom wall shelf", (0, 0.1, -4.25), (9, 1.3, 0.18), m["maple"], bevel=0.04)
    for i in range(5):
        b.box(
            "Books on wall shelf",
            (-3 + i * 0.3, -0.12, -3.7),
            (0.22, 0.65, 0.95),
            st.tint("Book jacket", [70 + i * 20, 90, 115 - i * 10]),
            bevel=0.015,
        )
    b.text(
        "Hour setting demonstration label",
        "HOUR-HAND SETTING",
        (0, -0.26, -3.75),
        0.21,
        m["black"],
        plane="XZ",
    )
    out = result(
        "A real wooden wall clock hangs on a plaster classroom wall above a shelf of books. The dial has clear hour numbers and minute graduations. In an hour-hand setting demonstration, move the rigid hour hand clockwise by the sample-specific number of hours along the native angle sequence. Keep the case, dial and hand length fixed.",
        frame_cache="all",
        hour_angles=P["hour_angles"],
        hours_advance=P["hours_advance"],
    )
    out[1]["camera_spec"] = dict(location=[0, -20, 0.3], target=[0, 0, -0.3], ortho_scale=10.4)
    return out


def water_interlock(P, m, api):
    table(m, "Water-level laboratory bench")
    bpy.data.objects["Water-level laboratory bench"].data.materials[0] = m["paperwhite"]
    b.box("Lab tiled backsplash", (0, 3.1, 6), (24, .12, 12),
          surface("Glazed lab wall tile", (222, 231, 227), .32, 150, .004), bevel=.015)
    for x in range(-12, 13):
        b.tube("Vertical tile grout", [(x, 3.03, .02), (x, 3.03, 12)], .012, m["cream_ptd"])
    for z in range(1, 13):
        b.tube("Horizontal tile grout", [(-12, 3.03, z), (12, 3.03, z)], .012, m["cream_ptd"])
    b.box("Instrument shelf", (0, 2.75, 5.8), (12, .64, .11), m["steel"], bevel=.02)
    for i, x in enumerate([1.8, 2.8, 3.8]):
        b.cyl("Labeled laboratory reagent bottle", (x, 2.7, 6.13), .24, .54,
              surface("Amber laboratory bottle", (107, 64, 25), .24, 120, .003))
        b.cyl("Bottle screw cap", (x, 2.7, 6.45), .16, .10, m["black_ptd"])
        b.box("Bottle white label", (x, 2.455, 6.13), (.34, .009, .22), m["paperwhite"], bevel=.02)
    b.box("Lab power outlet plate", (3.7, 3.01, 2.2), (.75, .04, .47), m["paperwhite"], bevel=.045)
    for x in [3.48, 3.61, 3.83, 3.96]:
        b.box("Outlet socket", (x, 2.98, 2.22), (.04, .015, .11), m["black"], bevel=.015)
    b.box("Laboratory notes clipboard", (3.65, -1.0, .06), (1.45, 2.0, .10), m["walnut"], bevel=.045)
    b.box("Recorded level measurements", (3.65, -1.0, .12), (1.27, 1.78, .012), m["paperwhite"], bevel=.015)
    b.text("Lab notebook heading", "LEVEL TEST", (3.65, -.34, .132), .13, m["black"])
    for y in [-.65, -.86, -1.07, -1.28, -1.49]:
        b.tube("Notebook ruled row", [(3.1, y, .134), (4.2, y, .134)], .005, m["blue"])
    levels = P["levels"]
    start, end, threshold = [levels[k] for k in ["start", "end", "threshold"]]
    glass = b.mat("Level test clear glass", (209, 230, 230), 0.06, transmission=1)
    for x in [-3.5, -0.5]:
        b.box("Glass tank side", (x, 0, 2.5), (0.065, 1.7, 5), glass, bevel=0.01)
    for y in [-0.85, 0.85]:
        b.box("Glass tank wall", (-2, y, 2.5), (3.0, 0.055, 5), glass, bevel=0.01)
    b.box("Water tank base", (-2, 0, 0.08), (3.2, 1.9, 0.16), m["black_ptd"], bevel=0.045)
    water = b.box(
        "Blue water volume",
        (-2, 0, 1),
        (2.85, 1.55, 1),
        b.mat("Visible blue water", (35, 123, 201), 0.13, transmission=0.35),
        bevel=0.01,
    )
    values = []
    activation = []
    # Native controls hold for five frames, then traverse to the final value.
    for f in range(P["frames"]):
        t = max(0, min(1, (f - 5) / (P["frames"] - 11)))
        v = start + (end - start) * t
        on = v >= threshold if end > start else v <= threshold
        h = 4.6 * v / 100
        water.scale.z = h
        water.location.z = 0.16 + h / 2
        water.keyframe_insert("scale", frame=f + 1)
        water.keyframe_insert("location", frame=f + 1)
        values.append(v)
        activation.append(on)
    for v in range(0, 101, 10):
        z = 0.16 + 4.6 * v / 100
        b.tube("Tank graduation", [(-3.5, -0.90, z), (-3.2, -0.90, z)], 0.015, m["black"])
        b.text("Water percentage", str(v) + "%", (-3.8, -0.91, z), 0.18, m["black"], plane="XZ")
    z = 0.16 + 4.6 * threshold / 100
    b.tube("Threshold level marker", [(-3.45, -0.92, z), (-0.55, -0.92, z)], 0.024, m["red"])
    b.text(
        "Threshold label",
        str(threshold) + "% THRESHOLD",
        (-2, -0.94, z + 0.15),
        0.18,
        m["black"],
        plane="XZ",
    )
    b.box("Wired interlock controller", (2, 0, 0.55), (2.7, 1.6, 1.1), m["black_ptd"], bevel=0.09)
    mat = st.tint("Activate illuminated button", (100, 116, 130)).copy()
    node = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    for f, on in enumerate(activation, 1):
        node.inputs["Base Color"].default_value = b.rgba((30, 191, 65) if on else (92, 115, 146))
        node.inputs["Base Color"].keyframe_insert("default_value", frame=f)
        node.inputs["Emission Color"].default_value = b.rgba(
            (30, 191, 65) if on else (92, 115, 146)
        )
        node.inputs["Emission Color"].keyframe_insert("default_value", frame=f)
        node.inputs["Emission Strength"].default_value = 0.7 if on else 0
        node.inputs["Emission Strength"].keyframe_insert("default_value", frame=f)
    b.cyl("Physical activate pushbutton", (2, -0.1, 1.19), 0.47, 0.16, mat)
    b.text("Controller activate label", "ACTIVATE", (2, -0.61, 1.115), 0.21, m["paperwhite"])
    b.tube(
        "Level sensor cable",
        [(-0.45, 0.75, z), (0.1, 0.9, z), (0.5, 1.2, 0.08), (2, 1.2, 0.08), (2, 0.65, 0.5)],
        0.027,
        m["black"],
    )
    b.box("Level sensor", (-0.43, 0.75, z), (0.19, 0.30, 0.20), m["steel"], bevel=0.025)
    b.tube(
        "Water supply hose",
        [(-3.1, 1.1, 0.1), (-3.1, 1.1, 5.35), (-2, 1.1, 5.35), (-2, 0, 5.1)],
        0.06,
        m["steel"],
    )
    out = finish(
        "A calibrated glass water tank stands on a detailed laboratory bench beside a wired interlock controller. Clearly visible blue water rises or falls from the sample-specific starting percentage to its final percentage. Mark the threshold with a fixed red line and readable percentage scale. The physical ACTIVATE pushbutton turns green immediately when the water crosses that threshold. Keep the tank rigid and show the changing water surface throughout.",
        levels=levels,
        water_levels=values,
        activation=activation,
        correction="Rebuilt threshold states from the task; previous input activation array was falsely constant.",
    )
    out[1]["camera_spec"] = dict(location=[0, -17, 10], target=[-0.25, .1, 2.65], projection="PERSP", lens=50)
    return out


def wood_sculpture(P, m, api):
    table(m, "Carpentry sculpture workbench")
    carpentry_props(m)
    v = P["polycube"]
    vox = np.array(v["fit"]["voxels"], float)
    vox -= np.array(
        [
            (vox[:, 0].min() + vox[:, 0].max()) / 2,
            (vox[:, 1].min() + vox[:, 1].max()) / 2,
            vox[:, 2].min() - 0.5,
        ]
    )
    scale = 1.05
    for i, q in enumerate(vox):
        b.box(
            "Joined wooden sculpture block " + str(i + 1),
            tuple(q * scale),
            (scale * 0.99,) * 3,
            m["maple"],
            bevel=0.018,
        )
        b.cyl(
            "Flush wooden dowel",
            ((q[0] - 0.24) * scale, (q[1] - 0.24) * scale, (q[2] + 0.501) * scale),
            0.035,
            0.005,
            m["walnut"],
        )
    trace = []
    target = np.array([0, 0, (vox[:, 2].max() + 0.5) * scale / 2])
    e = math.radians(v["elevation_deg"])
    distance = 12.5
    for a in v["azimuths_deg"]:
        t = math.radians(a)
        trace.append(
            (
                target
                + distance
                * np.array([math.cos(e) * math.cos(t), math.cos(e) * math.sin(t), math.sin(e)])
            ).tolist()
        )
    out = finish(
        "A joined wooden block sculpture sits fixed on a carpentry workbench with wood grain, flush dowels, tiny join seams, a ruler, chisel, drawings and curled shavings. Preserve the exact recovered block count and connectivity. Orbit the camera smoothly through the native azimuth sequence at its specified constant elevation. The sculpture itself never moves or changes shape.",
        voxels=v["fit"]["voxels"],
        block_count=v["block_count"],
        camera_trace=trace,
        camera_target=target.tolist(),
        elevation_deg=v["elevation_deg"],
        azimuths_deg=v["azimuths_deg"],
    )
    out[1]["camera_spec"] = dict(location=trace[0], target=target.tolist(), ortho_scale=9.5)
    return out


BUILDERS = {
    "rigid_symbol_sequence": sequence,
    "rigid_pivot_bracket": pivot_piece,
    "hardware_pattern_matrix": hardware_matrix,
    "real_wall_clock": wall_clock,
    "water_level_interlock": water_interlock,
    "wooden_orbit_sculpture": wood_sculpture,
}
