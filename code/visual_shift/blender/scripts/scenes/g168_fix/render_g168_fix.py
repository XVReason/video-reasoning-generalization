"""G-168 re-render: the published scene with its candidates and answer mark repaired."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kits as K  # noqa: E402
import render_any as ra  # noqa: E402
import render_designs as b  # noqa: E402
import stage as st  # noqa: E402

PLAN = json.loads((HERE / "g168_mark_plan.json").read_text())
SEGMENTS = 120
PAINT_TOP = 0.012
PAINT_BOTTOM = -0.004
PAINT_RGB = (205, 20, 16)
BUILT: dict = {"candidates": [], "segments": []}


def frame_butt_jointed(root, w, h, rgb, m, shape="rect", seed=0):
    """kits.frame with butt-jointed corners: the side bars stop at the top/bottom bars."""
    d = max(w, h)
    moulding = st.tint("Frame moulding", rgb, 0.55, noise=0.25)
    t = min(w, h) * 0.12
    for sx, sy, size in (
        (1, 0, (t, h - 2 * t, d * 0.1)),
        (-1, 0, (t, h - 2 * t, d * 0.1)),
        (0, 1, (w, t, d * 0.1)),
        (0, -1, (w, t, d * 0.1)),
    ):
        b.box(
            "Frame moulding",
            (sx * (w / 2 - t / 2), sy * (h / 2 - t / 2), d * 0.05),
            size,
            moulding,
            root,
            bevel=t * 0.12,
        )
    b.box("Glazing", (0, 0, d * 0.03), (w - 2 * t, h - 2 * t, d * 0.01), m["glassy"], root, bevel=0)
    b.box("Backing", (0, 0, d * 0.02), (w - 2 * t, h - 2 * t, d * 0.008), m["card"], root, bevel=0)
    return d * 0.1


def bind_candidates(P: dict, card: dict, m: dict) -> None:
    """One frame per abstract rectangle, all from the same kit builder, static all clip."""
    for i, o in enumerate(P["initial_objects"]):
        shape = ra.shape_of(o)
        w, h = o["size"][0] * ra.S, o["size"][1] * ra.S
        root = b.root(f"Candidate {i}")
        height = K.build(card["kit"], shape, root, w, h, o["rgb"], m, seed=i)
        x, y = ra.px(o["center"])
        root.location = (x, y, card.get("lift", 0.0))
        ra.HEIGHTS[f"c{i}"] = round(height, 3)
        BUILT["candidates"].append(dict(id=f"c{i}", root=root, obj=o, w=w, h=h, height=height))


def drawn(progress: float) -> int:
    if progress <= 0:
        return 0
    return max(1, min(SEGMENTS, math.floor(progress * SEGMENTS + 1e-9)))


def bind_circle(P: dict, card: dict, m: dict) -> None:
    """The answer circle: a red paint stroke on the bench, drawn on the abstract's timing."""
    plan = PLAN[P["sample"]]
    frames = P["frames"]
    assert len(plan["progress"]) == frames, (len(plan["progress"]), frames)
    cx, cy = ra.px(plan["circle"]["center"])
    r = plan["circle"]["radius"] * ra.S
    hw = plan["circle"]["half_width"] * ra.S
    red = b.mat("G-168 red paint", PAINT_RGB, 0.6)
    start = -math.pi / 2
    sub = 4

    def v(jj: int, side: int, lvl: int) -> int:
        """Vertex index of (arc step jj, inner/outer side, top/bottom level)."""
        return 4 * jj + 2 * side + lvl

    for k in range(SEGMENTS):
        a0 = start + math.tau * k / SEGMENTS
        a1 = start + math.tau * (k + 1) / SEGMENTS
        angles = [a0 + (a1 - a0) * j / sub for j in range(sub + 1)]
        verts = []
        for a in angles:
            ca, sa = math.cos(a), math.sin(a)
            for rr in (r - hw, r + hw):
                verts.append((cx + rr * ca, cy + rr * sa, PAINT_TOP))
                verts.append((cx + rr * ca, cy + rr * sa, PAINT_BOTTOM))
        faces = []
        for j in range(sub):
            faces.append((v(j, 0, 0), v(j, 1, 0), v(j + 1, 1, 0), v(j + 1, 0, 0)))  # top
            faces.append((v(j, 1, 0), v(j, 1, 1), v(j + 1, 1, 1), v(j + 1, 1, 0)))  # outer
            faces.append((v(j, 0, 1), v(j, 0, 0), v(j + 1, 0, 0), v(j + 1, 0, 1)))  # inner
        faces.append((v(0, 0, 0), v(0, 0, 1), v(0, 1, 1), v(0, 1, 0)))  # start cap
        faces.append((v(sub, 0, 0), v(sub, 1, 0), v(sub, 1, 1), v(sub, 0, 1)))  # end cap
        seg = b.mesh(f"G-168 circle stroke {k:03d}", verts, faces, red)
        on = []
        for f in range(frames):
            vis = k < drawn(plan["progress"][f])
            ra.set_visible(seg, vis, f + 1)
            on.append(vis)
        BUILT["segments"].append(on)


def project(scene, cam, pts) -> list[list[float]]:
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    out = []
    for p in pts:
        v = world_to_camera_view(scene, cam, Vector(p))
        out.append(
            [
                round(v.x * scene.render.resolution_x, 1),
                round((1 - v.y) * scene.render.resolution_y, 1),
            ]
        )
    return out


def finish_report(args_out: Path, sample: str) -> None:
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    cam = scene.camera
    plan = PLAN[sample]
    rp = args_out / "render.json"
    rep = json.loads(rp.read_text())
    cands = []
    for c in BUILT["candidates"]:
        root, w, h, H = c["root"], c["w"], c["h"], c["height"]
        x, y, z = root.location
        foot = [
            (x - w / 2, y - h / 2, z),
            (x + w / 2, y - h / 2, z),
            (x + w / 2, y + h / 2, z),
            (x - w / 2, y + h / 2, z),
        ]
        top = [(px_, py_, z + H) for px_, py_, _ in foot]
        parts = sorted(
            (
                ch.name.split(".")[0],
                ch.data.materials[0].name.split(".")[0] if ch.data and ch.data.materials else None,
            )
            for ch in root.children
        )
        dims = sorted(
            (ch.name.split(".")[0], round(ch.dimensions.z / max(w, h), 4)) for ch in root.children
        )
        cands.append(
            dict(
                id=c["id"],
                rgb=c["obj"]["rgb"],
                center_canvas=c["obj"]["center"],
                size_canvas=c["obj"]["size"],
                aspect=round(max(c["obj"]["size"]) / min(c["obj"]["size"]), 4),
                parts=[p for p, _ in parts],
                part_heights_rel=dims,
                height=round(H, 4),
                footprint_px=project(scene, cam, foot),
                top_px=project(scene, cam, top),
            )
        )
    cx, cy = ra.px(plan["circle"]["center"])
    r = plan["circle"]["radius"] * ra.S
    hw = plan["circle"]["half_width"] * ra.S
    ring = {
        f"{name}_px": project(
            scene,
            cam,
            [
                (cx + rr * math.cos(t), cy + rr * math.sin(t), PAINT_TOP)
                for t in (math.tau * i / 72 for i in range(72))
            ],
        )
        for name, rr in (("inner", r - hw), ("centre", r), ("outer", r + hw))
    }
    seg_on = [sum(s[f] for s in BUILT["segments"]) for f in range(len(plan["progress"]))]
    overlay = hashlib.sha256(
        Path(__file__).read_bytes() + (HERE / "g168_mark_plan.json").read_bytes()
    ).hexdigest()
    red_objects = [
        ob.name
        for ob in scene.objects
        if ob.type == "MESH"
        and not ob.name.startswith("G-168 circle stroke")
        and any(
            ms.material and ms.material.name.startswith(("Marker red", "G-168 red"))
            for ms in ob.material_slots
        )
    ]
    x0, y0, x1, y1 = rep["framing"]["play_extent"]
    horizontal = math.hypot(cam.location.x - (x0 + x1) / 2, cam.location.y - (y0 + y1) / 2)
    rep.update(
        elements=len(BUILT["candidates"]),
        shape_classes=[ra.shape_of(o) for o in PLAN_INPUT["initial_objects"]],
        elements_source="initial_objects (tracked `objects` carry the red annotation)",
        mark="paint",
        mark_style="drawn_circle",
        camera_actual={
            "matrix_world": [list(map(float, row)) for row in cam.matrix_world],
            "lens_mm": cam.data.lens,
            "elevation_deg": round(math.degrees(math.atan2(cam.location.z, horizontal)), 2),
        },
        g168_fix=dict(
            overlay="render_g168_fix.py",
            overlay_sha256=overlay,
            base_bundle_sha256="a2e8da568d824ba6feb30549d6216bf27522096108a0f8796775ce4039cbc75b",
            base_source_code_sha256=rep.get("source_code_sha256"),
            answer=plan["answer"],
            circle=plan["circle"],
            abstract_circle=plan["abstract_circle"],
            onset_frame_abstract=plan["onset_frame"],
            settle_frame_abstract=plan["settle_frame"],
            segments=SEGMENTS,
            segments_visible_by_frame=seg_on,
            first_visible_frame=next((f for f, n in enumerate(seg_on) if n), None),
            complete_frame=next((f for f, n in enumerate(seg_on) if n == SEGMENTS), None),
            paint_rgb=list(PAINT_RGB),
            other_red_meshes=red_objects,
            candidates=cands,
            ring=ring,
            world_units_per_canvas_px=ra.S,
        ),
    )
    rp.write_text(json.dumps(rep, indent=2))


PLAN_INPUT: dict = {}


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    fam = argv[argv.index("--family") + 1]
    sample = argv[argv.index("--sample") + 1]
    out = Path(argv[argv.index("--out") + 1])
    inputs = Path(argv[argv.index("--inputs") + 1])
    if fam != "G-168":
        raise SystemExit("render_g168_fix.py renders G-168 only")
    PLAN_INPUT.update(json.loads((inputs / fam / sample / "input.json").read_text()))
    assert PLAN[sample]["source_sha256"] == PLAN_INPUT["source_sha256"], sample
    assert all(builder is K.frame for builder, _ in K.KITS["frames"].values())
    K.KITS["frames"] = {k: (frame_butt_jointed, {}) for k in K.KITS["frames"]}
    ra.bind_objects = bind_candidates
    ra.bind_annotation = bind_circle
    ra.main()
    finish_report(out, sample)
    print(f"G168_FIX_COMPLETE {sample}", flush=True)


if __name__ == "__main__":
    main()
