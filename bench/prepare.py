#!/usr/bin/env python3
"""Turn a benchmark's official download into the flat manifest generate.py reads.

Each benchmark is fetched from its own authors (see bench/README.md for the download
command), then:

    python bench/prepare.py <bench> --src <official download> [--ids bench/ids/<bench>.txt]

writes bench/manifests/<bench>.json, a list of

    {"id": ..., "image": <first frame>, "prompt": ..., "out": <output path template>}

restricted to the items in the ID list. `out` is where the benchmark's own evaluator looks
for the video; it may contain {model} (the run's tag) and {s} (sample index, for benches
scored over several samples per item). The ID list defaults to the subset the paper was
measured on; point --ids at your own list to run fewer items.

Benches: vbvr_bench, vbvr_bench_visual_shift, viper, videothinkbench, genvire, vreasonbench, rbench.
WorldScore has its own runner (bench/worldscore/).

Visual shift: add --visual_shift <XVReason-VisualShift>/edited_first_frames/<bench> to swap each
item's first frame for its edited version; everything else (prompt, references, output layout)
stays the same, and the default ID list becomes bench/ids/visual_shift/<bench>.txt. The manifest
is written as <bench>_visual_shift.json -- pass it to generate.py with --manifest.
"""
import argparse
import csv
import io
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- VBVR-Bench
def vbvr_bench(src, work):
    """src: Video-Reason/VBVR-Bench-Data. Items are <split>/<task>/<sample>, output mirrors it."""
    items = []
    for split in ("In-Domain_50", "Out-of-Domain_50"):
        for task in sorted((src / split).iterdir()):
            if not task.is_dir():
                continue
            for sample in sorted(p for p in task.iterdir() if p.is_dir()):
                items.append({
                    "id": f"{split}/{task.name}/{sample.name}",
                    "image": str(sample / "first_frame.png"),
                    "prompt": (sample / "prompt.txt").read_text().strip(),
                    "out": f"{split}/{task.name}/{sample.name}.mp4",
                })
    return items


def vbvr_bench_visual_shift(src, work):
    """src: the `vbvr_bench_visual_shift/` folder of Zane-QIU/XVReason-VisualShift.

    Each Blender clip replaces one VBVR-Bench item one-to-one; the model is conditioned on its
    frame 0 and the Blender-scene prompt. Frame 0 ships as a PNG (first_frames/) so nobody has
    to decode the video to get the exact input."""
    items = []
    for r in csv.DictReader(open(src / "bench_index.csv")):
        items.append({
            "id": r["bench_id"],
            "image": str(src / r["first_frame"]),
            "prompt": r["prompt"].strip(),
            "out": f"{r['bench_id']}.mp4",
        })
    return items


# --------------------------------------------------------------------------- VIPER
def _pil(cell):
    from PIL import Image
    if isinstance(cell, dict):
        return Image.open(io.BytesIO(cell["bytes"])) if cell.get("bytes") else Image.open(cell["path"])
    return Image.open(io.BytesIO(cell))


def viper(src, work):
    """src: Monosail/VIPER (its dataset.parquet, 309 rows).

    Videos go to test_{model}/<task_type>_videos/<id>_{s}.mp4, the layout VIPER's own
    inference wrappers write; the per-task_type JSONs that VIPER's scorer reads are written
    next to the manifest (bench/manifests/viper/<task_type>.json)."""
    import pandas as pd
    df = pd.read_parquet(src / "dataset.parquet" if src.is_dir() else src)
    img_dir = work / "viper" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    items, by_task = [], {}
    for idx, row in df.iterrows():
        iid = row.get("id") or f"{idx:08d}"
        img = img_dir / f"{iid}_image.jpg"
        if not img.exists():
            im = _pil(row["image"])
            (im.convert("RGB") if im.mode in ("RGBA", "LA", "P") else im).save(img, quality=95)
        refs = []                               # the judge compares against these
        cells = row.get("reference_frames")
        for i, cell in enumerate([] if cells is None else list(cells)):
            ref = img_dir / f"{iid}_ref_{i:04d}.jpg"
            if not ref.exists():
                im = _pil(cell)
                (im.convert("RGB") if im.mode in ("RGBA", "LA", "P") else im).save(ref, quality=95)
            refs.append(str(ref))
        items.append({"id": iid, "image": str(img), "prompt": row["prompt"],
                      "out": f"test_{{model}}/{row['task_type']}_videos/{iid}_{{s}}.mp4"})
        seq = lambda v: list(v) if v is not None and not isinstance(v, str) else ([] if v is None else [v])
        by_task.setdefault(row["task_type"], []).append({
            "id": iid, "domain": row["domain"], "task_type": row["task_type"], "prompt": row["prompt"],
            "image": str(img), "reference_frames": refs, "reference_text": seq(row.get("reference_text")),
            "protocol": seq(row.get("protocol")), "server_url": []})
    return items, by_task


# --------------------------------------------------------------------------- VideoThinkBench
def videothinkbench(src, work):
    """src: the extracted minitest_* vision-centric parts of OpenMOSS-Team/VideoThinkBench
    (eyeballing_puzzles/, mazes/, arcagi/, visual_puzzles/). Output <family>/<type>/<id>/video_1.mp4,
    the name the official eyeballing evaluators glob for."""
    sys.path.insert(0, str(HERE / "score" / "videothinkbench"))
    from videothink_items import build_items
    return [{"id": f"{it['family']}/{it['type']}/{it['id']}", "image": it["image"], "prompt": it["prompt"],
             "out": f"{it['family']}/{it['type']}/{it['id']}/video_1.mp4"} for it in build_items(str(src))]


# --------------------------------------------------------------------------- Gen-ViRe
def genvire(src, work):
    """src: ciciciciliu/Gen-Vire_ds (its parquet, 72 rows). Five samples per item (the official
    protocol), laid out as {model}/{model}_<s>/<main>/<sub>/<id>.mp4 for the official step1-3."""
    import pandas as pd
    pq = src if src.is_file() else sorted(src.rglob("*.parquet"))[0]
    df = pd.read_parquet(pq)
    img_dir = work / "genvire" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for _, r in df.iterrows():
        img = img_dir / f"{r['main_category']}__{r['sub_category']}__{r['id']}.png"
        if not img.exists():
            _pil(r["image"]).convert("RGB").save(img)
        items.append({"id": f"{r['main_category']}/{r['sub_category']}/{r['id']}", "image": str(img),
                      "prompt": r["i2v_prompt"],
                      "out": f"{{model}}/{{model}}_{{s}}/{r['main_category']}/{r['sub_category']}/{r['id']}.mp4"})
    return items


# --------------------------------------------------------------------------- V-ReasonBench
VR_TASKS = ["block_slide", "code", "color_connect", "communicating_vessels", "math", "rule_follow",
            "sequence_completion", "shape_fit", "sudoku", "temperature", "tic_tac_toe",
            "visual_analogy", "visual_symmetry"]
VR_PROMPT_KEY = {"block_slide": "Block_slide", "code": "Code", "color_connect": "Color_connect",
                 "communicating_vessels": "Communicating_vessel", "math": "Math",
                 "rule_follow": "Rule_follow", "sequence_completion": "Sequence_completion",
                 "shape_fit": "Shape_fit", "tic_tac_toe": "Tic_tac_toe", "visual_analogy": "Visual_analogy"}


def _vr_prompts(path):
    prompts, key, buf = {}, None, []
    for line in path.read_text().splitlines():
        if line.startswith("=") or line.strip().upper().endswith("PROMPTS"):
            continue
        m = re.match(r"^([A-Za-z_0-9x]+):\s*$", line)
        if m:
            if key and buf:
                prompts[key] = " ".join(buf).strip()
            key, buf = m.group(1), []
        elif line.strip():
            buf.append(line.strip())
    if key and buf:
        prompts[key] = " ".join(buf).strip()
    return prompts


def vreasonbench(src, work):
    """src: a checkout of github.com/yangluo7/V-ReasonBench (dataset/*.png + prompts.txt).
    Output <task>_{model}_<rest>_seed{s}.mp4, the name vreason_bench parses the model tag from --
    so the run tag must not contain '_'."""
    prompts = _vr_prompts(src / "prompts.txt")
    items = []
    for png in sorted((src / "dataset").glob("*.png")):
        task = next(t for t in sorted(VR_TASKS, key=len, reverse=True) if png.stem.startswith(t + "_"))
        rest = png.stem[len(task) + 1:]
        if task == "sudoku":
            key = "4x4" if rest.split("_")[1] == "2" else "9x9"
        elif task in ("visual_symmetry", "temperature"):
            key = rest.split("_")[0]
        else:
            key = VR_PROMPT_KEY[task]
        items.append({"id": png.stem, "image": str(png), "prompt": prompts[key],
                      "out": f"{task}_{{model}}_{rest}_seed{{s}}.mp4"})
    return items


# --------------------------------------------------------------------------- RBench
RB_TASKS = ["common_manipulation", "long-horizon_planning", "multi-entity_collaboration",
            "spatial_relationship", "visual_reasoning"]


def rbench(src, work):
    """src: DAGroup-PKU/RBench (prompts/<category>_prompts.json + imgs/). The five task-oriented
    categories; output {model}/<category>/videos/<NNNN>.mp4 as the official scorer expects."""
    items = []
    for cat in RB_TASKS:
        for i, s in enumerate(json.load(open(src / "prompts" / f"{cat}_prompts.json"))):
            items.append({"id": s["name"], "image": str(src / "imgs" / s["image_path"]), "prompt": s["prompt"],
                          "out": f"{{model}}/{cat}/videos/{i + 1:04d}.mp4"})
    return items


BENCHES = {f.__name__: f for f in (vbvr_bench, vbvr_bench_visual_shift, viper, videothinkbench,
                                   genvire, vreasonbench, rbench)}


def read_ids(path):
    p = Path(path)
    if p.suffix == ".csv":
        return [r["id"] for r in csv.DictReader(open(p))]
    return [l.strip() for l in open(p) if l.strip() and not l.startswith("#")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("bench", choices=sorted(BENCHES))
    ap.add_argument("--src", required=True, help="the benchmark's official download (see bench/README.md)")
    ap.add_argument("--ids", default=None, help="ID list (default: bench/ids/<bench>.*, the paper's subset)")
    ap.add_argument("--visual_shift", default=None,
                    help="edited_first_frames/<bench>/ of Zane-QIU/XVReason-VisualShift: replace each "
                         "item's first frame with its visually shifted version (prompts unchanged)")
    ap.add_argument("--out_dir", default=str(HERE / "manifests"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = BENCHES[args.bench](Path(args.src).resolve(), out_dir)
    items, extra = res if isinstance(res, tuple) else (res, None)

    if args.visual_shift:
        vs = Path(args.visual_shift).resolve()
        edited = {r["id"]: str(vs / r["file"]) for r in csv.DictReader(open(vs / "index.csv"))}
        items = [dict(it, image=edited[it["id"]]) for it in items if it["id"] in edited]
        if extra:
            extra = {t: [dict(r, image=edited[r["id"]]) for r in rows if r["id"] in edited]
                     for t, rows in extra.items()}
    ids_dir = HERE / "ids" / ("visual_shift" if args.visual_shift else "")
    ids_path = args.ids or next(str(p) for p in sorted(ids_dir.glob(f"{args.bench}.*")))
    ids = read_ids(ids_path)
    by_id = {it["id"]: it for it in items}
    missing = [i for i in ids if i not in by_id]
    if missing:
        sys.exit(f"{len(missing)} ids from {ids_path} are not in the download, e.g. {missing[:3]} -- "
                 f"wrong --src, or a different release of the benchmark")
    for it in by_id.values():
        if not os.path.exists(it["image"]):
            sys.exit(f"missing input image {it['image']}")
    sel = [by_id[i] for i in ids]
    name = args.bench + ("_visual_shift" if args.visual_shift else "")
    dst = out_dir / f"{name}.json"
    dst.write_text(json.dumps(sel, ensure_ascii=False, indent=1))
    print(f"{args.bench}: {len(sel)} of {len(items)} items -> {dst}")

    if extra:                                   # VIPER's per-task_type files, selected items only
        keep = set(ids)
        sub = out_dir / name
        sub.mkdir(exist_ok=True)
        for task_type, rows in sorted(extra.items()):
            rows = [r for r in rows if r["id"] in keep]
            if rows:
                (sub / f"{task_type}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(f"  per-task_type files for the scorer -> {sub}/")


if __name__ == "__main__":
    main()
