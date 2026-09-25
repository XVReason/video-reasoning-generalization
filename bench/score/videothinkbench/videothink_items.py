"""Shared item manifest for the VideoThinkBench minitest vision-centric benchmark.

Builds a flat list of generation items from the extracted minitest data under
``data/`` (see README.md for how that data was fetched from
OpenMOSS-Team/VideoThinkBench). Used by both gen_wan22.py (to know what to
generate) and eval_all.py (to know how to score what was generated).

Directory layout on disk (as unzipped from the HF dataset's minitest_* parts):

    data/eyeballing_puzzles/<type>/{data.json,puzzles/,solutions/}   (21 types x 10 = 210)
    data/mazes/<type>/{data.json,puzzles/,solutions/}                (3 types, 50 total)
    data/arcagi/{data.json,puzzles/,solutions/}                      (140, no subtypes)
    data/visual_puzzles/<type>/{data.json,puzzles/,solutions/}       (10 types x 10 = 100)

Each item dict has:
    family:    "eyeballing" | "maze" | "arcagi" | "visual_puzzle"
    type:      puzzle subtype name (== family for arcagi, which has no subtypes)
    id:        the puzzle's "id" field from data.json
    image:     absolute path to the input (first-frame) PNG
    prompt:    the text prompt to feed Wan2.2 (the benchmark's own "prompt" field,
               which is what instructs the model to draw/mark in red)
    metadata_path: absolute path to the type's data.json (for the official evaluators)
    base_dir:  absolute path to the type dir (evaluators resolve relative paths from here)
    record:    the raw data.json record (only really needed for visual_puzzle scoring)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def _load(metadata_path: Path) -> List[Dict]:
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _type_dirs(root: Path) -> List[Path]:
    """Subdirectories of a family root, or nothing if the family is absent.

    A VIPE data root mirrors only the families whose judge can read a photorealistic frame
    (see vipe/items2.py), so mazes/ and arcagi/ simply do not exist there -- iterating them
    unconditionally raised FileNotFoundError and took the whole loader down.
    """
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())


def build_items(data_root: str) -> List[Dict]:
    root = Path(data_root)
    items: List[Dict] = []

    # --- eyeballing (point-target puzzles: midpoint, mirror, ray, ...) ---
    eyeball_root = root / "eyeballing_puzzles"
    for type_dir in _type_dirs(eyeball_root):
        meta_path = type_dir / "data.json"
        if not meta_path.is_file():
            continue
        for rec in _load(meta_path):
            items.append({
                "family": "eyeballing",
                "type": type_dir.name,
                "id": rec["id"],
                "image": str((type_dir / rec["image"]).resolve()),
                "prompt": rec["prompt"],
                "metadata_path": str(meta_path.resolve()),
                "base_dir": str(type_dir.resolve()),
                "record": rec,
            })

    # --- mazes (maze_square, maze_hexagon, maze_labyrinth) ---
    maze_root = root / "mazes"
    for type_dir in _type_dirs(maze_root):
        meta_path = type_dir / "data.json"
        if not meta_path.is_file():
            continue
        for rec in _load(meta_path):
            items.append({
                "family": "maze",
                "type": type_dir.name,
                "id": rec["id"],
                "image": str((type_dir / rec["image"]).resolve()),
                "prompt": rec["prompt"],
                "metadata_path": str(meta_path.resolve()),
                "base_dir": str(type_dir.resolve()),
                "record": rec,
            })

    # --- ARC-AGI-2 (single flat set, no subtypes) ---
    arc_dir = root / "arcagi"
    meta_path = arc_dir / "data.json"
    if meta_path.is_file():
        for rec in _load(meta_path):
            items.append({
                "family": "arcagi",
                "type": "arcagi",
                "id": rec["id"],
                "image": str((arc_dir / rec["image"]).resolve()),
                "prompt": rec["prompt"],
                "metadata_path": str(meta_path.resolve()),
                "base_dir": str(arc_dir.resolve()),
                "record": rec,
            })

    # --- visual puzzles (color_grid, shape_reflect, ...) ---
    vp_root = root / "visual_puzzles"
    for type_dir in _type_dirs(vp_root):
        meta_path = type_dir / "data.json"
        if not meta_path.is_file():
            continue
        for rec in _load(meta_path):
            items.append({
                "family": "visual_puzzle",
                "type": type_dir.name,
                "id": rec["id"],
                "image": str((type_dir / rec["image"]).resolve()),
                "prompt": rec["prompt"],
                "metadata_path": str(meta_path.resolve()),
                "base_dir": str(type_dir.resolve()),
                "record": rec,
            })

    return items


def item_video_path(output_root: str, item: Dict) -> Path:
    """Canonical mp4 location for one item: <output_root>/<family>/<type>/<id>/video_1.mp4

    One mp4 per own directory (not just <id>.mp4 in a shared dir) because the
    official eyeballing evaluators (VisionCentric/puzzle/point_target_base.py,
    puzzle/arc_connect/evaluator.py) glob for video files *in the candidate
    image's parent directory* to do their "Major Frame" majority vote, and the
    base class's transcribe_video() looks for a file literally named
    "video_1.mp4" in that directory -- so we use that exact name everywhere.
    """
    return Path(output_root) / item["family"] / item["type"] / item["id"] / "video_1.mp4"


if __name__ == "__main__":
    import argparse
    import collections

    ap = argparse.ArgumentParser(description="Sanity-print the item manifest")
    ap.add_argument("--data_root", default=str(Path(__file__).parent / "data"))
    args = ap.parse_args()
    items = build_items(args.data_root)
    counts = collections.Counter(it["family"] for it in items)
    print(f"total items: {len(items)}")
    for fam, n in counts.items():
        print(f"  {fam}: {n}")
    missing = [it for it in items if not Path(it["image"]).exists()]
    print(f"missing images: {len(missing)}")
    for it in missing[:5]:
        print("  MISSING", it["image"])
