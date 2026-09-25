#!/usr/bin/env python3
"""Assemble VIPER eval-ready manifests from generated mp4s.

generate.py shards the flat (item, sample_idx) list across ALL task types
(so that Structural's 70 items and Physics's 32 don't create GPU idle time),
which means any single shard can write videos belonging to many different
task_type dirs, and no single shard "owns" a whole task_type. So the
`test_<variant>/<task_type>.json` manifest that eval/scripts/gpt-4o.py and
score.py expect (with each item's `server_url` populated) has to be built as
a separate step, AFTER generation, by scanning
`test_<variant>/<task_type>_videos/*.mp4` on disk -- not written incrementally
by generate.py itself (which would race across concurrent shards writing the
same task_type.json).

Usage:
    python build_manifest.py --manifest_dir bench/manifests/viper --output_root outputs/viper --variant <tag>

Produces (mirrors models/standalone/wan26.py's own output layout):
    <output_root>/test_<variant>/<task_type>.json   (source item fields + server_url)
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_dir", default="data")
    ap.add_argument("--task_types", default=None, help="Comma-separated subset; default: all data/<t>.json found")
    ap.add_argument("--output_root", default="repo/results/video_inference")
    ap.add_argument("--variant", default="wan2.2-i2v-a14b")
    args = ap.parse_args()

    # Real task_type strings from VIPER's dataset.parquet (16 entries, not the 13 abbreviated
    # names of the paper table; `ttt` carries domain "Structure", distinct from "Structural").
    ALL_TASK_TYPES = [
        "experiment", "game", "navigation", "obj_manipulation",
        "block_rotate", "dice", "image_restore",
        "chess", "maze", "sudoku", "ttt",
        "knowledge", "math", "multimodal", "obj_move", "zoom",
    ]
    if args.task_types:
        task_types = args.task_types.split(",")
    else:
        task_types = sorted(p.stem for p in Path(args.manifest_dir).glob("*.json") if p.stem in ALL_TASK_TYPES)

    out_dir = Path(args.output_root) / f"test_{args.variant}"
    total_items = 0
    total_videos = 0
    for task_type in task_types:
        manifest_path = os.path.join(args.manifest_dir, f"{task_type}.json")
        if not os.path.exists(manifest_path):
            print(f"skip {task_type}: no manifest at {manifest_path}")
            continue
        items = json.loads(Path(manifest_path).read_text())

        video_dir = out_dir / f"{task_type}_videos"
        videos_by_id = {}
        if video_dir.is_dir():
            for f in sorted(video_dir.glob("*.mp4")):
                m = re.match(r"^(.*)_(\d+)\.mp4$", f.name)
                if not m:
                    print(f"  WARNING: unexpected filename, skipping: {f}")
                    continue
                item_id, sample_idx = m.group(1), int(m.group(2))
                videos_by_id.setdefault(item_id, {})[sample_idx] = str(f.resolve())

        n_videos = 0
        for item in items:
            samples = videos_by_id.get(item["id"], {})
            item["server_url"] = [samples[i] for i in sorted(samples.keys())]
            n_videos += len(item["server_url"])

        missing = [it["id"] for it in items if not it["server_url"]]
        out_path = out_dir / f"{task_type}.json"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2))
        print(f"  {task_type:>14s}: {len(items):3d} items, {n_videos:4d} videos -> {out_path}"
              + (f"  (MISSING videos for {len(missing)} items: {missing[:5]}{'...' if len(missing) > 5 else ''})" if missing else ""))
        total_items += len(items)
        total_videos += n_videos

    print(f"total: {total_items} items, {total_videos} videos across {len(task_types)} task types -> {out_dir}")


if __name__ == "__main__":
    main()
