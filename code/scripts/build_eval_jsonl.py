#!/usr/bin/env python3
"""Build per-task eval JSONL files for all 300 val samples.

One-time setup — these files are shared across all models.
Outputs eval_full/eval_inputs/{task}.jsonl.

Run on login node (no GPU needed):
    python build_eval_jsonl.py
"""
import json
import os
from pathlib import Path
from PIL import Image

ROOT     = Path(os.environ.get("PERCEPTION_REPO", Path(__file__).resolve().parents[1]))
VAL_ROOT = ROOT / "val_data"
OUT_DIR  = ROOT / "eval_full" / "eval_inputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TASKS = ["seg", "edge", "sr", "lowlight", "denoise", "keypoint"]


def img_dims(p: Path):
    with Image.open(p) as im:
        return im.height, im.width


def load_all_samples():
    """Load and group all 300 val samples by task."""
    by_task = {t: [] for t in TASKS}
    with open(VAL_ROOT / "prompts.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            task = rec["video_path"].split("/")[1]
            by_task[task].append(rec)
    return by_task


def build_simple(task, gt_field, samples):
    """Build eval JSONL for seg/edge/sr/lowlight/denoise."""
    out = []
    for s in samples:
        sid    = Path(s["first_frame_path"]).stem
        gt_rel = s["last_frame_path"]
        gt_abs = VAL_ROOT / gt_rel
        assert gt_abs.exists(), f"missing GT: {gt_abs}"
        h, w = img_dims(gt_abs)
        out.append({
            "sample_id":    sid,
            "image_height": h,
            "image_width":  w,
            gt_field:       f"val_data/{gt_rel}",
            "prompt":       s["prompt"],
        })
    out_path = OUT_DIR / f"{task}.jsonl"
    with open(out_path, "w") as f:
        for e in out:
            f.write(json.dumps(e) + "\n")
    print(f"{task}: {len(out)} samples → {out_path}")


def build_keypoint(samples):
    """Build keypoint eval JSONL with target_kps from full dataset."""
    # Load target_kps from full keypoint samples
    full_idx = {}
    with open(ROOT / "perception/keypoint/samples.jsonl") as f:
        for line in f:
            s = json.loads(line)
            full_idx[s["sample_id"]] = s

    out = []
    for s in samples:
        sid    = Path(s["first_frame_path"]).stem
        assert sid in full_idx, f"keypoint sid not in samples.jsonl: {sid}"
        base   = full_idx[sid]
        gt_rel = s["last_frame_path"]
        gt_abs = VAL_ROOT / gt_rel
        assert gt_abs.exists(), f"missing keypoint GT: {gt_abs}"
        out.append({
            "sample_id":    sid,
            "image_height": base["image_height"],
            "image_width":  base["image_width"],
            "gt_path":      f"val_data/{gt_rel}",
            "target_kps":   base["target_kps"],
            "prompt":       s["prompt"],
        })
    out_path = OUT_DIR / "keypoint.jsonl"
    with open(out_path, "w") as f:
        for e in out:
            f.write(json.dumps(e) + "\n")
    print(f"keypoint: {len(out)} samples → {out_path}")


def main():
    by_task = load_all_samples()
    for t in TASKS:
        print(f"  {t}: {len(by_task[t])} samples")

    build_simple("seg",      "gt_path",    by_task["seg"])
    build_simple("edge",     "gt_path",    by_task["edge"])
    build_simple("sr",       "image_path", by_task["sr"])
    build_simple("lowlight", "image_path", by_task["lowlight"])
    build_simple("denoise",  "image_path", by_task["denoise"])
    build_keypoint(by_task["keypoint"])
    print("\nDone. Eval inputs ready in", OUT_DIR)


if __name__ == "__main__":
    main()
