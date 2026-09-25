#!/usr/bin/env python3
"""Score VBVR-Bench videos with the official VBVR-EvalKit and report the paper's breakdown.

  git clone https://github.com/Video-Reason/VBVR-EvalKit && cd VBVR-EvalKit
  git checkout 4ce1ac4 && git apply /path/to/xvreason/bench/score/vbvr_bench/vbvr_evalkit_no_padding_crop.patch
  python bench/score/vbvr_bench/score.py --evalkit /path/to/VBVR-EvalKit \
      --gt /path/to/VBVR-Bench-Data --videos outputs/vbvr_bench --name wan22abstract

The patch matters: EvalKit's padding-crop heuristic mistakes the white/grey canvas margins of
many VBVR tasks for letterboxing and crops real content, shifting coordinates against the
ground truth. Our generated videos are always full-bleed, so we plain-resize instead; every
VBVR-Bench number in the paper is scored with it applied.

Only the videos present are scored, so a partial run (a subset of bench/ids/vbvr_bench.csv)
works as-is. Scores are 0-1 means over items; the paper reports them x100:
Overall, In-Domain / Out-of-Domain, and within each the reasoning / instruction-following
split of the VBVR-Bench task types (bench/ids/vbvr_bench.csv, column `class`).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = HERE.parent.parent / "ids" / "vbvr_bench.csv"


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evalkit", required=True, help="VBVR-EvalKit checkout (patched)")
    ap.add_argument("--gt", required=True, help="Video-Reason/VBVR-Bench-Data")
    ap.add_argument("--videos", required=True, help="output root of generate.py --bench vbvr_bench")
    ap.add_argument("--name", required=True)
    ap.add_argument("--results_dir", default="results/vbvr_bench")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    sys.path.insert(0, args.evalkit)
    from vbvr_bench import VBVRBench
    os.makedirs(args.results_dir, exist_ok=True)
    bench = VBVRBench(gt_base_path=args.gt, output_path=args.results_dir, device=args.device)
    scores = {}
    for split in ("In-Domain_50", "Out-of-Domain_50"):
        res = bench.evaluate(videos_path=args.videos, name=f"{args.name}__{split}", split=split,
                             task_specific_only=True)
        for d in res["detailed"]:
            vp = Path(d["video_path"])
            scores[f"{split}/{vp.parent.name}/{vp.stem}"] = d["score"]

    cls = {r["id"]: r for r in csv.DictReader(open(IDS))}
    groups = {"overall": [], "In-Domain": [], "Out-of-Domain": [],
              "reasoning": [], "instruction_following": []}
    for k, v in scores.items():
        r = cls[k]
        for g in ("overall", r["split"], r["class"], f"{r['split']}/{r['class']}"):
            groups.setdefault(g, []).append(v)
    summary = {g: {"score": round(100 * mean(v), 2), "n": len(v)} for g, v in groups.items()}
    out = Path(args.results_dir) / f"{args.name}_summary.json"
    out.write_text(json.dumps({"name": args.name, "summary": summary, "per_item": scores}, indent=1))
    for g, s in summary.items():
        print(f"{g:40s} {s['score']:6.2f}  (n={s['n']})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
