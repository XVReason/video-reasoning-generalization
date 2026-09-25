#!/usr/bin/env python3
"""Raw WorldScore aspect scores for every model that has results on disk.

Companion to reference_scores.py, which covers only the four open-source reference
models. This one sweeps MODEL_PATH and reports raw per-aspect means for everything,
so the LoRA variants and their backbones can be read off one table.

Raw only -- no WorldScore-Verified. Verified re-centres camera_control on T_base, the
camera_control of that backbone's own un-LoRA'd baseline, so it is defined per backbone
group and is not comparable across the Wan / LTX / standalone rows that share this table.
Use ws_table.py when a Verified number within one backbone is what is wanted.

Static is the plain 7-aspect mean (the official WorldScore-Static definition) over the
static/photorealistic split (1000 instances / 1400 clips), NOT the full static split of
2000 that the published leaderboard uses. Same definition, different sample.

    python raw_scores.py                       # every model with results
    python raw_scores.py --min-instances 1000  # only complete runs (default)
    python raw_scores.py --models Wan2.2-blend73 LTX-2
    python raw_scores.py --csv out.csv --json out.json
"""
import argparse
import csv
import glob
import json
import os

ROOT = os.environ.get("MODEL_PATH", "./WorldScore_models")

ASPECTS = [
    ("camera_control", "camera_error"),
    ("object_control", "object_detection"),
    ("content_alignment", "clip_score"),
    ("subjective_quality", None),           # mean of clip_iqa+ and clip_aesthetic
    ("3d_consistency", "reprojection_error"),
    ("photometric_consistency", "optical_flow_aepe"),
    ("style_consistency", "gram_matrix"),
]
NAMES = ["cam", "obj", "content", "subj", "3d", "photo", "style"]


def summarise(model_dir):
    base = os.path.join(ROOT, model_dir, "worldscore_output")
    acc = {n: [] for n in NAMES}
    n_inst = 0
    for f in glob.glob(os.path.join(base, "**", "evaluation.json"), recursive=True):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        n_inst += 1
        for (aspect, metric), name in zip(ASPECTS, NAMES):
            sub = d.get(aspect)
            if not sub:
                continue
            if metric is None:
                ms = [v["score_normalized"] for v in sub.values()]
                if ms:
                    acc[name].append(100.0 * sum(ms) / len(ms))
            elif metric in sub:
                acc[name].append(100.0 * sub[metric]["score_normalized"])
    if not n_inst:
        return None
    out = {"instances": n_inst, "aspects": {}, "counts": {}}
    for n in NAMES:
        if acc[n]:
            out["aspects"][n] = round(sum(acc[n]) / len(acc[n]), 2)
            out["counts"][n] = len(acc[n])
    # Refuse to average a partial aspect set -- a missing aspect would silently
    # shift Static rather than showing up as a gap.
    out["static"] = (round(sum(out["aspects"].values()) / len(NAMES), 2)
                     if len(out["aspects"]) == len(NAMES) else None)
    return out


def backbone(m):
    if m.startswith("Wan2.2-I2V-A14B"):
        return (0, 0, m)        # the Wan backbone's own baseline, pinned first
    if m.startswith("Wan2.2-"):
        return (0, 1, m)
    if m == "LTX-2.3-dev":
        return (1, 0, m)        # ditto for LTX
    if m.startswith("LTX-2.3-"):
        return (1, 1, m)
    return (2, 0, m)            # standalone open-source models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--min-instances", type=int, default=1000)
    ap.add_argument("--sort", choices=["group", "static"], default="group")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    models = args.models or sorted(
        d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d, "worldscore_output"))
    )

    results, skipped = {}, []
    for m in models:
        s = summarise(m)
        if s is None or s["instances"] < args.min_instances:
            skipped.append((m, 0 if s is None else s["instances"]))
            continue
        results[m] = s

    order = (sorted(results, key=backbone) if args.sort == "group"
             else sorted(results, key=lambda m: -(results[m]["static"] or -1)))

    hdr = f"| {'model':24s} | {'n':>5s} | " + " | ".join(f"{x:>7s}" for x in NAMES) + " | Static |"
    print(hdr)
    print("|" + "|".join("-" * (len(c) + 2) for c in hdr.split("|")[1:-1]) + "|")
    prev = None
    for m in order:
        s = results[m]
        if args.sort == "group" and prev is not None and backbone(m)[0] != prev:
            print("|" + "|".join(" " * (len(c) + 2) for c in hdr.split("|")[1:-1]) + "|")
        prev = backbone(m)[0]
        a = s["aspects"]
        cells = " | ".join(f"{a.get(x, float('nan')):7.2f}" for x in NAMES)
        static = f"{s['static']:6.2f}" if s["static"] is not None else "   n/a"
        print(f"| {m:24s} | {s['instances']:5d} | {cells} | {static} |")

    print(f"\n# {len(results)} models, raw per-aspect means, no WorldScore-Verified "
          f"(Verified needs a per-backbone T_base; see ws_table.py).")
    print("# content_alignment is defined on 700 of the 1000 instances; the other six on all 1000.")
    print("# Static = plain 7-aspect mean over static/photorealistic (1000), NOT the "
          "leaderboard's full static split (2000).")
    if skipped:
        print(f"# skipped (< {args.min_instances} instances): "
              + ", ".join(f"{m}({n})" for m, n in skipped))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "instances"] + NAMES + ["static"])
            for m in order:
                s = results[m]
                w.writerow([m, s["instances"]] + [s["aspects"].get(n) for n in NAMES] + [s["static"]])
        print(f"# wrote {args.csv}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"# wrote {args.json}")


if __name__ == "__main__":
    main()
