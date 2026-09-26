#!/usr/bin/env python3
"""Compute the Simulation-Calibrated score reported in the paper (0.7 Ability + 0.3 Consistency).

Plain WorldScore-Static (mean of the 7 aspects) is NOT the number to report: three of the
seven aspects -- 3d / photometric / style consistency -- are frame-to-frame *stability*
metrics that a near-frozen video maximizes for free. So a LoRA that barely animates scores
well on Static while a camera-control specialist ranks mid. Only camera_control penalises
freezing.

The calibrated score fixes that by pushing camera_control through a sigmoid centred on the backbone's
OWN baseline (so the baseline sits at exactly 50) and splitting the aspects into an Ability
group and a Consistency group, weighted 70/30.

Because T_base is per-backbone, Calibrated scores are comparable WITHIN a backbone only.
Comparing a Wan number against an LTX number is meaningless -- compare each against its own
baseline instead.

    python calibrated_score.py <model_dir_or_worldscore.json> [...]
    python calibrated_score.py raw.json       # the --json output of raw_scores.py (all its models)
    python calibrated_score.py --all          # every model under $MODEL_PATH
"""
import argparse, glob, json, math, os, sys

# camera_control of each backbone's un-LoRA'd baseline; the sigmoid midpoint.
T_BASE = {"wan": 32.45, "ltx": 24.58}
ABILITY = ["object_control", "content_alignment", "subjective_quality"]
CONSISTENCY = ["3d_consistency", "photometric_consistency", "style_consistency"]


def backbone_of(name):
    n = name.lower()
    if "ltx" in n:
        return "ltx"
    if "wan" in n:
        return "wan"
    raise ValueError(f"cannot tell backbone from {name!r}; T_base is per-backbone")


def calibrated(scores, backbone):
    a_cam = 100 / (1 + math.exp(-(scores["camera_control"] - T_BASE[backbone]) / 2.5))
    ability = (a_cam + sum(scores[k] for k in ABILITY)) / 4
    consistency = sum(scores[k] for k in CONSISTENCY) / 3
    return 0.7 * ability + 0.3 * consistency, a_cam, ability, consistency


SHORT = {"cam": "camera_control", "obj": "object_control", "content": "content_alignment",
         "subj": "subjective_quality", "3d": "3d_consistency", "photo": "photometric_consistency",
         "style": "style_consistency"}


def load_raw_table(path):
    """raw_scores.py --json: {model: {"aspects": {cam, obj, ...}, ...}} -> [(name, scores)]."""
    try:
        d = json.load(open(path))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or not d or not all(isinstance(v, dict) and "aspects" in v for v in d.values()):
        return None
    return [(m, {SHORT[k]: x for k, x in v["aspects"].items() if k in SHORT}) for m, v in d.items()]


def load(path):
    if os.path.isdir(path):
        for cand in (os.path.join(path, "worldscore_output", "worldscore.json"),
                     os.path.join(path, "worldscore.json")):
            if os.path.exists(cand):
                path = cand
                break
        else:
            return None, None
    d = json.load(open(path))
    # raw files nest the aspects under a "scores" key in some layouts
    scores = d.get("scores", d)
    if not all(k in scores for k in ["camera_control"] + ABILITY + CONSISTENCY):
        return None, None
    name = d.get("model") or os.path.basename(path.split("/worldscore_output")[0])
    return name, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--all", action="store_true", help="scan $MODEL_PATH")
    args = ap.parse_args()

    paths = list(args.paths)
    if args.all:
        root = os.environ.get("MODEL_PATH")
        if not root:
            sys.exit("MODEL_PATH not set")
        paths += sorted(glob.glob(os.path.join(root, "*")))

    loaded = []
    for p in paths:
        table = load_raw_table(p) if p.endswith(".json") else None
        loaded += table if table is not None else [load(p)]
    rows = []
    for name, scores in loaded:
        if scores is None or not all(k in scores for k in ["camera_control"] + ABILITY + CONSISTENCY):
            continue
        try:
            bb = backbone_of(name)
        except ValueError as e:
            print(f"  skip {name}: {e}", file=sys.stderr)
            continue
        v, a_cam, ability, cons = calibrated(scores, bb)
        static = sum(scores[k] for k in ["camera_control"] + ABILITY + CONSISTENCY) / 7
        rows.append((bb, name, v, static, a_cam, scores["camera_control"], ability, cons))

    for bb in ("wan", "ltx"):
        sub = sorted([r for r in rows if r[0] == bb], key=lambda r: -r[2])
        if not sub:
            continue
        print(f"\n=== {bb.upper()}  (T_base={T_BASE[bb]}, sorted by Calibrated) ===")
        print(f"{'#':>3} {'model':38s} {'Calibrated':>10s} {'Static':>7s} {'A_cam':>7s} {'cam':>6s}")
        for i, (_, name, v, static, a_cam, cam, _, _) in enumerate(sub, 1):
            print(f"{i:>3} {name:38s} {v:10.2f} {static:7.2f} {a_cam:7.2f} {cam:6.2f}")


if __name__ == "__main__":
    main()
