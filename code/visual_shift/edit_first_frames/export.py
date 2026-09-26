#!/usr/bin/env python3
"""Stage 5 of the visual-shift pipeline: write the verified edits as edited_first_frames/<bench>/.

The output is the layout of Zane-QIU/XVReason-VisualShift, which `bench/prepare.py --visual_shift`
reads: index.csv (id, file, source) plus one image per item. Items whose edit never passed
verification keep their original image (source = original).
"""
import argparse, csv, json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apply_edits import safe_name                     # noqa: E402


def verified_ok(outdir):
    """Ids whose latest verification record in <outdir>/_verify.jsonl is ok."""
    last = {}
    path = os.path.join(outdir, "_verify.jsonl")
    if os.path.isfile(path):
        for line in open(path):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            last[d["id"]] = bool(d.get("ok"))
    return {i for i, ok in last.items() if ok}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompts", required=True, help="prompts.jsonl of make_prompts.py")
    ap.add_argument("--outdir", required=True, help="the edited images of apply_edits.py / verify.py")
    ap.add_argument("--dst", required=True, help="e.g. data/XVReason-VisualShift-local/edited_first_frames/viper")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.prompts) if l.strip()]
    ok = verified_ok(args.outdir)
    os.makedirs(args.dst, exist_ok=True)
    rows = []
    for r in recs:
        edited = os.path.join(args.outdir, safe_name(r["id"]) + ".png")
        use_edit = r["id"] in ok and os.path.exists(edited)
        src = edited if use_edit else r["image"]
        name = safe_name(r["id"]) + os.path.splitext(src)[1]
        shutil.copyfile(src, os.path.join(args.dst, name))
        rows.append({"id": r["id"], "file": name, "source": "edited" if use_edit else "original"})
    with open(os.path.join(args.dst, "index.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "file", "source"])
        w.writeheader()
        w.writerows(rows)
    n = sum(r["source"] == "edited" for r in rows)
    print(f"{len(rows)} items -> {args.dst} ({n} edited, {len(rows) - n} original)")


if __name__ == "__main__":
    main()
