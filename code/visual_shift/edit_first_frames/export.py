#!/usr/bin/env python3
"""Write the edits as edited_first_frames/<bench>/ in the layout of Zane-QIU/XVReason-VisualShift.

index.csv (id, file, source) plus one image per item: the accepted edit (source = edited), or the
benchmark's own first frame (source = original) when the writer chose not to edit the item or no edit
passed verification. `bench/prepare.py --visual_shift` reads this folder.
"""
import argparse, collections, csv, json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from items import load_items                              # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench", required=True)
    ap.add_argument("--work", required=True, help="working dir of edit.py")
    ap.add_argument("--dst", required=True, help="e.g. data/XVReason-VisualShift-local/edited_first_frames/viper")
    a = ap.parse_args()
    log = {}
    for line in open(os.path.join(a.work, "edits.jsonl")):
        if line.strip():
            r = json.loads(line)
            if r["status"] != "error":
                log[r["id"]] = r
    os.makedirs(a.dst, exist_ok=True)
    rows, n = [], collections.Counter()
    for it in load_items(a.bench):
        r = log.get(it["id"])
        ok = bool(r and r["status"] == "accepted")
        src = r["image"] if ok else it["image"]
        name = it["id"].replace("/", "_") + (os.path.splitext(src)[1].lower() or ".png")
        shutil.copyfile(src, os.path.join(a.dst, name))
        rows.append({"id": it["id"], "file": name, "source": "edited" if ok else "original"})
        n["edited" if ok else "original"] += 1
    with open(os.path.join(a.dst, "index.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["id", "file", "source"]); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} items -> {a.dst}: {dict(n)}")


if __name__ == "__main__":
    main()
