#!/usr/bin/env python3
"""Stage 8: assemble the released edited_first_frames/<bench>/ from a previous release, the audit
(audit.py) and the re-imagined edits (reimagine.py).

Each item ends up as exactly one of:
  edited    the re-imagined edit (accepted by the verifier), or the previous edit when the audit found
            it already a convincing real-world scene with the logic intact;
  original  the benchmark's own first frame, unchanged -- digits/text-only images, images that are
            already photographs or otherwise unsuitable, and items whose re-edit failed verification.

    python assemble.py --bench viper --prev data/XVReason-VisualShift-local/edited_first_frames/viper \
        --work code/visual_shift/edit_first_frames/work/viper --dst data/XVReason-VisualShift-new/edited_first_frames/viper
"""
import argparse, collections, csv, json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from items import load_items                              # noqa: E402


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench", required=True)
    ap.add_argument("--prev", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    audit = {r["id"]: r for r in jl(os.path.join(a.work, "audit.jsonl"))}
    redo = {r["id"]: r for r in jl(os.path.join(a.work, "reimagine.jsonl")) if r["status"] != "error"}
    prev = {r["id"]: r for r in csv.DictReader(open(os.path.join(a.prev, "index.csv")))}
    os.makedirs(a.dst, exist_ok=True)
    rows, why = [], collections.Counter()
    for it in load_items(a.bench):
        i, r, au, p = it["id"], redo.get(it["id"]), audit.get(it["id"]), prev.get(it["id"])
        if r and r["status"] == "accepted":
            src, source, k = r["image"], "edited", "re-imagined"
        elif r:                                            # rejected / no_edit
            src, source, k = it["image"], "original", r["status"]
        elif au and au["editable"] and au["domain_shift"] >= 4 and au["logic_ok"]:
            src, source, k = os.path.join(a.prev, p["file"]), "edited", "previous edit kept"
        else:                                              # not editable, or never edited before
            src, source, k = it["image"], "original", "not suitable / never edited"
        name = i.replace("/", "_") + (os.path.splitext(src)[1].lower() or ".png")
        shutil.copyfile(src, os.path.join(a.dst, name))
        rows.append({"id": i, "file": name, "source": source}); why[k] += 1
    with open(os.path.join(a.dst, "index.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["id", "file", "source"]); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} items -> {a.dst}: {dict(why)}")


if __name__ == "__main__":
    main()
