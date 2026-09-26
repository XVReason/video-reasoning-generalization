#!/usr/bin/env python3
"""Stage 3 of the visual-shift pipeline: check that each edited image still poses the same task, and retry if not."""
import argparse, json, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _api import chat, b64_image, extract_image    # noqa: E402
from apply_edits import safe_name                   # noqa: E402
import regimes                                      # noqa: E402

QC_PY = sys.executable
QC_MIN_ALIGNED_IOU = float(os.environ.get("VISUAL_SHIFT_QC_MIN_IOU", "0.30"))


def geometry_ok(orig, edited):
    """-> (ok, detail)."""
    import subprocess
    code = ("import sys,json;sys.path.insert(0,%r);import qc_geometry as q;"
            "print(json.dumps(q.compare(sys.argv[1],sys.argv[2])))" % HERE)
    try:
        r = subprocess.run([QC_PY, "-c", code, orig, edited], capture_output=True,
                           text=True, timeout=120)
        m = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:                                # noqa: BLE001
        return True, f"qc unavailable ({e!r:.60})"
    if not m:
        return True, "qc returned nothing"
    ok = m["aligned_iou"] >= QC_MIN_ALIGNED_IOU
    return ok, (f"the figure was redrawn rather than re-photographed "
                f"(aligned ink IoU {m['aligned_iou']} < {QC_MIN_ALIGNED_IOU})" if not ok else "")


HERE = os.path.dirname(os.path.abspath(__file__))

VERIFIER_HEAD = """You audit an image edit that must preserve a reasoning task.

You are shown the ORIGINAL task image, then the EDITED version, plus the text prompt of the \
video the image will condition.

Reject the edit if any of these is true:
- The answer is revealed, drawn, computed or hinted at (a solution path, a filled-in answer cell, \
a written result, an arrow or dotted route pointing at the answer).
- A cell, slot or region that must be empty is no longer empty.
- Something the answer depends on changed: a count, a digit, a character, a colour, a size, which \
symbol or piece sits where, the identity or role of a marker.
- An element was added or removed that changes the problem.
- Two things that must stay distinguishable no longer are.
- The result is no longer a solvable instance of the task, or is drastically easier.
- The editor returned a description, refusal or blank image instead of an edited image."""

VERIFIER_FREE_TAIL = """
The edit was allowed to change the setting, materials, style and even the layout, as long as the \
EDITED image still poses the same well-formed task. Do NOT reject merely because the scene, \
materials, colours, background, resolution or exact geometry changed. Those are the point of the \
edit."""

VERIFIER_JSON = """

Reply with JSON only: {"ok": true} if the edit is acceptable, otherwise
{"ok": false, "violations": ["<short concrete description>", ...]}"""


def verifier_system(regime="free"):
    if regime == "free":
        return VERIFIER_HEAD + VERIFIER_FREE_TAIL + VERIFIER_JSON
    return (VERIFIER_HEAD + "\n\nThe edit had to obey this contract; check it clause by clause "
            "and reject any violation:\n\n" + regimes.CONTRACTS[regime] + VERIFIER_JSON)


def verify_one(orig, edited, task_prompt, model, regime="free"):
    r = chat(model, None, messages=[
        {"role": "system", "content": verifier_system(regime)},
        {"role": "user", "content": [
            {"type": "text", "text": f"Video task prompt: {task_prompt}\n\nORIGINAL image:"},
            {"type": "image_url", "image_url": {"url": b64_image(orig)}},
            {"type": "text", "text": "EDITED image:"},
            {"type": "image_url", "image_url": {"url": b64_image(edited)}},
        ]},
    ])
    txt = (r["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return {"ok": False, "violations": [f"verifier returned no JSON: {txt[:120]}"]}
    try:
        d = json.loads(m.group(0))
    except Exception:
        return {"ok": False, "violations": [f"verifier JSON parse failed: {txt[:120]}"]}
    out = {"ok": bool(d.get("ok")), "violations": d.get("violations", [])}
    if out["ok"] and regime == "construction":
        gok, detail = geometry_ok(orig, edited)
        if not gok:
            out = {"ok": False, "violations": [detail]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--verifier", default="gpt-5.6-luna")
    ap.add_argument("--editor", default="gemini-3.1-flash-image-preview", help="Nano Banana 2")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    report_path = args.report or os.path.join(args.outdir, "_verify.jsonl")
    recs = [json.loads(l) for l in open(args.prompts) if l.strip()]
    if args.only:
        keep = set(args.only.split(","))
        recs = [r for r in recs if r["id"] in keep]

    already = set()
    if os.path.isfile(report_path):
        for line in open(report_path):
            try:
                d = json.loads(line)
                if d.get("ok"):
                    already.add(d["id"])
            except Exception:
                pass
    todo = [r for r in recs if r["id"] not in already
            and os.path.exists(os.path.join(args.outdir, safe_name(r["id"]) + ".png"))]
    print(f"{len(recs)} items, {len(already)} already verified ok, {len(todo)} to check",
          flush=True)

    lock = threading.Lock()
    fh = open(report_path, "a")

    def work(r):
        path = os.path.join(args.outdir, safe_name(r["id"]) + ".png")
        instruction = r["edit_prompt"]
        regime = r.get("regime", "free")
        for attempt in range(args.max_retries + 1):
            v = verify_one(r["image"], path, r["prompt"], args.verifier, regime)
            if v["ok"]:
                rec = {"id": r["id"], "ok": True, "attempts": attempt + 1, "visual_shift": path,
                       "regime": regime}
                break
            if attempt == args.max_retries:
                rec = {"id": r["id"], "ok": False, "attempts": attempt + 1,
                       "violations": v["violations"], "visual_shift": path, "orig": r["image"]}
                break
            # feed the violations back and re-edit from the ORIGINAL image
            instruction = (r["edit_prompt"] + " Critically, a previous attempt at this edit "
                           "was rejected for: " + "; ".join(v["violations"]) +
                           ". Avoid those mistakes exactly.")
            resp = chat(args.editor, [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": b64_image(r["image"])}},
            ])
            if not extract_image(resp, path):
                rec = {"id": r["id"], "ok": False, "attempts": attempt + 1,
                       "violations": v["violations"] + ["re-edit returned no image"],
                       "visual_shift": path, "orig": r["image"]}
                break
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        return rec

    ok = bad = err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in [ex.submit(work, r) for r in todo]:
            try:
                rec = f.result()
                ok += bool(rec["ok"])
                bad += (not rec["ok"])
            except Exception as e:                        # noqa: BLE001
                err += 1
                print("  ERR", repr(e)[:200], flush=True)
    fh.close()
    print(f"verified: {ok} ok, {bad} still failing, {err} errored -> {report_path}")


if __name__ == "__main__":
    main()
