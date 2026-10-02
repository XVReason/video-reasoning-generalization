#!/usr/bin/env python3
"""Stage 6: audit an existing set of edited first frames -- is each edit a REAL domain change?

Stages 1-5 tended to recolour or re-texture the abstract render (translucent cubes on a white sweep,
the same diagram "printed on paper"), so many inputs never actually left the synthetic domain. This
asks gemini-3.8-flash to look at the original and the edited first frame side by side and grade

  domain_shift   1-5  (1 = same render, recoloured / re-textured; 3 = same layout as a physical
                       object or a photo of the drawing; 5 = re-imagined as a coherent real-world
                       scene in which the task objects become natural objects)
  logic_ok       does the edited frame still pose the SAME problem with the SAME answer
  editable       false = text-heavy / already realistic / cannot be re-imagined ("不用改")
  redo           editable and (domain_shift <= 2, or logic broken)

plus a one-line concept for a bolder redo. Read-only on the images; writes <work>/audit.jsonl
(resumable: ids already in the file are skipped).

    python audit.py --bench viper --prev data/XVReason-VisualShift-local/edited_first_frames/viper \
        --work code/visual_shift/edit_first_frames/work/viper
"""
import argparse, csv, json, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _api import chat, b64_image                 # noqa: E402
from items import load_items                       # noqa: E402


RUBRIC = """You audit image edits for a "visual domain shift" benchmark. Each item is the first frame of a
video-reasoning task (a puzzle, a physics setup, a geometry question, a counting or ordering task...).
The ORIGINAL is a synthetic, abstract render. The EDITED image is supposed to move the SAME problem
into a genuinely different, natural / real-world visual domain, so that a model trained only on
abstract renders faces something that looks like the real world -- while the task logic and its
answer stay exactly the same.

What GOOD looks like (examples the project lead approved):
- A grey sketch of two tilted lines above three trapezoid bins with a ball at the top becomes an
  industrial factory: steel chutes bolted to a concrete wall, three rusty metal bins, the ball at the
  same start; or a billiard table with cues as the ramps and pockets as the bins; or a zen garden with
  bamboo stems as the ramps and stone basins as the bins.
- Two plain numbers "91" and "89" on white become glowing neon arcade sprites in a starfield, numbered
  party balloons, or numbered jelly cubes -- the numbers and their relations unchanged.
- An abstract lavender cube assembly becomes wooden blocks glued together on a carpenter's workbench.
- A block-stacking diagram with coloured squares becomes a port gantry crane stacking shipping
  containers of the same colours in the same order.
- Abstract circles and squares to be sorted become real bowls and trays laid out on a table.
- A dot bouncing inside a box becomes a billiard ball on a pool table.
The objects change identity and the whole scene gets a real setting, lighting, materials and context.

What is NOT good enough:
- Same flat diagram with new colours, gradients, thicker lines, a texture or a background tint.
- The identical layout merely rendered "photorealistically" in a new material with no real-world
  context (e.g. translucent acrylic cubes on a seamless white studio sweep, a glossy 3D render of the
  same shapes on grey).
- A photo of the unchanged drawing printed on paper / drawn on a whiteboard (counts as weak, 2-3).

FIRST decide whether this item should be domain-shifted at all ("editable"):
  editable = false ("不用改") when the original is dominated by text or code (a page of text, a
  worksheet, a code listing, a dense table), or is already a realistic photo / real-world scene, or
  when any real-world re-imagining would necessarily break what the task grades (the answer depends
  on exact typography or pixel-level detail). Abstract shapes, diagrams, grids, simple game boards and
  images with just a few numbers or symbols are editable = true.
Grade:
  domain_shift: 1 = essentially the same render (recolour / restyle);
                2 = same objects re-materialised, no real-world setting;
                3 = physical photo of the same diagram, or a real setting with the abstract objects
                    pasted in largely unchanged;
                4 = convincing real-world scene, task objects become real objects, a bit literal;
                5 = imaginative, coherent real-world re-imagining like the examples above.
  logic_ok: true if the edited image still poses the same problem with the same answer (same counts,
            same relative positions / order / colours that the task depends on, nothing that gives
            the answer away). false if anything the task depends on was lost, moved, or changed.
            Use the TASK PROMPT to decide what matters.
Reply with JSON only:
{"editable": <true|false>, "editable_reason": "<short>", "domain_shift": <1-5>, "logic_ok": <true|false>, "logic_issue": "<empty or what broke>",
 "what_changed": "<one short phrase>", "redo_concept": "<one line: a bolder real-world scene for this item that keeps the logic>"}"""


def load(bench, prev):
    """bench items joined with the edited image of a previous release (index.csv, source == edited)."""
    rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(prev, "index.csv")))}
    out = []
    for it in load_items(bench):
        r = rows.get(it["id"])
        if r and r["source"] == "edited":
            out.append({"id": it["id"], "orig": it["image"], "edited": os.path.join(prev, r["file"]),
                        "prompt": it["prompt"], "task": it["task"], "regime": it["regime"]})
    return out


def grade(model, it):
    content = [
        {"type": "text", "text": RUBRIC},
        {"type": "text", "text": f"TASK: {it['task']}\nTASK PROMPT: {it['prompt']}\n\nORIGINAL:"},
        {"type": "image_url", "image_url": {"url": b64_image(it["orig"])}},
        {"type": "text", "text": "EDITED:"},
        {"type": "image_url", "image_url": {"url": b64_image(it["edited"])}},
    ]
    r = chat(model, content)
    txt = r["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", txt, re.S)
    d = json.loads(m.group(0), strict=False)
    d["domain_shift"] = int(d["domain_shift"])
    d["editable"] = bool(d.get("editable", True))
    # not suitable for a domain shift ("不用改", user 2026-10-01) -> never queued for a redo
    d["redo"] = d["editable"] and (d["domain_shift"] <= 2 or not d.get("logic_ok", True))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--prev", required=True, help="edited_first_frames/<bench> of the release to audit")
    ap.add_argument("--work", required=True, help="working dir; audit.jsonl is written here")
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    out = os.path.join(a.work, "audit.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out) if l.strip()}
    items = [i for i in load(a.bench, a.prev) if i["id"] not in done]
    if a.limit:
        items = items[:a.limit]
    print(f"{a.bench}: {len(items)} to grade ({len(done)} already)", flush=True)
    lock = threading.Lock()

    def work(it):
        try:
            d = grade(a.model, it)
        except Exception as e:                        # noqa: BLE001
            print(f"  FAIL {it['id']}: {e}", flush=True)
            return
        rec = {"id": it["id"], "task": it["task"], "regime": it["regime"],
               "orig": it["orig"], "edited": it["edited"], "model": a.model, **d}
        with lock, open(out, "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, items))


if __name__ == "__main__":
    main()
