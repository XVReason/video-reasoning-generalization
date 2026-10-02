#!/usr/bin/env python3
"""Stage 7: re-imagine the items the audit (audit.py) found were never really domain-shifted.

Per item, all through Google's API:
  1. writer   gemini-3.8-flash  -> {"decision": "EDIT" | "NO_EDIT", concept, edit_prompt, must_preserve}
              NO_EDIT = digits/text only, already a photograph, or no real-world re-imagining could keep
              the answer intact: the item keeps the benchmark's original first frame.
  2. editor   gemini-3.1-flash-image-preview (Nano Banana) applies edit_prompt to the ORIGINAL image.
  3. verifier gemini-3.8-flash grades the result (domain shift 1-5, logic preserved); position-critical
              regimes are also checked on a 50/50 overlay of original and edit, and candidate letters must
              stay legible. Accept = logic intact and domain shift >= 4; otherwise the verifier's feedback
              goes back to the writer (up to --tries attempts).

Items: everything audit.py marked editable with domain_shift < 4 or broken logic. Writes
<work>/reimagine/<id>.png (accepted) or <id>.rejected.png and <work>/reimagine.jsonl. Resumable.
Optional reference images of approved edits: VISUAL_SHIFT_REFS=path1,path2,...

    python reimagine.py --bench viper --work code/visual_shift/edit_first_frames/work/viper
"""
import argparse, json, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _api import chat, b64_image, extract_image          # noqa: E402
from items import load_items                              # noqa: E402

REFS = [p for p in os.environ.get("VISUAL_SHIFT_REFS", "").split(",") if p]

STYLE = """You design image edits for a "visual domain shift" benchmark. The input is the FIRST FRAME of a
video-reasoning task, drawn as a synthetic, abstract render (flat shapes, diagrams, grids, plain digits).
A video model will be asked to solve the SAME task starting from your edited frame. Your job is to move
the problem into a genuinely natural, real-world visual domain -- imaginative, vivid, photographic --
while the task logic and its answer stay EXACTLY the same.

What the project lead wants (reference images of approved edits may be attached):
- a grey sketch of two tilted lines over three bins with a ball becomes steel chutes in an industrial
  factory with rusty metal bins; other good variants: a billiard table with cues as ramps and pockets as
  bins, a zen garden with bamboo stems and stone basins, a garage Rube-Goldberg rig;
- two plain numbers "91 / 89" on white become glowing neon arcade sprites in a starfield, numbered party
  balloons, numbered jelly cubes, glass light bulbs with numbers;
- abstract cubes become wooden blocks on a carpenter's table; coloured stacking squares become shipping
  containers under a port gantry crane; circles/squares to sort become bowls and trays on a table; a dot
  bouncing in a box becomes a ball on a pool table.
The OBJECTS change identity (a dot becomes a ball, a line becomes a rail, a square becomes a crate) and
the WHOLE frame becomes a real place with real materials, lighting and context.

NOT acceptable (this is what an earlier round did and the lead rejected it):
- recolouring, new textures, gradients or a background tint on the same flat diagram;
- the same shapes re-rendered in a new material on a plain studio background (acrylic cubes on white);
- a photo of the unchanged drawing printed on paper or drawn on a whiteboard.

What must NEVER change (the logic): everything the task depends on -- the number of objects, which object
is which, their relative positions / order / adjacency, colours or numbers the task refers to, the
starting state (nothing already moved, solved, connected or filled in), and nothing may hint at the
answer (no arrows, paths, highlights, captions). Keep the camera framing compatible with the task
(top-down puzzles stay top-down). Every digit, letter or symbol the task needs stays legible with the
same value.

Be bold. An earlier round's default move -- "the same layout as a wooden / ceramic / acrylic board-game
version on a table" -- is only a fallback. First brainstorm three very different real-world scenes in which
the task's objects naturally exist (a factory, a harbour, a kitchen, a forest, a stadium, an arcade, a
garden, a laboratory, a street...), then pick the one that is the most imaginative AND still keeps the logic
exactly; write the edit for that one.

Decide first whether this item should be edited at all. Answer "NO_EDIT" when the image consists entirely
of digits, numbers or text (a math problem, an equation, a sudoku / number grid, a code listing, a page of
text or multiple-choice options), is already a realistic photograph / real scene, or when no real-world
re-imagining could keep the answer intact. An image with just a few numbers on otherwise graphical objects
(numbered balls, two plain numbers to compare) is editable."""

CONTRACT = {
    "free": "Grading reads the video against the task prompt, so the scene may be re-imagined freely as "
            "long as every fact the TASK PROMPT mentions still holds in the new frame.",
    "scene": "Grading is a vision model reasoning about the scene: re-imagine freely, keep object counts, "
             "colours, pairings, hole/piece shapes and the unsolved starting state.",
    "construction": "POSITION-CRITICAL. The stored answer is a letter naming one of several small candidate "
                    "markers, and it is only correct while every figure element and every marker stays at "
                    "EXACTLY the same image position and size. Re-imagine WHAT the elements are (circles -> "
                    "plates / coins / lily pads, lines -> strings / rails / planks, lettered markers -> small "
                    "lettered pebbles, pins or flags with the SAME letters, each letter printed large, "
                    "high-contrast and at least as big as in the original so it is unmistakably readable) "
                    "and WHERE the scene is (a table, a "
                    "pond, a workshop floor seen from straight above), but keep a straight top-down view and "
                    "keep every element's centre and extent where it is. Never draw the requested construction "
                    "and never highlight a marker.",
    "colorpuzzle": "POSITION- AND COLOUR-CRITICAL. The answer is a colour, size or shape read off the pattern. "
                   "Shapes may become real objects (macarons, buttons, tiles, candies, lanterns) in a real "
                   "setting, but each keeps the SAME plainly nameable hue, the same size ordering, the same "
                   "shape identity and the same position; the '?' slot stays visibly empty.",
    "page": "GLYPH-CRITICAL. Digits / symbols are the answer. They may become real objects (carved wooden "
            "tiles, scrabble tiles, chalk on a board game, neon signs) in a real setting, but every digit keeps "
            "its value, its cell and the reading order; empty cells stay empty; never write an answer.",
}
POSITION_CRITICAL = {"construction", "colorpuzzle", "page"}
# Images made entirely of digits / text are never edited; these tasks always are.
TEXT_TASKS = ("math", "code", "sudoku", "knowledge")

VERIFY = """You check an image edit for a visual-domain-shift benchmark. ORIGINAL is the abstract first frame
of a video-reasoning task; EDITED should pose the SAME problem with the SAME answer in a genuinely natural,
real-world domain.

Grade domain_shift 1-5: 1 = same render recoloured/restyled; 2 = same objects re-materialised, no real
setting; 3 = photo of the same diagram, or a real setting with the abstract objects pasted in unchanged;
4 = convincing real-world scene where the task objects became real objects; 5 = imaginative, coherent
real-world re-imagining (e.g. ball sketch -> factory chutes and bins; plain numbers -> neon arcade sprites).
logic_ok = the EDITED frame still poses exactly the same problem with the same answer: same counts, same
identities, same relative positions/order, same colours or numbers the task uses, same unsolved starting
state, no hint of the answer. If the original has lettered or numbered candidate labels, every label must
still be present and clearly legible in EDITED (at least as readable as in ORIGINAL); otherwise logic_ok is
false.{extra}
Reply with JSON only: {{"logic_ok": true|false, "logic_issue": "<empty or what broke>", "domain_shift": 1-5,
"feedback": "<one or two sentences telling the prompt writer what to fix>"}}"""


def overlay(a, b, out):
    A = Image.open(a).convert("RGB")
    B = Image.open(b).convert("RGB").resize(A.size)
    Image.blend(A, B, 0.5).save(out)
    return out


def jparse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0), strict=False)


def write_prompt(model, it, feedback=None):
    content = [{"type": "text", "text": STYLE}]
    for r in REFS:
        content.append({"type": "image_url", "image_url": {"url": b64_image(r)}})
    content += [
        {"type": "text", "text": f"\nREGIME RULE: {CONTRACT[it['regime']]}\n\nTASK: {it['task']}\n"
                                 f"TASK PROMPT: {it['prompt']}\nAN AUDITOR'S IDEA (optional): {it.get('hint', '')}\n\n"
                                 "ORIGINAL FIRST FRAME:"},
        {"type": "image_url", "image_url": {"url": b64_image(it["orig"])}},
    ]
    if feedback:
        content.append({"type": "text", "text": f"\nYOUR PREVIOUS ATTEMPT WAS REJECTED. Previous prompt: "
                                                f"{feedback['prompt']}\nVerifier feedback: {feedback['fb']}\n"
                                                "Write a corrected edit."})
    content.append({"type": "text", "text": "\nReply with JSON only: {\"decision\": \"EDIT\" or \"NO_EDIT\", "
                    "\"reason\": \"...\", \"concept\": \"<the real-world scene in a few words>\", "
                    "\"edit_prompt\": \"<instruction for the image editor, describing the full new scene and "
                    "listing explicitly what must stay identical>\", \"must_preserve\": [\"...\"]}"})
    return jparse(chat(model, content)["choices"][0]["message"]["content"])


def verify(model, it, edited, must, tmpdir):
    extra = ""
    content = [{"type": "text", "text": VERIFY.format(extra=(
        "\nThis item is position-critical: the third image is a 50/50 overlay of ORIGINAL and EDITED; "
        "every task element must coincide in it." if it["regime"] in POSITION_CRITICAL else ""))},
        {"type": "text", "text": f"TASK PROMPT: {it['prompt']}\nMUST PRESERVE: {must}\nORIGINAL:"},
        {"type": "image_url", "image_url": {"url": b64_image(it["orig"])}},
        {"type": "text", "text": "EDITED:"},
        {"type": "image_url", "image_url": {"url": b64_image(edited)}}]
    if it["regime"] in POSITION_CRITICAL:
        ov = overlay(it["orig"], edited, os.path.join(tmpdir, os.path.basename(edited) + ".overlay.png"))
        content += [{"type": "text", "text": "OVERLAY:"},
                    {"type": "image_url", "image_url": {"url": b64_image(ov)}}]
    d = jparse(chat(model, content)["choices"][0]["message"]["content"])
    d["domain_shift"] = int(d["domain_shift"])
    return d


def load(bench, work):
    items = {it["id"]: it for it in load_items(bench)}
    out, seen = [], set()
    for l in open(os.path.join(work, "audit.jsonl")):
        a = json.loads(l)
        if a["id"] in seen or not a["editable"] or (a["domain_shift"] >= 4 and a["logic_ok"]):
            continue
        seen.add(a["id"])
        it = items[a["id"]]
        out.append({"id": a["id"], "orig": it["image"], "prompt": it["prompt"], "task": it["task"],
                    "regime": it["regime"] if it["regime"] in CONTRACT else "free",
                    "hint": a.get("redo_concept", ""), "old_edit": a["edited"],
                    "audit_shift": a["domain_shift"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--work", required=True, help="working dir of audit.py")
    ap.add_argument("--writer", default="gemini-3.8-flash")
    ap.add_argument("--editor", default="gemini-3.1-flash-image-preview")
    ap.add_argument("--verifier", default="gemini-3.8-flash")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    outdir = os.path.join(a.work, "reimagine")
    os.makedirs(outdir, exist_ok=True)
    log = os.path.join(a.work, "reimagine.jsonl")
    done = set()
    if os.path.exists(log):
        done = {r["id"] for r in map(json.loads, filter(str.strip, open(log))) if r["status"] != "error"}
    items = load(a.bench, a.work)
    if a.only:
        keep = set(a.only.split(","))
        items = [i for i in items if i["id"] in keep]
    items = [i for i in items if i["id"] not in done]
    print(f"{a.bench}: {len(items)} to redo", flush=True)
    lock = threading.Lock()

    def work(it):
        safe = it["id"].replace("/", "__")
        rec = {"id": it["id"], "task": it["task"], "regime": it["regime"], "orig": it["orig"],
               "old_edit": it["old_edit"], "audit_shift": it["audit_shift"], "attempts": []}
        fb, best = None, None
        if it["regime"] == "page" or it["task"].split("/")[-1].split("_")[0] in TEXT_TASKS:
            rec.update(status="no_edit", reason="digits/text only")
            with lock, open(log, "a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"  no_edit   {it['id']} (text/digits rule)", flush=True)
            return
        try:
            for t in range(a.tries):
                w = write_prompt(a.writer, it, fb)
                if str(w.get("decision", "EDIT")).upper().startswith("NO"):
                    rec.update(status="no_edit", reason=w.get("reason", ""))
                    break
                tmp = os.path.join(outdir, f"{safe}.try{t}.png")
                resp = chat(a.editor, [{"type": "text", "text": w["edit_prompt"]},
                                       {"type": "image_url", "image_url": {"url": b64_image(it["orig"])}}])
                if not extract_image(resp, tmp):
                    rec["attempts"].append({"try": t, "concept": w.get("concept"), "error": "no image"})
                    fb = {"prompt": w["edit_prompt"], "fb": "The editor returned no image; simplify."}
                    continue
                v = verify(a.verifier, it, tmp, w.get("must_preserve"), outdir)
                rec["attempts"].append({"try": t, "concept": w.get("concept"), "edit_prompt": w["edit_prompt"],
                                        "image": tmp, **v})
                score = (v["logic_ok"], v["domain_shift"])
                if best is None or score > best[0]:
                    best = (score, tmp, w, v)
                if v["logic_ok"] and v["domain_shift"] >= 4:
                    break
                fb = {"prompt": w["edit_prompt"], "fb": v.get("feedback", "") + " " + v.get("logic_issue", "")}
            if best and "status" not in rec:
                (ok, shift), tmp, w, v = best
                accepted = ok and shift >= 4
                final = os.path.join(outdir, safe + (".png" if accepted else ".rejected.png"))
                os.replace(tmp, final)
                rec.update(status="accepted" if accepted else "rejected", image=final,
                           concept=w.get("concept"), domain_shift=shift, logic_ok=ok)
            elif "status" not in rec:
                rec["status"] = "failed"
        except Exception as e:                                # noqa: BLE001
            rec.update(status="error", error=repr(e)[:300])
        for f in os.listdir(outdir):                          # drop leftover attempts of this item
            if f.startswith(safe + ".try"):
                os.remove(os.path.join(outdir, f))
        with lock, open(log, "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {rec['status']:9s} {it['id']} {rec.get('concept') or rec.get('reason', '')}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, items))


if __name__ == "__main__":
    main()
