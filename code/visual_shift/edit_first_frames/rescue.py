#!/usr/bin/env python3
"""Stage 4 of the visual-shift pipeline: keep working on the items the main pass could not transform."""
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _api import chat, b64_image, extract_image      # noqa: E402
from apply_edits import safe_name                     # noqa: E402
from verify import verify_one                         # noqa: E402
from export import verified_ok                        # noqa: E402
import regimes                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

MODELS_OPENAI = [
    "gemini-3.1-flash-image-preview",
    "gemini-3-pro-image-preview",
    "gpt-image-2",
    "qwen-image-edit-plus-2025-12-15",
    "doubao-seedream-5-0-260128",
    "gemini-2.5-flash-image",
]
MODELS_GOOGLE = [
    "gemini-3.1-flash-image-preview",
    "gemini-3-pro-image",
    "nano-banana-pro-preview",
    "gemini-2.5-flash-image",
    "gemini-3.1-flash-lite-image",
]
MODELS = (MODELS_GOOGLE if os.environ.get("VISUAL_SHIFT_BACKEND", "").lower() == "google"
          else MODELS_OPENAI)

def styles(rec):
    full = rec["edit_prompt"]
    reg = rec.get("regime", "free")
    out = [("full", full)]
    if reg != "free":
        out.append(("contract", regimes.CONTRACTS[reg] +
                    " Return the edited image itself, not a description. " + full))
    return out + [
        ("imperative", "Output the edited image itself, not a description. " + full),
        ("photo_of_page",
         "Return an edited image. Photograph this exact page as a real printed sheet lying on "
         "a desk under soft daylight, or as a real whiteboard shot straight on: paper grain or "
         "board sheen, faint shadow, slight natural vignetting. Every word, number, symbol and "
         "diagram must stay exactly as it is, in the same place, fully legible and unchanged. "
         "Do not answer the question, do not fill in any blank or empty circle, do not add "
         "annotations, highlighting or a solution. Only the medium becomes photographic."),
        ("minimal",
         "Return an edited image, not text. Keep every element, number and word identical and "
         "in place; only make the picture look like a real photograph with natural lighting, "
         "material texture and a soft shadow. Do not reveal or write the answer."),
    ]


def load_recs(prompts, outdir, ids):
    recs = [json.loads(l) for l in open(prompts) if l.strip()]
    if ids:
        keep = set(ids.split(","))
        return [r for r in recs if r["id"] in keep]
    ok = verified_ok(outdir)
    return [r for r in recs if r["id"] not in ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--verifier", default="gpt-5.6-luna")
    ap.add_argument("--rounds", type=int, default=3, help="passes over the whole ladder")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    outdir = args.outdir
    report = f"{outdir}/_verify.jsonl"
    recs = load_recs(args.prompts, outdir, args.ids)
    print(f"rescuing {len(recs)} item(s): {[r['id'] for r in recs]}", flush=True)
    if not recs:
        return

    lock = threading.Lock()
    fh = open(report, "a")

    def work(r):
        path = os.path.join(outdir, safe_name(r["id"]) + ".png")
        tried = []
        for rnd in range(args.rounds):
            for model in MODELS:
                for style_name, instruction in styles(r):
                    tag = f"{model}/{style_name}"
                    try:
                        resp = chat(model, [
                            {"type": "text", "text": instruction},
                            {"type": "image_url", "image_url": {"url": b64_image(r["image"])}},
                        ])
                        tmp = path + ".cand.png"
                        if not extract_image(resp, tmp):
                            tried.append(tag + ":no-image")
                            continue
                        v = verify_one(r["image"], tmp, r["prompt"], args.verifier,
                                       r.get("regime", "free"))
                        if v["ok"]:
                            os.replace(tmp, path)
                            rec = {"id": r["id"], "ok": True, "attempts": len(tried) + 1,
                                   "visual_shift": path, "rescued_with": tag,
                                   "regime": r.get("regime", "free")}
                            with lock:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
                            print(f"  OK  {r['id']} via {tag}", flush=True)
                            return rec
                        tried.append(tag + ":" + ";".join(v["violations"])[:60])
                        os.path.exists(tmp) and os.remove(tmp)
                    except Exception as e:                       # noqa: BLE001
                        tried.append(tag + ":" + repr(e)[:60])
        rec = {"id": r["id"], "ok": False, "attempts": len(tried),
               "violations": tried[-4:], "orig": r["image"]}
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
        print(f"  FAIL {r['id']} after {len(tried)} attempts", flush=True)
        return rec

    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in [ex.submit(work, r) for r in recs]:
            try:
                ok += bool(f.result()["ok"])
            except Exception as e:                                # noqa: BLE001
                print("  ERR", repr(e)[:200], flush=True)
    fh.close()
    print(f"rescued {ok}/{len(recs)}")


if __name__ == "__main__":
    main()
