#!/usr/bin/env python3
"""Stage 2 of the visual-shift pipeline: apply each edit instruction with the image model (Nano Banana)."""
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _api import chat, b64_image, extract_image   # noqa: E402


def safe_name(item_id):
    return item_id.replace("/", "__")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", default="gemini-3.1-flash-image-preview")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    recs = [json.loads(l) for l in open(args.prompts) if l.strip()]
    if args.only:
        keep = set(args.only.split(","))
        recs = [r for r in recs if r["id"] in keep]

    todo = []
    for r in recs:
        out = os.path.join(args.outdir, safe_name(r["id"]) + ".png")
        if not os.path.exists(out):
            todo.append((r, out))
    print(f"{len(recs)} items, {len(recs) - len(todo)} already edited, {len(todo)} to do",
          flush=True)

    lock = threading.Lock()
    idx = open(os.path.join(args.outdir, "_index.jsonl"), "a")

    def work(pair):
        r, out = pair
        resp = chat(args.model, [
            {"type": "text", "text": r["edit_prompt"]},
            {"type": "image_url", "image_url": {"url": b64_image(r["image"])}},
        ])
        if not extract_image(resp, out):
            txt = str(resp["choices"][0]["message"].get("content"))[:200]
            raise RuntimeError(f"{r['id']}: no image in response: {txt}")
        with lock:
            idx.write(json.dumps({"id": r["id"], "orig": r["image"], "visual_shift": out},
                                 ensure_ascii=False) + "\n")
            idx.flush()
        return r["id"]

    ok = err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in [ex.submit(work, p) for p in todo]:
            try:
                f.result()
                ok += 1
            except Exception as e:                        # noqa: BLE001
                err += 1
                print("  ERR", repr(e)[:220], flush=True)
    idx.close()
    print(f"done: {ok} edited, {err} failed -> {args.outdir}")


if __name__ == "__main__":
    main()
