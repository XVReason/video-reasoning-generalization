#!/usr/bin/env python3
"""Stage 1 of the visual-shift pipeline: write a per-image Nano Banana edit instruction with a vision model."""
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _api import chat, b64_image               # noqa: E402
import samples                                   # noqa: E402
import regimes                                   # noqa: E402
from items import load_items                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True,
                    choices=["viper", "genvire", "vreasonbench", "videothinkbench"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N items")
    ap.add_argument("--only", default="", help="debug: comma-separated item ids")
    args = ap.parse_args()

    items = load_items(args.bench)
    if args.only:
        keep = set(args.only.split(","))
        items = [i for i in items if i["id"] in keep]
    if args.limit:
        items = items[:args.limit]

    done = set()
    if os.path.isfile(args.out):
        for line in open(args.out):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    todo = [i for i in items if i["id"] not in done]
    print(f"{args.bench}: {len(items)} items, {len(done)} already done, {len(todo)} to do",
          flush=True)

    regs = sorted({i.get("regime", "free") for i in todo})
    ctx = {}
    for r in regs:
        if r == "free":
            ctx[r] = (samples.SYSTEM, samples.fewshot_messages(b64_image))
        else:
            ctx[r] = (regimes.system_for(r), regimes.fewshot_messages(r, b64_image))
    print("regimes:", {r: len(ctx[r][1]) // 2 for r in regs}, flush=True)

    lock = threading.Lock()
    fh = open(args.out, "a")

    def work(it):
        system, fewshot = ctx[it.get("regime", "free")]
        msgs = ([{"role": "system", "content": system}] + fewshot +
                [{"role": "user", "content": [
                    {"type": "text", "text": f"Video task prompt: {it['prompt']}"},
                    {"type": "image_url", "image_url": {"url": b64_image(it["image"])}},
                ]}])
        r = chat(args.model, None, messages=msgs)
        txt = (r["choices"][0]["message"].get("content") or "").strip()
        if not txt:
            raise RuntimeError(f"empty edit prompt for {it['id']}")
        rec = dict(it, edit_prompt=txt, writer_model=args.model)
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        return it["id"]

    ok = err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in [ex.submit(work, it) for it in todo]:
            try:
                f.result()
                ok += 1
            except Exception as e:                       # noqa: BLE001
                err += 1
                print("  ERR", repr(e)[:200], flush=True)
    fh.close()
    print(f"done: {ok} written, {err} failed -> {args.out}")


if __name__ == "__main__":
    main()
