#!/usr/bin/env python3
"""VLM scoring for VideoThinkBench, for inputs the pixel rules cannot read.

Why this exists. eval_all.py runs the repo's official rule-based evaluators, and every one of
them assumes a synthetic render:

  * eyeballing  -- _red_mask() keeps pixels with R>=140 and R-max(G,B)>=40, takes their centroid
                   and picks the nearest candidate coordinate from data.json. On a photographed
                   scene any warm-toned object is a false positive.
  * visual_puzzle -- a normalized pixel diff against the abstract solution PNG, thresholded at
                   0.05. A photorealistic frame never lands within 5% of a line drawing.

Both families nonetheless ship a text answer key: eyeballing has gpt5_prompt + correct_option
(a letter A-E), visual_puzzle has question + answer + options (a full multiple choice). So the
scoring protocol here is the repo's OWN judge, TextCentric/eval/src/evaluator/judges.py ::
AnswerJudge.judge_by_last_frame -- its system prompt is reproduced verbatim below, including the
answer-extraction priority in rule 0 -- applied to the vision-centric families instead. Nothing
about the rubric is invented here; only which items it is pointed at.

Scores from this script are NOT comparable with eval_all.py's: different protocol, different
judge. Compare checkpoints against each other within one protocol.

It judges from the answer keys alone, which the visually shifted items share with the originals,
so --data_root is the official VideoThinkBench minitest download:

    GEMINI_API_KEYS=... python bench/score/videothinkbench/eval_vlm_visual_shift.py \
        --videos_dir outputs/videothinkbench_visual_shift --data_root /path/to/VideoThinkBench/minitest \
        --variant wan22abstract --results_dir results/videothinkbench_visual_shift
"""
from __future__ import annotations

import argparse, base64, json, os, statistics, sys, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))

from videothink_items import build_items, item_video_path      # noqa: E402
from _api import chat                                          # noqa: E402

# Verbatim from TextCentric/eval/src/evaluator/judges.py (the active prompt, not the commented
# out earlier version).
JUDGE_SYSTEM = """You are an expert answer checker for educational videos. Your task is to determine if an image (the last frame of a solution video) displays the correct answer to a given question.

Rules:
0. First, determine the visible answer from the image using this priority:
   - If there is an explicit statement indicating the answer (e.g., "The answer is ..."), use that answer.
   - Else, check for an answer marked by a symbol such as box, circle, underline, arrow, etc. If multiple positions are marked but show different results, respond 'no' immediately.
   - Else, use the bottom-rightmost result in the image as the visible answer.
1. Compare the visible answer in the image with the provided correct answer
2. Be strict but reasonable - minor formatting differences are acceptable if the core answer is correct
3. For multiple choice questions, check if the answer given in the image matches the correct option (e.g., A, B, C, etc.). Marking or highlighting the correct option in the question is allowed.
4. For numerical answers, check if the number matches (ignore minor formatting like "4" vs "4.0")
5. For text answers, check if the key content matches (ignore case sensitivity and minor punctuation)
6. You must respond with ONLY 'yes' or 'no', nothing else"""


def question_and_answer(item):
    """The text answer key each family already carries in its data.json."""
    r = item["record"]
    if item["family"] == "eyeballing":
        # gpt5_prompt is the benchmark's own text-answer phrasing of the same puzzle; the video
        # answers by colouring one lettered marker red, which rule 3 explicitly allows.
        q = r.get("gpt5_prompt") or r.get("prompt", "")
        q += (" The video answers by marking its chosen option in red; report which lettered "
              "option is marked.")
        return q, str(r.get("correct_option", "")).strip().upper()
    if item["family"] == "visual_puzzle":
        q = r.get("question", "")
        opts = r.get("options")
        if opts:
            q += " Options: " + ", ".join(map(str, opts)) + "."
        return q, str(r.get("answer", "")).strip()
    raise ValueError(f"no text answer key for family {item['family']}")


def last_frame(video_path, out_png):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    frame, ok = None, False
    while True:
        got, f = cap.read()
        if not got:
            break
        frame, ok = f, True
    cap.release()
    if not ok:
        return None
    cv2.imwrite(str(out_png), frame)
    return out_png


def judge(image_path, question, correct, model):
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    r = chat(model, None, messages=[
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": [
            {"type": "text", "text": f"Question: {question}\n\nCorrect answer: {correct}\n\n"
                                     f"Does the image show the correct answer?"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]},
    ])
    txt = (r["choices"][0]["message"].get("content") or "").strip().lower()
    return "yes" in txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--data_root", default=str(HERE / "data"))
    ap.add_argument("--variant", required=True)
    ap.add_argument("--results_dir", default=str(HERE / "results_vlm"))
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--families", default="eyeballing,visual_puzzle")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--frames_dir", default="")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N items")
    args = ap.parse_args()

    fams = set(args.families.split(","))
    items = [i for i in build_items(args.data_root) if i["family"] in fams]
    if args.limit:
        items = items[:args.limit]
    frames_dir = Path(args.frames_dir or (HERE / "_frames" / args.variant))
    frames_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    print(f"{args.variant}: {len(items)} items, judge={args.model}", flush=True)

    lock = threading.Lock()
    out = {}

    def work(it):
        vp = Path(item_video_path(args.videos_dir, it))
        rec = {"id": it["id"], "family": it["family"], "type": it["type"]}
        if not vp.exists():
            rec.update(error="missing_video", correct=False)
            return rec
        png = frames_dir / f"{it['family']}__{it['type']}__{it['id']}.png"
        if not last_frame(vp, png):
            rec.update(error="unreadable_video", correct=False)
            return rec
        q, a = question_and_answer(it)
        try:
            rec.update(correct=bool(judge(png, q, a, args.model)), answer=a)
        except Exception as e:                                    # noqa: BLE001
            rec.update(error=repr(e)[:160], correct=False)
        return rec

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in [ex.submit(work, it) for it in items]:
            rec = f.result()
            with lock:
                out[rec["id"]] = rec
                done += 1
                if done % 50 == 0:
                    print(f"  {done}/{len(items)}", flush=True)

    per_type, per_family = defaultdict(list), defaultdict(list)
    for r in out.values():
        per_type[f"{r['family']}/{r['type']}"].append(r["correct"])
        per_family[r["family"]].append(r["correct"])
    summary = {
        "variant": args.variant, "judge": args.model, "data_root": args.data_root,
        "n": len(out),
        "errors": sum(1 for r in out.values() if r.get("error")),
        "per_type": {k: round(100 * statistics.mean(v), 2) for k, v in sorted(per_type.items())},
        "per_family": {k: round(100 * statistics.mean(v), 2)
                       for k, v in sorted(per_family.items())},
        "overall": round(100 * statistics.mean([r["correct"] for r in out.values()]), 2),
    }
    path = Path(args.results_dir) / f"{args.variant}.json"
    json.dump({"summary": summary, "items": out}, open(path, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
