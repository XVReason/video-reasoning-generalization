"""
perception/seg/03_evaluate.py
[Server] Evaluate instance segmentation results.

Scans pred_dir for {sample_id}.mp4, extracts last frame,
detects magenta (RGB 255,0,255) regions via HSV, compares to GT magenta mask.

Metrics:
  - main score: mIoU (continuous, 0~1)

Usage:
  python perception/seg/03_evaluate.py \
    --pred_dir /path/to/wan_outputs/ \
    --samples_jsonl samples.jsonl \
    --output results.json
"""
import json, argparse
import numpy as np
import cv2
from pathlib import Path
from collections import defaultdict

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent.parent


def extract_last_frame(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0: cap.release(); return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, total - 1)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None

EVAL_FRAMES = 1


def iter_eval_frames(videos, n=1):
    """Yield candidate frames to be scored, across all of a sample's videos.

    The benchmark asks the model to settle into a target state and hold it, but the
    LAST frame is not reliably the best-held one -- a model can drift or flicker at the
    tail. So we sample n frames uniformly from the SECOND HALF of each video (the last
    frame always included) and let the caller's existing max(...) pick the best.

    n=1 reproduces the historical last-frame-only behaviour EXACTLY, so old numbers stay
    reproducible. Note that scores are monotonically non-decreasing in n, so any
    comparison must hold n fixed across every variant in the table.
    """
    import cv2 as _cv2
    for _vid in videos:
        cap = _cv2.VideoCapture(str(_vid))
        if not cap.isOpened():
            continue
        total = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release(); continue
        if n <= 1:
            idxs = {total - 1}
        else:
            start = total // 2                      # second half only
            span = (total - 1) - start
            idxs = {start + round(i * span / (n - 1)) for i in range(n)}
        # Sequential decode, NOT cap.set(POS_FRAMES) per frame: seeking forces H.264 to
        # re-decode from the preceding keyframe every time, measured 6x slower than just
        # reading straight through and keeping the frames we want.
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in idxs and fr is not None:
                yield fr
            i += 1
        cap.release()


def extract_magenta_mask(frame: np.ndarray) -> np.ndarray:
    """Detect magenta (RGB 255,0,255) regions via HSV. Returns binary uint8 mask."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:,:,0] >= 140) & (hsv[:,:,0] <= 170) &
        (hsv[:,:,1] > 100)  & (hsv[:,:,2] > 100)
    ).astype(np.uint8)
    # Morphological opening to remove noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # Remove small components (area < 30px)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for lbl in range(1, n_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= 30:
            clean[labels == lbl] = 1
    return clean


def iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def main(args):
    global EVAL_FRAMES
    EVAL_FRAMES = args.eval_frames
    pred_dir = Path(args.pred_dir)
    with open(Path(__file__).resolve().parent / args.samples_jsonl) as f:
        samples = {json.loads(l)["sample_id"]: json.loads(l) for l in f}

    pred_videos = defaultdict(list)
    for mp4 in sorted(pred_dir.glob("*.mp4")):
        pred_videos[mp4.stem].append(mp4)

    results = []
    missing_preds = []
    iou_sum = 0.0

    for sample_id, sample in samples.items():
        videos = pred_videos.get(sample_id, [])
        if not videos:
            missing_preds.append(sample_id); continue

        h, w = sample["image_height"], sample["image_width"]
        gt_path = BENCHMARK_ROOT / sample["gt_path"]
        gt_raw  = cv2.imread(str(gt_path))
        if gt_raw is None:
            missing_preds.append(sample_id); continue
        if gt_raw.shape[:2] != (h, w):
            gt_raw = cv2.resize(gt_raw, (w, h), interpolation=cv2.INTER_NEAREST)
        gt_mask = extract_magenta_mask(gt_raw)

        ious = []
        for frame in iter_eval_frames(videos, EVAL_FRAMES):
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            pred_mask = extract_magenta_mask(frame)
            ious.append(iou(pred_mask, gt_mask))

        if not ious:
            missing_preds.append(sample_id); continue

        best_iou = max(ious)
        iou_sum += best_iou

        results.append({
            "sample_id":     sample_id,
            "category_name": sample.get("category_name"),
            "ious":          [round(v, 4) for v in ious],
            "best_iou":      round(best_iou, 4),
        })

    n = len(results)
    summary = {
        "task": "seg",
        "n_evaluated":     n,
        "n_missing_preds": len(missing_preds),
        "metrics": {
            "main_score":    round(iou_sum / n, 4) if n else 0,
            "miou_mean":     round(iou_sum / n, 4) if n else 0,
        },
        "per_sample": results,
    }

    print(f"  Evaluated     : {n}")
    print(f"  Missing preds : {len(missing_preds)}")
    print(f"  mIoU          : {iou_sum/n:.4f}" if n else "  mIoU: N/A")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f: json.dump(summary, f, indent=2)
    print(f"  Results → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir",      required=True)
    parser.add_argument("--samples_jsonl", default="samples.jsonl")
    parser.add_argument("--output",        default="results.json")
    parser.add_argument("--eval_frames", type=int, default=1,
        help="Frames sampled uniformly from each video's SECOND HALF; the best "
             "scoring one wins. 1 = last frame only (historical default). Scores "
             "rise monotonically with this, so hold it fixed across a table.")
    main(parser.parse_args())
