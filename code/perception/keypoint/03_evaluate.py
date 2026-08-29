"""
perception/keypoint/03_evaluate.py
[Server] Evaluate keypoint detection results.

Extracts last frame, detects three colored dots via HSV:
  - Magenta  (nose):              H ∈ [140,170], S > 100, V > 100
  - Cyan     (both shoulders):    H ∈ [80,100],  S > 100, V > 100
Shoulders use optimal matching (no left/right distinction needed).

Per-point score (normalized distance):
  d_i      = Euclidean distance(pred_i, gt_i)
  diagonal = sqrt(w^2 + h^2)
  score_i  = max(0.0, 1.0 - d_i / (0.1 * diagonal))

Final score = mean of three point scores, range [0, 1].

Usage:
  python perception/keypoint/03_evaluate.py \
    --pred_dir /path/to/wan_outputs/ \
    --samples_jsonl samples.jsonl \
    --output results.json
"""
import json, argparse, math
import numpy as np
import cv2
from pathlib import Path
from collections import defaultdict

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent.parent

# HSV color ranges (H in OpenCV 0-180 scale)
NOSE_RANGE     = {"h_lo": 140, "h_hi": 170, "s_min": 100, "v_min": 100}  # magenta
SHOULDER_RANGE = {"h_lo":  80, "h_hi": 100, "s_min": 100, "v_min": 100}  # cyan (both shoulders)
MIN_AREA  = 30
DIST_FRAC = 0.1  # 10% of diagonal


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


def _color_mask(hsv, h_lo, h_hi, s_min, v_min):
    mask = (
        (hsv[:,:,0] >= h_lo) & (hsv[:,:,0] <= h_hi) &
        (hsv[:,:,1] > s_min) & (hsv[:,:,2] > v_min)
    ).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def detect_dot_centroids(frame, h_lo, h_hi, s_min, v_min, top_k=1):
    """Detect up to top_k largest color blobs. Returns list of (cx, cy)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = _color_mask(hsv, h_lo, h_hi, s_min, v_min)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []
    for lbl in range(1, n_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area >= MIN_AREA:
            blobs.append((area, centroids[lbl]))
    blobs.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in blobs[:top_k]]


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
    missing = []
    score_sum = 0.0

    for sid, sample in samples.items():
        videos = pred_videos.get(sid, [])
        if not videos:
            missing.append(sid); continue

        h, w = sample["image_height"], sample["image_width"]
        diagonal = math.sqrt(w ** 2 + h ** 2)
        target_kps = {kp["name"]: (kp["x"], kp["y"]) for kp in sample["target_kps"]}

        best_score = 0.0
        for frame in iter_eval_frames(videos, EVAL_FRAMES):
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)

            def _pt_score(centroid, gt_xy):
                if centroid is None:
                    return 0.0
                d = math.sqrt((centroid[0] - gt_xy[0]) ** 2 + (centroid[1] - gt_xy[1]) ** 2)
                return max(0.0, 1.0 - d / (DIST_FRAC * diagonal))

            # Nose: single magenta blob
            nose_blobs = detect_dot_centroids(frame, **NOSE_RANGE, top_k=1)
            nose_score = _pt_score(nose_blobs[0] if nose_blobs else None,
                                   target_kps["nose"])

            # Shoulders: two cyan blobs, optimal assignment
            sh_blobs = detect_dot_centroids(frame, **SHOULDER_RANGE, top_k=2)
            gt_L = target_kps["left_shoulder"]
            gt_R = target_kps["right_shoulder"]
            if len(sh_blobs) == 0:
                sh1, sh2 = 0.0, 0.0
            elif len(sh_blobs) == 1:
                s_L = _pt_score(sh_blobs[0], gt_L)
                s_R = _pt_score(sh_blobs[0], gt_R)
                sh1, sh2 = max(s_L, s_R), 0.0
            else:
                a = _pt_score(sh_blobs[0], gt_L) + _pt_score(sh_blobs[1], gt_R)
                b = _pt_score(sh_blobs[0], gt_R) + _pt_score(sh_blobs[1], gt_L)
                if a >= b:
                    sh1 = _pt_score(sh_blobs[0], gt_L)
                    sh2 = _pt_score(sh_blobs[1], gt_R)
                else:
                    sh1 = _pt_score(sh_blobs[0], gt_R)
                    sh2 = _pt_score(sh_blobs[1], gt_L)

            point_scores = [nose_score, sh1, sh2]
            score = float(np.mean(point_scores))
            best_score = max(best_score, score)

        score_sum += best_score
        results.append({
            "sample_id":  sid,
            "best_score": round(best_score, 4),
        })

    n = len(results)
    summary = {
        "task": "keypoint",
        "n_evaluated": n,
        "n_missing_preds": len(missing),
        "metrics": {
            "main_score": round(score_sum / n, 4) if n else 0,
        },
        "per_sample": results,
    }
    print(f"  Evaluated: {n}  Missing: {len(missing)}")
    if n: print(f"  mean score: {score_sum/n:.4f}")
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
