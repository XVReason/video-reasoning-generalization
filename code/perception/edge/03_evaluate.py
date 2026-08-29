"""
perception/edge/03_evaluate.py
[Server] Evaluate edge detection results.

Pred edge extraction: HSV Value < 30 (dark regions), NMS thinning, drop components < 30px.
Tolerance: 1.5% of diagonal (tol = max(1, round(sqrt(h^2+w^2) * 0.015))).
F-measure is the continuous main score (0~1).

Usage:
  python perception/edge/03_evaluate.py \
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
DIAG_RATIO  = 0.015
MIN_AREA    = 30
# "White" definition for the edge-map sanity check. Loose enough that a
# slightly-off-white background from a generative model (e.g. (240,245,238))
# still qualifies, but not so loose that skin / cream / beige tones pass.
WHITE_V_MIN = 180
WHITE_S_MAX = 60
# Minimum fraction of white pixels for a prediction to be treated as an edge
# map at all. Calibrated on the Wan2.2 un-fine-tuned outputs (max ~27% with the
# loose white definition above) vs. real GT edge maps (min ~78%). 0.40 gives
# ~13% margin over regular photos and ~38% headroom for imperfect-but-real
# generated edge maps.
MIN_WHITE_FRAC = 0.40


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


def get_tol(h, w):
    return max(1, round(math.sqrt(h ** 2 + w ** 2) * DIAG_RATIO))


def white_fraction(frame: np.ndarray) -> float:
    """Fraction of pixels that look like white background (high V, low S).
    Used to check whether the prediction even resembles an edge map."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    V, S = hsv[:, :, 2], hsv[:, :, 1]
    return float(((V > WHITE_V_MIN) & (S < WHITE_S_MAX)).sum() / V.size)


def extract_pred_edge(frame: np.ndarray) -> np.ndarray:
    """Extract edge map from frame using HSV dark-region detection + thinning."""
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    dark = (hsv[:,:,2] < 30).astype(np.uint8)
    # NMS thinning (requires opencv-contrib; falls back if unavailable)
    try:
        thinned = cv2.ximgproc.thinning(dark * 255)
        dark = (thinned > 0).astype(np.uint8)
    except AttributeError:
        pass
    # Remove small connected components
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    clean = np.zeros_like(dark)
    for lbl in range(1, n_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= MIN_AREA:
            clean[labels == lbl] = 1
    return clean.astype(bool)


def f_measure(pred_edge, gt_edge, tol):
    if pred_edge.sum() == 0 and gt_edge.sum() == 0: return 1.0, 1.0, 1.0
    if pred_edge.sum() == 0 or gt_edge.sum() == 0:  return 0.0, 0.0, 0.0
    k      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gt_d   = cv2.dilate(gt_edge.astype(np.uint8), k).astype(bool)
    pred_d = cv2.dilate(pred_edge.astype(np.uint8), k).astype(bool)
    prec   = (pred_edge & gt_d).sum()  / (pred_edge.sum() + 1e-8)
    rec    = (gt_edge  & pred_d).sum() / (gt_edge.sum()   + 1e-8)
    f      = 2 * prec * rec / (prec + rec + 1e-8)
    return float(prec), float(rec), float(f)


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
    f_sum = 0

    for sample_id, sample in samples.items():
        videos = pred_videos.get(sample_id, [])
        if not videos: missing.append(sample_id); continue

        h, w = sample["image_height"], sample["image_width"]
        tol  = get_tol(h, w)
        gt   = cv2.imread(str(BENCHMARK_ROOT / sample["gt_path"]), cv2.IMREAD_GRAYSCALE)
        if gt is None: missing.append(sample_id); continue
        if gt.shape != (h, w): gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
        gt_edge = gt < 128

        fs = []
        whites = []
        for frame in iter_eval_frames(videos, EVAL_FRAMES):
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            wf = white_fraction(frame)
            whites.append(wf)
            if wf < MIN_WHITE_FRAC:
                # Prediction is not a white-background edge map — reject.
                fs.append(0.0)
                continue
            pred_edge = extract_pred_edge(frame)
            _, _, f = f_measure(pred_edge, gt_edge, tol)
            fs.append(f)

        if not fs: missing.append(sample_id); continue
        best_f = max(fs)
        f_sum += best_f

        results.append({
            "sample_id":  sample_id,
            "ois_scores":     [round(v, 4) for v in fs],
            "white_fracs":    [round(v, 4) for v in whites],
            "best_f":         round(best_f, 4),
        })

    n = len(results)
    summary = {
        "task": "edge",
        "n_evaluated": n, "n_missing_preds": len(missing),
        "metrics": {
            "main_score":      round(f_sum / n, 4) if n else 0,
            "mean_OIS":        round(f_sum / n, 4) if n else 0,
            "tolerance_ratio": DIAG_RATIO,
            "min_white_frac":  MIN_WHITE_FRAC,
            "white_v_min":     WHITE_V_MIN,
            "white_s_max":     WHITE_S_MAX,
        },
        "per_sample": results,
    }
    print(f"  Evaluated: {n}  Missing: {len(missing)}")
    print(f"  mean OIS: {f_sum/n:.4f}" if n else "  No results.")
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
