"""
perception/sr/03_evaluate.py
[Server] Evaluate super-resolution results.

Primary metric (unified across sr / lowlight / denoise restoration tasks):
    main_score = sqrt((1 - LPIPS) * (MUSIQ / 100)) * brightness_match
    brightness_match = 1 - |mean(V_pred) - mean(V_gt)| / 255   (V from HSV)

Rationale: restoration is inherently a "guessing" task — pixel-perfect
reconstruction is impossible. A fidelity-only metric like LPIPS happily
rewards predictions close to the GT but visually a mess (e.g. still mosaic).
MUSIQ is a no-reference IQA metric trained on human quality ratings and
cleanly identifies "this is a low-quality image" regardless of distortion
type; combining the two forces the prediction to be both *close to GT* and
*visually good*. brightness_match catches a specific failure mode that both
LPIPS and MUSIQ miss: over-brightening. For SR this factor is ≈ 1 (block-
average mosaic has the same global mean as GT) and has no effect; on
lowlight it is the main guard against "model makes everything look daylight".

Reference: LPIPS, PSNR, SSIM, MUSIQ (raw 0-100).
GT = original image (sample["image_path"]).

Usage:
  python perception/sr/03_evaluate.py --pred_dir /path/to/outputs/
  pip install lpips pyiqa
"""
import json, argparse, math
import numpy as np
import cv2
import torch
import lpips as lpips_lib
import pyiqa
from pathlib import Path
from collections import defaultdict
from skimage.metrics import structural_similarity as ssim_fn

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent.parent


def extract_last_frame(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0: cap.release(); return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, total - 1)
    ret, frame = cap.read(); cap.release()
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


def psnr(pred, gt):
    mse = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2)
    return 100.0 if mse < 1e-10 else 10 * math.log10(255 ** 2 / mse)


def ssim(pred, gt):
    return float(np.mean([ssim_fn(pred[:,:,c], gt[:,:,c], data_range=255) for c in range(3)]))


def compute_lpips(pred, gt, fn):
    def t(img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0) * 2 - 1
    with torch.no_grad(): return float(fn(t(pred), t(gt)).item())


def bgr_to_musiq_tensor(bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)


def compute_musiq(frame: np.ndarray, musiq_fn, device) -> float:
    with torch.no_grad():
        return float(musiq_fn(bgr_to_musiq_tensor(frame, device)).item())


def mean_v(bgr: np.ndarray) -> float:
    """Mean of HSV V channel (0-255)."""
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2].mean())


def restoration_main_score(lpips_val: float, musiq_val: float,
                           pred_bgr: np.ndarray, gt_bgr: np.ndarray) -> tuple:
    """Unified main score for sr/lowlight/denoise. Returns (main, bmatch)."""
    musiq_norm  = max(0.0, min(1.0, musiq_val / 100.0))
    one_m_lpips = max(0.0, 1.0 - lpips_val)
    bmatch = max(0.0, 1.0 - abs(mean_v(pred_bgr) - mean_v(gt_bgr)) / 255.0)
    return math.sqrt(one_m_lpips * musiq_norm) * bmatch, bmatch


def main(args):
    global EVAL_FRAMES
    EVAL_FRAMES = args.eval_frames
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Loading LPIPS (VGG)...")
    lpips_fn = lpips_lib.LPIPS(net="vgg"); lpips_fn.eval()
    print("Loading MUSIQ...")
    musiq_fn = pyiqa.create_metric("musiq", device=device)
    pred_dir = Path(args.pred_dir)
    with open(Path(__file__).resolve().parent / args.samples_jsonl) as f:
        samples = {json.loads(l)["sample_id"]: json.loads(l) for l in f}

    pred_videos = defaultdict(list)
    for mp4 in sorted(pred_dir.glob("*.mp4")): pred_videos[mp4.stem].append(mp4)

    results = []; missing = []
    score_sum = ps = ss = ls = ms = bms = 0

    for sid, sample in samples.items():
        videos = pred_videos.get(sid, [])
        if not videos: missing.append(sid); continue
        h, w = sample["image_height"], sample["image_width"]
        gt = cv2.imread(str(BENCHMARK_ROOT / sample["image_path"]))
        if gt is None: missing.append(sid); continue
        if gt.shape[:2] != (h, w): gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_CUBIC)

        per_vid = []
        for frame in iter_eval_frames(videos, EVAL_FRAMES):
            if frame.shape[:2] != (h, w): frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_CUBIC)
            p = psnr(frame, gt)
            s = ssim(frame, gt)
            l = compute_lpips(frame, gt, lpips_fn)
            m = compute_musiq(frame, musiq_fn, device)
            combined, bmatch = restoration_main_score(l, m, frame, gt)
            per_vid.append({
                "psnr": p, "ssim": s, "lpips": l, "musiq": m,
                "bmatch": bmatch, "combined": combined,
            })

        if not per_vid: missing.append(sid); continue
        best = max(per_vid, key=lambda r: r["combined"])
        bp, bs, bl, bm, bb = best["psnr"], best["ssim"], best["lpips"], best["musiq"], best["bmatch"]
        main_score = best["combined"]
        score_sum += main_score; ps += bp; ss += bs; ls += bl; ms += bm; bms += bb

        results.append({
            "sample_id":          sid,
            "main_score":         round(main_score, 4),
            "best_psnr":          round(bp, 4),
            "best_ssim":          round(bs, 4),
            "best_lpips":         round(bl, 4),
            "best_musiq":         round(bm, 4),
            "brightness_match":   round(bb, 4),
        })

    n = len(results)
    summary = {
        "task": "sr", "n_evaluated": n, "n_missing_preds": len(missing),
        "metrics": {
            "main_score":         round(score_sum / n, 4) if n else 0,
            "mean_LPIPS":         round(ls / n, 4) if n else 0,
            "mean_PSNR":          round(ps / n, 2) if n else 0,
            "mean_SSIM":          round(ss / n, 4) if n else 0,
            "mean_MUSIQ":         round(ms / n, 2) if n else 0,
            "mean_bmatch":        round(bms / n, 4) if n else 0,
        },
        "per_sample": results,
    }
    if n: print(f"  main_score: {score_sum/n:.4f}"
                f"  LPIPS: {ls/n:.4f}  MUSIQ: {ms/n:.2f}"
                f"  bmatch: {bms/n:.4f}  PSNR: {ps/n:.2f}")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f: json.dump(summary, f, indent=2)
    print(f"  n={n} missing={len(missing)} → {out}")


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
