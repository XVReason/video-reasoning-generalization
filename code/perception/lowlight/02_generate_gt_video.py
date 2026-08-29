"""
perception/lowlight/02_generate_gt_video.py
[Local/Server] Generate GT training videos for lowlight task.

Video: 49 frames, 16fps, ease-in interpolation from input image to GT image.
  - Frame 1:     input image (dark_path)
  - Frame 2-32:  alpha = (i/31)^2, frame = (1-alpha)*input + alpha*gt
  - Frame 33-49: GT image static (image_path)

Output: data/coco/processed/lowlight/gt_videos/{sample_id}.mp4

Usage:
  cd benchmark/
  python perception/lowlight/02_generate_gt_video.py
  python perception/lowlight/02_generate_gt_video.py --start_idx 0 --end_idx 1000
  python perception/lowlight/02_generate_gt_video.py --samples_jsonl samples_1k.jsonl
"""
import json, argparse, subprocess, tempfile, shutil
from pathlib import Path
from multiprocessing import Pool
import cv2
import numpy as np

TASK        = "lowlight"
INPUT_FIELD = "dark_path"
GT_FIELD    = "image_path"
N_FRAMES    = 49
FPS         = 16

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = BENCHMARK_ROOT / "data" / "coco" / "processed" / TASK / "gt_videos"


def make_video(args_tuple):
    sample, overwrite = args_tuple
    sample_id = sample["sample_id"]
    out_path  = OUT_DIR / f"{sample_id}.mp4"
    if out_path.exists() and not overwrite:
        return f"SKIP {sample_id}"

    inp_path = BENCHMARK_ROOT / sample[INPUT_FIELD]
    gt_path_ = BENCHMARK_ROOT / sample[GT_FIELD]

    inp = cv2.imread(str(inp_path))
    gt  = cv2.imread(str(gt_path_))
    if inp is None or gt is None:
        return f"MISSING {sample_id}"

    h, w = inp.shape[:2]
    if gt.shape[:2] != (h, w):
        gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_CUBIC)

    inp_f = inp.astype(np.float32)
    gt_f  = gt.astype(np.float32)

    # Write frames to temp dir then encode with ffmpeg
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # Frame 1: input
        cv2.imwrite(str(tmp / "frame_000.png"), inp)
        # Frames 2-32: ease-in interpolation (alpha = (i/31)^2)
        for i in range(1, 32):
            alpha = (i / 31) ** 2
            frame = np.clip((1 - alpha) * inp_f + alpha * gt_f, 0, 255).astype(np.uint8)
            cv2.imwrite(str(tmp / f"frame_{i:03d}.png"), frame)
        # Frames 33-49: GT static
        for i in range(32, 49):
            cv2.imwrite(str(tmp / f"frame_{i:03d}.png"), gt)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(FPS),
            "-i", str(tmp / "frame_%03d.png"),
            "-c:v", "libx264",
            "-crf", "18",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-pix_fmt", "yuv420p",
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            return f"FAIL {sample_id}: {result.stderr.decode()[-200:]}"

    return f"OK {sample_id}"


def main(args):
    samples_path = Path(__file__).resolve().parent / args.samples_jsonl
    with open(samples_path) as f:
        all_samples = [json.loads(l) for l in f]

    end = args.end_idx if args.end_idx >= 0 else len(all_samples)
    samples = all_samples[args.start_idx:end]
    print(f"Generating GT videos for [{args.start_idx}:{end}] = {len(samples)} samples")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    work = [(s, args.overwrite) for s in samples]
    with Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(make_video, work)):
            if (i + 1) % 100 == 0 or not result.startswith("OK"):
                print(f"[{i+1}/{len(work)}] {result}")

    done = len(list(OUT_DIR.glob("*.mp4")))
    print(f"Done. Videos in {OUT_DIR}: {done}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples_jsonl", default="samples.jsonl")
    parser.add_argument("--start_idx",  type=int, default=0)
    parser.add_argument("--end_idx",    type=int, default=-1)
    parser.add_argument("--workers",    type=int, default=4)
    parser.add_argument("--overwrite",  action="store_true")
    main(parser.parse_args())
