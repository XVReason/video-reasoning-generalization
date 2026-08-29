"""
perception/edge/01_prepare_data.py
[Local] Prepare Edge Detection benchmark data using Canny pseudo-labels.

Downloads COCO 2017 train images, applies Canny edge detection,
outputs samples.jsonl.

GT format: white background (255), black edges (0).

Usage:
  cd benchmark/
  python perception/edge/01_prepare_data.py
"""
import json, random, argparse, urllib.request, zipfile, hashlib
from pathlib import Path
import cv2
import numpy as np

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR  = BENCHMARK_ROOT / "data" / "coco"
IMG_DIR   = DATA_DIR / "train2017"
GT_DIR    = BENCHMARK_ROOT / "data" / "coco" / "processed" / "edge"
OUT_FILE  = Path(__file__).resolve().parent / "samples.jsonl"
MIN_SHORT_EDGE = 400

PROMPT = (
    "In this image, all edges and boundaries gradually become more salient, "
    "transforming into sharp black outlines. "
    "All objects, people, and the camera must remain completely still throughout the entire video — "
    "no movement, no animation, no change in position, pose, size, or viewpoint from the first frame to the last. "
    "Meanwhile, all textures, colors, and object surfaces slowly fade away. "
    "Do not move or animate any objects — only the visual appearance changes. "
    "In the final frame: "
    "all detected edges and boundaries are solid black (RGB 0, 0, 0), "
    "and all non-edge areas are solid white (RGB 255, 255, 255). "
    "No gradients. No gray tones. No text. No labels. Two colors only."
)

def download_coco_images(data_dir: Path):
    img_dir = data_dir / "train2017"
    data_dir.mkdir(parents=True, exist_ok=True)
    if img_dir.exists() and len(list(img_dir.glob("*.jpg"))) > 100000:
        print(f"  Images already exist at {img_dir}, skipping.")
        return
    def progress(count, block, total):
        print(f"\r  {min(100, count*block*100//total)}%", end="", flush=True)
    z = data_dir / "train2017.zip"
    print("  Downloading train2017 images (~18GB)...")
    urllib.request.urlretrieve("http://images.cocodataset.org/zips/train2017.zip", z, reporthook=progress)
    print()
    print("  Unzipping ...")
    with zipfile.ZipFile(z) as zf: zf.extractall(data_dir)
    z.unlink()

def canny_edge(img_path: Path) -> np.ndarray:
    img = cv2.imread(str(img_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_thresh, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(blurred, max(0, otsu_thresh * 0.5), min(255, otsu_thresh * 1.5))
    return (255 - edges).astype(np.uint8)  # white bg, black edges

def main(args):
    from tqdm import tqdm
    download_coco_images(DATA_DIR)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    all_images = sorted(IMG_DIR.glob("*.jpg"))
    print(f"Found {len(all_images)} images.")

    candidates = []
    for p in tqdm(all_images, desc="Filtering"):
        img = cv2.imread(str(p))
        if img is None or len(img.shape) < 3: continue
        h, w = img.shape[:2]
        if min(h, w) < MIN_SHORT_EDGE: continue
        candidates.append(p)
    print(f"Candidates: {len(candidates)}")

    random.seed(args.seed)
    n = min(args.max_samples, len(candidates))
    if n < args.max_samples:
        print(f"NOTE: only {n} candidates available.")
    selected = random.sample(candidates, n)
    selected.sort()
    print(f"Selected: {len(selected)}")

    samples = []
    for img_path in tqdm(selected, desc="Canny GT"):
        stem = img_path.stem
        image_id_int = int(stem)
        img_id_str   = str(image_id_int).zfill(12)
        sample_id    = f"edge_train2017_{img_id_str}"
        gt_path      = GT_DIR / f"{sample_id}.png"

        if not gt_path.exists():
            edge_map = canny_edge(img_path)
            cv2.imwrite(str(gt_path), edge_map)

        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        samples.append({
            "sample_id":    sample_id,
            "image_path":   f"data/coco/train2017/{img_path.name}",
            "gt_path":      f"data/coco/processed/edge/{sample_id}.png",
            "prompt":       PROMPT,
            "image_width":  w,
            "image_height": h,
            "gt_source":    "canny",
        })

    with open(OUT_FILE, "w") as f:
        for s in samples: f.write(json.dumps(s) + "\n")
    print(f"Saved {len(samples)} → {OUT_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--seed",        type=int, default=42)
    main(parser.parse_args())
