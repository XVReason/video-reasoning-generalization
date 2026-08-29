"""
perception/sr/01_prepare_data.py
[Local] Prepare Super-Resolution benchmark data (nearest-neighbor ×4 degradation).

GT = original image. Input (lr_path) = nearest-neighbor ×4 down then up (block mosaic).

Usage:
  cd benchmark/
  python perception/sr/01_prepare_data.py
"""
import json, random, argparse, urllib.request, zipfile
from pathlib import Path
import cv2
import numpy as np

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR  = BENCHMARK_ROOT / "data" / "coco"
IMG_DIR   = DATA_DIR / "train2017"
LR_DIR    = BENCHMARK_ROOT / "data" / "coco" / "processed" / "sr"
OUT_FILE  = Path(__file__).resolve().parent / "samples.jsonl"
MIN_SHORT_EDGE = 400
BLOCK = 16  # mosaic block size in pixels

PROMPT = (
    "This image is pixelated and low-resolution, with visible block artifacts. "
    "All objects, people, and the camera must remain completely still throughout the entire video — "
    "no movement, no animation, no change in position, pose, size, or viewpoint from the first frame to the last. "
    "Gradually enhance the resolution, removing the pixelation and revealing fine details. "
    "Do not change the content, colors, layout, or composition — only clarity improves. "
    "In the final frame: a sharp, high-resolution version of the same image, "
    "with clear textures, crisp edges, and fine details fully restored. "
    "No color changes. No new objects. No cropping."
)

def download_coco_images(data_dir: Path):
    img_dir = data_dir / "train2017"
    data_dir.mkdir(parents=True, exist_ok=True)
    if img_dir.exists() and len(list(img_dir.glob("*.jpg"))) > 100000:
        print("  Images already exist, skipping."); return
    def progress(count, block, total):
        print(f"\r  {min(100, count*block*100//total)}%", end="", flush=True)
    z = data_dir / "train2017.zip"
    print("  Downloading train2017 images (~18GB)...")
    urllib.request.urlretrieve("http://images.cocodataset.org/zips/train2017.zip", z, reporthook=progress)
    print()
    with zipfile.ZipFile(z) as zf: zf.extractall(data_dir)
    z.unlink()

def make_lr(img: np.ndarray, block: int) -> np.ndarray:
    """Block mosaic using mean color of each block."""
    h, w = img.shape[:2]
    result = np.empty_like(img)
    for y in range(0, h, block):
        for x in range(0, w, block):
            patch = img[y:y + block, x:x + block]
            result[y:y + block, x:x + block] = patch.mean(axis=(0, 1)).astype(np.uint8)
    return result

def main(args):
    from tqdm import tqdm
    download_coco_images(DATA_DIR)
    LR_DIR.mkdir(parents=True, exist_ok=True)

    all_images = sorted(IMG_DIR.glob("*.jpg"))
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
    if n < args.max_samples: print(f"NOTE: only {n} candidates available.")
    selected = random.sample(candidates, n)
    selected.sort()

    samples = []
    for img_path in tqdm(selected, desc="Nearest LR"):
        img_id_str = str(int(img_path.stem)).zfill(12)
        sample_id  = f"sr_train2017_{img_id_str}"
        lr_path    = LR_DIR / f"{sample_id}.png"

        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        if not lr_path.exists():
            lr = make_lr(img, BLOCK)
            cv2.imwrite(str(lr_path), lr)

        samples.append({
            "sample_id":    sample_id,
            "image_path":   f"data/coco/train2017/{img_path.name}",
            "lr_path":      f"data/coco/processed/sr/{sample_id}.png",
            "prompt":       PROMPT,
            "image_width":  w,
            "image_height": h,
        })

    with open(OUT_FILE, "w") as f:
        for s in samples: f.write(json.dumps(s) + "\n")
    print(f"Saved {len(samples)} → {OUT_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--seed",        type=int, default=42)
    main(parser.parse_args())
