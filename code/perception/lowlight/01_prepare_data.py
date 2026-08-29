"""
perception/lowlight/01_prepare_data.py
[Local] Prepare Low-light Enhancement benchmark data (synthetic gamma darkening).

GT = original image. Input (dark_path) = gamma-darkened + noisy image.
Gamma and sigma are deterministic per image (path hash), reproducible.

Usage:
  cd benchmark/
  python perception/lowlight/01_prepare_data.py
"""
import json, random, argparse, hashlib, urllib.request, zipfile
from pathlib import Path
import cv2
import numpy as np

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR  = BENCHMARK_ROOT / "data" / "coco"
IMG_DIR   = DATA_DIR / "train2017"
DARK_DIR  = BENCHMARK_ROOT / "data" / "coco" / "processed" / "lowlight"
OUT_FILE  = Path(__file__).resolve().parent / "samples.jsonl"
MIN_SHORT_EDGE = 400
GAMMA_MIN, GAMMA_MAX = 2.0, 5.0
SIGMA_MIN, SIGMA_MAX = 3.0, 10.0

PROMPT = (
    "This image is dark and underexposed. "
    "All objects, people, and the camera must remain completely still throughout the entire video — "
    "no movement, no animation, no change in position, pose, size, or viewpoint from the first frame to the last. "
    "Gradually brighten and enhance the image, restoring natural colors and "
    "revealing details hidden in the shadows. "
    "Do not change the content, composition, or structure of the scene — "
    "only the lighting improves. "
    "In the final frame: a well-lit, naturally exposed version of the same scene, "
    "with balanced brightness, restored colors, and clear details throughout. "
    "No color shifts. No new objects. No cropping."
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

def path_rng(p: Path) -> random.Random:
    h = int(hashlib.md5(str(p).encode()).hexdigest(), 16) % (2**32)
    return random.Random(h)

def make_dark(img: np.ndarray, gamma: float, sigma: float, image_path: Path) -> np.ndarray:
    seed = int(hashlib.md5(str(image_path).encode()).hexdigest(), 16) % (2 ** 32)
    rng  = np.random.RandomState(seed)
    dark  = np.power(img.astype(np.float32) / 255.0, gamma) * 255.0
    noise = rng.normal(0, sigma, dark.shape).astype(np.float32)
    return np.clip(dark + noise, 0, 255).astype(np.uint8)

def main(args):
    from tqdm import tqdm
    download_coco_images(DATA_DIR)
    DARK_DIR.mkdir(parents=True, exist_ok=True)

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
    for img_path in tqdm(selected, desc="Dark GT"):
        img_id_str = str(int(img_path.stem)).zfill(12)
        sample_id  = f"lowlight_train2017_{img_id_str}"
        dark_path  = DARK_DIR / f"{sample_id}.jpg"

        rng   = path_rng(img_path)
        gamma = rng.uniform(GAMMA_MIN, GAMMA_MAX)
        sigma = rng.uniform(SIGMA_MIN, SIGMA_MAX)

        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        if not dark_path.exists():
            dark = make_dark(img, gamma, sigma, img_path)
            cv2.imwrite(str(dark_path), dark)

        samples.append({
            "sample_id":    sample_id,
            "image_path":   f"data/coco/train2017/{img_path.name}",
            "dark_path":    f"data/coco/processed/lowlight/{sample_id}.jpg",
            "prompt":       PROMPT,
            "image_width":  w,
            "image_height": h,
            "gamma":        round(gamma, 4),
            "noise_sigma":  round(sigma, 4),
        })

    with open(OUT_FILE, "w") as f:
        for s in samples: f.write(json.dumps(s) + "\n")
    print(f"Saved {len(samples)} → {OUT_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--seed",        type=int, default=42)
    main(parser.parse_args())
