"""
perception/keypoint/01_prepare_data.py
[Local] Prepare Keypoint Detection benchmark data.

Downloads COCO 2017 person_keypoints annotations, filters for:
  - iscrowd=0
  - exactly 1 person annotation per image
  - nose (idx 0), left_shoulder (idx 5), right_shoulder (idx 6) all v=2 (visible)
  - person bbox covers >= 10% of image area

GT: pure black background (0,0,0), three colored solid circles (radius 8px):
  - nose:           magenta  (RGB 255, 0, 255)
  - left_shoulder:  cyan     (RGB 0, 255, 255)
  - right_shoulder: cyan     (RGB 0, 255, 255)

GT images → data/coco/processed/keypoint/gt_dots/{sample_id}.png
samples.jsonl → perception/keypoint/samples.jsonl

Usage:
  cd benchmark/
  python perception/keypoint/01_prepare_data.py
"""
import json, argparse, urllib.request, zipfile
from pathlib import Path
import cv2
import numpy as np

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR    = BENCHMARK_ROOT / "data" / "coco"
ANN_DIR     = DATA_DIR / "annotations"
GT_DIR      = DATA_DIR / "processed" / "keypoint" / "gt_dots"
OUT_FILE    = Path(__file__).resolve().parent / "samples.jsonl"

# Target keypoints: (coco_index, name, color_rgb)
TARGET_KPS = [
    (0,  "nose",           (255,   0, 255)),   # magenta
    (5,  "left_shoulder",  (  0, 255, 255)),   # cyan
    (6,  "right_shoulder", (  0, 255, 255)),   # cyan (same as left)
]
DOT_RADIUS = 8
MIN_PERSON_AREA_RATIO = 0.10  # person bbox must cover >= 10% of image area

PROMPT = (
    "Identify three keypoints of the person in this image: the nose, the left shoulder, and the right shoulder. "
    "All objects, people, and the camera must remain completely still throughout the entire video — "
    "no movement, no animation, no change in position, pose, size, or viewpoint from the first frame to the last. "
    "The image gradually fades to black while three colored dots appear precisely on the keypoints. "
    "In the final frame: a pure black background (RGB 0, 0, 0) with exactly three solid colored dots: "
    "Nose: magenta (RGB 255, 0, 255); "
    "Left shoulder: cyan (RGB 0, 255, 255); "
    "Right shoulder: cyan (RGB 0, 255, 255). "
    "Each dot should be clearly visible, approximately 10-15 pixels in radius. "
    "No skeleton lines. No labels. No text. No other colors."
)


def download_coco(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = data_dir / "annotations"

    def dl(url, dest):
        print(f"  Downloading {url.split('/')[-1]} ...")
        def progress(count, block, total):
            print(f"\r  {min(100, count*block*100//total)}%", end="", flush=True)
        urllib.request.urlretrieve(url, dest, reporthook=progress)
        print()

    if not (ann_dir / "person_keypoints_train2017.json").exists():
        z = data_dir / "annotations.zip"
        if not z.exists():
            dl("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", z)
        with zipfile.ZipFile(z) as zf: zf.extractall(data_dir)
        if z.exists(): z.unlink()
        print(f"  Annotations → {ann_dir}")

    for split_name, zip_name, min_count in [
        ("train2017", "train2017.zip", 100000),
        ("val2017",   "val2017.zip",   4000),
    ]:
        split_dir = data_dir / split_name
        if split_dir.exists() and len(list(split_dir.glob("*.jpg"))) >= min_count:
            print(f"  {split_name} images already exist, skipping.")
            continue
        z = data_dir / zip_name
        dl(f"http://images.cocodataset.org/zips/{zip_name}", z)
        print(f"  Unzipping {zip_name} ...")
        with zipfile.ZipFile(z) as zf: zf.extractall(data_dir)
        z.unlink()


def make_gt_dot_image(h: int, w: int, kps_bgr: list) -> np.ndarray:
    """Draw colored solid dots on black background. kps_bgr: [(x, y, (b,g,r)), ...]"""
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    for x, y, color in kps_bgr:
        cv2.circle(canvas, (int(round(x)), int(round(y))), DOT_RADIUS, color, -1)
    return canvas


def collect_samples(ann_file: Path, split: str) -> list:
    print(f"Loading {ann_file} ...")
    with open(ann_file) as f:
        data = json.load(f)
    img_info = {img["id"]: img for img in data["images"]}

    # Group non-crowd annotations by image_id
    img2anns = {}
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) != 0:
            continue
        iid = ann["image_id"]
        img2anns.setdefault(iid, []).append(ann)

    samples = []
    for image_id, anns in img2anns.items():
        if len(anns) != 1:
            continue
        ann = anns[0]
        kps = ann.get("keypoints", [])
        if len(kps) < 17 * 3:
            continue
        # All three target keypoints must be visible (v=2)
        if not all(kps[idx * 3 + 2] == 2 for idx, _, _ in TARGET_KPS):
            continue
        # Person must cover >= 10% of image area
        info = img_info.get(image_id)
        if info is None:
            continue
        img_area = info["width"] * info["height"]
        bbox = ann.get("bbox", [0, 0, 0, 0])
        if img_area == 0 or (bbox[2] * bbox[3]) / img_area < MIN_PERSON_AREA_RATIO:
            continue
        samples.append({
            "image_id":       image_id,
            "file_name":      info["file_name"],
            "width":          info["width"],
            "height":         info["height"],
            "keypoints_flat": kps,
            "split":          split,
        })
    return samples


def main(args):
    from tqdm import tqdm
    download_coco(DATA_DIR)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    all_raw = []
    for split, ann_fname in [
        ("train", "person_keypoints_train2017.json"),
        ("val",   "person_keypoints_val2017.json"),
    ]:
        found = collect_samples(ANN_DIR / ann_fname, split)
        print(f"  {split}: {len(found)} valid samples")
        all_raw.extend(found)
    print(f"Total: {len(all_raw)} samples")

    records = []
    for sample in tqdm(all_raw, desc="Generating GT dots"):
        split      = sample["split"]
        img_id_str = str(sample["image_id"]).zfill(12)
        sample_id  = f"keypoint_{split}_{img_id_str}"
        gt_path    = GT_DIR / f"{sample_id}.png"

        kps = sample["keypoints_flat"]
        h, w = sample["height"], sample["width"]

        kps_bgr = []
        target_kps_out = []
        for idx, name, color_rgb in TARGET_KPS:
            x, y = kps[idx * 3], kps[idx * 3 + 1]
            b, g, r = color_rgb[2], color_rgb[1], color_rgb[0]
            kps_bgr.append((x, y, (b, g, r)))
            target_kps_out.append({"name": name, "x": x, "y": y, "color_rgb": list(color_rgb)})

        if not gt_path.exists():
            gt_img = make_gt_dot_image(h, w, kps_bgr)
            cv2.imwrite(str(gt_path), gt_img)

        records.append({
            "sample_id":      sample_id,
            "image_path":     f"data/coco/{split}2017/{sample['file_name']}",
            "gt_path":        f"data/coco/processed/keypoint/gt_dots/{sample_id}.png",
            "prompt":         PROMPT,
            "image_width":    w,
            "image_height":   h,
            "keypoints_flat": kps,
            "target_kps":     target_kps_out,
        })

    with open(OUT_FILE, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {len(records)} → {OUT_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    main(parser.parse_args())
