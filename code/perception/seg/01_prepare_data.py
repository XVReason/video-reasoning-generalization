"""
perception/seg/01_prepare_data.py
[Local] Prepare Instance Segmentation benchmark data.

Downloads COCO 2017 train images + annotations, generates magenta GT masks,
outputs samples.jsonl.

GT mask: foreground = solid magenta (RGB 255,0,255), background = original image pixels.

Usage:
  cd benchmark/
  python perception/seg/01_prepare_data.py
  python perception/seg/01_prepare_data.py --max_samples 1000 --seed 42
"""
import json, random, argparse, urllib.request, zipfile, shutil
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR   = BENCHMARK_ROOT / "data" / "coco"
IMG_DIR    = DATA_DIR / "train2017"
ANN_DIR    = DATA_DIR / "annotations"
GT_DIR     = BENCHMARK_ROOT / "data" / "coco" / "processed" / "seg"
OUT_FILE   = Path(__file__).resolve().parent / "samples.jsonl"

MIN_AREA_RATIO      = 0.05
MAX_INSTANCES_PER_CAT = 5
MAX_CATS_PER_IMAGE  = 3

VOWELS = set("aeiouAEIOU")
def get_article(w): return "an" if w[0] in VOWELS else "a"

def download_coco(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = data_dir / "annotations"
    img_dir = data_dir / "train2017"

    def dl(url, dest):
        print(f"  Downloading {url.split('/')[-1]} ...")
        def progress(count, block, total):
            pct = min(100, count * block * 100 // total)
            print(f"\r  {pct}%", end="", flush=True)
        urllib.request.urlretrieve(url, dest, reporthook=progress)
        print()

    if not (ann_dir / "instances_train2017.json").exists():
        z = data_dir / "annotations.zip"
        dl("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", z)
        with zipfile.ZipFile(z) as zf: zf.extractall(data_dir)
        z.unlink()
        print(f"  Annotations → {ann_dir}")

    if not img_dir.exists() or len(list(img_dir.glob("*.jpg"))) < 100000:
        z = data_dir / "train2017.zip"
        dl("http://images.cocodataset.org/zips/train2017.zip", z)
        print("  Unzipping images ...")
        with zipfile.ZipFile(z) as zf: zf.extractall(data_dir)
        z.unlink()
        print(f"  Images → {img_dir}")

def make_seg_gt(ann_ids, coco_obj, img, h, w):
    """Magenta foreground mask: foreground = magenta (RGB 255,0,255), background = original pixels."""
    from pycocotools import mask as maskUtils
    union = np.zeros((h, w), dtype=np.uint8)
    for ann in coco_obj.loadAnns(ann_ids):
        rle = coco_obj.annToRLE(ann)
        m   = maskUtils.decode(rle)
        union = np.logical_or(union, m).astype(np.uint8)
    canvas = img.copy()
    canvas[union == 1] = (255, 0, 255)  # BGR: RGB(255,0,255) = magenta on foreground
    return canvas

def main(args):
    from pycocotools.coco import COCO
    from tqdm import tqdm

    download_coco(DATA_DIR)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    ann_file = ANN_DIR / "instances_train2017.json"
    print(f"Loading {ann_file} ...")
    coco = COCO(str(ann_file))
    cat_id2name = {c["id"]: c["name"] for c in coco.dataset["categories"]}
    img_info = {img["id"]: img for img in coco.dataset["images"]}

    img2anns = defaultdict(list)
    for ann in coco.dataset["annotations"]:
        img2anns[ann["image_id"]].append(ann)

    print(f"Building candidate samples ...")
    candidates = []
    for image_id, anns in img2anns.items():
        info = img_info.get(image_id)
        if not info: continue
        img_area = info["width"] * info["height"]

        valid = [a for a in anns
                 if a["iscrowd"] == 0
                 and a.get("segmentation") and len(a["segmentation"]) > 0
                 and a["area"] / img_area >= MIN_AREA_RATIO]
        if not valid: continue

        cat2anns = defaultdict(list)
        for a in valid: cat2anns[a["category_id"]].append(a)
        if len(cat2anns) > MAX_CATS_PER_IMAGE: continue

        for cat_id, cat_anns in cat2anns.items():
            if len(cat_anns) > MAX_INSTANCES_PER_CAT: continue
            candidates.append({
                "image_id": image_id,
                "file_name": info["file_name"],
                "width": info["width"],
                "height": info["height"],
                "category_id": cat_id,
                "category_name": cat_id2name.get(cat_id, "object"),
                "gt_ann_ids": [a["id"] for a in cat_anns],
                "n_instances": len(cat_anns),
            })

    print(f"Candidates: {len(candidates)}")
    random.seed(args.seed)
    n = min(args.max_samples, len(candidates))
    selected = random.sample(candidates, n)
    print(f"Selected: {len(selected)}")

    print("Generating GT masks ...")
    samples = []
    for c in tqdm(selected):
        img_id_str = str(c["image_id"]).zfill(12)
        sample_id  = f"seg_train2017_{img_id_str}_{c['category_id']}"
        gt_path    = GT_DIR / f"{sample_id}.png"

        if not gt_path.exists():
            img = cv2.imread(str(IMG_DIR / c["file_name"]))
            mask = make_seg_gt(c["gt_ann_ids"], coco, img, c["height"], c["width"])
            cv2.imwrite(str(gt_path), mask)

        cat  = c["category_name"]
        art  = get_article(cat)
        samples.append({
            "sample_id":      sample_id,
            "image_path":     f"data/coco/train2017/{c['file_name']}",
            "gt_path":        f"data/coco/processed/seg/{sample_id}.png",
            "prompt":         (
                              f"Identify {art} {cat} in this image. "
                              "All objects, people, and the camera must remain completely still throughout the entire video — "
                              "no movement, no animation, no change in position, pose, size, or viewpoint from the first frame to the last. "
                              f"The {cat} gradually transitions to solid magenta while the background retains its original appearance. "
                              f"In the final frame: {art} {cat} is shown in uniform solid magenta (RGB 255, 0, 255), "
                              "with the original background fully preserved. "
                              "No changes to the background. No labels. No outlines. No gradients."
                              ),
            "image_width":    c["width"],
            "image_height":   c["height"],
            "category_id":    c["category_id"],
            "category_name":  c["category_name"],
            "article":        get_article(c["category_name"]),
            "gt_ann_ids":     c["gt_ann_ids"],
            "n_instances":    c["n_instances"],
        })

    with open(OUT_FILE, "w") as f:
        for s in samples: f.write(json.dumps(s) + "\n")
    print(f"Saved {len(samples)} → {OUT_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--seed",        type=int, default=42)
    main(parser.parse_args())
