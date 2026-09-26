#!/usr/bin/env python3
"""Write configs/scenes/families.json: each VBVR-Bench task family and its sample-00000 source clip."""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vbvr_bench", type=Path, default=ROOT / "data/VBVR-Bench-Data",
                    help="download of Video-Reason/VBVR-Bench-Data")
    a = ap.parse_args()
    out = []
    for split in ("In-Domain_50", "Out-of-Domain_50"):
        for task in sorted(p for p in (a.vbvr_bench / split).iterdir() if p.is_dir()):
            video = sorted((task / "00000").glob("*.mp4"))[0]
            out.append({"id": task.name.split("_")[0], "task": task.name, "split": split,
                        "source": {"video": str(video.resolve().relative_to(ROOT.resolve()))
                                   if video.resolve().is_relative_to(ROOT.resolve()) else str(video.resolve())}})
    dst = ROOT / "configs/scenes/families.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} families -> {dst}")


if __name__ == "__main__":
    main()
