"""Score generated videos on VBVR-Bench Blender (the Blender re-render) with the Blender EvalKit.

    python bench/score/vbvr_bench_visual_shift/run.py \
        --model_path outputs/vbvr_bench_visual_shift --model_name wan22abstract \
        --gt_base /path/to/XVReason-VisualShift/vbvr_bench_visual_shift \
        --abstract_root /path/to/VBVR-Bench-Data --output_dir results/vbvr_bench_visual_shift

``model_path`` uses the VBVR-Bench layout generate.py writes (``In-Domain_50/<task>/<idx>.mp4``).
Reports In_Domain / Out_of_Domain / overall mean scores (x100 in the paper) with a
family-clustered bootstrap interval. Run it single-threaded per process (the numbers in the
paper were produced with OMP_NUM_THREADS=1 and cv2.setNumThreads(1)).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from visual_shift_evalkit.dataset import BlenderBench  # noqa: E402
from visual_shift_evalkit.runner import evaluate_model, print_summary  # noqa: E402


def main() -> None:
    import cv2
    cv2.setNumThreads(1)
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model_path", required=True, help="directory of generated videos")
    ap.add_argument("--gt_base", required=True, help="vbvr_bench_visual_shift/ of Zane-QIU/XVReason-VisualShift")
    ap.add_argument("--state_root", default=None)
    ap.add_argument("--abstract_root", default=None)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--model_name", default=None)
    args = ap.parse_args()

    name = args.model_name or os.path.basename(args.model_path.rstrip("/"))
    out_dir = args.output_dir or os.path.join("results", "vbvr_bench_visual_shift")
    bench = BlenderBench(args.gt_base, state_root=args.state_root, abstract_root=args.abstract_root)
    results = evaluate_model(name, args.model_path, bench, out_dir)
    print(f"\nResults saved to {results['output_file']}")
    print_summary(results)


if __name__ == "__main__":
    main()
