#!/usr/bin/env python3
"""V-ReasonBench: per-task pass@1 and the four reasoning dimensions the paper reports.

Within a dimension the score is pooled over that dimension's items (tasks have unequal sizes,
so a plain mean over tasks would weight a 10-item task like a 50-item one); the Average is the
unweighted mean of the four dimensions, which is how the V-ReasonBench paper's Average column
is formed. Items the official evaluator marks as errors (e.g. no code readable in the last frame)
are excluded from the count, as the evaluator itself does.

    python bench/score/vreasonbench/summarize.py --vreason_repo /path/to/V-ReasonBench --tag wan22abstract
"""
import argparse
import glob
import json
import os

DIMS = {
    "structured": ["math", "code", "sudoku", "tic_tac_toe"],
    "spatial":    ["shape_fit", "visual_symmetry", "color_connect"],
    "pattern":    ["sequence_completion", "visual_analogy", "rule_follow"],
    "physical":   ["block_slide", "communicating_vessels", "temperature"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vreason_repo", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    per_task = {}
    for f in glob.glob(os.path.join(args.vreason_repo, "evaluations", "*", "eval_results", "*_eval.json")):
        task = os.path.basename(f)[:-len("_eval.json")]
        for m in json.load(open(f))["model_summary"]:
            if m["model"] == args.tag:
                per_task[task] = (m["pass_at_k"], m["count"])
    for t in sorted(per_task):
        print(f"{t:24s} pass@1 {100 * per_task[t][0]:6.2f}  (n={per_task[t][1]})")
    dims = {}
    for d, ts in DIMS.items():
        hit = [per_task[t] for t in ts if t in per_task]
        if len(hit) == len(ts):
            n = sum(c for _, c in hit)
            dims[d] = sum(p * c for p, c in hit) / n
            print(f"dim {d:12s} {100 * dims[d]:6.2f}  (n={n})")
        else:
            print(f"dim {d:12s}   --    (missing {sorted(set(ts) - set(per_task))})")
    if len(dims) == len(DIMS):
        print(f"Average (4 dims) {100 * sum(dims.values()) / 4:6.2f}")


if __name__ == "__main__":
    main()
