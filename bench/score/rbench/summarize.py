#!/usr/bin/env python3
"""RBench: mean judge score per category and over the five, rescaled to 0-100.

The GPT rubric scores 1-5; the paper maps a mean m to 100 * (m - 1) / 4 so that RBench sits on
the same 0-100 axis as the other benchmarks.

    python bench/score/rbench/summarize.py results/rbench/<tag>
"""
import csv
import glob
import os
import sys

TASKS = ["visual_reasoning", "spatial_relationship", "common_manipulation",
         "long-horizon_planning", "multi-entity_collaboration"]
root = sys.argv[1]
means = {}
for t in TASKS:
    files = glob.glob(os.path.join(root, t, "**", "results.csv"), recursive=True)
    vals = []
    for f in files:
        for row in csv.DictReader(open(f)):
            try:
                vals.append(float(row["score"]))
            except (TypeError, ValueError, KeyError):
                pass
    if vals:
        means[t] = (sum(vals) / len(vals) - 1) / 4
        print(f"{t:28s} {100 * means[t]:6.2f}  (n={len(vals)})")
if len(means) == len(TASKS):
    print(f"{'RBench (5 tasks)':28s} {100 * sum(means.values()) / len(means):6.2f}")
