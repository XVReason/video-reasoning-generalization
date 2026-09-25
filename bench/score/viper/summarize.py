#!/usr/bin/env python3
"""Summarize VIPER judge output into POC / OC / Hack, overall and per domain.

repo/eval/scripts/score.py already computes pass@k accuracy for three judge
fields (decision, process_consistency, outcome_consistency) per domain/task,
but its file-saving and overall-average code paths are commented out
upstream -- it only logs a per-domain table to stdout and exits. This script
re-derives the same per-item pass@k logic (kept in lockstep with score.py's
calculate_pass_at_k) directly from the raw
`<task_type>_fps@<fps>_pass@<k>_<model>.json` judge files under
`results/<variant>/`, and adds the terms the benchmark paper actually reports:

    POC (Process-Outcome Consistency) = accuracy of the judge's own combined
        `decision` field (correct only if BOTH process and outcome consistency
        hold) -- this is what the official README/paper table calls POC@k.
    OC  (Outcome Consistency)         = accuracy of `outcome_consistency` alone.
    Hack = OC - POC                    = outcome-hacking rate: fraction of items
        where the video reaches the right end state without a correct process.

This mapping is our interpretation (the repo's score.py never names its three
fields "POC"/"OC"/"Hack" explicitly) but matches the paper's reported
Wan2.2 baseline: POC@1 7.7, OC 26.6 -> Hack ~18.9 (score.py's `decision` and
`outcome_consistency` fields reproduce exactly this pair).

Usage:
    python summarize.py --results_dir results/wan2.2-i2v-a14b --fps 1.0 --pass_k 1
"""
import argparse
import glob
import json
import os
from collections import defaultdict


def calc_accuracy(results, k, field):
    """Pass@k accuracy for one judge field ('decision' | 'outcome_consistency' |
    'process_consistency'), matching repo/eval/scripts/score.py:calculate_pass_at_k."""
    by_item = defaultdict(list)
    all_ids = set()
    for r in results:
        item_id = r.get("item_id")
        all_ids.add(item_id)
        if r.get("success"):
            by_item[item_id].append(r)
    correct = 0
    for item_id in all_ids:
        vids = sorted(by_item.get(item_id, []), key=lambda v: v.get("video_idx", 0))
        vids = vids[:k] if k else vids
        if any(v.get(field) == "correct" for v in vids):
            correct += 1
    total = len(all_ids)
    return (correct / total if total else 0.0), correct, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True, help="Dir with <task_type>_fps@F_pass@K_<model>.json files")
    ap.add_argument("--fps", default="1.0")
    ap.add_argument("--pass_k", type=int, default=1)
    args = ap.parse_args()

    pattern = os.path.join(args.results_dir, f"*_fps@{args.fps}_pass@{args.pass_k}_*.json")
    files = sorted(f for f in glob.glob(pattern) if not f.endswith("_scores.json"))
    if not files:
        raise SystemExit(f"no judge result files matching {pattern}")

    domain_rows = defaultdict(list)  # domain -> list of (task_type, results)
    for f in files:
        results = json.loads(open(f).read())
        if not results:
            continue
        domain = results[0].get("domain", "unknown")
        task_type = os.path.basename(f).split("_fps@")[0]
        domain_rows[domain].append((task_type, results))

    print(f"{'domain':<12} {'task_type':<14} {'n':>4}  {'POC':>7} {'OC':>7} {'Hack':>7}")
    print("-" * 60)

    overall_results = []
    domain_summ = {}
    for domain in sorted(domain_rows):
        dom_results = []
        for task_type, results in sorted(domain_rows[domain]):
            poc, _, n = calc_accuracy(results, args.pass_k, "decision")
            oc, _, _ = calc_accuracy(results, args.pass_k, "outcome_consistency")
            hack = oc - poc
            print(f"{domain:<12} {task_type:<14} {n:>4}  {poc*100:6.1f}% {oc*100:6.1f}% {hack*100:+6.1f}%")
            dom_results.extend(results)
        poc, _, n = calc_accuracy(dom_results, args.pass_k, "decision")
        oc, _, _ = calc_accuracy(dom_results, args.pass_k, "outcome_consistency")
        hack = oc - poc
        domain_summ[domain] = (poc, oc, hack, n)
        print(f"{domain:<12} {'[domain avg]':<14} {n:>4}  {poc*100:6.1f}% {oc*100:6.1f}% {hack*100:+6.1f}%")
        print("-" * 60)
        overall_results.extend(dom_results)

    poc, _, n = calc_accuracy(overall_results, args.pass_k, "decision")
    oc, _, _ = calc_accuracy(overall_results, args.pass_k, "outcome_consistency")
    hack = oc - poc
    print(f"{'OVERALL':<12} {'':<14} {n:>4}  {poc*100:6.1f}% {oc*100:6.1f}% {hack*100:+6.1f}%")
    print(f"\n(official Wan2.2-I2V-A14B reference: POC@1 7.7%  OC 26.6%  Hack ~18.9%)")


if __name__ == "__main__":
    main()
