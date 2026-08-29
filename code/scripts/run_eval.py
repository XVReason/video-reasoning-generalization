#!/usr/bin/env python3
"""Run all 6 evaluators for a model's outputs and compute perception score.

Usage (needs GPU for sr/lowlight/denoise):
    python run_eval.py --model wan22_i2v
    python run_eval.py --model wan22_ti2v
    python run_eval.py --model cogvideox

Reads predictions from  eval_full/outputs/{model}/{task}/*.mp4
Reads eval inputs from  eval_full/eval_inputs/{task}.jsonl
Writes results to       eval_full/results/{model}/{task}.json
Prints final perception score (equal-weight average).
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

REPO      = Path(os.environ.get("PERCEPTION_REPO", Path(__file__).resolve().parent.parent))
EVAL_DIR  = REPO / "eval_full"
EVAL_IN   = EVAL_DIR / "eval_inputs"
MODELS    = ["wan22_i2v", "wan22_ti2v", "cogvideox", "hunyuan", "ltx2", "cosmos25",
             "sora2", "veo31", "kling26",
             "wan21_i2v_baseline",
             "wan21_i2v_lora_abstract_100",
             "wan21_i2v_lora_abstract_500",
             "wan21_i2v_lora_abstract_2000",
             "ltx23_dev_baseline",
             "ltx23_lora_perception_epoch0",
             "ltx23_lora_vbvr_official",
             "wan22_vbvr_official",
             "ltx23_lora_perception_10k",
             "ltx23_lora_perception_50k",
             "ltx23_lora_perception_full",
             "ltx23_lora_simulation_10k",
             "ltx23_lora_simulation_50k",
             "ltx23_lora_simulation_full",
             "wan22_i2v_lora_perception_10k",
             "wan22_i2v_lora_perception_50k",
             "wan22_i2v_lora_perception_full",
             "wan22_i2v_lora_simulation_10k",
             "wan22_i2v_lora_simulation_50k",
             "wan22_i2v_lora_simulation_full",
             "ltx23_lora_embodied_10k",
             "ltx23_lora_embodied_50k",
             "wan22_i2v_lora_embodied_10k",
             "ltx23_lora_rovidx_100k",
             "ltx23_lora_vbvr_200k",
             "ltx23_lora_vbvr_inst_200k",
             "ltx23_lora_vbvr_reason_50k",
             "ltx23_lora_vbvr_reason_200k",
             "ltx23_lora_vbvr_reason_500k",
             "wan22_i2v_lora_vbvr_inst_200k",
             "wan22_i2v_lora_vbvr_200k",
             "ltx23_lora_vbvr_50k",
             "ltx23_lora_vbvr_500k",
             "ltx23_lora_vbvr_inst_50k",
             "ltx23_lora_vbvr_inst_500k",
             "wan22_i2v_lora_vbvr_reason_200k",
             "ltx23_lora_rovidx_50k_2",
             "ltx23_lora_worldsim_3903",
             "wan22_i2v_lora_rovidx_50k_2",
             "wan22_i2v_lora_worldsim_3903"]
# The list above is the historical record. Any directory that actually exists under
# outputs/ is also accepted, so adding a variant no longer means editing this file.
MODELS   += sorted({d.name for d in (EVAL_DIR / "outputs").iterdir() if d.is_dir()}
                   - set(MODELS)) if (EVAL_DIR / "outputs").is_dir() else []
TASKS     = ["seg", "edge", "sr", "lowlight", "denoise", "keypoint"]

# Map task → evaluator script path
EVALUATOR = {t: REPO / "perception" / t / "03_evaluate.py" for t in TASKS}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS,
                   help="Run only specific tasks")
    p.add_argument("--eval_frames", type=int, default=1,
                   help="Frames scored per video, sampled from its SECOND HALF; best wins. "
                        "1 = last frame only (historical). Scores rise monotonically with it.")
    p.add_argument("--results_dir", default="results",
                   help="Subdir under eval_full/ for the JSONs. Kept separate from the "
                        "historical k=1 'results/' so a re-score never overwrites it.")
    return p.parse_args()


def run_evaluator(task, pred_dir, samples_jsonl, output_path, eval_frames=1):
    """Run a single evaluator as a subprocess."""
    cmd = [
        sys.executable,
        str(EVALUATOR[task]),
        "--pred_dir", str(pred_dir),
        "--samples_jsonl", str(samples_jsonl),
        "--output", str(output_path),
        "--eval_frames", str(eval_frames),
    ]
    print(f"\n{'='*60}")
    print(f"  {task}:  {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"  WARNING: {task} evaluator exited with code {result.returncode}")
        return None

    with open(output_path) as f:
        data = json.load(f)
    return data


def main():
    args = parse_args()
    model = args.model

    out_base = EVAL_DIR / "outputs" / model
    res_dir  = EVAL_DIR / args.results_dir / model
    res_dir.mkdir(parents=True, exist_ok=True)

    scores = {}
    details = {}

    for task in args.tasks:
        pred_dir     = out_base / task
        samples_jsonl = EVAL_IN / f"{task}.jsonl"
        output_path  = res_dir / f"{task}.json"

        if not pred_dir.exists():
            print(f"\n  SKIP {task}: {pred_dir} does not exist")
            continue
        if not samples_jsonl.exists():
            print(f"\n  SKIP {task}: {samples_jsonl} does not exist")
            print(f"  Run build_eval_jsonl.py first.")
            continue

        # Count available predictions
        n_pred = len(list(pred_dir.glob("*.mp4")))
        print(f"\n  {task}: {n_pred} predictions in {pred_dir}")
        if n_pred == 0:
            print(f"  SKIP {task}: no predictions found")
            continue

        data = run_evaluator(task, pred_dir, samples_jsonl, output_path, args.eval_frames)
        if data is None:
            continue

        main_score = data.get("metrics", {}).get("main_score", None)
        n_eval     = data.get("n_evaluated", 0)
        n_miss     = data.get("n_missing_preds", 0)

        scores[task] = main_score
        details[task] = {
            "main_score": main_score,
            "n_evaluated": n_eval,
            "n_missing": n_miss,
        }

        # Print task-specific auxiliary metrics
        metrics = data.get("metrics", {})
        aux = {k: v for k, v in metrics.items() if k != "main_score"}
        print(f"  main_score = {main_score:.4f}  (n={n_eval}, missing={n_miss})")
        if aux:
            aux_str = "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                for k, v in sorted(aux.items()))
            print(f"  aux: {aux_str}")

    # ---------- Final perception score ----------
    print(f"\n{'='*60}")
    print(f"  RESULTS:  {model}")
    print(f"{'='*60}")

    valid = {t: s for t, s in scores.items() if s is not None}
    for task in TASKS:
        if task in valid:
            print(f"  {task:12s}  {valid[task]:.4f}")
        elif task in args.tasks:
            print(f"  {task:12s}  ---")

    if valid:
        perception_score = sum(valid.values()) / len(valid)
        print(f"\n  perception_score = {perception_score:.4f}  "
              f"(avg of {len(valid)} tasks)")
    else:
        perception_score = None
        print("\n  No valid scores to average.")

    # Save summary
    summary = {
        "model": model,
        "perception_score": perception_score,
        "per_task": details,
    }
    summary_path = res_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary → {summary_path}")


if __name__ == "__main__":
    main()
