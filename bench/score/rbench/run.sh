#!/bin/bash
# Score RBench's five task-oriented categories (250 videos) with the official GPT judge.
#
#   OPENAI_API_KEY=... bash bench/score/rbench/run.sh /path/to/ReVidgen outputs/rbench wan22abstract
#
# /path/to/ReVidgen: github.com/DAGroup-PKU/ReVidgen with its eval requirements installed and
# apply_judge_settings.py run once. /path/to/RBench (DAGroup-PKU/RBench) supplies the prompts.
# Frame grids are built from the videos on first use (grid sizes as the official scripts use them).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RV="$(cd "${1:?ReVidgen checkout}" && pwd)"; OUT="$(cd "${2:?output root of generate.py --bench rbench}" && pwd)"; TAG="${3:?tag}"
RB="${RBENCH_DATA:-${RV}/RBench}"
: "${OPENAI_API_KEY:?set OPENAI_API_KEY (and OPENAI_BASE_URL for a non-OpenAI endpoint)}"
RES="${RESULTS_ROOT:-results/rbench}/${TAG}"; mkdir -p "${RES}"; RES="$(cd "${RES}" && pwd)"
cd "${RV}"
for item in common_manipulation:6 long-horizon_planning:6 multi-entity_collaboration:6 spatial_relationship:3 visual_reasoning:6; do
  T="${item%%:*}"; N="${item##*:}"
  echo "--- ${T}"
  python "eval/5_tasks/${T}.py" --model gpt --video_path "${OUT}/${TAG}/${T}/videos" \
    --image_grid_path "${OUT}/${TAG}/${T}/image_grid_${N}frame" --output_path "${RES}/${T}" \
    --read_prompt_file "${RB}/prompts/${T}_prompts.json" --api_key "${OPENAI_API_KEY}" --num_workers 8
done
python "${HERE}/summarize.py" "${RES}"
