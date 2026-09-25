#!/bin/bash
# Score V-ReasonBench videos with the official evaluator, all 13 tasks, then report the four
# reasoning dimensions.
#
#   VLM_API_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions \
#   VLM_API_KEY=... bash bench/score/vreasonbench/run.sh /path/to/V-ReasonBench outputs/vreasonbench wan22abstract
#
# /path/to/V-ReasonBench is a checkout of github.com/yangluo7/V-ReasonBench (we used 08b37b3) with
# its checkpoints/ and evaluations/*/GT set up per its README, and our endpoint patch applied:
#   git -C /path/to/V-ReasonBench apply bench/score/vreasonbench/openai_compatible_endpoint.patch
# The patch only changes the transport: the upstream code builds Gemini-native `parts`
# messages, which an OpenAI-compatible chat/completions endpoint rejects, so they are
# translated; prompts are unchanged. Three tasks (color_connect, shape_fit, temperature) are
# judged by gemini-2.5-pro, the other ten by rules.
#
# The evaluator reads the model tag from each file name, which is why --tag must not contain '_'.
# Results accumulate per task under the checkout's evaluations/<Task>/eval_results/; they are
# shared by every model scored in that checkout, and summarize.py picks out this tag's rows.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VR="$(cd "${1:?V-ReasonBench checkout}" && pwd)"; VIDEOS="$(cd "${2:?videos dir}" && pwd)"; TAG="${3:?tag}"
: "${VLM_API_URL:?set VLM_API_URL (an OpenAI-compatible chat/completions URL serving gemini-2.5-pro)}"
: "${VLM_API_KEY:?set VLM_API_KEY}"
export VLM_MODEL="${VLM_MODEL:-gemini-2.5-pro}"
TASKS="block_slide code color_connect communicating_vessels math rule_follow sequence_completion
       shape_fit sudoku temperature tic_tac_toe visual_analogy visual_symmetry"
cd "${VR}"
for t in ${TASKS}; do
  echo "--- ${t}"
  python evaluate.py --generated_videos "${VIDEOS}" --task "${t}"
done
python "${HERE}/summarize.py" --vreason_repo "${VR}" --tag "${TAG}"
