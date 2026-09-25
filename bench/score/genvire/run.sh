#!/bin/bash
# Score Gen-ViRe videos with the official four-step pipeline (frames -> configs -> judge -> csv).
#
#   GOOGLE_API_KEY=... bash bench/score/genvire/run.sh /path/to/GVR wan22abstract
#
# /path/to/GVR is a checkout of github.com/L-CodingSpace/GVR (we used dd532d1); its evaluators
# run unmodified. Generate into that checkout so the videos sit where the steps look for them:
#
#   python bench/generate.py --bench genvire ... --out /path/to/GVR/0_generated_videos --tag wan22abstract
#
# The judge is gemini-2.5-pro. The official scripts call Google's `google-genai` SDK; the paper's
# numbers were judged through the OpenAI-compatible shim in shim/, which sends each video as 16
# uniformly sampled frames rather than as a native video upload. Keep the shim on PYTHONPATH (as
# below) to reproduce our numbers; drop it to run the official protocol against Google directly.
# The summary CSV reports each dimension and the average over 5 samples per item.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GVR="$(cd "${1:?path to the GVR checkout}" && pwd)"; TAG="${2:?run tag}"
: "${GOOGLE_API_KEY:?set GOOGLE_API_KEY (Gemini API)}"
export GEMINI_API_KEY="${GOOGLE_API_KEY}"
export GENAI_SHIM_MODEL="${GENAI_SHIM_MODEL:-gemini-2.5-pro}"
[ "${NO_SHIM:-0}" = 1 ] || export PYTHONPATH="${HERE}/shim${PYTHONPATH:+:${PYTHONPATH}}"
cd "${GVR}/code"
python3 step1_extract_all_frames.py --video-model "${TAG}" --mode batch
python3 step2_generate_configs.py --video-model "${TAG}" --mode batch
python3 step3_batch_eval.py --video-model "${TAG}"
python3 step4_generate_summary.py --video-model "${TAG}" --mode batch --output-base "${GVR}/0_generated_videos"
echo "summary: ${GVR}/0_generated_videos/${TAG}/${TAG}_summary.csv"
