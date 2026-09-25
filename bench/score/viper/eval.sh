#!/bin/bash
# Score VIPER videos with VIPER's official judge, then summarise POC / OC per domain.
#
#   OPENAI_BASE_URL=https://api.openai.com/v1 OPENAI_API_KEY=... \
#   bash bench/score/viper/eval.sh --viper_repo /path/to/VIPER --videos outputs/viper --tag wan22abstract
#
# --viper_repo is a checkout of github.com/RUCAIBox/VIPER (we used 56f77dd), with its Python deps
# installed. The official judge script reads an OpenRouter-style config from the environment, so
# any OpenAI-compatible endpoint works without touching its code. Judge model: the VIPER paper
# uses gpt-5-chat-2025-08-07 via OpenRouter; our numbers use gpt-5 (gpt-5-2025-08-07). Prompts
# and rubrics are the official ones, unmodified.
#
# Items are scored from the per-task_type files prepare.py wrote (bench/manifests/viper/ by
# default, or bench/manifests/viper_visual_shift/), so only the prepared subset is judged.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST_DIR="${HERE}/../../manifests/viper"
RESULTS_ROOT="results/viper"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --viper_repo) VIPER_REPO="$2"; shift 2 ;;
    --videos) VIDEOS="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --manifest_dir) MANIFEST_DIR="$2"; shift 2 ;;
    --results_root) RESULTS_ROOT="$2"; shift 2 ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
: "${VIPER_REPO:?--viper_repo}" "${VIDEOS:?--videos}" "${TAG:?--tag}"
: "${OPENAI_API_KEY:?set OPENAI_API_KEY (and OPENAI_BASE_URL for a non-OpenAI endpoint)}"
export OPENROUTER_API_KEY="${OPENAI_API_KEY}"
export OPENROUTER_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
export OPENROUTER_MODEL="${JUDGE_MODEL:-gpt-5}"
VIDEOS="$(cd "${VIDEOS}" && pwd)"; OUT="$(mkdir -p "${RESULTS_ROOT}/${TAG}" && cd "${RESULTS_ROOT}/${TAG}" && pwd)"

# 1. <videos>/test_<tag>/<task_type>.json: the prepared items with their generated videos attached
python "${HERE}/build_manifest.py" --manifest_dir "${MANIFEST_DIR}" --output_root "${VIDEOS}" --variant "${TAG}"
# 2. the official judge, one pass@1 sample per item at 1 fps
(cd "${VIPER_REPO}" && bash eval/scripts/eval.sh --data_path "${VIDEOS}/test_${TAG}" --output_path "${OUT}" \
    --fps 1.0 --model_name "${OPENROUTER_MODEL}" --pass_k 1 --max_workers "${MAX_WORKERS:-8}")
# 3. POC (the headline) / OC / outcome-hacking rate, overall and per domain
python "${HERE}/summarize.py" --results_dir "${OUT}" --fps 1.0 --pass_k 1
