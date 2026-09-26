#!/bin/bash
# Edit the first frames of one benchmark: write instructions, edit, verify, rescue, export.
#   bash code/visual_shift/edit_first_frames/run.sh <viper|genvire|vreasonbench|videothinkbench> [dst]
# Needs bench/manifests/<bench>.json (bench/prepare.py) and GEMINI_API_KEYS; models that are not
# Gemini go through an OpenAI-compatible endpoint (VISUAL_SHIFT_BASE_URL, OPENAI_API_KEY).
set -euo pipefail
B="${1:?usage: run.sh <viper|genvire|vreasonbench|videothinkbench> [dst]}"
DST="${2:-data/XVReason-VisualShift-local/edited_first_frames/$B}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$HERE/work/$B}"
mkdir -p "$WORK"

case "$B" in
  viper|genvire) WRITER="${WRITER:-gpt-5.6-luna}"; VERIFIER="${VERIFIER:-gpt-5.6-luna}" ;;
  *)             WRITER="${WRITER:-gemini-3.8-flash}"; VERIFIER="${VERIFIER:-gemini-3.8-flash}" ;;
esac
EDITOR="${EDITOR:-gemini-3.1-flash-image-preview}"
W="${WORKERS:-8}"

python3 "$HERE/make_prompts.py" --bench "$B" --out "$WORK/prompts.jsonl" --model "$WRITER" --workers "$W"
python3 "$HERE/apply_edits.py" --prompts "$WORK/prompts.jsonl" --outdir "$WORK/images" --model "$EDITOR" --workers "$W"
python3 "$HERE/verify.py" --prompts "$WORK/prompts.jsonl" --outdir "$WORK/images" \
    --verifier "$VERIFIER" --editor "$EDITOR" --workers "$W"
python3 "$HERE/rescue.py" --prompts "$WORK/prompts.jsonl" --outdir "$WORK/images" --verifier "$VERIFIER" --workers "$W"
python3 "$HERE/export.py" --prompts "$WORK/prompts.jsonl" --outdir "$WORK/images" --dst "$DST"
