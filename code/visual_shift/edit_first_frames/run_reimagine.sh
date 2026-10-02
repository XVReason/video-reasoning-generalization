#!/bin/bash
# Stages 6-8: audit an existing edited_first_frames/<bench>/ release, re-imagine what never left the
# synthetic domain, and assemble the new release. All models are Gemini (GEMINI_API_KEYS).
#
#   bash run_reimagine.sh viper data/XVReason-VisualShift-local/edited_first_frames/viper [dst]
set -euo pipefail
B="${1:?usage: run_reimagine.sh <viper|genvire|vreasonbench|videothinkbench> <prev release dir> [dst]}"
PREV="${2:?previous edited_first_frames/<bench> folder}"
DST="${3:-data/XVReason-VisualShift-new/edited_first_frames/$B}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$HERE/work/$B}"
W="${WORKERS:-8}"
export VISUAL_SHIFT_BACKEND=google
python3 "$HERE/audit.py"     --bench "$B" --prev "$PREV" --work "$WORK" --workers "$W"
python3 "$HERE/reimagine.py" --bench "$B" --work "$WORK" --workers "$W"
python3 "$HERE/assemble.py"  --bench "$B" --prev "$PREV" --work "$WORK" --dst "$DST"
