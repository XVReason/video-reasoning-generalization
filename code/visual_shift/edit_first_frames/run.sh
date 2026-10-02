#!/bin/bash
# Edit the visual-shift first frames of one bench and export them in the Hub layout.
# All models are Gemini (GEMINI_API_KEYS). Every stage resumes from its own output.
#
#   bash run.sh viper [dst]
set -euo pipefail
B="${1:?usage: run.sh <viper|genvire|vreasonbench|videothinkbench> [dst]}"
DST="${2:-data/XVReason-VisualShift-local/edited_first_frames/$B}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$HERE/work/$B}"
export VISUAL_SHIFT_BACKEND=google
python3 "$HERE/edit.py"   --bench "$B" --work "$WORK" --workers "${WORKERS:-8}"
python3 "$HERE/export.py" --bench "$B" --work "$WORK" --dst "$DST"
