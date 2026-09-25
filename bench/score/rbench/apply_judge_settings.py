#!/usr/bin/env python3
"""Point RBench's five task judges at our judge settings.

Two changes to eval/5_tasks/<task>.py of github.com/DAGroup-PKU/ReVidgen, nothing else:
  - the OpenAI client honours OPENAI_BASE_URL, so any OpenAI-compatible endpoint can serve it;
  - the judge call uses `gpt-5` with reasoning_effort="low" (upstream: gpt-5-2025-08-07 at the
    default effort) -- the setting every RBench number in the paper was judged with.
The rubric, prompts and score aggregation are upstream's, unmodified.

    python bench/score/rbench/apply_judge_settings.py /path/to/ReVidgen
"""
import sys
from pathlib import Path

TASKS = ["common_manipulation", "long-horizon_planning", "multi-entity_collaboration",
         "spatial_relationship", "visual_reasoning"]
EDITS = [
    ("client = OpenAI(api_key=api_key)",
     'client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)'),
    ('model="gpt-5-2025-08-07",', 'model="gpt-5",\n            reasoning_effort="low",'),
]

root = Path(sys.argv[1]) / "eval" / "5_tasks"
for t in TASKS:
    p = root / f"{t}.py"
    s = p.read_text()
    if 'reasoning_effort="low"' in s:
        print(f"{t}: already applied")
        continue
    for old, new in EDITS:
        if s.count(old) < 1:
            sys.exit(f"{p}: expected text not found ({old!r}); upstream changed -- apply by hand")
        s = s.replace(old, new)
    p.write_text(s)
    print(f"{t}: patched")
