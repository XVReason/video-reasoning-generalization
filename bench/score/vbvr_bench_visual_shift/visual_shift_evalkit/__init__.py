"""Blender-scene adaptation of the VBVR-EvalKit.

The authors' EvalKit scores a generated VBVR-Bench video with a per-family rule
(`_evaluate_task_specific`) whose detectors are hard-coded to the abstract
renderer's colours. VBVR-Bench visual shift re-stages every bench item as a Blender scene,
so those detectors fail silently (measured 2026-09-22: colour identity does not
survive the restaging). This package keeps the EvalKit's contract, criteria and
weights, and replaces the detectors with ones that use the item's own Blender
render as the oracle:

* the Blender ground-truth clip says *where* and *when* the answer changes the
  frame (moved object, appearing marker, rotated hand, lit trail);
* the recovered abstract state says *what* moves and how many things move;
* every comparison is localised to the task region and made relative to the
  ground truth, so absolute colour never enters a score.

Public entry points: :mod:`dataset` (load the published set), :mod:`evaluators`
(the evaluator classes), :mod:`runner` (score a directory of generated videos),
:mod:`controls` and :mod:`validate` (the instrument-validation battery).
"""

from .evaluators import BlenderBaseEvaluator, get_evaluator
from .specs import FAMILY_SPECS

__all__ = ["FAMILY_SPECS", "BlenderBaseEvaluator", "get_evaluator"]
