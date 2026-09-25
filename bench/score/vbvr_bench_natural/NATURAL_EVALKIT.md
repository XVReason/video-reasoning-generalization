# Natural EvalKit: scoring generated videos on VBVR-Natural

**Status (2026-09-24):** built, unit-tested, validated on a 19-control battery over all
500 items; cross-checked against the authors' EvalKit on the abstract twins. Results
are in the last section and in `validation/battery_report.md`.

Code (in this folder): `natural_evalkit/`. CLIs: `run.py` (score a directory of generated
videos), `natural_evalkit_battery.py` (the validation battery), `natural_evalkit_crosscheck.py`
(the abstract EvalKit on the same controls).

## 1. The problem

The authors' VBVR-EvalKit scores a generated bench video with one rule per family
(`_evaluate_task_specific`) and reports the flat per-sample mean as `mean_score`. Those
rules find the task's elements by **hard-coded colour** in 77 of 100 families and
**diff raw pixels against the abstract GT** in 15. On VBVR-Natural (the 500 bench
items re-staged as Blender scenes, `vbvr_bench_natural/` of `Zane-QIU/XVReason-VisualShift`, prompts
tagged `natural-prompts-v2`) neither survives: an element's colour covers a median 0 %
of its own footprint after restaging, and every pixel differs from the abstract GT. The
EvalKit therefore scores a *correct* natural video near zero without raising an error.

A generation on VBVR-Natural takes the natural first frame and the natural prompt and
must produce the natural video. We need an evaluator that judges that video by the same
criteria the EvalKit applies to the abstract one.

## 2. Design

**Same contract, same criteria, different detectors.**

- Every natural evaluator implements the EvalKit's
  `evaluate(eval_info, task_specific_only=True) -> {score, dimensions, details}` and
  `_evaluate_task_specific(video_frames, gt_frames, gt_first_frame, gt_final_frame,
  eval_info)`; the runner produces the EvalKit's `In_Domain / Out_of_Domain / overall`
  `mean_score` with `by_task`, plus a family-clustered bootstrap interval.
- Every family keeps the EvalKit's criterion names and weights (`specs.py`, copied from
  EvalKit commit `275472f`). Each criterion is assigned to one of four natural-domain
  components; the assignment is data and can be reviewed line by line:

  | component | what it stands for | EvalKit criteria mapped to it (examples) |
  |---|---|---|
  | `final_state` (F) | the answer as it stands in the last frame | identification, position, marking, completion, count, angle, mixing |
  | `process` (P) | how the answer was reached | movement, sequence, animation, smoothness, path length, legality |
  | `preservation` (V) | what the task must leave alone | fidelity, preservation, layout, structure, visual quality |
  | `no_extra` (X) | nothing else marked, added or moved | uniqueness, no wrong connections, no new shapes |

  The family's natural weights are the EvalKit weights summed per component
  (`family_weights`). Route families (G-13, G-16, G-18, O-39) put their path-optimality
  and path-validity criteria under P because the EvalKit measures them on the tracked
  agent's path.

**The natural ground truth is the oracle; the recovered state says what moves.** Each
item's own render (rendered from the recovered abstract state, so the answer is preserved
by construction) tells the evaluator *where* and *when* the answer changes the frame.
Nothing is matched against an absolute colour; every comparison is made relative to the
GT's own first and last frames, inside the region the GT changes.

Measurements (`measures.py`), all at a 512² working resolution in Lab after a robust
per-channel affine alignment (median / MAD, gain clipped to 0.8-1.25) fitted where the
task leaves the frame alone. That is the "relative, calibrated colour" rule from the
colour-survival measurement: nothing absolute, everything against the item's own render.

1. **Change field.** The GT's last-vs-first change mask is the task footprint. The
   threshold is adaptive (6× the frame's robust noise) between a floor (8 for the clean
   GT render, 12 for a candidate) and a cap of 40, because when most of the frame changes
   the "noise" estimate is the change itself. The footprint is split into the **start
   zone** (already changed a fifth of the way into the clip: where something left) and
   the **arrival zone** (where something arrived or appeared); a leftover arrival sliver
   under 10 % of the footprint means the split is noise and the whole footprint is used.
   A tolerance zone of 3 % of the frame side surrounds it. A GT whose footprint is under
   20 working pixels is **unmeasurable**: the item is reported, never averaged.
2. **Progress.** For any frame and zone, `p = d0 / (d0 + d1)` with `d0 = d(frame,
   gt_first) − ε` and `d1 = d(frame, gt_last) − ε`, where ε is the frame's own rendering
   difference from the GT measured where nothing should change (80th percentile of the
   static region). A frame that still looks like the start reads 0, one that looks like
   the answer reads 1, and a codec, exposure or blur difference, which adds the same
   amount to both distances, no longer pulls the ratio toward one half.
3. **Final state** = `(0.7·arrival + 0.3·departure)` (arrival only when nothing leaves),
   blended 50/50 with **per-object endpoints** when objects are trackable by appearance
   (first-frame crops of the start-zone components that find themselves in the GT last
   frame with NCC ≥ 0.55; a wrong endpoint scores `max(0, 1 − d / 0.2·side)`, the
   EvalKit's own distance form), times `(1 − unexpected)`, the share of the generated
   change that lies outside the tolerance zone.
4. **Process** = timing (1 − mean |p_gen(t) − p_gt(t)| over 24 normalised time points,
   with a monotonicity term) blended with **trajectory** agreement of the consecutive-
   frame motion centroids (`exp(−d / 0.08·side)`, times the fraction of GT motion the
   candidate also has) for families that move things.
5. **Preservation** = the EvalKit's first-frame SSIM mapping, averaged with a static term
   (mean Lab change outside the task footprint, zero credit at ΔE 20).
6. **No extra** = `1 − unexpected`.

Family-specific evaluators reuse those measurements with the EvalKit's own criteria:

- `NaturalBallBounceEvaluator` (O-15): bounce count from direction reversals of the
  displaced-object track, final position, path-length ratio, smoothness; weights
  0.30 / 0.35 / 0.25 / 0.10 as in `BallBounceEvaluator`.
- `NaturalRouteEvaluator` (G-13, G-15, G-16, G-18, G-31, G-41, G-45, G-47, O-39):
  endpoint accuracy plus the change field for F; path-length ratio and in-order
  waypoint visits for P (the waypoint share is 0.6 where the route itself is the answer
  and 0.2 where any shortest path is), times an axis-alignment factor on grid families.
  The agent is followed by the consecutive-frame motion centroid; when a clip hops cell to
  cell and holds (few moving frames) the displaced-object track is used instead.

All other families use `GenericNaturalEvaluator`.

## 3. Inputs the evaluator needs per item

From the Hub snapshot (`NaturalBench`): the natural video (1024², native fps and frame
count), its prompt, the camera block and the source-clip SHA. Optionally, via
`--state_root <dir>/<family>/<sample>/input.json`, the recovered abstract state (the frozen
render bundles carry it for 390 of the 500 items), used to decide whether the family moves
objects; the numbers in the paper were computed without `--state_root`. From the abstract
VBVR-Bench (`--abstract_root`): the abstract twin, for the cross-check only. No first-frame or final-frame PNGs are needed; they are taken from the video.

## 4. Validation battery

"The evaluator scores the GT high" is not evidence; the battery asks what an instrument
must answer (`controls.py`, `validate.py`). Every control is derived from the item's own
GT so the evaluator is tested on the imagery it will meet.

| kind | control | expectation |
|---|---|---|
| positive | identity | ceiling ≥ 0.85 |
| nuisance | JPEG q45, exposure ×1.15+8, blur σ1.5, noise σ6, 0.8× / 1.25× pace, 20 % held ending | each ≥ ceiling − 0.10 |
| partial | stop at 25 / 50 / 75 % of the answer and hold: by time for moving families; otherwise by the GT's own per-frame arrival progress, the 25 % cut falling just *before* that level so a one-frame marker is absent | p25 ≤ p50 ≤ p75 ≤ ceiling (±0.05), p25 ≤ ceiling − 0.2·w_F |
| diagnostic | still answer: first frame then the last frame held | reported only (process credit must fall, final credit must hold) |
| negative, subtle | every arrival component displaced by half an object width in the final frames | ≤ ceiling − 0.03 and ≥ the two-width result |
| negative, gross | displaced by two widths; wrong splice (correct first frame, a sibling sample's rest); reversed; frozen | each ≤ ceiling − 0.7·w_F |
| reported only | wrong instance (a sibling's whole clip: its first frame already violates the conditioning, which the task rule does not score) | mean reported per family |
| negative, process | frames shuffled (the last frame is often still the answer) | ≤ ceiling − 0.5·w_P where w_P ≥ 0.1 |
| separation | AUROC of {identity + nuisance} vs gross negatives | ≥ 0.90 |

The sibling for the wrong-instance controls is the same-family sample whose last frame
reads least "arrived" in the item's arrival zone; a sibling that shares the answer (O-53's
samples 0 and 1 end at the same hour-hand angle) is flagged degenerate and excluded. The
displacement controls do not apply when the answer's footprint covers more than half the
frame (a rotating polycube), because a displaced patch cannot leave the footprint.

Numbers depend on the video decoder: the same H.264 clip decodes to slightly different
pixels under the Mac's and the cluster's ffmpeg builds, which moved one item's arrival
split. The canonical numbers are the cluster Job's (`k8s/natural-evalkit/job-battery.yaml`,
`python:3.11-slim`, versions recorded in `battery_summary.json`).
Verdicts: `VALIDATED` (all checks pass), `WEAK` (AUROC ≥ 0.75 but a check fails),
`BLIND` (AUROC < 0.75), `BROKEN` (ceiling < 0.85).

**Cross-check.** The same edits are applied to each item's abstract twin and scored with
the authors' evaluator, so each family has two response profiles over the same 19
controls. Their Spearman agreement, and the size of the gross-negative drop under each
instrument, say whether the natural evaluator judges what the original judges, and where
it is stricter or more lenient.

**What the battery cannot show.** All negatives are video edits of the GT. A model that
solves the task differently but correctly (an alternative shortest path, a different pace)
is covered by the nuisance and route rules, but a *physically different correct solution*
whose change footprint differs from the GT's (another valid arrangement in a sorting task
with ties) would lose credit. The planned complement is negative controls re-rendered
from mutated recovered state (`docs/pilot-real-eval-plan.md` on `blender-domain-eval`),
which this battery does not replace.

## 5. How to run

```bash
# score a directory of generated videos (EvalKit or natural layout)
python run.py --model_path outputs/vbvr_bench_natural --model_name <run> \
    --gt_base data/XVReason-VisualShift/vbvr_bench_natural \
    --abstract_root data/VBVR-Bench-Data --output_dir results/vbvr_bench_natural

# validation battery (all 500 items, ~19 controls each)
python natural_evalkit_battery.py --bench data/XVReason-VisualShift/vbvr_bench_natural \
    --abstract-root data/VBVR-Bench-Data --out results/battery-v1 --workers 8

# the authors' EvalKit on the abstract twins under the same controls
python natural_evalkit_crosscheck.py --evalkit /path/to/VBVR-EvalKit \
    --abstract-root data/VBVR-Bench-Data --bench data/XVReason-VisualShift/vbvr_bench_natural \
    --natural-rows results/battery-v1/battery_rows.jsonl --out results/crosscheck-v1 --workers 8
```

The ground truth is the `vbvr_bench_natural/` folder of `Zane-QIU/XVReason-VisualShift`
(videos 197 MB). Generated videos may be any resolution and frame count; they
are resized to the working resolution and time-normalised, as the EvalKit does.

## 6. Results (battery v1, 2026-09-24, cluster Job)

9,427 control rows over the 500 items, zero errors; python 3.11.14 / numpy 2.2.6 /
opencv 5.0.0 (`battery_summary.json` → `environment`).

| control | mean over families | what it shows |
|---|---|---|
| identity | 0.987 | the GT scores near 1 in 96 families |
| JPEG q45 / exposure / blur / noise | 0.95 / 0.90 / 0.95 / 0.95 | codec and rendering nuisances cost 2-10 points on average; exposure the most |
| 0.8× / 1.25× pace, held ending | 0.98 / 0.98 / 0.96 | pace is free, as it should be |
| partial 25 / 50 / 75 % | 0.35 / 0.66 / 0.83 | partial credit is graded and monotone |
| still answer | 0.89 | the process credit falls, the final credit holds |
| displaced ½ / 2 widths | 0.52 / 0.38 | a half-width error already costs half |
| wrong splice / wrong instance | 0.30 / 0.36 | the wrong answer from the right start loses ~70 % |
| shuffled | 0.68 | judged on process only: its last frame is usually the answer |
| reversed / frozen | 0.27 / 0.23 | what survives is the preservation credit the EvalKit also grants |

**Verdicts: 36 VALIDATED, 60 WEAK, 4 BROKEN**, 2 unmeasurable items (G-193/00004,
G-240/00003: their GT render changes nothing detectable at 512²).

- VALIDATED (36): G-5, G-8, G-13, G-15, G-16, G-25, G-31, G-39, G-45, G-47, G-51, G-138,
  G-206, G-212, G-217, G-221, G-240, G-248, O-9, O-11, O-14, O-15, O-16, O-21, O-25, O-29,
  O-30, O-38, O-43, O-49, O-52, O-53, O-56, O-58, O-60, O-61 (21 In-Domain, 15 OOD).
- WEAK (60): separation holds (AUROC ≥ 0.9 in 58 of them) but a check fails. 31 fail
  only the nuisance tolerance, 21 of those on exposure (median drop 0.20): the exposure
  edit is not affine in Lab for saturated answer regions, so the static-region
  calibration under-corrects there. 20 fail only the two-width displacement control
  (O-23 0.92, O-5 0.87, O-34 0.80, O-39 0.79, O-75 0.76): multi-part or wide answers
  whose displaced patches stay inside the tolerance zone, which limits the control more
  than the evaluator. The rest fail the subtle-displacement ordering or the
  process-negative bound by small margins.
- BROKEN (4): O-55 (a rotating polycube covers 28 % of the frame, so nothing is static
  and two samples read 0.31 on their own GT), G-41 (hop-and-hold clips leave the route
  tracker too few moving frames: process 0.4 on identity), G-135 and G-219 (one sample
  each with a misdetected GT change field).

Read the per-family table in `validation/battery_report.md`
before quoting a family's number; a WEAK family's ceiling and negatives are usually
fine and the failing check names the caveat.

### Cross-check against the authors' EvalKit (same controls, abstract twins)

The same 19 edits were applied to each item's abstract twin and scored with the
authors' evaluator (`crosscheck_summary.json`, 95 families: the O-18, O-19, O-23, O-34
and O-53 rules crash on every re-encoded control clip with an unpacking error, which
their own error path would turn into a score of 0).

| control | abstract EvalKit on abstract twins | natural EvalKit on natural twins |
|---|---|---|
| identity | 0.90 (31 families below 0.85) | 0.98 (6 below 0.85) |
| nuisances (JPEG, exposure, blur, noise, pace, hold) | 0.85–0.90 | 0.89–0.98 |
| partial 25 / 50 / 75 % | 0.49 / 0.68 / 0.79 | 0.34 / 0.66 / 0.83 |
| displaced ½ / 2 widths | 0.64 / 0.52 | 0.52 / 0.38 |
| wrong splice / wrong instance | 0.49 / 0.65 | 0.30 / 0.36 |
| reversed / frozen | 0.39 / 0.38 | 0.27 / 0.23 |

Two readings. First, the two instruments order the controls alike where the original
rule is itself discriminative: in the 34 families whose abstract rule drops its worst
gating negative (frozen, reversed, wrong splice, two-width displacement) by at least
0.3, the median Spearman agreement over the 19 control means is 0.76 (0.66 over all 95).
Second, the original rule is the weaker instrument on these edits: its median
gating-negative drop is 0.18 against 0.55 for the natural evaluator, and in 51 of 95
families at least one gating negative stays within 0.2 of its ceiling (4 of 95 for the
natural evaluator). Per control, the abstract rule registers a frozen, reversed or
wrong-splice clip (drop ≥ 0.3) in 63–78 % of families and a two-width displacement in
57 %; the natural evaluator in 97–99 % and 92 %. In 45 families the natural evaluator
separates the gating negatives where the abstract rule does not; the reverse holds in
two (G-13, O-5). So the natural verdicts above should be read against the authors'
instrument, not against an ideal: a natural family graded WEAK for a nuisance margin
usually separates wrong from right more sharply than the original rule does on the
abstract twin.
