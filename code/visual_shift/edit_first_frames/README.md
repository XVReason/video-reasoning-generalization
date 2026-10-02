# Edited first frames

This pipeline produces the edited first frames of the visual-shift split (paper Section 2.2 and
Appendix F) for VIPER (309 items), Gen-ViRe (72), V-ReasonBench (193, six VLM-scored tasks) and
VideoThinkBench (310, eyeballing and visual puzzles). The released images are in
[`Zane-QIU/XVReason-VisualShift`](https://huggingface.co/datasets/Zane-QIU/XVReason-VisualShift)
(`edited_first_frames/`).

| Stage | Script | |
|---|---|---|
| 1 | `make_prompts.py` | a VLM writes an image-specific edit instruction (few-shot: `samples.py`, `regimes.py`) |
| 2 | `apply_edits.py` | Nano Banana 2 applies it |
| 3 | `verify.py` | a VLM checks that the answer-bearing content survives and re-edits on failure; geometric-construction items also need an aligned ink-mask IoU of at least 0.30 (`qc_geometry.py`) |
| 4 | `rescue.py` | retries the remaining failures with other editors and phrasings |
| 5 | `export.py` | writes `index.csv` and the images in the Hub layout; items that never pass keep the original image |

The released images are the output of stages 6-8 below, applied to the output of stages 1-5.

`items.py` reads the items from `bench/manifests/<bench>.json` and keeps those in
`bench/ids/visual_shift/<bench>.txt`. VIPER and Gen-ViRe use a free regime, in which the scene may be
re-imagined as long as the task is unchanged; V-ReasonBench and VideoThinkBench use per-task regimes
(`regimes.py`) that preserve printed pages, scenes, geometric constructions or color puzzles.

## Re-imagining (stages 6-8, current release)

Stages 1-5 tended to restyle the abstract render -- new colours, a new material, a photo of the same
diagram -- rather than move it into a real-world scene. The released images therefore went through a
second pass:

| Stage | Script | |
|---|---|---|
| 6 | `audit.py` | a VLM compares each original with its edit and grades the domain shift (1-5) and whether the logic survived; it also decides whether the item should be edited at all |
| 7 | `reimagine.py` | for every editable item below 4/5: a VLM brainstorms real-world scenes and writes the edit, Nano Banana applies it, a verifier accepts it only at domain shift >= 4/5 with the logic intact (up to three attempts; position-critical items are also checked on an overlay, and candidate letters must stay legible) |
| 8 | `assemble.py` | writes the release: the re-imagined edit, the previous edit where the audit already rated it a real-world scene, or the benchmark's original first frame (`source = original`) for digits/text-only images, photographs and failed re-edits |

```bash
export GEMINI_API_KEYS=key1,key2
bash code/visual_shift/edit_first_frames/run_reimagine.sh viper \
    data/XVReason-VisualShift-local/edited_first_frames/viper    # -> data/XVReason-VisualShift-new/...
```

## Running

```bash
python bench/prepare.py viper --src data/VIPER             # -> bench/manifests/viper.json
export GEMINI_API_KEYS=key1,key2                           # Gemini models (Google AI Studio)
export VISUAL_SHIFT_BASE_URL=... OPENAI_API_KEY=...        # other models, any OpenAI-compatible endpoint
bash code/visual_shift/edit_first_frames/run.sh viper      # -> data/XVReason-VisualShift-local/edited_first_frames/viper
python bench/prepare.py viper --src data/VIPER --visual_shift data/XVReason-VisualShift-local/edited_first_frames/viper
```

The regime few-shot images come from the benchmark downloads: set `VREASONBENCH_DIR` and
`VIDEOTHINKBENCH_DIR` to the `--src` folders you passed to `prepare.py`. Every stage resumes from
its own output, so a run can be restarted at any point.
