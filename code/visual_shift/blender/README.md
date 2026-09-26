# Blender re-rendering of VBVR-Bench

These scene builders produce the visual-shift version of VBVR-Bench (paper Section 2.2). For each
task family, the procedural generator's task state and its valid solution are mapped to real
objects, environments, motion, markers and cameras in Blender. The rendered clip keeps the task
and its answer, and its first frame is the model input. The 500 rendered clips are in
[`Zane-QIU/XVReason-VisualShift`](https://huggingface.co/datasets/Zane-QIU/XVReason-VisualShift)
(`vbvr_bench_visual_shift/`), and they are scored by `bench/score/vbvr_bench_visual_shift/`.

## Layout

| Path | Purpose |
| --- | --- |
| `scripts/scenes/render_any.py` | Render one sample of a configured family; routes the family to its scene module. |
| `scripts/scenes/render_handbuilt.py`, `run_handbuilt.py` | The hand-built scenes and their driver. |
| `scripts/scenes/scene_*.py` | Scene modules: objects, environments, motion, markers and cameras per family. |
| `scripts/scenes/stage.py`, `kits.py` | Shared stage, lighting and object kits. |
| `scripts/scenes/recover_*.py` | Recover object outlines and anchor positions from the source clip, so the scene matches the task state exactly. |
| `scripts/scenes/make_cards.py`, `configs/scenes/cards.json` | Per-family scene, object kit, camera and sample selection. |
| `scripts/scenes/make_families.py` | Writes `configs/scenes/families.json`, the family list with each family's VBVR-Bench source clip. |
| `scripts/scenes/g168_fix/` | The corrected G-168 scene (candidate markers and answer circle). |
| `scripts/design_previews/` | Shared geometry and materials. |
| `scripts/selected_renders/` | Recovered cable tracks. |

## Requirements

Blender **4.3.2** with Cycles, FFmpeg, and Python 3.12+ with `requirements.txt` for the host-side
recovery scripts. HDRIs and PBR textures come from Poly Haven and ambientCG (CC0); extract the
shared asset archive into `assets/`.

## Rendering one clip

```sh
python scripts/scenes/make_families.py --vbvr_bench data/VBVR-Bench-Data
blender -b -t 1 --python-exit-code 1 --python scripts/scenes/render_any.py -- \
  --design G-189-S1 --family G-189 --sample 00002 \
  --cards configs/scenes/cards.json --inputs work/selected-renders/input --assets assets \
  --out work/scenes/G-189/00002 --size 1024 --samples 96 --device gpu
```

`--device cpu` is supported, and `--probe` renders three diagnostic frames. For
`render_handbuilt.py`, omit `--design` and `--cards`. Encode the numbered frames with H.264,
`yuv420p` and `+faststart` at the clip's native frame rate; clips keep the frame count and frame
rate of their VBVR-Bench original.

Each rendered clip records the SHA-256 of the source bundle it was rendered from in
`meta/<family>.jsonl` on the Hub. GPU, driver and encoder differences can change the output bytes,
so the recorded hashes identify the released videos rather than promise bit-identical re-renders.
