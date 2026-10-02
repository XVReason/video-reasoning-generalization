# Benchmarks: reproducing the paper's numbers

Every benchmark is run the same way, in three steps:

1. **prepare**: the benchmark's official download becomes a manifest restricted to an ID list;
2. **generate**: videos are generated with the paper's settings for that benchmark and backbone;
3. **score**: the benchmark's own evaluator scores them, plus a short summary script.

The ID lists in [`ids/`](ids/) are the exact item sets the paper was measured on. Pass your own
list (a subset of one of them) to `--ids` to run fewer items; the scorers only look at what
was generated.

| benchmark | items in the paper | ID list | official source | what we report |
|---|---:|---|---|---|
| VBVR-Bench | 500 (all) | `ids/vbvr_bench.csv` | [Video-Reason/VBVR-Bench-Data](https://huggingface.co/datasets/Video-Reason/VBVR-Bench-Data) | mean score: overall, In-Domain / Out-of-Domain, reasoning / instruction-following |
| VIPER | 309 (all) | `ids/viper.txt` | [Monosail/VIPER](https://huggingface.co/datasets/Monosail/VIPER) | POC@1, per domain |
| VideoThinkBench | 500 (vision-centric minitest) | `ids/videothinkbench.txt` | [OpenMOSS-Team/VideoThinkBench](https://huggingface.co/datasets/OpenMOSS-Team/VideoThinkBench) | accuracy, Last-Frame and Major-Frame |
| Gen-ViRe | 72 x 5 samples (all) | `ids/genvire.txt` | [ciciciciliu/Gen-Vire_ds](https://huggingface.co/datasets/ciciciciliu/Gen-Vire_ds) | six dimensions and their average |
| V-ReasonBench | 328 (all) | `ids/vreasonbench.txt` | [yangluo7/V-ReasonBench](https://github.com/yangluo7/V-ReasonBench) | pass@1, four dimensions and their average |
| RBench | 250 of 650 (the five task categories) | `ids/rbench.txt` | [DAGroup-PKU/RBench](https://huggingface.co/datasets/DAGroup-PKU/RBench) | mean GPT score, rescaled to 0-100 |
| WorldScore | 1,000 (static x photorealistic) | `ids/worldscore.txt` | [Howieeeee/WorldScore](https://huggingface.co/datasets/Howieeeee/WorldScore) | seven aspects and the Simulation-Calibrated score |
| Perception | 300 | `../data/benchmark300_inputs/` | COCO 2017, rebuilt | see `../code/perception/` |

The VBVR-Bench task-type labels (`class`, reasoning vs instruction-following) come from
`../data/vbvr_task_types/vbvr_bench_task_classes.csv`; `split` is VBVR-Bench's In-Domain /
Out-of-Domain.

## Setup

Generation runs on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio); every
number in the paper was produced with the fork at `Video-Reason/VBVR-Wan2.2@14883ca`:

```bash
pip install git+https://github.com/Video-Reason/VBVR-Wan2.2@14883ca
pip install huggingface_hub pandas pyarrow opencv-python-headless
```

Base models download on first use: Wan2.2-I2V-A14B from Hugging Face, and LTX-2.3 from
ModelScope, where DiffSynth-Studio publishes its repackaged weights. To use copies you already
have, pass `--wan_dir`, `--ltx_dir` or `--gemma_dir`. The XVReason adapters are loaded straight
from the Hub by repo id:

| | Wan2.2-I2V-A14B | LTX-2.3 |
|---|---|---|
| Abstract reasoning | `Zane-QIU/XVReason-Wan2.2-Abstract` | `Zane-QIU/XVReason-LTX2.3-Abstract` |
| Perception | `Zane-QIU/XVReason-Wan2.2-Perception` | `Zane-QIU/XVReason-LTX2.3-Perception` |
| Embodiment | `Zane-QIU/XVReason-Wan2.2-Embodiment` | `Zane-QIU/XVReason-LTX2.3-Embodiment` |
| Simulation | `Zane-QIU/XVReason-Wan2.2-Simulation` | `Zane-QIU/XVReason-LTX2.3-Simulation` |

## Example: VIPER, Abstract-reasoning LoRA on Wan2.2

```bash
hf download Monosail/VIPER --repo-type dataset --local-dir data/VIPER
python bench/prepare.py viper --src data/VIPER                       # -> bench/manifests/viper.json (309 items)

for i in $(seq 0 7); do                                             # 8 GPUs, one shard each
  CUDA_VISIBLE_DEVICES=$i python bench/generate.py --bench viper --backbone wan2.2 \
      --lora Zane-QIU/XVReason-Wan2.2-Abstract --tag wan22abstract --out outputs/viper \
      --shard $i --num_shards 8 &
done; wait

OPENAI_API_KEY=... bash bench/score/viper/eval.sh --viper_repo /path/to/VIPER \
    --videos outputs/viper --tag wan22abstract
```

To run only a few items, put their IDs in a file and add `--ids my_ids.txt` to `prepare.py`.
For a quick look, `generate.py --limit N` stops after N videos. Omit `--lora` for the base
model; `--lora_experts high|low` loads the Wan2.2 adapter into one expert only, as in the
denoising-stage analysis. To evaluate ReasonGraft, pass a merged adapter folder to `--lora`
(see the top-level README).

## Generation settings

`generate.py` holds them in one table (`PRESETS`), so they are easy to audit:

| | Wan2.2-I2V-A14B | LTX-2.3 |
|---|---|---|
| shared | 81 frames @ 16 fps, 40 steps, CFG 3.5, sigma shift 3.0, expert switch at 0.9 | 121 frames @ 24 fps, 40 steps, CFG 3.0 |
| VBVR-Bench (+ visual shift) | 832 x 480 | 1536 x 1024, 97 frames |
| VIPER | aspect-preserving, <= 921,600 px | same |
| VideoThinkBench, V-ReasonBench | aspect-preserving, <= 262,144 px | same |
| Gen-ViRe | aspect-preserving, <= 262,144 px, 5 samples per item | same |
| RBench | 832 x 480, Lanczos resize, pipeline-default CFG and shift | 832 x 480, Lanczos, pipeline-default CFG, untiled VAE |

The seed is 42 for sample 0 and 42 + 1000·s for sample s. WorldScore uses its own settings (below).

## Scoring, per benchmark

The judges we used are named below; a different judge model gives different numbers. The
patches only change how the judge is reached (endpoint, message format), never a rubric or a
prompt.

**VBVR-Bench**: [VBVR-EvalKit](https://github.com/Video-Reason/VBVR-EvalKit) @ `4ce1ac4`, with
`score/vbvr_bench/vbvr_evalkit_no_padding_crop.patch` applied (without it, the padding-crop
heuristic mistakes the canvas margins of many tasks for letterboxing and crops real content).
Rule-based, no API.
```bash
python bench/score/vbvr_bench/score.py --evalkit /path/to/VBVR-EvalKit --gt data/VBVR-Bench-Data \
    --videos outputs/vbvr_bench --name wan22abstract
```

**VIPER**: the official judge ([RUCAIBox/VIPER](https://github.com/RUCAIBox/VIPER) @ `56f77dd`)
with `gpt-5`, through any OpenAI-compatible endpoint (`OPENAI_BASE_URL`, `OPENAI_API_KEY`).
`score/viper/eval.sh` builds the per-task files the judge reads, runs it, and prints POC / OC per
domain (`summarize.py`).

**VideoThinkBench**: the official rule-based evaluators of
[Thinking-with-Video](https://github.com/tongjingqi/Thinking-with-Video) @ `a89c06a`:
```bash
python bench/score/videothinkbench/eval_all.py --videos_dir outputs/videothinkbench \
    --data_root data/VideoThinkBench/minitest --repo_root /path/to/Thinking-with-Video \
    --variant wan22abstract --results_dir results/videothinkbench [--ids my_ids.txt]
```

**Gen-ViRe**: the official four-step pipeline ([L-CodingSpace/GVR](https://github.com/L-CodingSpace/GVR)
@ `dd532d1`, unmodified). Generate into `<GVR>/0_generated_videos`, then
`GOOGLE_API_KEY=... bash bench/score/genvire/run.sh /path/to/GVR wan22abstract`. The judge is
gemini-2.5-pro. Our numbers were judged through `score/genvire/shim/`, which sends each video as 16
uniformly sampled frames to an OpenAI-compatible endpoint rather than uploading it natively. That
is the one protocol difference from the official pipeline. `run.sh` uses the shim; set
`NO_SHIM=1` to call Google's SDK directly.

**V-ReasonBench**: the official evaluator ([yangluo7/V-ReasonBench](https://github.com/yangluo7/V-ReasonBench)
@ `08b37b3`) with `score/vreasonbench/openai_compatible_endpoint.patch`. The patch translates
Gemini-native messages for an OpenAI-compatible endpoint, which is how gemini-2.5-pro judged the
three VLM-scored tasks; the other ten are rule-based.
`bash bench/score/vreasonbench/run.sh /path/to/V-ReasonBench outputs/vreasonbench wan22abstract`
prints pass@1 per task and per dimension. Keep the tag free of `_`, because the evaluator parses
it from file names.

**RBench**: the official GPT judge of [DAGroup-PKU/ReVidgen](https://github.com/DAGroup-PKU/ReVidgen),
after `python bench/score/rbench/apply_judge_settings.py /path/to/ReVidgen`. That script makes the
client honour `OPENAI_BASE_URL` and sets the judge to `gpt-5` with `reasoning_effort="low"`,
the setting behind every RBench number in the paper. Then run
`OPENAI_API_KEY=... bash bench/score/rbench/run.sh /path/to/ReVidgen outputs/rbench wan22abstract`.
The 1-5 rubric mean m is reported as 100·(m-1)/4.

## WorldScore (simulation)

WorldScore drives its own generation loop, so its models are installed into a WorldScore
checkout ([haoyi-duan/WorldScore](https://github.com/haoyi-duan/WorldScore) @ `344983c`):

```bash
python bench/worldscore/install.py /path/to/WorldScore --wan_dir ckpt/Wan2.2-I2V-A14B \
    --ltx_dir ckpt/LTX-2.3 --gemma_dir ckpt/gemma-3-12b-it-qat-q4_0-unquantized --lora_dir ckpt/xvreason
cd /path/to/WorldScore
for s in $DATA_PATH/WorldScore-Dataset/static/shards_xvreason/*.json; do
  python world_generators/generate_shard.py --model_name xvr_wan22_abstract --movement static \
      --shard_json shards_xvreason/$(basename $s)
  python worldscore/eval_instances.py --model_name xvr_wan22_abstract --movement static \
      --shard_json shards_xvreason/$(basename $s)
done
MODEL_PATH=$MODEL_PATH python bench/worldscore/scoring/raw_scores.py --models xvr_wan22_abstract --json raw.json
python bench/worldscore/scoring/calibrated_score.py raw.json
```

`install.py` registers ten models: `xvr_{wan22,ltx23}_{base,abstract,perception,embodiment,simulation}`.
Wan2.2 runs at 832 x 480, 81 frames, 40 steps, CFG 3.5, sigma shift 5.0. LTX-2.3 runs at
768 x 512, 121 frames, 30 steps, CFG 3.0. Shards are resumable, and an instance that already has
its `evaluation.json` is skipped.

`raw_scores.py` gives WorldScore's seven static aspects. `calibrated_score.py` computes the
Simulation-Calibrated score used in the paper, in three parts:

- The camera-control score c is mapped through a logistic centered on the backbone's own base
  model: A_cam = 100 / (1 + exp(-(c - T)/2.5)), with T = 32.45 for Wan2.2 and 24.58 for LTX-2.3.
- Ability = mean(A_cam, object control, content alignment, subjective quality), and
  Consistency = mean of the three consistency aspects.
- Simulation-Calibrated = 0.7·Ability + 0.3·Consistency.

## Visual shift

The visual-shift inputs are in
[Zane-QIU/XVReason-VisualShift](https://huggingface.co/datasets/Zane-QIU/XVReason-VisualShift):

- **VBVR-Bench, Blender re-rendering**: VBVR-Bench's 500 items re-rendered as 3D scenes in Blender
  (renderer: `code/visual_shift/blender/`). It is scored as its own benchmark:
  ```bash
  python bench/prepare.py vbvr_bench_visual_shift --src data/XVReason-VisualShift/vbvr_bench_visual_shift
  python bench/generate.py --bench vbvr_bench_visual_shift --backbone wan2.2 --tag wan22abstract \
      --lora Zane-QIU/XVReason-Wan2.2-Abstract --out outputs/vbvr_bench_visual_shift
  python bench/score/vbvr_bench_visual_shift/run.py --model_path outputs/vbvr_bench_visual_shift \
      --model_name wan22abstract --gt_base data/XVReason-VisualShift/vbvr_bench_visual_shift \
      --abstract_root data/VBVR-Bench-Data --output_dir results/vbvr_bench_visual_shift
  ```
  VBVR-EvalKit locates task elements by hard-coded color, so it cannot read these scenes. The
  visual-shift EvalKit (`score/vbvr_bench_visual_shift/visual_shift_evalkit/`) keeps EvalKit's per-family
  criteria and weights but uses detectors that work on rendered scenes. Its design and its
  19-control validation battery (current version: 79 of 100 families VALIDATED, 21 WEAK,
  0 BROKEN) are documented in `VISUAL_SHIFT_EVALKIT.md` and `validation/`.
  `visual_shift_evalkit_battery.py` and `visual_shift_evalkit_crosscheck.py` re-run that validation;
  `python -m pytest bench/score/vbvr_bench_visual_shift/tests` runs the unit tests.
- **Edited first frames** for VIPER, Gen-ViRe, V-ReasonBench and VideoThinkBench: the same items
  and prompts with the first frame re-imagined as a real-world scene (a ball sketch becomes chutes and
  bins in a factory, tic-tac-toe becomes cinnamon sticks and cookies on a floured board). Where an edit
  is not meaningful -- images made only of digits or text, images that are already photographs, edits
  that failed verification -- the benchmark's own first frame is used unchanged; `index.csv` marks
  these `source = original`. Add `--visual_shift` to `prepare.py`; the default
  ID list then becomes `ids/visual_shift/<bench>.txt`, and the manifest is written as
  `<bench>_visual_shift.json`:
  ```bash
  python bench/prepare.py viper --src data/VIPER \
      --visual_shift data/XVReason-VisualShift/edited_first_frames/viper
  python bench/generate.py --bench viper --manifest bench/manifests/viper_visual_shift.json ...
  bash bench/score/viper/eval.sh ... --manifest_dir bench/manifests/viper_visual_shift
  ```
  VideoThinkBench's rule-based evaluators look for red marks and pixel matches, which a
  photographic frame defeats, so its visual-shift videos are scored by the benchmark's own
  answer-checking VLM prompt instead: `score/videothinkbench/eval_vlm_visual_shift.py`
  (gemini-3.8-flash). Scores from the two protocols are not comparable with each other.
