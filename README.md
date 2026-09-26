# Video Reasoning Generalizes to Perception, Embodiment, and Real-World Simulation

🌐 [Project page](https://zane-zyqiu.github.io/xvreason) &middot;
🤗 [Models](https://huggingface.co/collections/Zane-QIU/xvreason-models-6a92baa324390954fedde999) &middot;
🤗 [Datasets](https://huggingface.co/collections/Zane-QIU/xvreason-datasets-6a92baa6e710781835aed649)

<p align="center"><img src="assets/teaser.png" width="100%" alt="XVReason overview"></p>

**XVReason** is a video corpus with a training split in four domains: abstract visual reasoning,
low-level perception, embodied manipulation, and world simulation. **XVReason-Bench** pairs each
domain with a matched evaluation, plus a visual-shift split that re-renders the reasoning
benchmarks while keeping each task and its answer.

A controlled 4x4 cross-domain study on two video backbones (Wan2.2-I2V-A14B and LTX-2.3) finds
that generalization is **asymmetric**. Abstract reasoning is the only fine-tuning domain that
improves all four domains on both backbones, with gains of +42.3% / +20.6% / +10.7% on
perception / embodied manipulation / simulation for Wan2.2, and the gain carries over to
visually shifted inputs. Every application domain regresses on at least one domain it was not
trained on. **ReasonGraft** blends a reasoning LoRA with an in-domain LoRA at 3:7 in weight space
and beats in-domain fine-tuning on all three application domains, with no extra training.

## Contents

- [What is released](#what-is-released)
- [Quick start](#quick-start)
- [Results](#results)
- [Training data](#training-data)
- [XVReason-Bench](#xvreason-bench)
- [Repository layout](#repository-layout)
- [License](#license) and [citation](#citation)

## What is released

| | What | Where |
|---|---|---|
| **Models** | Four domain LoRAs for each of Wan2.2-I2V-A14B and LTX-2.3 (8 adapters, 50K clips each) | [🤗 Models](https://huggingface.co/collections/Zane-QIU/xvreason-models-6a92baa324390954fedde999) |
| **ReasonGraft** | Weight-space merge of a reasoning and an in-domain LoRA | [`code/scripts/merge_loras.py`](code/scripts/merge_loras.py) |
| **Training data** | Per domain: redistributable video, or a manifest plus a fetch or rebuild script | [Training data](#training-data) |
| **XVReason-Bench** | The perception benchmark, item lists for every benchmark, and the scoring code | [`bench/`](bench/README.md) |
| **Visual-shift split** | 884 edited first frames (VIPER, Gen-ViRe, V-ReasonBench, VideoThinkBench) and 500 Blender re-renderings of VBVR-Bench | [🤗 XVReason-VisualShift](https://huggingface.co/datasets/Zane-QIU/XVReason-VisualShift), [`code/visual_shift/blender/`](code/visual_shift/blender/README.md) |
| **Task types** | Reasoning / instruction-following label of each VBVR task type | [`data/vbvr_task_types/`](data/vbvr_task_types/) |

The eight adapters, loaded by Hub repo id:

| Domain | Wan2.2-I2V-A14B | LTX-2.3 |
|---|---|---|
| Abstract reasoning (the paper's Reasoning FT) | [`Zane-QIU/XVReason-Wan2.2-Abstract`](https://huggingface.co/Zane-QIU/XVReason-Wan2.2-Abstract) | [`Zane-QIU/XVReason-LTX2.3-Abstract`](https://huggingface.co/Zane-QIU/XVReason-LTX2.3-Abstract) |
| Perception | [`Zane-QIU/XVReason-Wan2.2-Perception`](https://huggingface.co/Zane-QIU/XVReason-Wan2.2-Perception) | [`Zane-QIU/XVReason-LTX2.3-Perception`](https://huggingface.co/Zane-QIU/XVReason-LTX2.3-Perception) |
| Embodiment | [`Zane-QIU/XVReason-Wan2.2-Embodiment`](https://huggingface.co/Zane-QIU/XVReason-Wan2.2-Embodiment) | [`Zane-QIU/XVReason-LTX2.3-Embodiment`](https://huggingface.co/Zane-QIU/XVReason-LTX2.3-Embodiment) |
| Simulation | [`Zane-QIU/XVReason-Wan2.2-Simulation`](https://huggingface.co/Zane-QIU/XVReason-Wan2.2-Simulation) | [`Zane-QIU/XVReason-LTX2.3-Simulation`](https://huggingface.co/Zane-QIU/XVReason-LTX2.3-Simulation) |

## Quick start

Generation runs on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio); every number
in the paper was produced with the fork at `Video-Reason/VBVR-Wan2.2@14883ca`.

```bash
git clone https://github.com/Zane-ZYQiu/xvreason && cd xvreason
pip install git+https://github.com/Video-Reason/VBVR-Wan2.2@14883ca
pip install huggingface_hub pandas pyarrow opencv-python-headless
```

**Run a benchmark with an XVReason adapter.** For example, VIPER with the abstract-reasoning LoRA
on Wan2.2 (base models and adapters download on first use):

```bash
hf download Monosail/VIPER --repo-type dataset --local-dir data/VIPER
python bench/prepare.py viper --src data/VIPER                 # -> bench/manifests/viper.json (309 items)
python bench/generate.py --bench viper --backbone wan2.2 \
    --lora Zane-QIU/XVReason-Wan2.2-Abstract --tag wan22abstract --out outputs/viper
OPENAI_API_KEY=... bash bench/score/viper/eval.sh --viper_repo /path/to/VIPER \
    --videos outputs/viper --tag wan22abstract
```

Omit `--lora` for the base model. `--shard i --num_shards N` splits generation across GPUs, and
[`bench/README.md`](bench/README.md) covers every other benchmark.

**ReasonGraft.** Merge the abstract-reasoning LoRA into an in-domain LoRA at 3:7, once per Wan2.2
expert, then pass the merged folder to `--lora`:

```bash
hf download Zane-QIU/XVReason-Wan2.2-Abstract --local-dir ckpt/abstract
hf download Zane-QIU/XVReason-Wan2.2-Perception --local-dir ckpt/perception
for e in high_noise low_noise; do
  python code/scripts/merge_loras.py --method concat --scale1 0.3 --scale2 0.7 \
      --lora1 ckpt/abstract/$e.safetensors --lora2 ckpt/perception/$e.safetensors \
      --out ckpt/reasongraft-perception/$e.safetensors
done
python bench/generate.py ... --lora ckpt/reasongraft-perception
```

For LTX-2.3, merge the single `adapter.safetensors` the same way.

## Results

<details open>
<summary><b>Training clips</b>, one per domain (more on the <a href="https://zane-zyqiu.github.io/xvreason">project page</a>)</summary>

| Abstract reasoning | Perception | Embodied manipulation | World simulation |
|:---:|:---:|:---:|:---:|
| <img src="assets/samples/abstract.gif" width="220"> | <img src="assets/samples/perception.gif" width="220"> | <img src="assets/samples/embodied.gif" width="220"> | <img src="assets/samples/simulation.gif" width="220"> |
| Move the agent from the purple start square to the yellow end square along the shortest path. | Edges sharpen into black outlines while textures and colors fade; final frame binary black and white. | A robotic arm picks a metal cylinder from a conveyor belt, rotates it, and places it in a slot. | Camera pan left. Aerial view of luxury homes on a lush island. |

</details>

**Asymmetric generalization.** Only abstract-reasoning training improves all four domains on
both backbones, with the largest mean off-diagonal gain: +24.6% on Wan2.2 and +17.0% on LTX-2.3.
Each application domain lowers at least one other domain; perception training, for example,
lowers embodied manipulation and simulation on both backbones, by up to -37.2% on LTX-2.3.

**Visual domain shifts.** The visual-shift split changes how a task looks while keeping the task and
its answer. For the four image-only benchmarks, Nano Banana 2 edits the first frame and a VLM checks
that the answer-bearing content survives; for VBVR-Bench, the procedural generators drive Blender
scenes ([`code/visual_shift/blender/`](code/visual_shift/blender/README.md)).

<details open>
<summary>Edited first frames (left: original, right: edited)</summary>

| | | |
|:---:|:---:|:---:|
| **Maze (VIPER)** | **Raven matrix (Gen-ViRe)** | **Shape reflection (VideoThinkBench)** |
| <img src="assets/shift/edit_1_original.jpg" width="130"> <img src="assets/shift/edit_1_edited.jpg" width="130"> | <img src="assets/shift/edit_2_original.jpg" width="130"> <img src="assets/shift/edit_2_edited.jpg" width="130"> | <img src="assets/shift/edit_3_original.jpg" width="130"> <img src="assets/shift/edit_3_edited.jpg" width="130"> |
| **Shape fitting (V-ReasonBench)** | **Chess (VIPER)** | **Object moving (VIPER)** |
| <img src="assets/shift/edit_4_original.jpg" width="130"> <img src="assets/shift/edit_4_edited.jpg" width="130"> | <img src="assets/shift/edit_5_original.jpg" width="130"> <img src="assets/shift/edit_5_edited.jpg" width="130"> | <img src="assets/shift/edit_6_original.jpg" width="130"> <img src="assets/shift/edit_6_edited.jpg" width="130"> |

</details>

<details open>
<summary>VBVR-Bench re-rendered in Blender (left: original solution video, right: Blender re-rendering)</summary>

| | | |
|:---:|:---:|:---:|
| **Clock** | **Maze** | **Cube assembly** |
| <img src="assets/shift/blender_1_original.gif" width="130"> <img src="assets/shift/blender_1_rerendered.gif" width="130"> | <img src="assets/shift/blender_2_original.gif" width="130"> <img src="assets/shift/blender_2_rerendered.gif" width="130"> | <img src="assets/shift/blender_3_original.gif" width="130"> <img src="assets/shift/blender_3_rerendered.gif" width="130"> |
| **Block stacking** | **Sorting** | **Ball bouncing** |
| <img src="assets/shift/blender_4_original.gif" width="130"> <img src="assets/shift/blender_4_rerendered.gif" width="130"> | <img src="assets/shift/blender_5_original.gif" width="130"> <img src="assets/shift/blender_5_rerendered.gif" width="130"> | <img src="assets/shift/blender_6_original.gif" width="130"> <img src="assets/shift/blender_6_rerendered.gif" width="130"> |

</details>

**Visual domain generalization.** On the visual-shift split, the abstract-reasoning adapter
raises the weighted reasoning score from 20.9 to 26.7 on Wan2.2 and from 19.7 to 24.3 on LTX-2.3.

**What governs it.** Full fine-tuning helps in domain but loses the cross-domain gain; transfer
peaks at 50K clips; the high-noise expert alone recovers 92.4% of the reasoning gain; and both
the reasoning and the instruction-following task types transfer, instruction following more.

**ReasonGraft** on Wan2.2 (reasoning : in-domain; simulation uses the Simulation-Calibrated score):

| | Perception | Embodied | Simulation |
|---|:---:|:---:|:---:|
| Reasoning FT | 46.2 | 49.1 | 68.6 |
| In-domain FT | 78.7 | 48.8 | 69.4 |
| **ReasonGraft (3:7)** | **78.9** | **52.3** | **69.7** |
| LoRA-LEGO | 78.4 | 52.7 | 70.1 |
| RobustMerge | 78.5 | 51.3 | 70.4 |
| Mixed-data FT (3:7) | 78.3 | 40.9 | 69.5 |

**Before and after reasoning fine-tuning** (Wan2.2-I2V-A14B, LoRA on 50K abstract-reasoning clips
only; no perception, robot, or simulation data):

| | Base | Reasoning FT |
|:--|:---:|:---:|
| **Perception, edge detection.** The base model treats "edge map" as a style effect and pastes the full-color photo onto a black canvas; the reasoning-tuned model traces the tableware into contours. | <img src="assets/cases/perception_edge_base.gif" width="300"> | <img src="assets/cases/perception_edge_reason.gif" width="300"> |
| **Embodied, "press the button to turn the lamp off."** The base gripper reaches the lamp and retreats with the lamp still lit; after reasoning fine-tuning the press lands and the light goes off. | <img src="assets/cases/embodied_lamp_base.gif" width="300"> | <img src="assets/cases/embodied_lamp_reason.gif" width="300"> |
| **Simulation, "modern kitchen", camera move left.** The base camera pushes in and cuts to a different room; the reasoning-tuned model trucks left inside the same kitchen. | <img src="assets/cases/simulation_kitchen_base.gif" width="300"> | <img src="assets/cases/simulation_kitchen_reason.gif" width="300"> |

## Training data

Each adapter was trained on 50K clips of its domain. Where a source's terms do not allow us to
redistribute the video, the repo ships the selection and a script that fetches exactly those files
from the upstream release, checking each against its md5.

| Domain | Source | How to get it |
|---|---|---|
| Abstract reasoning | [VBVR](https://huggingface.co/datasets/Video-Reason/VBVR-Dataset) | public upstream; task-type labels in `data/vbvr_task_types/` |
| Perception | COCO 2017 | rebuilt from your COCO download, see below; [🤗 XVReason-Perception](https://huggingface.co/datasets/Zane-QIU/XVReason-Perception) has the parameters and the edge ground truth |
| Embodied manipulation | DROID, RoboTwin 2.0 | [🤗 XVReason-Embodiment](https://huggingface.co/datasets/Zane-QIU/XVReason-Embodiment) |
| | RoVid-X (100,000 clips) | `python code/data/fetch_rovidx.py --out ./rovidx` |
| Simulation | SpatialVID-HQ; RealEstate10K and DL3DV-10K via RealCam-Vid | captions in [🤗 XVReason-Simulation](https://huggingface.co/datasets/Zane-QIU/XVReason-Simulation); video via `python code/data/fetch_simulation.py --out ./simulation` |

**RoVid-X.** `fetch_rovidx.py` streams the 256 upstream shards of `DAGroup-PKU/RoVid-X` and keeps
the 100,000 selected clips as `video/<id>.mp4`, plus `prompts.jsonl` with our captions. The
selection touches every shard, so the whole 3.3 TB is read once and only the kept clips are
written. A dropped connection resumes at the next tar member; `--shard_dir` reads a local copy.

**Simulation.** `fetch_simulation.py` reproduces the `video_path` tree of `prompts.jsonl` from
`SpatialVID/SpatialVID-HQ` (gated: accept its terms and export `HF_TOKEN`) and `MuteApo/RealCam-Vid`,
whose zips are read with HTTP range requests so only the selected members are downloaded. DL3DV-10K
also needs its signed Term of Use. DL3DV is the only source below 16 fps; interpolate it afterwards
with `code/data/rife_interpolate_dl3dv.py --root ./simulation` (RIFE v4.26).

**Perception.** The pipeline records concrete parameters per sample, not just a seed, so a rebuild
from your own COCO 2017 download is exact for five of the six tasks
(`code/perception/<task>/01_prepare_data.py`, then `02_generate_gt_video.py`):

| Task | Recorded per sample (`data/samples/`) | Exact |
|---|---|---|
| denoise | `noise_sigma` | yes |
| lowlight | `gamma`, `noise_sigma` | yes |
| sr | deterministic downsample | yes |
| seg | `category_id`, `gt_ann_ids` | yes |
| keypoint | `keypoints_flat`, dot coordinates and colors | yes |
| edge | DexiNed forward pass | ground-truth maps shipped instead |

**Task types.** `data/vbvr_task_types/vbvr_train_task_classes.csv` labels the 100 VBVR training
task types as reasoning (47) or instruction following (53): a type is instruction following if its
prompt fully specifies the answer the video must produce. `vbvr_bench_task_classes.csv` labels the
100 VBVR-Bench task types (44 reasoning, 56 instruction following; 31 / 19 In-Domain and 13 / 37
Out-of-Domain).

## XVReason-Bench

| Domain | Benchmark | Items | Score |
|---|---|---:|---|
| Abstract reasoning | VBVR-Bench, VIPER, Gen-ViRe, V-ReasonBench, VideoThinkBench | 500 / 309 / 72 / 328 / 500 | 0.5 VBVR-Bench + 0.125 each other |
| Perception | six COCO tasks rendered as video (ours) | 300 | six-task mean |
| Embodied manipulation | RBench, five task categories | 250 | GPT rubric, rescaled to 0-100 |
| Simulation | WorldScore, static x photorealistic | 1,000 | Simulation-Calibrated |
| Visual shift | edited first frames; VBVR-Bench re-rendered in Blender | 884 / 500 | same as the original benchmark |

[`bench/README.md`](bench/README.md) runs each benchmark in three steps (prepare from the official
download, generate with the paper's settings, score with the official evaluator) on the exact item
lists in `bench/ids/`. The perception benchmark ships as ids and prompts in
`data/benchmark300_inputs/` and rebuilds from COCO like the training data.

## Repository layout

```
bench/                    benchmark reproduction: item lists, prepare / generate / score (bench/README.md)
code/data/                fetch_rovidx.py, fetch_simulation.py, rife_interpolate_dl3dv.py
code/perception/<task>/   01_prepare_data.py, 02_generate_gt_video.py, 03_evaluate.py
code/scripts/             merge_loras.py (ReasonGraft), run_eval.py and build_eval_jsonl.py (perception
                          scoring), build_manifests.py
code/visual_shift/blender Blender re-rendering of VBVR-Bench (its README)
data/manifests/           per-clip provenance and license, one CSV per subset (gzipped)
data/checksums/           md5 of every clip the fetch scripts retrieve
data/prompts/             captions for the RoVid-X selection
data/samples/             per-sample degradation parameters, one JSONL per perception task
data/benchmark300_inputs/ the 300-sample perception benchmark, as ids and prompts
data/vbvr_task_types/     reasoning / instruction-following labels of the VBVR task types
```

## License

Code is released under Apache-2.0. The adapters are for research use: their training data includes
NonCommercial-licensed material (COCO images, SpatialVID-HQ clips), and we do not grant commercial
rights over what that data contributed. The Wan2.2 adapters follow the base model's Apache-2.0
license; the LTX-2.3 adapters are Derivative Works under the LTX-2 Community License, which each
model card carries forward. The manifests describe third-party data under the licenses they list.

## Citation

```bibtex
@article{qiu2026xvreason,
  title   = {Video Reasoning Generalizes to Perception, Embodiment, and Real-World Simulation},
  author  = {Qiu, Zongyang and Li, Yijiang and Chen, Xingbei and Yu, Qian and Liu, Tian and Vasconcelos, Nuno},
  journal = {arXiv preprint},
  year    = {2026}
}
```
