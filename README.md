# Video Reasoning Generalizes to Perception, Embodiment, and Real-World Simulation

🌐 [Project page](https://zane-zyqiu.github.io/xvreason) &middot;
🤗 [Datasets](https://huggingface.co/collections/Zane-QIU/xvreason-datasets) &middot;
🤗 [Models](https://huggingface.co/collections/Zane-QIU/xvreason-models)

<p align="center"><img src="assets/teaser.png" width="100%" alt="XVReason overview"></p>

XVReason pairs a training split with a matched benchmark in four domains: abstract visual reasoning, low-level perception, robotic manipulation, and world simulation. A controlled 4x4 cross-domain study on two video backbones shows that fine-tuning on abstract reasoning data improves every other domain, whereas fine-tuning on any application domain regresses on at least one domain it was not trained on. ReasonGraft, a 3:7 weight-space blend of a reasoning LoRA and an in-domain LoRA, beats in-domain fine-tuning on every application domain at no extra training or inference cost.

## 🎬 Training data

One clip from each of the four domains. More samples on the [project page](https://zane-zyqiu.github.io/xvreason).

| Abstract reasoning | Perception | Embodied manipulation | World simulation |
|:---:|:---:|:---:|:---:|
| <img src="assets/samples/abstract.gif" width="220"> | <img src="assets/samples/perception.gif" width="220"> | <img src="assets/samples/embodied.gif" width="220"> | <img src="assets/samples/simulation.gif" width="220"> |
| Move the agent from the purple start square to the yellow end square along the shortest path. | Edges sharpen into black outlines while textures and colors fade; final frame binary black and white. | A robotic arm picks a metal cylinder from a conveyor belt, rotates it, and places it in a slot. | Camera pan left. Aerial view of luxury homes on a lush island. |

## ✨ Before and After Reasoning Fine-Tuning

Base model vs. the same backbone (Wan2.2-I2V-A14B) after LoRA fine-tuning on 50K abstract-reasoning clips only. No perception, robot, or simulation data was used.

| | Base | Reasoning FT |
|:--|:---:|:---:|
| **Perception, edge detection.** The base model treats "edge map" as a style effect and pastes the full-color photo onto a black canvas; the reasoning-tuned model traces the tableware into contours. | <img src="assets/cases/perception_edge_base.gif" width="300"> | <img src="assets/cases/perception_edge_reason.gif" width="300"> |
| **Embodied, "press the button to turn the lamp off."** The base gripper reaches the lamp and retreats with the lamp still lit; after reasoning fine-tuning the press lands and the light goes off. | <img src="assets/cases/embodied_lamp_base.gif" width="300"> | <img src="assets/cases/embodied_lamp_reason.gif" width="300"> |
| **Simulation, "modern kitchen", camera move left.** The base camera pushes in and cuts to a different room; the reasoning-tuned model trucks left inside the same kitchen. | <img src="assets/cases/simulation_kitchen_base.gif" width="300"> | <img src="assets/cases/simulation_kitchen_reason.gif" width="300"> |

## 📖 BibTeX

```bibtex
@article{qiu2026xvreason,
  title   = {Video Reasoning Generalizes to Perception, Embodiment, and Real-World Simulation},
  author  = {Qiu, Zongyang and Li, Yijiang and Chen, Xingbei and Yu, Qian and Liu, Tian and Vasconcelos, Nuno},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## 🛠️ Release tooling and manifests

Everything needed to reconstruct the XVReason training corpus and the perception benchmark
from their upstream sources. Owing to copyright and distribution agreements, the corpus is
released as manifests that point to the upstream sources rather than as video.

## Layout

```
bench/                    benchmark reproduction: ID lists, prepare / generate / score (bench/README.md)
code/data/                fetch_rovidx.py, fetch_simulation.py, rife_interpolate_dl3dv.py
code/perception/<task>/   01_prepare_data.py, 02_generate_gt_video.py, 03_evaluate.py
code/scripts/             build_manifests.py, build_eval_jsonl.py, run_eval.py, merge_loras.py
data/manifests/           per-clip provenance and license, one CSV per subset (gzipped)
data/checksums/           md5 of every clip the fetch scripts retrieve
data/prompts/             captions for the RoVid-X selection
data/samples/             per-sample degradation parameters, one JSONL per perception task
data/benchmark300_inputs/ the 300-sample perception benchmark, as ids + prompts
data/vbvr_task_types/     reasoning / instruction-following labels of the VBVR task types
```

## Getting the training data

Each domain draws on the sources below. Where a source's terms do not allow us
to redistribute the video, the repo ships the selection and a script that fetches exactly those
files from the upstream release, checking each against its md5.

| domain | source | how to get it |
|---|---|---|
| Abstract reasoning | [VBVR](https://huggingface.co/datasets/Video-Reason/VBVR-Dataset) | public upstream; task-type labels in `data/vbvr_task_types/` |
| Perception | COCO 2017 | rebuilt from your COCO download, see below |
| Embodiment | DROID, RoboTwin 2.0 | [Zane-QIU/XVReason-Embodiment](https://huggingface.co/datasets/Zane-QIU/XVReason-Embodiment) |
| | RoVid-X | `python code/data/fetch_rovidx.py --out ./rovidx` |
| Simulation | SpatialVID-HQ, RealEstate10K and DL3DV-10K via RealCam-Vid | captions in [Zane-QIU/XVReason-Simulation](https://huggingface.co/datasets/Zane-QIU/XVReason-Simulation); video via `python code/data/fetch_simulation.py --out ./simulation` |

**VBVR task types.** `vbvr_train_task_classes.csv` labels the 100 training task types as
reasoning (47) or instruction-following (53). The labels follow the reorganized VBVR task
inventory (`VBVR-Reorganized_TASK_INVENTORY.json`); its four paired `*B` variant generators are
not separate tasks and are excluded. `vbvr_bench_task_classes.csv` labels the 100 VBVR-Bench
task types: 44 reasoning and 56 instruction-following, which is 31 / 19 In-Domain and 13 / 37
Out-of-Domain. The 50 In-Domain types are training tasks and carry the same label in both files.

**RoVid-X.** `fetch_rovidx.py` streams the 256 upstream shards of `DAGroup-PKU/RoVid-X` and keeps
the 100,000 selected clips as `video/<id>.mp4`, plus `prompts.jsonl` with the captions we trained
on. The selection touches every shard, so the whole 3.3 TB is read once; only the kept clips are
written. A dropped connection resumes at the next tar member. `--shard_dir` reads a local copy
of the shards instead.

**Simulation.** `fetch_simulation.py` reproduces our `video_path` tree from `SpatialVID/SpatialVID-HQ`
(gated: accept its terms and export `HF_TOKEN`) and `MuteApo/RealCam-Vid`. The RealCam-Vid zips are
read with HTTP range requests, so only the selected members are downloaded. DL3DV-10K also needs
its signed Term of Use. DL3DV is the only source below 16 fps; interpolate it afterwards with
`code/data/rife_interpolate_dl3dv.py --root ./simulation` (RIFE v4.26).

## Benchmarks

`bench/` reproduces every benchmark number in the paper on the exact item subsets we used.
Each benchmark has an ID list in `bench/ids/`, and each goes through the same steps: prepare
from the official download, generate with the paper's settings, then score with the official
evaluator. It covers VBVR-Bench, VIPER, VideoThinkBench, Gen-ViRe, V-ReasonBench, RBench,
WorldScore (with the calibrated score) and the visual-shift variants. The visual-shift inputs,
VBVR-Bench re-rendered in Blender plus edited first frames for four benchmarks, are in
[Zane-QIU/XVReason-VisualShift](https://huggingface.co/datasets/Zane-QIU/XVReason-VisualShift).
See [`bench/README.md`](bench/README.md).

## Rebuilding the perception data

The pipeline records concrete parameters per sample, not just a seed, so a rebuild from your
own COCO 2017 download is exact for five of six tasks:

| task | recorded per sample | exact |
|---|---|---|
| denoise | `noise_sigma` | yes |
| lowlight | `gamma`, `noise_sigma` | yes |
| sr | deterministic downsample | yes |
| seg | `category_id`, `gt_ann_ids` | yes |
| keypoint | `keypoints_flat`, dot coordinates and colors | yes |
| edge | DexiNed forward pass | ground-truth maps shipped instead |

`denoise` and `lowlight` additionally seed their RNG from an md5 of the image path, so they
reproduce even without the recorded parameters.

The 300-sample benchmark rebuilds the same way. Rebuilt inputs are identical to the ones every
published number was measured on, so results stay comparable.

## Regenerating the manifests

```bash
XVREASON_ROOT=/path/to/XVReason \
COCO_LICENSE_CSV=/path/to/image_licenses.csv \
MANIFEST_OUT=./manifests \
python code/scripts/build_manifests.py
```

It fails loudly on any clip it cannot attribute to an upstream asset — an unattributable clip
is a release blocker, not a warning.

`rovidx_manifest.csv` is the 100,000-clip RoVid-X selection used for training. It is a
frozen list rather than something the script re-derives, so it is read back as-is.

## License

Code in `code/` is Apache-2.0. The manifests describe third-party data under mixed licenses;
`MODEL_CARDS.md` states the terms per adapter.
