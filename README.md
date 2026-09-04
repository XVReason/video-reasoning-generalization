# XVReason

**Video Reasoning Generalizes to Perception, Embodiment, and Real-World Simulation**

[Project page](https://zane-zyqiu.github.io/xvreason) &middot;
[Paper (PDF)](https://zane-zyqiu.github.io/xvreason/static/xvreason.pdf) &middot;
[Datasets on Hugging Face](https://huggingface.co/collections/Zane-QIU/xvreason-datasets) &middot;
[Models on Hugging Face](https://huggingface.co/collections/Zane-QIU/xvreason-models)

<p align="center"><img src="assets/teaser.png" width="100%" alt="XVReason overview"></p>

XVReason pairs a training split with a matched benchmark in four domains: abstract visual reasoning, low-level perception, robotic manipulation, and world simulation. A controlled 4x4 cross-domain study on two video backbones shows that fine-tuning on abstract reasoning data improves every other domain, whereas fine-tuning on any application domain regresses on at least one domain it was not trained on. ReasonGraft, a 3:7 weight-space blend of a reasoning LoRA and an in-domain LoRA, beats in-domain fine-tuning on every application domain at no extra training or inference cost.

## Training data

One clip from each of the four domains. More samples on the [project page](https://zane-zyqiu.github.io/xvreason).

| Abstract reasoning | Perception | Embodied manipulation | World simulation |
|:---:|:---:|:---:|:---:|
| <img src="assets/samples/abstract.gif" width="220"> | <img src="assets/samples/perception.gif" width="220"> | <img src="assets/samples/embodied.gif" width="220"> | <img src="assets/samples/simulation.gif" width="220"> |
| Move the agent from the purple start square to the yellow end square along the shortest path. | Edges sharpen into black outlines while textures and colors fade; final frame binary black and white. | A robotic arm picks a metal cylinder from a conveyor belt, rotates it, and places it in a slot. | Camera pan left. Aerial view of luxury homes on a lush island. |

## What reasoning fine-tuning fixes

Base model vs. the same backbone (Wan2.2-I2V-A14B) after LoRA fine-tuning on 50K abstract-reasoning clips only. No perception, robot, or simulation data was used.

| | Base | Reasoning FT |
|:--|:---:|:---:|
| **Perception, edge detection.** The base model treats "edge map" as a style effect and pastes the full-color photo onto a black canvas; the reasoning-tuned model traces the tableware into contours. | <img src="assets/cases/perception_edge_base.gif" width="300"> | <img src="assets/cases/perception_edge_reason.gif" width="300"> |
| **Embodied, "press the button to turn the lamp off."** The base gripper reaches the lamp and retreats with the lamp still lit; after reasoning fine-tuning the press lands and the light goes off. | <img src="assets/cases/embodied_lamp_base.gif" width="300"> | <img src="assets/cases/embodied_lamp_reason.gif" width="300"> |
| **Simulation, "modern kitchen", camera move left.** The base camera pushes in and cuts to a different room; the reasoning-tuned model trucks left inside the same kitchen. | <img src="assets/cases/simulation_kitchen_base.gif" width="300"> | <img src="assets/cases/simulation_kitchen_reason.gif" width="300"> |

## BibTeX

```bibtex
@article{qiu2026xvreason,
  title   = {Video Reasoning Generalizes to Perception, Embodiment, and Real-World Simulation},
  author  = {Qiu, Zongyang and Li, Yijiang and Chen, Xingbei and Yu, Qian and Liu, Tian and Vasconcelos, Nuno},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Release tooling and manifests

Everything needed to reconstruct the XVReason training corpus and the perception benchmark
from their upstream sources. **Most of the corpus is not distributed as video**; see
`LICENSE_INVENTORY.md` for why, and the manifests for what to fetch.

## Layout

```
code/perception/<task>/   01_prepare_data.py, 02_generate_gt_video.py, 03_evaluate.py
code/scripts/             build_manifests.py, build_eval_jsonl.py, run_eval.py, merge_loras.py
data/manifests/           per-clip provenance and license, one CSV per subset (gzipped)
data/samples/             per-sample degradation parameters, one JSONL per perception task
data/benchmark300_inputs/ the 300-sample perception benchmark, as ids + prompts
```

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
`LICENSE_INVENTORY.md` and `MODEL_CARDS.md` state the terms per subset and per adapter.
