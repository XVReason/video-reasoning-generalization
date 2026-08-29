# XVReason — release tooling and manifests

Everything needed to reconstruct the XVReason training corpus and the perception benchmark
from their upstream sources. **Most of the corpus is not distributed as video**; see
`LICENSE_INVENTORY.md` for why, and the manifests for what to fetch.

## Layout

```
code/perception/<task>/   01_prepare_data.py, 02_generate_gt_video.py, 03_evaluate.py
code/scripts/             build_manifests.py, build_eval_jsonl.py, run_eval.py, merge_loras.py
data/manifests/           per-clip provenance and license, one CSV per subset (gzipped)
                          rovidx is a seeded random 100k draw from the 500k filtered pool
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

`rovidx_manifest.csv` is a random 100,000-clip draw from the 500,000-clip quality-filtered
pool, matching the random sample the paper trains on. The seed (42) is recorded in every row
and the draw reproduces exactly, so the published list is itself verifiable:

```bash
ROVIDX_SAMPLE=100000 ROVIDX_SEED=42 python code/scripts/build_manifests.py --subsets rovidx
```

## License

Code in `code/` is Apache-2.0. The manifests describe third-party data under mixed licenses;
`LICENSE_INVENTORY.md` and `MODEL_CARDS.md` state the terms per subset and per adapter.
