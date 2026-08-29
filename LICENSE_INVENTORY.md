# XVReason release: measured license inventory

Every count here was computed from the actual `prompts.jsonl` of each subset, not from the
paper. Reproduce with `code/scripts/build_manifests.py`; per-clip rows are in `manifests/*.csv`.

## 1. What is actually in the dataset

| subset | clips | upstream | distinct upstream assets |
|---|---:|---|---:|
| perception | 177,407 | COCO 2017 | 104,186 images |
| embodied | 188,845 | DROID 94,237 + RoboTwin 2.0 94,608 | 188,845 episodes |
| simulation | 105,818 | **HM3D / MP3D Habitat renders** | 865 scenes |
| worldsim | 62,446 | SpatialVID-HQ 33,058 + RealEstate10K 25,259 + DL3DV-10K 4,129 | 33,058 + 5,397 YouTube ids + 4,129 scenes |
| **total** | **534,516** | | |

`simulation` (105,818 clips, 20% of the corpus) is **absent from the release plan's license
table**. Its clips are Habitat renders of HM3D / MP3D meshes -- see the repo's own
`world-in-world/docs/02_evaluation_datasets.md`, which documents downloading both. Both scene
sets are governed by Matterport end-user agreements: academic / non-commercial, signed request
required, redistribution of the assets and their renders not granted. A render of a mesh is a
derivative of the mesh, so these pixels are in the same category as DL3DV, not in the
"redistributable" column.

## 2. COCO, measured per clip

COCO license ids, and whether we may re-host the derived clip:

| id | license | clips | share | verdict |
|---:|---|---:|---:|---|
| 1 | CC BY-NC-SA 2.0 | 49,886 | 28.12% | non-commercial only, SA propagates |
| 2 | CC BY-NC 2.0 | 24,320 | 13.71% | non-commercial only |
| 3 | CC BY-NC-ND 2.0 | 47,398 | 26.72% | **blocked (ND)** |
| 4 | CC BY 2.0 | 29,593 | 16.68% | ok, attribution |
| 5 | CC BY-SA 2.0 | 16,486 | 9.29% | ok, but SA propagates |
| 6 | CC BY-ND 2.0 | 9,103 | 5.13% | **blocked (ND)** |
| 7 | No known restrictions | 621 | 0.35% | ok |
| 8 | US Government Work | 0 | 0% | — |

- **ND (3+6) = 56,501 clips = 31.85%** cannot be re-hosted at all.
- **NC (1+2+3) = 121,604 = 68.55%** cannot be re-hosted for commercial use.
- Fully permissive **excluding** ShareAlike (4+7+8) = **30,214 = 17.03%**.
- Including ShareAlike (4+5+7+8) = 46,700 = 26.32%.

Per task, if the release keeps only permissive images:

| task | total | perm (4,5,7,8) | perm without SA | ND |
|---|---:|---:|---:|---:|
| seg | 40,000 | 10,283 | 6,546 | 12,756 |
| lowlight | 32,103 | 8,514 | 5,522 | 10,182 |
| denoise | 32,093 | 8,640 | 5,573 | 10,163 |
| sr | 32,090 | 8,488 | 5,515 | 10,220 |
| edge | 30,000 | 8,007 | 5,249 | 9,521 |
| **keypoint** | **11,121** | **2,768** | **1,809** | 3,659 |

Keypoint is the binding constraint: a permissive-only release leaves 1,809 clips there,
below the ~5,833/task the balanced mixture assumes.

### The clips are not a loose derivative of the source image

Measured PSNR between a clip frame and its COCO source: denoise last frame 32.2 dB,
sr 34.3, lowlight 28.7, seg first frame 34.9, edge 34.6. At 28-35 dB the source photograph is
recoverable from the mp4. So this is not a gray-area "is it transformative" question --
distributing the clips is distributing the COCO images. ND has no exemption to argue, and
CC BY attribution is owed on **all** 177,407 clips, not just the permissive ones.

## 3. The benchmark's 300 clips have the same problem

| task | n | perm (4,5,7,8) | perm without SA | ND | NC |
|---|---:|---:|---:|---:|---:|
| denoise | 50 | 14 | 8 | 16 | 35 |
| edge | 50 | 14 | 8 | 16 | 35 |
| keypoint | 50 | 12 | 6 | 19 | 36 |
| lowlight | 50 | 14 | 8 | 16 | 35 |
| seg | 50 | 14 | 8 | 16 | 35 |
| sr | 50 | 14 | 8 | 16 | 35 |
| **all** | **300** | **82** | **46** | **99** | **211** |

Per-clip rows: `manifests/benchmark300_licensed.csv`.

**Do not re-select the benchmark from permissive images.** Every perception number in the
paper -- roughly 20 model rows, both the k=1 and k=8 tables -- was measured on these exact 300
clips. Changing the set invalidates all of them and costs a full re-evaluation of every model.

Ship the benchmark as image ids + the deterministic regeneration script instead. The
degradation parameters are seeded per image, so a user reconstructs bit-identical inputs from
their own COCO download, and no published number moves.

## 4. Corrected release policy per subset

| subset | ship pixels? | what to publish |
|---|---|---|
| VBVR (abstract) | n/a | point at the official HF repo + the 50k sampling id list |
| perception | **partial** | clips for license 4/7/8 (30,214); ids + seeded regeneration script for the rest; SA (5) only if the whole subset is SA-licensed |
| perception benchmark | **no** | 300 image ids + regeneration script (see above) |
| embodied / DROID | yes | clips + our Qwen3-VL captions, CC BY 4.0, mark as modified |
| embodied / RoboTwin | yes | clips, MIT |
| RoVid-X | no | clip id list + filtering script |
| simulation (HM3D/MP3D) | **no** | 865 scene ids + trajectory files + Habitat render script |
| worldsim / SpatialVID-HQ | no | 33,058 clip uuids + our camera captions; user fetches the gated source |
| worldsim / RealEstate10K | no | 5,397 YouTube ids + clip timestamps |
| worldsim / DL3DV-10K | no | 4,129 scene hashes; user signs the DL3DV ToU |

## 5. Metadata defects to fix before publishing

- `XVReason/README.md` declares `license: apache-2.0` in its YAML front matter. 68.55% of
  the perception subset is NonCommercial and the simulation subset is under a Matterport EULA.
  The front matter must not claim Apache-2.0.
- The same README's License section lists only DROID and RoboTwin. Perception, simulation and
  worldsim are missing entirely.
- `worldsim/README.md` says the clips are "redistributed here for research use". RealEstate10K
  is distributed by Google as URLs and poses only, and DL3DV's Term of Use says sharing the
  data otherwise is strictly prohibited. That sentence should be replaced by the manifest flow.
- `perception_tasks/data/coco/` holds 76 GB of unmodified COCO originals (118,287 train +
  5,000 val). Not tracked by git, but exclude it explicitly from any release tarball.
