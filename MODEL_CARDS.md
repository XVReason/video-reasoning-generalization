# Model card boilerplate

All released adapters are marked research / non-commercial (decision 2026-08-28), because
their training data includes NonCommercial COCO images and CC BY-NC-SA SpatialVID clips.
Whether trained weights are "adapted material" is unsettled; this is a deliberate posture,
not a claim about the law.

## Wan2.2 LoRAs

```yaml
---
license: apache-2.0
license_name: apache-2.0-with-research-use-notice
base_model: Wan-AI/Wan2.2-I2V-A14B
tags: [lora, video-generation, research-only]
---
```

> **Research use only.** The adapter weights themselves are offered under Apache-2.0,
> matching the Wan2.2 base model, but they were fine-tuned on data that includes
> NonCommercial-licensed images and clips. We do not grant, and cannot grant, commercial
> rights over what that data contributed. Clear the upstream terms yourself before any
> commercial use.

Attribution: include Wan2.2's `LICENSE.txt` and cite the Wan2.2 technical report.

## LTX-2.3 LoRAs

```yaml
---
license: other
license_name: ltx-2-community-license
license_link: LICENSE-LTX2.txt
base_model: Lightricks/LTX-2.3
tags: [lora, video-generation, research-only]
---
```

The LTX-2 Community License treats fine-tuned weights and LoRA adapters as Derivative Works,
so it must be carried forward unchanged. It **cannot** be relabelled Apache-2.0 or MIT.
Required with the release:

1. The full license text, verbatim, as `LICENSE-LTX2.txt`.
2. A statement that these weights are a modification of LTX-2.3.
3. Attachment A's use restrictions, passed through to downstream users.
4. A note that entities with annual revenue at or above US$10M must obtain a commercial
   license from Lightricks; this release does not and cannot grant it.

Plus the same research-use notice as above.

## Per-adapter training-data note

Put the relevant line in each card, so a reader can see which upstream terms bind them:

| adapter | trained on | note |
|---|---|---|
| vbvr (abstract) | VBVR, Apache-2.0, fully synthetic | no upstream restriction |
| perception | COCO 2017, mixed Flickr licenses | 68.55% NonCommercial, 31.85% NoDerivatives |
| embodied / rovidx | DROID (CC BY 4.0), RoboTwin (MIT), RoVid-X | RoVid-X is a compilation; upstream terms vary |
| simulation (worldsim) | SpatialVID-HQ (CC BY-NC-SA 4.0), RealEstate10K, DL3DV-10K | NonCommercial throughout; DL3DV requires a signed Term of Use |
| merged adapters | n/a | not published as weights -- publish `merge_loras.py` instead; merges are deterministic given the sources and seed |
