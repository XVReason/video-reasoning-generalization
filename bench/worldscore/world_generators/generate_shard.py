"""Resume-safe single-GPU shard generation driver for WorldScore.

Loads the model ONCE, then generates every instance in one shard json for one
visual_movement. The dataloader (regenerate=False) skips already-complete
instances, so a preempted spot job simply resumes where it left off.

Usage:
  python world_generators/generate_shard.py \
      --model_name wan2.2_i2v --movement static --shard_json shards/static_000.json
"""
import os
import sys
import traceback
from pathlib import Path

import fire
import hydra
import omegaconf

PROJ = Path(__file__).parent.parent
sys.path.insert(0, str(PROJ.resolve()))

from worldscore.benchmark.helpers import GetHelpers  # noqa: E402
from world_generators.generate_videos import generate_video  # noqa: E402


def _evaluated(instance):
    """True if this instance already has evaluation.json — fully done in the
    fused flow (its frames were deleted post-eval); regenerating it would only
    waste GPU. The dataloader can't see this (it checks frames/, now gone).
    The dataloader yields data_point dicts whose "output_dir" IS the instance's
    output root (see dataloader.load_data)."""
    return os.path.exists(os.path.join(instance["output_dir"], "evaluation.json"))


def main(model_name: str, movement: str, shard_json: str):
    dataloader, helper = GetHelpers(model_name, movement, shard_json)
    n = len(dataloader)
    print(f"[{model_name} {movement} {shard_json}] {n} instances to generate "
          f"(already-complete ones were skipped by the dataloader)", flush=True)
    if n == 0:
        print("nothing to do for this shard — already complete.", flush=True)
        return

    cfg_path = Path(__file__).parent / "configs" / f"{model_name}.yaml"
    model_config = omegaconf.OmegaConf.load(cfg_path)
    generation_type = model_config.generation_type
    generator = hydra.utils.instantiate(model_config)
    print(f"model loaded: {model_name}", flush=True)

    n_ok, n_fail, n_skip = 0, 0, 0
    for i, instance in enumerate(dataloader):
        if _evaluated(instance):
            n_skip += 1
            print(f"=== instance {i + 1}/{n} === already evaluated; skip regen", flush=True)
            continue
        print(f"=== instance {i + 1}/{n} ===", flush=True)
        try:
            generate_video(generator, helper, instance, generation_type)
            n_ok += 1
        except Exception as err:  # keep going on a single bad instance
            n_fail += 1
            print(f"FAILED instance {i + 1}: {err}", flush=True)
            traceback.print_exc()
    print(f"[{model_name} {movement} {shard_json}] done: {n_ok} ok, {n_fail} failed, "
          f"{n_skip} skipped (already evaluated)", flush=True)


if __name__ == "__main__":
    fire.Fire(main)
