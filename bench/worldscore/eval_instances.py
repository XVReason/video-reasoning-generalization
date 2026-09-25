"""Evaluate EXACTLY the instances listed in one gen shard_json (resume-safe),
optionally deleting each instance's frames/ right after it is evaluated.

This is the eval half of the fused gen->eval->clean shard job: after generation
of a shard finishes (same SLURM job / same GPU), evaluate precisely those
instances (not a stride over the whole model dir), so a shard is fully processed
and its frames reclaimed before the job exits. Peak on-disk frames = one shard.

  python worldscore/eval_instances.py --model_name ltx2.3_i2v \
      --movement static --shard_json shards_ph/static_ph_000.json --clean_after True
"""
import json
import os
import shutil
import sys
from pathlib import Path

import fire
from omegaconf import OmegaConf

PROJ = Path(__file__).parent.parent
sys.path.insert(0, str(PROJ.resolve()))

from worldscore.benchmark.helpers.evaluator import Evaluator, process_batch  # noqa: E402


def _idir(root, inst):
    vs, st = inst["visual_style"], inst["scene_type"]
    cat = inst["image"].split("/")[-2]
    name = inst["image"].split("/")[-1].split(".")[0]
    return vs, st, cat, name, root / vs / st / cat / name


def main(model_name: str, movement: str, shard_json: str, clean_after: bool = False):
    base = OmegaConf.load("config/base_config.yaml")
    cfg = OmegaConf.merge(base, OmegaConf.load(f"config/model_configs/{model_name}.yaml"))
    cfg.visual_movement = "static"
    cfg = OmegaConf.to_container(cfg, resolve=True)

    root = Path(cfg["runs_root"]) / cfg["output_dir"] / "static"
    shard_path = Path(os.environ["DATA_PATH"]) / "WorldScore-Dataset" / movement / shard_json
    shard = json.load(open(shard_path))

    ev = Evaluator(cfg)
    aspect_list = ev.build_full_aspect_list()

    pending, done_dirs = [], []
    for inst in shard:
        vs, st, cat, name, idir = _idir(root, inst)
        if not ev.data_exists(idir):
            continue  # incomplete generation (partial / failed) -> skip, don't eval
        if (idir / "evaluation.json").exists():
            done_dirs.append(idir)  # already evaluated (resume) -> eligible for cleanup
        else:
            pending.append([vs, st, cat, name, idir])

    print(f"[{model_name} eval-instances {shard_json}] {len(shard)} in shard; "
          f"{len(pending)} to eval; {len(done_dirs)} already evaluated", flush=True)
    if pending:
        # clean_after is now pushed INTO process_batch so each instance's frames are freed
        # as soon as its evaluation.json lands, rather than only after the whole shard.
        # The sweep below still runs, to catch instances evaluated by an earlier (killed)
        # run whose frames were never reclaimed.
        process_batch(config=cfg, instance_batch=pending, aspect_list=aspect_list,
                      visual_movement="static", clean_after=clean_after)

    if clean_after:
        freed = 0
        for x in pending + [[None, None, None, None, d] for d in done_dirs]:
            idir = x[4]
            if (idir / "evaluation.json").exists():  # only delete frames of EVALUATED instances
                fr = idir / "frames"
                if fr.is_dir():
                    shutil.rmtree(fr, ignore_errors=True)
                    freed += 1
        print(f"[eval-instances] cleaned frames/ for {freed} evaluated instances", flush=True)
    print("[eval-instances done]", flush=True)


if __name__ == "__main__":
    fire.Fire(main)
