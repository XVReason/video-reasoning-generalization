#!/usr/bin/env python3
"""Install the XVReason generators, configs and subset into a WorldScore checkout.

    python bench/worldscore/install.py /path/to/WorldScore \
        --wan_dir /ckpt/Wan2.2-I2V-A14B --ltx_dir /ckpt/LTX-2.3 \
        --gemma_dir /ckpt/gemma-3-12b-it-qat-q4_0-unquantized --lora_dir /ckpt/xvreason

/path/to/WorldScore is github.com/haoyi-duan/WorldScore (we used 344983c) with its environment
set up and the dataset (Howieeeee/WorldScore) under $DATA_PATH/WorldScore-Dataset. --lora_dir
holds the Hub adapters side by side, e.g. from
    hf download Zane-QIU/XVReason-Wan2.2-Abstract --local-dir /ckpt/xvreason/XVReason-Wan2.2-Abstract

It adds, for each backbone, a base model and one model per released adapter:
    xvr_wan22_base  xvr_wan22_abstract  xvr_wan22_perception  xvr_wan22_embodiment  xvr_wan22_simulation
    xvr_ltx23_base  xvr_ltx23_abstract  ...
with the generation settings the paper used (below), and writes the paper's evaluation subset --
all 1,000 static x photorealistic instances (bench/ids/worldscore.txt) -- as 50-instance shards
under WorldScore-Dataset/static/shards_xvreason/. Nothing in WorldScore itself is modified except
three additive edits: the model names are registered in modeltype.py, the two generator
classes are copied into world_generators/, and evaluator.py gains an opt-in `clean_after` flag
(drops an instance's frames once its evaluation.json exists).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
DOMAINS = ["Abstract", "Perception", "Embodiment", "Simulation"]
WAN = dict(height=480, width=832, num_frames=81, num_inference_steps=40, cfg_scale=3.5,
           sigma_shift=5.0, switch_DiT_boundary=0.9, base_seed=0, fps=16)
LTX = dict(height=512, width=768, num_frames=121, num_inference_steps=30, cfg_scale=3.0,
           base_seed=0, fps=24, dit_file="ltx-2.3-22b-dev.safetensors")


def yaml(d):
    return "".join(f"{k}: {v}\n" for k, v in d.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("worldscore")
    ap.add_argument("--wan_dir", required=True)
    ap.add_argument("--ltx_dir", required=True, help="local Lightricks/LTX-2.3")
    ap.add_argument("--gemma_dir", required=True)
    ap.add_argument("--lora_dir", required=True)
    ap.add_argument("--shard_size", type=int, default=50)
    a = ap.parse_args()
    ws = Path(a.worldscore).resolve()

    # generators + drivers
    for f in ("wan22.py", "ltx23.py", "generate_shard.py"):
        shutil.copy(HERE / "world_generators" / f, ws / "world_generators" / f)
    shutil.copy(BENCH / "lm_ablation.py", ws / "world_generators" / "lm_ablation.py")
    shutil.copy(HERE / "eval_instances.py", ws / "worldscore" / "eval_instances.py")
    ev = ws / "worldscore/benchmark/helpers/evaluator.py"
    if "clean_after" not in ev.read_text():
        subprocess.run(["git", "apply", str(HERE / "evaluator_clean_after.patch")], cwd=ws, check=True)

    # model configs
    names = []
    for bb, short, base in (("Wan2.2", "wan22", WAN), ("LTX2.3", "ltx23", LTX)):
        for dom in ["base"] + DOMAINS:
            name = f"xvr_{short}_{dom.lower()}"
            names.append(name)
            if short == "wan22":
                g = {"_target_": "world_generators.wan22.Wan22", "model_name": name,
                     "generation_type": "i2v", "ckpt_dir": a.wan_dir, **base}
                if dom != "base":
                    d = os.path.join(a.lora_dir, f"XVReason-{bb}-{dom}")
                    g.update(lora_high=f"{d}/high_noise.safetensors", lora_low=f"{d}/low_noise.safetensors",
                             lora_alpha=1.0)
                m = {"resolution": "[832, 480]", "frames": 81, "fps": 16}
            else:
                g = {"_target_": "world_generators.ltx23.LTX23", "model_name": name, "generation_type": "i2v",
                     "ltx_dir": a.ltx_dir, "gemma_dir": a.gemma_dir, **base}
                if dom != "base":
                    g.update(lora_path=os.path.join(a.lora_dir, f"XVReason-{bb}-{dom}", "adapter.safetensors"),
                             lora_alpha=1.0)
                m = {"resolution": "[768, 512]", "frames": 121, "fps": 24}
            (ws / "world_generators/configs" / f"{name}.yaml").write_text(yaml(g))
            (ws / "config/model_configs" / f"{name}.yaml").write_text(
                f"model: {name}\n\nruns_root: ${{oc.env:MODEL_PATH}}/{name}\n\n"
                f"resolution: {m['resolution']}\ngenerate_type: i2v\n\nframes: {m['frames']}\nfps: {m['fps']}\n")

    # register the names as i2v models
    mt = ws / "worldscore/benchmark/utils/modeltype.py"
    s = mt.read_text()
    new = [n for n in names if f'"{n}"' not in s]
    if new:
        s = re.sub(r'("wan2\.1_i2v",\n)', lambda m: m.group(1) + "".join(f'        "{n}",\n' for n in new), s, count=1)
        assert all(f'"{n}"' in s for n in new), "could not find the i2v list in modeltype.py"
        mt.write_text(s)

    # the 1,000-instance subset as shards
    data = Path(os.environ.get("DATA_PATH", ws / "data")) / "WorldScore-Dataset" / "static"
    rows = json.load(open(data / "photorealistic.json"))
    want = [l.strip() for l in open(BENCH / "ids" / "worldscore.txt") if l.strip()]
    by_img = {r["image"]: r for r in rows}
    missing = [w for w in want if w not in by_img]
    if missing:
        raise SystemExit(f"{len(missing)} instances not in {data}/photorealistic.json, e.g. {missing[:2]}")
    out = data / "shards_xvreason"
    out.mkdir(exist_ok=True)
    for i in range(0, len(want), a.shard_size):
        (out / f"static_{i // a.shard_size:03d}.json").write_text(
            json.dumps([by_img[w] for w in want[i:i + a.shard_size]], indent=1))
    print(f"installed {len(names)} models ({', '.join(names)})")
    print(f"{len(want)} instances -> {out}/ ({(len(want) - 1) // a.shard_size + 1} shards)")


if __name__ == "__main__":
    main()
