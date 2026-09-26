#!/usr/bin/env python3
"""Generate benchmark videos with Wan2.2-I2V-A14B or LTX-2.3, with or without an XVReason LoRA.

Reads a manifest written by prepare.py and applies the generation settings the paper used for
that benchmark and backbone (PRESETS below; resolution, frame count, sampler, seed, samples per
item). Everything else is identical across benchmarks, so a result differs from ours only by
GPU / driver nondeterminism.

  # the paper's Abstract-reasoning LoRA on VIPER
  python bench/generate.py --bench viper --backbone wan2.2 \
      --lora Zane-QIU/XVReason-Wan2.2-Abstract --tag wan22abstract --out outputs/viper

  # base model, first 20 items only, 8 GPUs
  for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python bench/generate.py --bench vreasonbench \
      --backbone ltx2.3 --tag ltx23base --out outputs/vreason --limit 20 --shard $i --num_shards 8 & done

--lora takes a Hub repo id or a local directory holding the adapter files
(high_noise.safetensors + low_noise.safetensors for Wan2.2, adapter.safetensors for LTX-2.3).
A repo id may name a folder of the repo: the Abstract repos keep the data-scaling checkpoints in
10k/ 50k/ 200k/ 500k/, e.g. --lora Zane-QIU/XVReason-Wan2.2-Abstract/200k.
--tag names the run inside the output tree wherever the benchmark's scorer reads a model name
from it; keep it free of '_' (V-ReasonBench splits file names on '_').

Existing outputs are skipped, so an interrupted run resumes; shards never overlap.
Models download from the Hub on first use (Wan2.2 from Hugging Face; the LTX-2.3 repackage
from ModelScope, as DiffSynth-Studio publishes it), or pass local copies with --wan_dir /
--ltx_dir / --gemma_dir.
"""
import argparse
import glob
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

WAN_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
LTX_NEGATIVE = (
    "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
    "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
    "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
    "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
    "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
    "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
    "valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, "
    "mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, "
    "off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward "
    "pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, "
    "inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts."
)

# Settings shared by every benchmark, per backbone.
BASE = {
    "wan2.2": dict(num_frames=81, fps=16, steps=40, cfg_scale=3.5, sigma_shift=3.0,
                   switch_DiT_boundary=0.9, tiled=True, quality=5, resize="bicubic", stride=16),
    "ltx2.3": dict(num_frames=121, fps=24, steps=40, cfg_scale=3.0, sigma_shift=None,
                   switch_DiT_boundary=None, tiled=True, quality=5, resize="bicubic", stride=32),
}
# Per-benchmark overrides. max_area: aspect-preserving size with h*w <= max_area (sides rounded
# down to the VAE stride); otherwise the fixed height x width. samples: videos per item, seeds
# seed + 1000*s. cfg_scale / sigma_shift = None means "the pipeline's own default" -- RBench's
# official protocol does not set them.
PRESETS = {
    ("vbvr_bench", "wan2.2"):         dict(height=480, width=832),
    ("vbvr_bench", "ltx2.3"):         dict(height=1024, width=1536, num_frames=97),
    ("vbvr_bench_visual_shift", "wan2.2"): dict(height=480, width=832),
    ("vbvr_bench_visual_shift", "ltx2.3"): dict(height=1024, width=1536, num_frames=97),
    ("viper", "wan2.2"):              dict(max_area=921600),
    ("viper", "ltx2.3"):              dict(max_area=921600),
    ("videothinkbench", "wan2.2"):    dict(max_area=262144),
    ("videothinkbench", "ltx2.3"):    dict(max_area=262144),
    ("genvire", "wan2.2"):            dict(max_area=262144, samples=5),
    ("genvire", "ltx2.3"):            dict(max_area=262144, samples=5),
    ("vreasonbench", "wan2.2"):       dict(max_area=262144),
    ("vreasonbench", "ltx2.3"):       dict(max_area=262144),
    ("rbench", "wan2.2"):             dict(height=480, width=832, cfg_scale=None, sigma_shift=None,
                                           resize="lanczos", quality=8),
    ("rbench", "ltx2.3"):             dict(height=480, width=832, cfg_scale=None, tiled=False,
                                           resize="lanczos", quality=8),
}


def settings(bench, backbone):
    s = dict(BASE[backbone], samples=1, seed=42, max_area=0, height=None, width=None)
    s.update(PRESETS[(bench, backbone)])
    return s


def gen_size(img, s):
    if s["max_area"]:
        ratio, k = img.width / img.height, s["stride"]
        return (int(math.sqrt(s["max_area"] * ratio)) // k * k,
                int(math.sqrt(s["max_area"] / ratio)) // k * k)
    return s["width"], s["height"]


def resolve_lora(spec, backbone):
    """Hub repo id or local dir -> {'high': path, 'low': path} (Wan) or {'dit': path} (LTX)."""
    if spec is None:
        return None
    d = Path(spec)
    if not d.exists():
        # "<user>/<repo>" or "<user>/<repo>/<folder>", e.g. Zane-QIU/XVReason-Wan2.2-Abstract/200k
        from huggingface_hub import snapshot_download
        parts = spec.split("/")
        repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
        names = ["high_noise.safetensors", "low_noise.safetensors", "adapter.safetensors"]
        d = Path(snapshot_download(repo, allow_patterns=[f"{sub}/{n}" if sub else n for n in names])) / sub
    if d.is_file():
        return {"dit": str(d)}
    if backbone == "wan2.2":
        return {"high": str(d / "high_noise.safetensors"), "low": str(d / "low_noise.safetensors")}
    return {"dit": str(d / "adapter.safetensors")}


def load_wan(args, torch):
    from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
    if args.wan_dir:
        w = Path(args.wan_dir)
        cfgs = [ModelConfig(path=sorted(glob.glob(str(w / "high_noise_model/diffusion_pytorch_model*.safetensors")))),
                ModelConfig(path=sorted(glob.glob(str(w / "low_noise_model/diffusion_pytorch_model*.safetensors")))),
                ModelConfig(path=str(w / "models_t5_umt5-xxl-enc-bf16.pth")),
                ModelConfig(path=str(w / "Wan2.1_VAE.pth"))]
        tok = ModelConfig(path=str(w / "google/umt5-xxl"))
    else:
        m = "Wan-AI/Wan2.2-I2V-A14B"
        cfgs = [ModelConfig(model_id=m, origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors"),
                ModelConfig(model_id=m, origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors"),
                ModelConfig(model_id=m, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
                ModelConfig(model_id=m, origin_file_pattern="Wan2.1_VAE.pth")]
        tok = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
    pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda",
                                            model_configs=cfgs, tokenizer_config=tok)
    lora = resolve_lora(args.lora, "wan2.2")
    if lora:
        # Wan2.2 is a two-expert MoE: dit = high-noise expert, dit2 = low-noise expert.
        if args.lora_experts in ("both", "high"):
            pipe.load_lora(pipe.dit, lora["high"], alpha=args.lora_alpha)
        if args.lora_experts in ("both", "low"):
            pipe.load_lora(pipe.dit2, lora["low"], alpha=args.lora_alpha)
    return pipe


def load_ltx(args, torch):
    from diffsynth.pipelines.ltx2_audio_video import LTX2AudioVideoPipeline, ModelConfig
    vram = dict(offload_dtype=torch.bfloat16, offload_device="cpu",
                onload_dtype=torch.bfloat16, onload_device="cuda",
                preparing_dtype=torch.bfloat16, preparing_device="cuda",
                computation_dtype=torch.bfloat16, computation_device="cuda")
    parts = ["transformer", "text_encoder_post_modules", "video_vae_decoder", "video_vae_encoder",
             "audio_vae_decoder", "audio_vocoder"]
    g = "google/gemma-3-12b-it-qat-q4_0-unquantized"
    if args.gemma_dir:
        cfgs = [ModelConfig(path=sorted(glob.glob(os.path.join(args.gemma_dir, "model-*.safetensors"))), **vram)]
        tok = ModelConfig(path=args.gemma_dir)
    else:
        cfgs = [ModelConfig(model_id=g, origin_file_pattern="model-*.safetensors", **vram)]
        tok = ModelConfig(model_id=g)
    for p in parts:
        cfgs.append(ModelConfig(path=os.path.join(args.ltx_dir, f"{p}.safetensors"), **vram) if args.ltx_dir else
                    ModelConfig(model_id="DiffSynth-Studio/LTX-2.3-Repackage",
                                origin_file_pattern=f"{p}.safetensors", **vram))
    pipe = LTX2AudioVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda",
                                                  model_configs=cfgs, tokenizer_config=tok)
    lora = resolve_lora(args.lora, "ltx2.3")
    if lora:
        pipe.load_lora(pipe.dit, lora["dit"], alpha=args.lora_alpha)
    return pipe


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench", required=True, choices=sorted({b for b, _ in PRESETS}))
    ap.add_argument("--backbone", required=True, choices=["wan2.2", "ltx2.3"])
    ap.add_argument("--manifest", default=None, help="default: bench/manifests/<bench>.json")
    ap.add_argument("--out", required=True, help="output root; the benchmark's own layout goes under it")
    ap.add_argument("--tag", required=True, help="run name the scorer sees, e.g. wan22abstract (no '_')")
    ap.add_argument("--lora", default=None, help="Hub repo id (optionally /<folder>) or local dir; omit for the base model")
    ap.add_argument("--lora_alpha", type=float, default=1.0)
    ap.add_argument("--lora_experts", choices=["both", "high", "low"], default="both",
                    help="Wan2.2 only: load the LoRA into both experts or one (the expert ablation)")
    ap.add_argument("--ids", default=None, help="file with a subset of manifest ids to run")
    ap.add_argument("--limit", type=int, default=None, help="first N (item, sample) units only")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--wan_dir", default=None, help="local Wan2.2-I2V-A14B (Hub layout)")
    ap.add_argument("--ltx_dir", default=None, help="local DiffSynth-Studio/LTX-2.3-Repackage")
    ap.add_argument("--gemma_dir", default=None, help="local google/gemma-3-12b-it-qat-q4_0-unquantized")
    ap.add_argument("--dry_run", action="store_true", help="list what would be generated and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", stream=sys.stdout)
    if "_" in args.tag:
        sys.exit("--tag must not contain '_' (V-ReasonBench parses the model tag from '_'-split file names)")

    s = settings(args.bench, args.backbone)
    items = json.loads(Path(args.manifest or HERE / "manifests" / f"{args.bench}.json").read_text())
    if args.ids:
        keep = {l.strip() for l in open(args.ids) if l.strip()}
        items = [it for it in items if it["id"] in keep]
    units = [(it, k) for it in items for k in range(s["samples"])]
    if args.limit:
        units = units[:args.limit]
    units = units[args.shard::args.num_shards]
    out = Path(args.out)
    todo = [(it, k, out / it["out"].format(model=args.tag, s=k)) for it, k in units]
    todo = [u for u in todo if not (u[2].exists() and u[2].stat().st_size > 0)]
    logging.info(f"{args.bench} / {args.backbone}: {len(items)} items x {s['samples']} samples; "
                 f"shard {args.shard}/{args.num_shards}: {len(todo)} videos to generate")
    logging.info(f"settings: {s}")
    if args.dry_run or not todo:
        for it, k, dst in todo[:5]:
            logging.info(f"  {it['id']}#{k} -> {dst}")
        return

    import torch
    from PIL import Image
    from diffsynth.utils.data import save_video

    t0 = time.time()
    pipe = (load_wan if args.backbone == "wan2.2" else load_ltx)(args, torch)
    logging.info(f"pipeline ready in {time.time() - t0:.0f}s (lora={args.lora}, experts={args.lora_experts})")
    resample = Image.LANCZOS if s["resize"] == "lanczos" else Image.BICUBIC

    for n, (it, k, dst) in enumerate(todo):
        img = Image.open(it["image"]).convert("RGB")
        width, height = gen_size(img, s)
        img = img.resize((width, height), resample)
        seed = s["seed"] + 1000 * k
        kw = dict(prompt=it["prompt"], seed=seed, height=height, width=width, num_frames=s["num_frames"],
                  num_inference_steps=s["steps"], tiled=s["tiled"])
        if s["cfg_scale"] is not None:
            kw["cfg_scale"] = s["cfg_scale"]
        ts = time.time()
        if args.backbone == "wan2.2":
            kw.update(negative_prompt=WAN_NEGATIVE, input_image=img,
                      switch_DiT_boundary=s["switch_DiT_boundary"])
            if s["sigma_shift"] is not None:
                kw["sigma_shift"] = s["sigma_shift"]
            video = pipe(**kw)
        else:
            kw.update(negative_prompt=LTX_NEGATIVE, frame_rate=s["fps"], input_images=[img],
                      input_images_indexes=[0], input_images_strength=1.0)
            video, _audio = pipe(**kw)             # the audio track is discarded
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(".tmp_" + dst.name)     # never leave a truncated mp4 behind
        save_video(video, str(tmp), fps=s["fps"], quality=s["quality"])
        os.replace(tmp, dst)
        logging.info(f"[{n + 1}/{len(todo)}] {it['id']}#{k} {width}x{height} seed={seed} "
                     f"{time.time() - ts:.0f}s -> {dst}")
        del video
        torch.cuda.empty_cache()
    logging.info("done")


if __name__ == "__main__":
    main()
