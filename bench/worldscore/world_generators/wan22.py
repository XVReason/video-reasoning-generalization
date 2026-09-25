"""WorldScore generator wrapper for Wan2.2-I2V-A14B via DiffSynth-Studio.

Dual-DiT MoE (high-noise + low-noise) image-to-video, optionally with an XVReason LoRA pair. Returns a list of
PIL frames that WorldScore's helper.save() consumes.
"""
import glob
import os
from typing import List, Literal, Optional

import torch
from PIL import Image

from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig

# LM-pathway ablation (inference-side only; bench/lm_ablation.py).
# Defaults (prompt_mode full, temb_noise 0) leave generation unchanged.
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # install.py puts lm_ablation.py here
import lm_ablation  # noqa: E402

# Standard Wan negative prompt (Chinese), same as the DiffSynth official example.
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


class Wan22:
    def __init__(
        self,
        model_name: str,
        generation_type: Literal["i2v"] = "i2v",
        ckpt_dir: str = "Wan2.2-I2V-A14B",  # local copy of Wan-AI/Wan2.2-I2V-A14B
        tokenizer_dir: Optional[str] = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        num_inference_steps: int = 40,
        cfg_scale: float = 3.5,
        sigma_shift: float = 5.0,
        switch_DiT_boundary: float = 0.9,
        base_seed: int = 0,
        fps: int = 16,
        lora_high: Optional[str] = None,
        lora_low: Optional[str] = None,
        lora_alpha: float = 1.0,
        # Which MoE expert receives the adapter(s). 'high' fuses only lora_high into
        # pipe.dit and leaves the low_noise expert at base weights (and vice versa). The
        # untouched expert still runs its share of the 40 steps, so this ablates WHERE in
        # the denoising trajectory the LoRA acts, not how many steps are taken.
        lora_experts: str = "both",
        # Optional SECOND adapter pair, stacked on top of the first with its own alpha.
        # Used to probe the camera-vs-content trade-off by blending a pure-worldsim and a
        # pure-VBVR LoRA without retraining. load_lora fuses into the weights, so order does
        # not matter and the effect is additive in the delta-W sense.
        lora2_high: Optional[str] = None,
        lora2_low: Optional[str] = None,
        lora2_alpha: float = 1.0,
        # A full fine-tune ships complete DiTs (~28 GB per expert) in the base key format.
        # They REPLACE the base shards instead of being fused on top, so they are mutually
        # exclusive with every lora_* option. Mirrors --full_dir in RBench's infer script.
        full_high: Optional[str] = None,
        full_low: Optional[str] = None,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        prompt_mode: str = "full",
        temb_noise: float = 0.0,
    ):
        assert generation_type == "i2v", "Wan2.2-I2V-A14B only supports i2v"
        self.generation_type = generation_type
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.num_inference_steps = num_inference_steps
        self.cfg_scale = cfg_scale
        self.sigma_shift = sigma_shift
        self.switch_DiT_boundary = switch_DiT_boundary
        self.base_seed = base_seed
        self.fps = fps
        self.negative_prompt = negative_prompt
        self.prompt_mode = prompt_mode
        if temb_noise > 0:
            lm_ablation.patch_wan_text_noise(temb_noise, negative_prompt)
        print(f"[Wan22] LM ablation: prompt_mode={prompt_mode} temb_noise={temb_noise}", flush=True)

        if tokenizer_dir is None:
            tokenizer_dir = os.path.join(ckpt_dir, "google", "umt5-xxl")

        if full_high or full_low:
            assert full_high and full_low, "Wan2.2 dual-DiT needs BOTH full-FT experts"
            assert not (lora_high or lora_low or lora2_high or lora2_low), \
                "full_high/full_low replace the DiTs; they cannot be combined with a LoRA"
            for f in (full_high, full_low):
                assert os.path.exists(f), f"full fine-tuned DiT not found: {f}"
            high, low = [full_high], [full_low]
            print(f"[Wan22] FULL fine-tune replacing base DiTs\n"
                  f"  high={full_high}\n  low={full_low}", flush=True)
        else:
            high = sorted(glob.glob(os.path.join(ckpt_dir, "high_noise_model", "diffusion_pytorch_model-*.safetensors")))
            low = sorted(glob.glob(os.path.join(ckpt_dir, "low_noise_model", "diffusion_pytorch_model-*.safetensors")))
            assert high and low, f"high/low DiT shards not found under {ckpt_dir}"

        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cuda",
            model_configs=[
                ModelConfig(path=high),
                ModelConfig(path=low),
                ModelConfig(path=os.path.join(ckpt_dir, "models_t5_umt5-xxl-enc-bf16.pth")),
                ModelConfig(path=os.path.join(ckpt_dir, "Wan2.1_VAE.pth")),
            ],
            tokenizer_config=ModelConfig(path=tokenizer_dir),
        )

        # Dual-DiT MoE LoRA: high-noise LoRA -> pipe.dit, low-noise LoRA -> pipe.dit2.
        # Without vram_config the LoRA is fused into the base weights (fine; one
        # LoRA per process). MUST patch BOTH or you get half-LoRA outputs.
        assert lora_experts in ("both", "high", "low"), f"bad lora_experts={lora_experts!r}"
        want_hi = lora_experts in ("both", "high")
        want_lo = lora_experts in ("both", "low")
        if lora_high or lora_low:
            assert lora_high and lora_low, "Wan2.2 dual-DiT needs BOTH high and low noise LoRAs"
            assert os.path.exists(lora_high), f"high LoRA not found: {lora_high}"
            assert os.path.exists(lora_low), f"low LoRA not found: {lora_low}"
            if want_hi:
                print(f"[Wan22] loading high-noise LoRA {lora_high} (alpha={lora_alpha})", flush=True)
                self.pipe.load_lora(self.pipe.dit, lora_high, alpha=lora_alpha)
            else:
                print("[Wan22] high-noise expert LEFT AT BASE WEIGHTS (lora_experts=low)", flush=True)
            if want_lo:
                print(f"[Wan22] loading low-noise LoRA {lora_low} (alpha={lora_alpha})", flush=True)
                self.pipe.load_lora(self.pipe.dit2, lora_low, alpha=lora_alpha)
            else:
                print("[Wan22] low-noise expert LEFT AT BASE WEIGHTS (lora_experts=high)", flush=True)

        # The second pair is gated by the same switch so a blend cannot silently
        # re-introduce the ablated expert.
        if lora2_high or lora2_low:
            assert lora2_high and lora2_low, "Wan2.2 dual-DiT needs BOTH high and low noise LoRAs"
            assert os.path.exists(lora2_high), f"second high LoRA not found: {lora2_high}"
            assert os.path.exists(lora2_low), f"second low LoRA not found: {lora2_low}"
            if want_hi:
                print(f"[Wan22] stacking 2nd high-noise LoRA {lora2_high} (alpha={lora2_alpha})", flush=True)
                self.pipe.load_lora(self.pipe.dit, lora2_high, alpha=lora2_alpha)
            if want_lo:
                print(f"[Wan22] stacking 2nd low-noise LoRA {lora2_low} (alpha={lora2_alpha})", flush=True)
                self.pipe.load_lora(self.pipe.dit2, lora2_low, alpha=lora2_alpha)

    def generate_video(self, prompt: str, image_path: Optional[str] = None) -> List[Image.Image]:
        img = Image.open(image_path).convert("RGB").resize((self.width, self.height))
        lm_ablation.CURRENT_SEED = self.base_seed
        prompt = lm_ablation.apply_prompt_mode(prompt, self.prompt_mode)
        video = self.pipe(
            prompt=prompt,
            negative_prompt=self.negative_prompt,
            input_image=img,
            seed=self.base_seed,
            height=self.height,
            width=self.width,
            num_frames=self.num_frames,
            num_inference_steps=self.num_inference_steps,
            cfg_scale=self.cfg_scale,
            sigma_shift=self.sigma_shift,
            switch_DiT_boundary=self.switch_DiT_boundary,
            tiled=True,
        )
        # WanVideoPipeline returns a list of PIL.Image frames.
        return video
