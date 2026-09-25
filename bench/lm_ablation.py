"""Inference-side ablations of the text (LM) pathway, shared by gen_wan22.py / gen_ltx23.py.

Three interventions, all applied at inference only -- the DiT and the LoRA are untouched, so
any score change is attributable to what the text encoder hands the DiT:

  prompt_mode=full     the benchmark's own prompt (control)
  prompt_mode=drop     the empty string -- no text conditioning at all
  prompt_mode=generic  one caption for every sample -- "A video that solves the problem in
                       the image." It keeps the register of the real prompts (a video is
                       expected to SOLVE something) while naming no task, so the gap between
                       `generic` and `full` isolates task content from task framing, and the
                       gap between `generic` and `drop` isolates framing from no text at all
  temb_noise=SIGMA     the real prompt, encoded normally, then perturbed with Gaussian noise
                       of std SIGMA x (the embedding's own std)

`drop`/`generic` cut the channel at its input, `temb_noise` degrades it continuously; together
they separate "the DiT needs *some* text vector" from "the DiT needs *this* text vector".

Two things are deliberately NOT ablated:
  - the negative prompt. CFG subtracts it, and changing it at the same time as the positive
    prompt would confound the two. Every variant keeps the baseline's negative prompt, so the
    only difference between a variant and its control is the positive branch.
  - the padding positions. Wan zeroes the embedding past the prompt's true length and LTX
    left-pads; noise added there would be conditioning on padding, not on the prompt, so the
    zero rows are restored after the perturbation.
"""
import logging

GENERIC_PROMPT = "A video that solves the problem in the image."

MODES = ("full", "drop", "generic")

# Set by the generation loop before each pipe() call so the perturbation is a deterministic
# function of the sample's seed -- reproducible, and different for every sample (a single
# fixed noise vector would be a systematic offset, not noise).
CURRENT_SEED = 0


def apply_prompt_mode(prompt, mode):
    if mode == "full":
        return prompt
    if mode == "drop":
        return ""
    if mode == "generic":
        return GENERIC_PROMPT
    raise ValueError(f"unknown prompt_mode {mode!r}, expected one of {MODES}")


def _perturb(t, sigma):
    import torch
    flat = t.reshape(-1, t.shape[-1])
    keep = flat.abs().sum(-1) > 0           # non-padding rows
    ref = flat[keep] if keep.any() else flat
    scale = ref.float().std()
    gen = torch.Generator(device=flat.device).manual_seed(CURRENT_SEED * 100003 + 7)
    noise = torch.randn(flat.shape, generator=gen, device=flat.device, dtype=torch.float32)
    out = (flat.float() + sigma * scale * noise).to(t.dtype)
    if keep.any():
        out[~keep] = 0
    return out.reshape(t.shape)


def patch_wan_text_noise(sigma, negative_prompt):
    """Perturb UMT5's output on the positive branch only."""
    from diffsynth.pipelines.wan_video import WanVideoUnit_PromptEmbedder as U
    orig = U.encode_prompt

    def encode_prompt(self, pipe, prompt):
        emb = orig(self, pipe, prompt)
        if prompt == negative_prompt:
            return emb
        return _perturb(emb, sigma)

    U.encode_prompt = encode_prompt
    logging.info(f"UMT5 output perturbation active: sigma={sigma} x emb.std (positive branch only)")


def patch_ltx_text_noise(sigma, negative_prompt):
    """Perturb Gemma-3's video-conditioning encoding on the positive branch only.

    The audio encoding is left alone: VBVR scores frames, and LTX's audio pathway feeds the
    soundtrack we discard.
    """
    from diffsynth.pipelines.ltx2_audio_video import LTX2AudioVideoUnit_PromptEmbedder as U
    orig = U.encode_prompt

    def encode_prompt(self, pipe, text, padding_side="left"):
        video_encoding, audio_encoding, attention_mask = orig(self, pipe, text, padding_side)
        if text == negative_prompt:
            return video_encoding, audio_encoding, attention_mask
        return _perturb(video_encoding, sigma), audio_encoding, attention_mask

    U.encode_prompt = encode_prompt
    logging.info(f"Gemma-3 output perturbation active: sigma={sigma} x emb.std (video branch, positive only)")


def add_cli_args(ap):
    ap.add_argument("--prompt_mode", choices=MODES, default="full",
                    help="Text given to the encoder: the benchmark prompt (full), the empty "
                         "string (drop), or one task-agnostic caption (generic).")
    ap.add_argument("--temb_noise", type=float, default=0.0,
                    help="Gaussian noise on the text embedding, in units of the embedding's "
                         "own std. 0 disables.")
    return ap
