"""Load SDXL the way every phase of this project does: PyTorch SDPA attention, and the
fastest precision that works on the device (bf16 on NVIDIA, fp16 on Intel GPUs, fp32 on CPU).
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"

# Default precision per device type.
# - cuda: bf16. The SDXL VAE overflows to NaN in fp16, and bf16 avoids that.
# - xpu: fp16. Intel's Meteor Lake iGPU has no matrix (XMX) units, so fp16 is the safe fast
#   path. The SDXL VAE config sets force_upcast, so diffusers decodes in fp32 and the fp16
#   NaN problem doesn't arise.
# - cpu: fp32. Without AVX-512 or AMX, bf16 on CPU is emulated and slow.
DEFAULT_DTYPES = {"cuda": "bfloat16", "xpu": "float16", "cpu": "float32"}

# Where the two CLIP text encoders run when ``text_encoder_device="auto"``. On Intel's
# Meteor Lake iGPU (driver 32.0.101.8801, torch 2.15+xpu), advanced indexing such as
# ``hidden[arange, eos_index]``, which CLIP uses for its pooled output, crashes the device
# (UR_RESULT_ERROR_DEVICE_LOST). The text encoders are small, so they run on the CPU in
# fp32; that costs about 2.5 s per image and frees 1.5 GB of GPU memory. (fp16 on this CPU
# is emulated and takes about 12 s.)
TEXT_ENCODER_DEVICES = {"xpu": "cpu"}

# Scheduler names used in prompts.yaml -> diffusers class names.
SCHEDULERS = {
    "euler": "EulerDiscreteScheduler",
    "dpmpp_2m": "DPMSolverMultistepScheduler",
    "ddim": "DDIMScheduler",
}


def resolve_device(name: str = "auto") -> str:
    """Return ``name``, or for ``"auto"`` the best available device: cuda, then xpu, then cpu."""
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def default_dtype(device: str) -> torch.dtype:
    import torch

    return getattr(torch, DEFAULT_DTYPES.get(device.split(":")[0], "float32"))


def synchronize(device: str) -> None:
    """Wait for queued GPU work to finish, so wall-clock timings are real."""
    import torch

    kind = device.split(":")[0]
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "xpu":
        torch.xpu.synchronize()


def device_name(device: str) -> str:
    import platform

    import torch

    kind = device.split(":")[0]
    if kind == "cuda":
        return torch.cuda.get_device_name()
    if kind == "xpu":
        return torch.xpu.get_device_name()
    return platform.processor() or platform.machine()


def resolve_text_encoder_device(device: str, name: str = "auto") -> str:
    if name != "auto":
        return name
    return TEXT_ENCODER_DEVICES.get(device.split(":")[0], device)


def load_sdxl(
    model_id: str = SDXL_BASE,
    *,
    variant: str | None = "fp16",
    dtype: torch.dtype | None = None,
    device: str = "cuda",
    text_encoder_device: str | None = None,
):
    """Load an SDXL text-to-image pipeline onto ``device``.

    ``dtype`` defaults to the device's entry in ``DEFAULT_DTYPES``. The fp16 variant is the
    smaller download, and its weights are cast to ``dtype`` on load.

    With ``text_encoder_device`` set to a different device, the two text encoders go there
    instead, in that device's default dtype. Encode prompts with ``PromptEncoder`` below.
    """
    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype or default_dtype(device),
        variant=variant,
        use_safetensors=True,
    )
    if text_encoder_device in (None, device):
        return pipe.to(device)
    pipe.unet.to(device)
    pipe.vae.to(device)
    for encoder in (pipe.text_encoder, pipe.text_encoder_2):
        encoder.to(text_encoder_device, default_dtype(text_encoder_device))
    return pipe


class PromptEncoder:
    """Encode prompts for an SDXL pipeline, wherever its text encoders are.

    Calling it returns keyword arguments for ``pipe(...)``: prompt_embeds,
    pooled_prompt_embeds and their negatives, on the UNet's device and dtype. This is the
    computation the pipeline runs itself when given ``prompt=``.

    When ``load_sdxl`` put the text encoders on another device, this moves them into a
    text-only pipeline and detaches them from ``pipe``. A pipeline without text encoders
    casts the embeddings it is given to the UNet's dtype; with them still attached, it would
    cast fp32 CPU embeddings back to fp32 and the fp16 UNet would reject them.
    """

    NAMES = ("prompt_embeds", "negative_prompt_embeds",
             "pooled_prompt_embeds", "negative_pooled_prompt_embeds")

    def __init__(self, pipe):
        self.unet_device, self.unet_dtype = pipe.unet.device, pipe.unet.dtype
        self.device = pipe.text_encoder_2.device
        if self.device == self.unet_device:
            self.text_pipe = pipe
            return
        from diffusers import StableDiffusionXLPipeline

        self.text_pipe = StableDiffusionXLPipeline(
            vae=None,
            text_encoder=pipe.text_encoder,
            text_encoder_2=pipe.text_encoder_2,
            tokenizer=pipe.tokenizer,
            tokenizer_2=pipe.tokenizer_2,
            unet=None,
            scheduler=pipe.scheduler,
            force_zeros_for_empty_prompt=pipe.config.force_zeros_for_empty_prompt,
        )
        pipe.text_encoder = None
        pipe.text_encoder_2 = None

    def __call__(self, prompt: str, negative_prompt: str | None) -> dict:
        embeds = self.text_pipe.encode_prompt(
            prompt=prompt,
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=negative_prompt,
        )
        return {n: e.to(self.unet_device, self.unet_dtype) for n, e in zip(self.NAMES, embeds)}


def set_scheduler(pipe, name: str) -> str:
    """Swap in the scheduler named in prompts.yaml; returns its diffusers class name."""
    import diffusers

    if name not in SCHEDULERS:
        raise ValueError(f"unknown scheduler {name!r}; known: {sorted(SCHEDULERS)}")
    cls = getattr(diffusers, SCHEDULERS[name])
    pipe.scheduler = cls.from_config(pipe.scheduler.config)
    return cls.__name__


def attention_processors(pipe) -> dict[str, dict[str, int]]:
    """Count attention processor classes per model, e.g. ``{"unet": {"AttnProcessor2_0": 140}}``."""
    counts = {}
    for name in ("unet", "vae"):
        processors = getattr(getattr(pipe, name, None), "attn_processors", None)
        if processors:
            counts[name] = dict(Counter(type(p).__name__ for p in processors.values()))
    return counts


def use_sdpa(pipe) -> bool:
    """Route every UNet and VAE attention layer through PyTorch SDPA.

    Returns True if any processor had to be replaced.
    """
    from diffusers.models.attention_processor import AttnProcessor2_0

    changed = False
    for name, classes in attention_processors(pipe).items():
        if set(classes) != {"AttnProcessor2_0"}:
            getattr(pipe, name).set_attn_processor(AttnProcessor2_0())
            changed = True
    return changed
