"""Render the canonical prompt set with SDXL (Phase 1: the base-model failure gallery).

    python -m vncult.infer.generate                              # everything: 136 images
    python -m vncult.infer.generate --concepts ao_dai --templates scene --seeds 0
    python -m vncult.infer.generate --dry-run                    # list what would render

Each image is written as ``<out-dir>/<concept>/<template>__seed<N>.png`` with a JSON
sidecar beside it recording the prompt, seed, every generation setting, the device and the
timing. An image whose sidecar already records the same settings is skipped, so an
interrupted run picks up where it stopped. Changing any setting re-renders that image.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from vncult.eval.prompts import DEFAULT_PROMPTS, GenerationParams, Job, load_prompt_set
from vncult.resources import (
    GB,
    ensure_disk,
    exit_on_resource_error,
    retry_on_oom,
    wait_for_gpu,
)
from vncult.sdxl import SDXL_BASE

# GPU memory for SDXL at 1024x1024 in bf16: about 7 GB of weights, the denoising
# activations for a CFG batch of two, and the VAE decode, which runs in fp32.
SDXL_GPU_NEED = 16 * GB
# What one render needs on top of the loaded weights (to retry after running out).
SDXL_HEADROOM = 8 * GB
# Disk per render: a 1024x1024 PNG is 1.2-1.8 MB; this leaves room.
PNG_BYTES = 3 * 10**6


def render_settings(
    job: Job,
    gen: GenerationParams,
    *,
    model: str,
    variant: str | None,
    dtype: str,
    text_encoder_dtype: str,
    prompt_set_version: int,
) -> dict:
    """Everything that determines the pixels of one render. Two renders with equal settings
    are interchangeable; the device is left out on purpose."""
    return {
        "prompt": job.prompt,
        "negative_prompt": gen.negative_prompt,
        "seed": job.seed,
        "model": model,
        "variant": variant,
        "lora": None,
        "dtype": dtype,
        "text_encoder_dtype": text_encoder_dtype,
        "scheduler": gen.scheduler,
        "steps": gen.steps,
        "guidance_scale": gen.guidance_scale,
        "height": gen.height,
        "width": gen.width,
        "prompt_set_version": prompt_set_version,
    }


def needs_render(sidecar: Path, settings: dict, force: bool = False) -> bool:
    """True unless ``sidecar`` exists, its image exists, and it records ``settings``."""
    if force or not sidecar.exists() or not sidecar.with_suffix(".png").exists():
        return True
    try:
        recorded = json.loads(sidecar.read_text(encoding="utf-8")).get("settings")
    except (OSError, ValueError):
        return True
    return recorded != settings


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render the canonical prompt set with SDXL.")
    p.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS, help="prompt-set YAML")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/base"))
    p.add_argument("--concepts", help="comma-separated concept ids (default: all)")
    p.add_argument("--templates", help="comma-separated template ids (default: all)")
    p.add_argument("--seeds", help="comma-separated seeds (default: the prompt set's)")
    p.add_argument("--model", default=SDXL_BASE)
    p.add_argument("--variant", default="fp16",
                   help='weights variant to download; "none" for the full-precision files')
    p.add_argument("--device", default="auto", help="auto, cuda, xpu or cpu")
    p.add_argument("--dtype", default="auto",
                   help="auto (bf16 on cuda, fp16 on xpu, fp32 on cpu), bfloat16, float16, float32")
    p.add_argument("--text-encoder-device", default="auto",
                   help="auto (the CPU when --device is xpu, else the same device), or a device")
    p.add_argument("--force", action="store_true", help="re-render images that are up to date")
    p.add_argument("--dry-run", action="store_true", help="list the jobs; load no model")
    return p.parse_args(argv)


def _split(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def _utf8_stdout() -> None:
    # On Windows, a piped stdout defaults to the ANSI code page, which can't print "Tết".
    for stream in (sys.stdout, sys.stderr):
        if (getattr(stream, "encoding", "") or "").lower().replace("-", "") != "utf8":
            try:
                stream.reconfigure(encoding="utf-8")
            except (AttributeError, ValueError):
                pass


def save_atomically(image, path: Path) -> None:
    """Write the PNG under a temporary name and rename it, so a write cut short (a full
    disk) never leaves a truncated image that a matching sidecar would mark as done."""
    tmp = path.with_name(path.name + ".part")
    try:
        image.save(tmp, format="PNG")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text_atomically(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@exit_on_resource_error
def main(argv: list[str] | None = None) -> int:
    _utf8_stdout()
    args = parse_args(argv)
    prompt_set = load_prompt_set(args.prompts)
    gen = prompt_set.generation
    try:
        seeds = [int(s) for s in _split(args.seeds)] if args.seeds else None
        jobs = prompt_set.jobs(_split(args.concepts), _split(args.templates), seeds)
    except (KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not jobs:
        print("Nothing to render: the filters matched no prompts.", file=sys.stderr)
        return 2
    variant = None if args.variant.lower() == "none" else args.variant

    if args.dry_run:
        for job in jobs:
            print(f"{job.relpath}: {job.prompt}")
        print(f"{len(jobs)} images, {gen.steps} steps each, {gen.width}x{gen.height}")
        return 0

    import diffusers
    import torch
    import transformers

    from vncult.sdxl import (
        PromptEncoder,
        default_dtype,
        device_name,
        load_sdxl,
        resolve_device,
        resolve_text_encoder_device,
        set_scheduler,
        synchronize,
        use_sdpa,
    )

    device = resolve_device(args.device)
    dtype = default_dtype(device) if args.dtype == "auto" else getattr(torch, args.dtype)
    dtype_name = str(dtype).removeprefix("torch.")
    te_device = resolve_text_encoder_device(device, args.text_encoder_device)
    te_dtype_name = dtype_name if te_device == device else (
        str(default_dtype(te_device)).removeprefix("torch."))

    def settings_for(job: Job) -> dict:
        return render_settings(job, gen, model=args.model, variant=variant, dtype=dtype_name,
                               text_encoder_dtype=te_dtype_name,
                               prompt_set_version=prompt_set.version)

    todo = [j for j in jobs
            if needs_render(args.out_dir / f"{j.relpath}.json", settings_for(j), args.force)]
    print(f"{len(jobs)} images selected, {len(jobs) - len(todo)} already up to date, "
          f"{len(todo)} to render")
    if not todo:
        return 0

    ensure_disk(args.out_dir, len(todo) * PNG_BYTES, f"{len(todo)} renders")
    gpu = wait_for_gpu(SDXL_GPU_NEED, "SDXL", device)
    te_note = "" if te_device == device else f", text encoders on {te_device} as {te_dtype_name}"
    print(f"Loading {args.model} on {device} ({device_name(device)}) as {dtype_name}{te_note}...")
    t0 = time.perf_counter()
    pipe = load_sdxl(args.model, variant=variant, dtype=dtype, device=device,
                     text_encoder_device=te_device)
    use_sdpa(pipe)
    scheduler_cls = set_scheduler(pipe, gen.scheduler)
    encode = PromptEncoder(pipe)
    print(f"Loaded in {time.perf_counter() - t0:.0f} s; scheduler {scheduler_cls}")

    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
    }
    step_ends: list[float] = []

    def on_step_end(_pipe, _step, _timestep, callback_kwargs):
        synchronize(device)
        step_ends.append(time.perf_counter())
        return callback_kwargs

    def render(job: Job):
        """One image from scratch: retrying after running out of memory starts here again."""
        step_ends.clear()
        # A CPU generator gives the same starting noise on every device.
        generator = torch.Generator("cpu").manual_seed(job.seed)
        synchronize(device)
        start = time.perf_counter()
        embeds = encode(job.prompt, gen.negative_prompt or None)
        image = pipe(
            **embeds,
            num_inference_steps=gen.steps,
            guidance_scale=gen.guidance_scale,
            height=gen.height,
            width=gen.width,
            generator=generator,
            callback_on_step_end=on_step_end,
        ).images[0]
        synchronize(device)
        return image, time.perf_counter() - start

    for i, job in enumerate(todo, 1):
        image_path = args.out_dir / f"{job.relpath}.png"
        ensure_disk(image_path.parent, PNG_BYTES, f"render {job.relpath}")
        image, seconds = retry_on_oom(lambda job=job: render(job), what=f"render {job.relpath}",
                                      device=device, headroom=SDXL_HEADROOM)
        step_s = [b - a for a, b in itertools.pairwise(step_ends)]
        median_step = statistics.median(step_s) if step_s else seconds

        image_path.parent.mkdir(parents=True, exist_ok=True)
        save_atomically(image, image_path)
        record = {
            "concept": job.concept.id,
            "concept_name": job.concept.name,
            "role": job.concept.role,
            "template": job.template,
            "settings": settings_for(job),
            "scheduler_class": scheduler_cls,
            "runtime": {
                "device": device,
                "device_name": device_name(device),
                "text_encoder_device": te_device,
                "seconds": round(seconds, 2),
                "median_step_s": round(median_step, 3),
                "first_in_session": i == 1,  # includes one-off kernel compilation
                # Other processes on the GPU when the model loaded: timings run slower.
                "gpu_shared_with": [str(p) for p in (gpu.others or [])] if gpu else [],
            },
            "versions": versions,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        # The sidecar is written last, so a half-finished image is re-rendered next time.
        write_text_atomically(image_path.with_suffix(".json"),
                              json.dumps(record, indent=2, ensure_ascii=False))
        print(f"[{i}/{len(todo)}] {job.relpath}: {seconds:.1f} s "
              f"({median_step:.2f} s/step) -> {image_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
