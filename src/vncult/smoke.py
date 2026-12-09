"""Phase 0 smoke test: render one SDXL image on the GPU and record how long it takes.

    python -m vncult.smoke

Writes reports/env/smoke_sdxl.png and reports/env/smoke_report.json. Exits with status
1 if CUDA is missing or the image comes out blank (usually a sign of NaNs).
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

from vncult.sdxl import SDXL_BASE

DEFAULT_PROMPT = (
    "a photograph of a woman wearing an áo dài in Hội An, paper lanterns, golden hour, 35mm"
)
DEFAULT_NEGATIVE = "lowres, blurry, deformed, watermark, text"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 0 SDXL smoke test.")
    p.add_argument("--model", default=SDXL_BASE)
    p.add_argument("--variant", default="fp16",
                   help='weights variant to download; "none" for the full-precision files')
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--size", type=int, default=1024, help="image height and width in pixels")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=2, help="timed runs after one short warm-up")
    p.add_argument("--out-dir", type=Path, default=Path("reports/env"))
    args = p.parse_args(argv)
    if args.runs < 1 or args.steps < 2:
        p.error("--runs must be at least 1 and --steps at least 2")
    return args


def generate_timed(pipe, args: argparse.Namespace, steps: int):
    """Generate one image and time the stages: setup + first step, each step, VAE decode."""
    import torch

    step_ends: list[float] = []

    def on_step_end(_pipe, _step, _timestep, callback_kwargs):
        torch.cuda.synchronize()
        step_ends.append(time.perf_counter())
        return callback_kwargs

    # A CPU generator gives the same starting noise on any GPU, which Phase 1 relies on.
    generator = torch.Generator("cpu").manual_seed(args.seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    image = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=steps,
        guidance_scale=args.guidance,
        height=args.size,
        width=args.size,
        generator=generator,
        callback_on_step_end=on_step_end,
    ).images[0]
    torch.cuda.synchronize()
    end = time.perf_counter()

    step_s = [b - a for a, b in itertools.pairwise(step_ends)]
    median_step = statistics.median(step_s)
    timing = {
        "total_s": round(end - start, 3),
        "median_step_s": round(median_step, 4),
        "it_per_s": round(1 / median_step, 3),
        "text_encode_and_first_step_s": round(step_ends[0] - start, 3),
        "vae_decode_s": round(end - step_ends[-1], 3),
    }
    return image, timing


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    import diffusers
    import numpy as np
    import torch
    import transformers

    from vncult.sdxl import attention_processors, load_sdxl, use_sdpa

    if not torch.cuda.is_available():
        print("CUDA is not available. Run `python -m vncult.envcheck` to see why.", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} (the first run downloads about 7 GB)...")
    t0 = time.perf_counter()
    pipe = load_sdxl(args.model, variant=None if args.variant.lower() == "none" else args.variant)
    load_s = time.perf_counter() - t0

    default_processors = attention_processors(pipe)
    sdpa_forced = use_sdpa(pipe)
    processors = attention_processors(pipe)
    print(f"Attention processors by default: {default_processors}")
    if sdpa_forced:
        print(f"Switched to SDPA: {processors}")

    print("Warm-up run (2 steps)...")
    t0 = time.perf_counter()
    generate_timed(pipe, args, steps=2)
    warmup_s = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats()
    pil_images, runs = [], []
    for i in range(args.runs):
        image, timing = generate_timed(pipe, args, args.steps)
        pil_images.append(image)
        runs.append(timing)
        print(f"Run {i + 1}/{args.runs}: {timing['total_s']:.1f} s/image, "
              f"{timing['it_per_s']:.2f} it/s")
    peak_gib = torch.cuda.max_memory_allocated() / 2**30

    image_path = args.out_dir / "smoke_sdxl.png"
    pil_images[0].save(image_path)
    images = [np.asarray(img) for img in pil_images]
    pixel_std = float(images[0].std())
    blank = pixel_std < 2.0
    max_diff = max((int(np.abs(img.astype(np.int16) - images[0]).max()) for img in images[1:]),
                   default=None)

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    seconds_per_image = statistics.median(r["total_s"] for r in runs)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "passed": not blank,
        "model": args.model,
        "variant": args.variant,
        "dtype": "bfloat16",
        "scheduler": type(pipe.scheduler).__name__,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "seed": args.seed,
        "steps": args.steps,
        "guidance_scale": args.guidance,
        "size": [args.size, args.size],
        "attention_processors_default": default_processors,
        "attention_processors_used": processors,
        "sdpa_forced": sdpa_forced,
        "load_s": round(load_s, 1),
        "warmup_s": round(warmup_s, 1),
        "runs": runs,
        "seconds_per_image": round(seconds_per_image, 2),
        "it_per_s": round(statistics.median(r["it_per_s"] for r in runs), 3),
        "peak_memory_gib": round(peak_gib, 2),
        "image": str(image_path),
        "image_pixel_std": round(pixel_std, 2),
        "max_pixel_diff_between_runs": max_diff,
        "gpu": {"name": props.name, "capability": f"{props.major}.{props.minor}"},
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
        },
        "machine": platform.machine(),
    }
    report_path = args.out_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    used = ", ".join(sorted({c for counts in processors.values() for c in counts}))
    print()
    if blank:
        print(f"FAILED: the image is blank (pixel std {pixel_std:.2f}), usually a sign of NaNs.")
    else:
        print("SDXL smoke test passed")
    print(f"  image:             {image_path}")
    print(f"  seconds per image: {seconds_per_image:.1f} ({args.steps} steps, "
          f"{args.size}x{args.size}, median of {args.runs})")
    print(f"  denoising speed:   {report['it_per_s']:.2f} it/s")
    print(f"  peak GPU memory:   {peak_gib:.1f} GiB")
    print(f"  attention:         {used}")
    if max_diff is not None:
        print(f"  same seed, max pixel difference between runs: {max_diff}")
    print(f"  report:            {report_path}")
    return 1 if blank else 0


if __name__ == "__main__":
    sys.exit(main())
