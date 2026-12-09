"""Checks before a long run, and the model downloads both phases need.

    python -m vncult.preflight contact                 # is VNCULT_WIKIMEDIA_CONTACT usable?
    python -m vncult.preflight check                   # contact, disk space and the GPU
    python -m vncult.preflight check --phases 2 --smoke
    python -m vncult.preflight prefetch                # download every model now

``check`` works out the disk space each phase still needs: the models not yet in the
Hugging Face cache, the renders not yet made, and the Commons images not yet downloaded.
It adds them up per disk, since the cache and the repo can sit on different ones. It also
reports the GPU memory free and the other processes using the GPU. It exits with 74 when
a disk is too small, and with 75 when the GPU is busy under VNCULT_GPU_POLICY=fail
(see ``vncult.resources``). It exits with 1 when the Wikimedia contact is set but unusable.

``prefetch`` downloads the models up front, so a failed download shows up before hours of
other work rather than in the middle of them.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from vncult.resources import (
    EXIT_GPU_BUSY,
    EXIT_NO_DISK,
    GB,
    disk_free,
    ensure_disk,
    existing_ancestor,
    exit_on_resource_error,
    gpu_policy,
    gpu_wait_seconds,
    min_free_disk,
)

SDXL_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
# Download sizes in GB, from the Hugging Face API (December 2026). SDXL counts only the
# fp16 files that generate.py loads.
DOWNLOAD_GB = {
    SDXL_REPO: 6.94,
    "Qwen/Qwen3-VL-8B-Instruct": 17.55,
    "Qwen/Qwen3-VL-2B-Instruct": 4.27,
    "openai/clip-vit-large-patch14": 1.71,
    "Falconsai/nsfw_image_detection": 0.34,
}
UNKNOWN_MODEL_GB = 20.0
# What transformers loads: weights, configs, tokenizer and chat template. The CLIP repo
# also holds PyTorch .bin, TensorFlow and Flax copies of its weights; those are skipped.
TRANSFORMERS_FILES = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"]
PHASE2_EXTRA_BYTES = 500 * 10**6  # caches, manifests, contact sheets, datasheet figures
PHASE1_EXTRA_BYTES = 100 * 10**6  # gallery figures
SMOKE_LIMIT = 4  # images per concept in the Phase 2 smoke test


@dataclass(frozen=True)
class Model:
    repo: str
    phase: int
    purpose: str
    loader: str  # "diffusers" or "transformers"

    @property
    def download_bytes(self) -> int:
        return int(DOWNLOAD_GB.get(self.repo, UNKNOWN_MODEL_GB) * GB)


@dataclass
class Need:
    what: str
    path: Path
    bytes: int


def hf_cache_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def cached_bytes(repo: str, cache: Path | None = None) -> int:
    """Bytes of ``repo`` already in the Hugging Face cache, partial downloads included."""
    blobs = (cache or hf_cache_dir()) / f"models--{repo.replace('/', '--')}" / "blobs"
    if not blobs.is_dir():
        return 0
    return sum(f.stat().st_size for f in blobs.iterdir() if f.is_file())


def missing_bytes(model: Model, cache: Path | None = None) -> int:
    return max(0, model.download_bytes - cached_bytes(model.repo, cache))


def phase2_config(path: Path) -> dict:
    from vncult.data.manifest import load_config

    return load_config(path)


def models_for(phases: set[int], device: str, cfg: dict | None) -> list[Model]:
    models = []
    if 1 in phases:
        models.append(Model(SDXL_REPO, 1, "renders", "diffusers"))
    if 2 in phases and cfg is not None:
        caption = cfg["caption"]["model" if device.startswith("cuda") else "cpu_model"]
        models += [
            Model(cfg["clip_model"], 2, "dedupe and filter", "transformers"),
            Model(cfg["filter"]["nsfw_model"], 2, "NSFW filter", "transformers"),
            Model(caption, 2, "captions", "transformers"),
        ]
    return models


def phase1_missing_renders(out_dir: Path, smoke: bool) -> tuple[int, int]:
    """(renders not made yet, renders in the run)."""
    from vncult.eval.prompts import load_prompt_set

    prompts = load_prompt_set()
    jobs = prompts.jobs(["ao_dai"], ["scene"], [0]) if smoke else prompts.jobs(None, None, None)
    missing = sum(not (out_dir / f"{j.relpath}.png").exists() for j in jobs)
    return missing, len(jobs)


def phase2_missing_images(cfg: dict, data_root: Path, smoke: bool) -> int:
    """Upper bound on the Commons images still to download."""
    per_concept = SMOKE_LIMIT if smoke else cfg["commons"]["max_candidates_per_concept"]
    images = data_root / "raw" / "images"
    have = sum(1 for _ in images.iterdir()) if images.is_dir() else 0
    return max(0, per_concept * len(cfg["concepts"]) - have)


def disk_needs(phases: set[int], models: list[Model], *, out_dir: Path, data_root: Path,
               cfg: dict | None, smoke: bool) -> list[Need]:
    from vncult.data.fetch_commons import IMAGE_BYTES
    from vncult.infer.generate import PNG_BYTES

    cache = hf_cache_dir()
    needs = [Need(f"model {m.repo}", cache, missing_bytes(m, cache)) for m in models]
    if 1 in phases:
        missing, total = phase1_missing_renders(out_dir, smoke)
        needs.append(Need(f"Phase 1: {missing} of {total} renders", out_dir,
                          missing * PNG_BYTES + (0 if smoke else PHASE1_EXTRA_BYTES)))
    if 2 in phases and cfg is not None:
        missing = phase2_missing_images(cfg, data_root, smoke)
        needs.append(Need(f"Phase 2: up to {missing} images, caches and reports", data_root,
                          missing * IMAGE_BYTES + PHASE2_EXTRA_BYTES))
    return needs


def mount_point(path: Path) -> Path:
    path = existing_ancestor(path)
    dev = os.stat(path).st_dev
    while path.parent != path and os.stat(path.parent).st_dev == dev:
        path = path.parent
    return path


def group_by_disk(needs: list[Need], free_fn=disk_free) -> list[dict]:
    """One entry per file system: what goes on it, the space needed, and the space free."""
    disks: dict[int, dict] = {}
    for need in needs:
        anchor = existing_ancestor(need.path)
        disk = disks.setdefault(os.stat(anchor).st_dev, {
            "path": mount_point(anchor), "free": free_fn(anchor), "need": 0, "items": []})
        disk["need"] += need.bytes
        disk["items"].append(need)
    return list(disks.values())


def _gb(n: int) -> str:
    return f"{n / GB:.1f} GB"


def report_contact() -> tuple[str, str]:
    """(status, detail) for VNCULT_WIKIMEDIA_CONTACT."""
    from vncult.data.fetch_commons import CONTACT_ENV, contact_kind, contact_problem, user_agent

    contact = os.environ.get(CONTACT_ENV, "").strip()
    problem = contact_problem(contact)
    if not contact:
        return "WARN", (f"{CONTACT_ENV} is not set: Commons allows 9 API requests and 20 "
                        "downloads a minute instead of 150 and 100, so fetching takes about "
                        "an hour longer")
    if problem:
        return "FAIL", f"{CONTACT_ENV}={contact!r} is unusable: {problem}"
    agent, _ = user_agent()
    return "PASS", f"{contact_kind(contact)}; User-Agent: {agent}"


def report_gpu(phases: set[int], device: str, models: list[Model]) -> tuple[str, str]:
    """(status, detail) for the GPU: memory free against what the largest model needs."""
    import torch

    from vncult.data.caption import vlm_gpu_need
    from vncult.infer.generate import SDXL_GPU_NEED
    from vncult.resources import gpu_status
    from vncult.sdxl import resolve_device

    device = resolve_device(device)
    if not device.startswith("cuda"):
        return "WARN", (f"no CUDA GPU (device {device}, torch {torch.__version__}): the "
                        "models run on the CPU, which takes many hours")
    needs = []
    if 1 in phases:
        needs.append(("SDXL", SDXL_GPU_NEED))
    needs += [(m.repo, vlm_gpu_need(m.repo)) for m in models if m.purpose == "captions"]
    what, need = max(needs, key=lambda n: n[1]) if needs else ("nothing", 0)
    status = gpu_status(device)
    detail = (f"{torch.cuda.get_device_name()}: {status.describe()}. The largest model, "
              f"{what}, needs {_gb(need)}.")
    if status.others is None:
        detail += " (nvidia-smi unavailable: other GPU processes not listed)"
    policy = gpu_policy()
    if status.free >= need:
        return ("WARN" if status.others else "PASS"), detail + (
            " Other processes will slow the run down." if status.others else "")
    if policy == "fail":
        return "FAIL", detail + " Not enough free, and VNCULT_GPU_POLICY=fail."
    return "WARN", detail + (f" Not enough free now: each step waits up to "
                             f"{gpu_wait_seconds() / 60:.0f} min (VNCULT_GPU_POLICY={policy}).")


def print_rows(rows: list[tuple[str, str, str]]) -> None:
    width = max(len(name) for _, name, _ in rows)
    print("-" * 78)
    for status, name, detail in rows:
        print(f"{status:<5} {name:<{width}}  {detail}")
    print("-" * 78, flush=True)


def cmd_contact(args: argparse.Namespace) -> int:
    status, detail = report_contact()
    print_rows([(status, "Wikimedia contact", detail)])
    return 1 if status == "FAIL" else 0


def cmd_check(args: argparse.Namespace) -> int:
    phases = parse_phases(args.phases)
    cfg = phase2_config(args.config) if 2 in phases else None
    device = args.device
    if device == "auto":
        from vncult.sdxl import resolve_device

        device = resolve_device(device)
    models = models_for(phases, device, cfg)
    data_root = args.data_root or Path("data/smoke" if args.smoke else "data")
    rows = []
    if 2 in phases:
        rows.append(("Wikimedia contact", *report_contact()))
    reserve = min_free_disk()
    disk_ok = True
    needs = disk_needs(phases, models, out_dir=args.out_dir, data_root=data_root, cfg=cfg,
                       smoke=args.smoke)
    for disk in group_by_disk(needs):
        ok = disk["free"] - disk["need"] >= reserve
        disk_ok &= ok
        items = "; ".join(f"{n.what} {_gb(n.bytes)}" for n in disk["items"]
                          if n.bytes >= 0.05 * GB)
        rows.append((f"Disk {disk['path']}", "PASS" if ok else "FAIL",
                     f"needs {_gb(disk['need'])} + {_gb(reserve)} kept free, has "
                     f"{_gb(disk['free'])}" + (f" ({items})" if items else "")))
    gpu_status_text = None
    if phases & {1, 2}:
        gpu_status_text, detail = report_gpu(phases, device, models)
        rows.append(("GPU", gpu_status_text, detail))
    print(f"\nPreflight: phases {', '.join(map(str, sorted(phases)))}"
          f"{' (smoke test)' if args.smoke else ''}")
    print_rows([(s, n, d) for n, s, d in rows])
    if not disk_ok:
        print("Not enough disk space. Free some, or point the Hugging Face cache at a bigger "
              "disk (export HF_HOME=/path/to/disk/huggingface), then run again.")
        return EXIT_NO_DISK
    if gpu_status_text == "FAIL":
        return EXIT_GPU_BUSY
    if any(s == "FAIL" for n, s, d in rows):
        return 1
    return 0


def download(model: Model) -> None:
    if model.loader == "diffusers":
        from diffusers import DiffusionPipeline

        # Exactly the files generate.py loads: the fp16 safetensors and the configs.
        DiffusionPipeline.download(model.repo, variant="fp16", use_safetensors=True)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(model.repo, allow_patterns=TRANSFORMERS_FILES)


def cmd_prefetch(args: argparse.Namespace) -> int:
    phases = parse_phases(args.phases)
    cfg = phase2_config(args.config) if 2 in phases else None
    device = args.device
    if device == "auto":
        from vncult.sdxl import resolve_device

        device = resolve_device(device)
    cache = hf_cache_dir()
    models = models_for(phases, device, cfg)
    print(f"Models for phases {', '.join(map(str, sorted(phases)))} -> {cache}", flush=True)
    for m in models:
        missing = missing_bytes(m, cache)
        if missing < 0.05 * GB:  # the sizes in DOWNLOAD_GB are rounded
            missing = 0
            print(f"  {m.repo} ({m.purpose}): in the cache", flush=True)
        else:
            print(f"  {m.repo} ({m.purpose}): downloading about {_gb(missing)}", flush=True)
        ensure_disk(cache, missing, f"downloading {m.repo}")
        t0 = time.perf_counter()
        download(m)
        if missing:
            print(f"  {m.repo}: done in {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


def parse_phases(text: str) -> set[int]:
    phases = {int(p) for p in text.replace(" ", "").split(",") if p}
    if not phases or not phases <= {1, 2}:
        raise SystemExit(f"--phases {text!r}: expected 1, 2 or 1,2")
    return phases


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    from vncult.data.manifest import DEFAULT_CONFIG

    p = argparse.ArgumentParser(description="Checks before a long run; model downloads.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("contact", help="check VNCULT_WIKIMEDIA_CONTACT")
    for name, text in (("check", "contact, disk space and GPU"),
                       ("prefetch", "download every model the phases need")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--phases", default="1,2", help="1, 2 or 1,2 (default)")
        s.add_argument("--device", default="auto", help="auto, cuda, xpu or cpu")
        s.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Phase 2 config")
        if name == "check":
            s.add_argument("--smoke", action="store_true", help="size the smoke test instead")
            s.add_argument("--out-dir", type=Path, default=Path("outputs/base"),
                           help="Phase 1 render directory")
            s.add_argument("--data-root", type=Path,
                           help="Phase 2 data root (default: data, or data/smoke with --smoke)")
    return p.parse_args(argv)


@exit_on_resource_error
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {"contact": cmd_contact, "check": cmd_check, "prefetch": cmd_prefetch}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
