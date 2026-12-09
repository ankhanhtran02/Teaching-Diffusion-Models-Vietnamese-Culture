"""GPU environment check.

Checks the GPU, the CUDA build of PyTorch, bf16 and SDPA attention kernels, the
Hugging Face cache, and every package the project needs. Run it on the GPU machine, in
the project container or the venv (scripts/run_gb10.sh runs it before every run):

    python -m vncult.envcheck

It prints a PASS/WARN/FAIL table, writes reports/env/env_report.json, and exits with
status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"
GIB = 2**30

# (import name, distribution name): every package the plan uses. The check requires all
# of them to install on this machine, even those first used in later phases.
PACKAGES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("diffusers", "diffusers"),
    ("transformers", "transformers"),
    ("peft", "peft"),
    ("accelerate", "accelerate"),
    ("safetensors", "safetensors"),
    ("huggingface_hub", "huggingface_hub"),
    ("datasets", "datasets"),
    ("torchmetrics", "torchmetrics"),
    ("torch_fidelity", "torch-fidelity"),
    ("open_clip", "open_clip_torch"),
    ("imagehash", "ImageHash"),
    ("cv2", "opencv-python-headless"),
    ("gradio", "gradio"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("yaml", "PyYAML"),
    ("PIL", "pillow"),
    ("matplotlib", "matplotlib"),
    ("tensorboard", "tensorboard"),
]


@dataclass
class Check:
    name: str
    status: str
    detail: str


def _short(exc: BaseException, limit: int = 200) -> str:
    text = f"{type(exc).__name__}: {exc}".strip().splitlines()[0]
    return text if len(text) <= limit else text[: limit - 3] + "..."


_ARCH_RE = re.compile(r"^(sm|compute)_(\d+)([af]?)$")


def arch_support(major: int, minor: int, arch_list: list[str]) -> str | None:
    """How a torch build covers a GPU of compute capability ``major.minor``.

    Returns "native" if the build ships a compatible cubin, "ptx" if it only ships PTX
    that the driver must JIT-compile, and None if neither. A plain ``sm_XY`` cubin runs on
    any GPU with the same major version and an equal or higher minor version; an
    arch-specific ``sm_XYa`` cubin runs only on exactly X.Y.
    """
    has_ptx = False
    for arch in arch_list:
        match = _ARCH_RE.match(arch)
        if not match:
            continue
        kind, num, suffix = match.groups()
        a_major, a_minor = int(num[:-1] or 0), int(num[-1])
        if kind == "sm":
            if suffix == "a":
                if (a_major, a_minor) == (major, minor):
                    return "native"
            elif a_major == major and a_minor <= minor:
                return "native"
        elif (a_major, a_minor) <= (major, minor):
            has_ptx = True
    return "ptx" if has_ptx else None


def check_platform(checks: list[Check], info: dict) -> None:
    info["platform"] = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    checks.append(
        Check(
            "Platform",
            INFO,
            f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        )
    )


def check_torch_cuda(checks: list[Check], info: dict) -> bool:
    """Returns True if CUDA is usable, so the GPU checks can run."""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - report any import failure
        checks.append(Check("PyTorch import", FAIL, _short(exc)))
        return False

    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    info["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda, "cudnn": cudnn}
    if not torch.cuda.is_available():
        checks.append(
            Check(
                "CUDA available",
                FAIL,
                "torch.cuda.is_available() is False: this torch build is CPU-only, "
                "or the container was started without --gpus all.",
            )
        )
        return False

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    major, minor = props.major, props.minor
    archs = torch.cuda.get_arch_list()
    info["gpu"] = {
        "name": props.name,
        "capability": f"{major}.{minor}",
        "device_count": torch.cuda.device_count(),
        "torch_arch_list": archs,
    }
    checks.append(
        Check(
            "CUDA available",
            PASS,
            f"{props.name}, compute capability {major}.{minor}, "
            f"torch {torch.__version__}, CUDA {torch.version.cuda}",
        )
    )

    support = arch_support(major, minor, archs)
    if support == "native":
        checks.append(Check("Kernels for this GPU", PASS, f"torch ships cubins for sm_{major}{minor}"))
    elif support == "ptx":
        checks.append(
            Check(
                "Kernels for this GPU",
                WARN,
                f"only PTX covers sm_{major}{minor}, so kernels are JIT-compiled on first use "
                "(slow start). A newer PyTorch build or base image may ship native kernels.",
            )
        )
    else:
        checks.append(
            Check(
                "Kernels for this GPU",
                FAIL,
                f"this torch build has no kernels for sm_{major}{minor} (built for: "
                f"{' '.join(archs)}). Install a newer PyTorch build or NGC base image.",
            )
        )
    return True


def check_bf16_and_memory(checks: list[Check], info: dict) -> None:
    import torch

    bf16 = torch.cuda.is_bf16_supported()
    checks.append(
        Check(
            "bf16 support",
            PASS if bf16 else FAIL,
            "supported" if bf16 else "not supported; the project trains and samples in bf16",
        )
    )

    free, total = torch.cuda.mem_get_info()
    info["gpu"]["memory_free_gib"] = round(free / GIB, 1)
    info["gpu"]["memory_total_gib"] = round(total / GIB, 1)
    detail = f"{free / GIB:.1f} GiB free of {total / GIB:.1f} GiB"
    status = PASS
    if total < 24 * GIB:
        status = WARN
        detail += " (SDXL LoRA training wants at least ~24 GiB)"
    checks.append(Check("GPU memory", status, detail))


def check_matmul(checks: list[Check]) -> None:
    import torch

    try:
        a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        out = (a @ b).float()
        ref = a.float() @ b.float()
        rel = ((out - ref).norm() / ref.norm()).item()
        ok = rel < 2e-2
        checks.append(
            Check("bf16 matmul", PASS if ok else FAIL, f"relative error {rel:.1e} vs fp32")
        )
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("bf16 matmul", FAIL, _short(exc)))


def _time_cuda_ms(fn, iters: int = 10) -> float:
    import torch

    fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def check_sdpa(checks: list[Check], info: dict) -> None:
    """Try each SDPA backend on SDXL-shaped attention and compare it with an fp32 reference."""
    import torch
    import torch.nn.functional as F

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        checks.append(
            Check("SDPA backends", WARN, "torch.nn.attention is missing (torch < 2.3); not tested")
        )
        return

    # SDXL at 1024x1024: a 64x64 grid of latent tokens, 10 heads of 64 dims, 77 text tokens.
    gen = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    q = rand(2, 10, 4096, 64)
    cases = {"self": (rand(2, 10, 4096, 64), rand(2, 10, 4096, 64)),
             "cross": (rand(2, 10, 77, 64), rand(2, 10, 77, 64))}

    def reference(k, v):
        scores = (q.float() @ k.float().transpose(-1, -2)) / q.shape[-1] ** 0.5
        return torch.softmax(scores, dim=-1) @ v.float()

    refs = {name: reference(k, v) for name, (k, v) in cases.items()}
    k_self, v_self = cases["self"]

    def self_attention():
        return F.scaled_dot_product_attention(q, k_self, v_self)

    results: dict[str, dict] = {}
    for backend_name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        backend = getattr(SDPBackend, backend_name, None)
        if backend is None:
            results[backend_name] = {"ok": False, "error": "not in this torch version"}
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with sdpa_kernel([backend]):
                    err = max(
                        (F.scaled_dot_product_attention(q, k, v).float() - refs[name]).abs().max().item()
                        for name, (k, v) in cases.items()
                    )
                    ms = _time_cuda_ms(self_attention)
                results[backend_name] = {
                    "ok": err < 2e-2,
                    "max_abs_err": round(err, 5),
                    "self_attn_ms": round(ms, 3),
                }
            except RuntimeError as exc:
                # torch explains why a backend was skipped through warnings; keep the first few.
                reason = " | ".join(str(w.message).strip().splitlines()[0]
                                    for w in caught[:3] if str(w.message).strip())
                results[backend_name] = {"ok": False, "error": (reason or _short(exc))[:300]}

    default_ms = _time_cuda_ms(self_attention)
    info["sdpa"] = {"backends": results, "default_dispatch_self_attn_ms": round(default_ms, 3)}

    fused = [n for n in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION")
             if results[n].get("ok")]
    timings = ", ".join(f"{n.split('_')[0].lower()} {results[n]['self_attn_ms']:.2f} ms"
                        for n in results if results[n].get("ok"))
    if fused:
        checks.append(Check("SDPA attention", PASS, f"working backends: {timings}; "
                                                    f"default dispatch {default_ms:.2f} ms"))
    elif results["MATH"].get("ok"):
        checks.append(Check("SDPA attention", WARN, "only the math backend works: correct but "
                                                    "slow and memory-hungry. Try a newer PyTorch build."))
    else:
        checks.append(Check("SDPA attention", FAIL, f"no SDPA backend works: {results}"))


def check_hf_cache(checks: list[Check], info: dict) -> None:
    try:
        from huggingface_hub import constants

        cache = Path(constants.HF_HUB_CACHE)
    except Exception:  # noqa: BLE001 - fall back to the documented default location
        cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    info["hf_cache"] = str(cache)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        probe = cache / f".vncult_write_test_{os.getpid()}"
        probe.write_text("ok")
        probe.unlink()
    except OSError as exc:
        checks.append(Check("Hugging Face cache", FAIL, f"{cache} is not writable: {_short(exc)}"))
        return
    free = shutil.disk_usage(cache).free
    detail = f"{cache} is writable, {free / GIB:.0f} GiB free"
    if free < 10 * GIB:
        status, detail = FAIL, detail + " (SDXL alone needs about 7 GB)"
    elif free < 60 * GIB:
        status, detail = WARN, detail + " (Phases 1 and 2 need about 27 GB of models; training needs more)"
    else:
        status = PASS
    checks.append(Check("Hugging Face cache", status, detail))


def check_packages(checks: list[Check], info: dict) -> None:
    versions: dict[str, str] = {}
    failed = 0
    for module_name, dist in PACKAGES:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - a broken install can raise anything
            checks.append(Check(f"import {module_name}", FAIL, f"{dist}: {_short(exc)}"))
            failed += 1
            continue
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[dist] = str(getattr(module, "__version__", "unknown"))
    info["packages"] = versions
    if not failed:
        checks.append(Check("Project packages", PASS, f"all {len(PACKAGES)} packages import"))


def check_pip(checks: list[Check], info: dict) -> None:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "check"],
            check=False, capture_output=True, text=True, timeout=300,
        )
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("pip check", WARN, f"could not run: {_short(exc)}"))
        return
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    info["pip_check"] = lines
    if proc.returncode == 0:
        checks.append(Check("pip check", PASS, "no broken requirements"))
    else:
        shown = "\n".join(lines[:5]) + ("\n..." if len(lines) > 5 else "")
        checks.append(
            Check("pip check", WARN, f"{len(lines)} broken requirement(s), full list in the report:\n{shown}")
        )


def print_table(checks: list[Check]) -> None:
    width = max(len(c.name) for c in checks)
    print("\nGPU environment check")
    print("-" * 78)
    for c in checks:
        first, *rest = c.detail.splitlines() or [""]
        print(f"{c.status:<5} {c.name:<{width}}  {first}")
        for line in rest:
            print(f"{'':<5} {'':<{width}}  {line}")
    print("-" * 78)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GPU environment check.")
    parser.add_argument("--out", type=Path, default=Path("reports/env/env_report.json"),
                        help="where to write the JSON report")
    parser.add_argument("--skip-pip-check", action="store_true", help="skip the slow pip check")
    args = parser.parse_args(argv)

    checks: list[Check] = []
    info: dict = {}
    check_platform(checks, info)
    if check_torch_cuda(checks, info):
        check_bf16_and_memory(checks, info)
        check_matmul(checks)
        check_sdpa(checks, info)
    check_hf_cache(checks, info)
    check_packages(checks, info)
    if not args.skip_pip_check:
        check_pip(checks, info)

    print_table(checks)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checks": [asdict(c) for c in checks],
        **info,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    n_fail = sum(c.status == FAIL for c in checks)
    n_warn = sum(c.status == WARN for c in checks)
    print(f"Result: {n_fail} FAIL, {n_warn} WARN. Report: {args.out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
