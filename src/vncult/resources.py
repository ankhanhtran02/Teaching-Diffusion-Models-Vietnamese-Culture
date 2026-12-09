"""Guards for long GPU runs: free disk space, other processes on the GPU, and GPU
out-of-memory errors. Phase 1 (``vncult.infer.generate``) and every Phase 2 step use them.

What happens in each case:

- **Not enough disk space.** Steps check before writing anything large (each downloaded
  image, each render). They stop with ``DiskSpaceError`` before the disk is actually full,
  so the operating system keeps some room. A write that fails with ENOSPC anyway is
  reported the same way, instead of being recorded as a failed file. Exit code 74.
- **Another process is using the GPU.** Before loading a model, a step checks how much
  GPU memory is free. Under the default policy, ``wait``, it waits for the memory it needs
  and prints the processes holding the GPU. Processes that leave enough memory only cost
  speed; the step warns and goes ahead.
- **Out of GPU memory mid-run** (say, another job started after the model loaded). The
  failed image or batch is retried after the GPU cache is released and memory is free
  again, up to three times. Then the step stops with exit code 75. Every step caches its
  finished work, so rerunning it resumes there.

On the GB10, CPU and GPU share one 128 GB memory. CUDA's free-memory figure leaves out page
cache that Linux can reclaim, so this module also reads MemAvailable from /proc/meminfo.

Settings, read from the environment so that every step sees the same ones:

    VNCULT_GPU_POLICY        wait (default): wait for enough free memory;
                             exclusive: also wait until no other process uses the GPU;
                             fail: stop at once (exit 75); ignore: skip the checks.
    VNCULT_GPU_WAIT_MIN      how long to wait for the GPU, in minutes (default 60)
    VNCULT_MIN_FREE_DISK_GB  free space to leave on every disk written to (default 2)
"""

from __future__ import annotations

import errno
import functools
import gc
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

GB = 10**9
EXIT_NO_DISK = 74  # sysexits EX_IOERR
EXIT_GPU_BUSY = 75  # sysexits EX_TEMPFAIL: try again later
POLICIES = ("wait", "exclusive", "fail", "ignore")
DISK_FULL_ERRNOS = {errno.ENOSPC, errno.EDQUOT}
OOM_MESSAGES = ("out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED",
                "cudaErrorMemoryAllocation")


class DiskSpaceError(RuntimeError):
    exit_code = EXIT_NO_DISK


class GpuBusyError(RuntimeError):
    exit_code = EXIT_GPU_BUSY


def log(message: str) -> None:
    print(f"[resources] {message}", flush=True)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"{name}={value!r} is not a number") from None


def min_free_disk() -> int:
    return int(_env_float("VNCULT_MIN_FREE_DISK_GB", 2.0) * GB)


def gpu_policy() -> str:
    policy = os.environ.get("VNCULT_GPU_POLICY", "wait").strip().lower() or "wait"
    if policy not in POLICIES:
        raise ValueError(f"VNCULT_GPU_POLICY={policy!r}; expected one of {', '.join(POLICIES)}")
    return policy


def gpu_wait_seconds() -> float:
    return _env_float("VNCULT_GPU_WAIT_MIN", 60.0) * 60


# --- disk ---------------------------------------------------------------------------------

def existing_ancestor(path: str | Path) -> Path:
    """``path`` itself, or its nearest parent that exists (for a directory not made yet)."""
    p = Path(path).absolute()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def disk_free(path: str | Path) -> int:
    return shutil.disk_usage(existing_ancestor(path)).free


def ensure_disk(path: str | Path, need: int = 0, what: str = "writing",
                free_fn: Callable[[Path], int] = disk_free) -> None:
    """Raise ``DiskSpaceError`` unless ``need`` bytes fit on ``path``'s disk with
    ``VNCULT_MIN_FREE_DISK_GB`` to spare."""
    reserve = min_free_disk()
    free = free_fn(existing_ancestor(path))
    if free - need < reserve:
        raise DiskSpaceError(
            f"not enough disk space for {what}: {existing_ancestor(path)} has "
            f"{free / GB:.2f} GB free, {need / GB:.2f} GB is needed and "
            f"{reserve / GB:.0f} GB is kept free (VNCULT_MIN_FREE_DISK_GB). Free some space "
            "and rerun the same command: finished work is kept.")


def is_disk_full(exc: BaseException | None) -> bool:
    """True if ``exc``, or an exception it was raised from, is 'no space left on device'."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, DiskSpaceError):
            return True
        if isinstance(exc, OSError) and exc.errno in DISK_FULL_ERRNOS:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def disk_full_error(path: str | Path, what: str) -> DiskSpaceError:
    free = disk_free(path)
    return DiskSpaceError(
        f"the disk filled up while {what}: {existing_ancestor(path)} has {free / GB:.2f} GB "
        "free. Free some space and rerun the same command: finished work is kept.")


# --- GPU ----------------------------------------------------------------------------------

def is_cuda(device) -> bool:
    return str(device).startswith("cuda")


@dataclass
class GpuProcess:
    pid: int
    name: str
    used_mb: float | None  # None where the driver can't say (the GB10's unified memory)

    def __str__(self) -> str:
        used = f", {self.used_mb / 1000:.1f} GB" if self.used_mb else ""
        return f"{Path(self.name).name} (pid {self.pid}{used})"


@dataclass
class GpuStatus:
    free: int
    total: int
    unified: bool
    others: list[GpuProcess] | None = field(default=None)  # None: could not list them

    def describe(self) -> str:
        kind = "unified CPU+GPU memory" if self.unified else "GPU memory"
        text = f"{self.free / GB:.1f} GB of {self.total / GB:.1f} GB {kind} free"
        if self.others:
            text += "; also on the GPU: " + ", ".join(str(p) for p in self.others)
        return text


def parse_compute_apps(text: str, own_pid: int) -> list[GpuProcess]:
    """Parse ``nvidia-smi --query-compute-apps=pid,process_name,used_memory
    --format=csv,noheader,nounits``, leaving out this process."""
    procs = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if pid == own_pid:
            continue
        try:
            used = float(parts[-1])
        except ValueError:  # "[N/A]" or "Not Supported"
            used = None
        procs.append(GpuProcess(pid, ",".join(parts[1:-1]), used))
    return procs


def other_gpu_processes() -> list[GpuProcess] | None:
    """Other processes with a CUDA context, from nvidia-smi; None if it can't be run.
    In a container, processes outside it may not be listed."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_compute_apps(out, os.getpid())


def meminfo(path: str = "/proc/meminfo") -> dict[str, int]:
    """/proc/meminfo in bytes; empty where there is none."""
    values = {}
    try:
        for line in Path(path).read_text().splitlines():
            m = re.match(r"(\w+):\s+(\d+)\s*kB", line)
            if m:
                values[m.group(1)] = int(m.group(2)) * 1024
    except OSError:
        pass
    return values


def gpu_status(device="cuda") -> GpuStatus:
    """Free and total memory on ``device``, and the other processes using the GPU."""
    import torch

    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    free, total = torch.cuda.mem_get_info(index)
    props = torch.cuda.get_device_properties(index)
    mem = meminfo()
    system_total = mem.get("MemTotal", 0)
    unified = bool(getattr(props, "is_integrated", False)) or (
        system_total > 0 and abs(total - system_total) < 0.1 * system_total)
    if unified and "MemAvailable" in mem:
        free = max(free, mem["MemAvailable"])
    # Memory this process's allocator holds but isn't using is free for this process.
    free += torch.cuda.memory_reserved(index) - torch.cuda.memory_allocated(index)
    return GpuStatus(free, total, unified, other_gpu_processes())


def wait_for_gpu(need: int, what: str, device="cuda", *, policy: str | None = None,
                 timeout: float | None = None, poll: float = 30.0,
                 status_fn: Callable[[], GpuStatus] | None = None,
                 sleep: Callable[[float], None] | None = None,
                 clock: Callable[[], float] | None = None) -> GpuStatus | None:
    """Return once ``need`` bytes of GPU memory are free (and, under the ``exclusive``
    policy, no other process uses the GPU). Raises ``GpuBusyError`` under the ``fail``
    policy, or when the wait runs out. Returns the last status (None off CUDA)."""
    policy = policy or gpu_policy()
    if not is_cuda(device) or policy == "ignore":
        return None
    timeout = gpu_wait_seconds() if timeout is None else timeout
    status_fn = status_fn or (lambda: gpu_status(device))
    sleep, clock = sleep or time.sleep, clock or time.monotonic
    start = clock()
    last_note = None
    while True:
        status = status_fn()
        enough = status.free >= need
        alone = not status.others
        if enough and (alone or policy != "exclusive"):
            if status.others:
                log(f"{what}: sharing the GPU, so this runs slower than alone. {status.describe()}")
            return status
        problem = (f"{what} needs {need / GB:.1f} GB" if not enough
                   else f"{what} waits for the GPU to itself (VNCULT_GPU_POLICY=exclusive)")
        waited = clock() - start
        if policy == "fail" or waited >= timeout:
            how = ("VNCULT_GPU_POLICY=fail" if policy == "fail"
                   else f"gave up after {waited / 60:.0f} min")
            raise GpuBusyError(f"GPU unavailable: {problem}; {status.describe()} ({how}). "
                               "Stop the other processes, or rerun later: finished work is kept.")
        if last_note is None or clock() - last_note >= 300:
            log(f"waiting for the GPU: {problem}; {status.describe()}. "
                f"Waiting up to {(timeout - waited) / 60:.0f} more min (VNCULT_GPU_WAIT_MIN).")
            last_note = clock()
        sleep(min(poll, max(1.0, timeout - waited)))


def is_oom(exc: BaseException) -> bool:
    """True for a CUDA out-of-memory error, whichever form torch raised it in."""
    if any(cls.__name__ == "OutOfMemoryError" for cls in type(exc).__mro__):
        return True
    return isinstance(exc, RuntimeError) and any(m in str(exc) for m in OOM_MESSAGES)


def release_gpu() -> None:
    """Free Python garbage and the CUDA cache, so other steps and processes get it back."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def retry_on_oom(fn: Callable, *, what: str, device, headroom: int, retries: int = 3,
                 policy: str | None = None, backoff: float = 15.0,
                 sleep: Callable[[float], None] | None = None,
                 status_fn: Callable[[], GpuStatus] | None = None):
    """Call ``fn``; after a GPU out-of-memory error, release the cache, wait until
    ``headroom`` bytes are free, and call it again, at most ``retries`` more times.
    ``fn`` must start from scratch on every call (fresh random generator, and so on)."""
    if not is_cuda(device):
        return fn()
    policy = policy or gpu_policy()
    sleep = sleep or time.sleep
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:  # only OOM is handled; anything else is re-raised
            if not is_oom(exc):
                raise
            message = str(exc).splitlines()[0][:200]
        # Out of the except block, so the traceback no longer pins the failed tensors.
        release_gpu()
        if attempt == retries or policy == "fail":
            raise GpuBusyError(
                f"out of GPU memory during {what} after {attempt + 1} tries ({message}). "
                "Another process is probably using the GPU; stop it or rerun later: "
                "finished work is kept.")
        log(f"out of GPU memory during {what} (try {attempt + 1} of {retries + 1}): {message}. "
            "Retrying once memory is free.")
        sleep(backoff * 2**attempt)
        wait_for_gpu(headroom, what, device, policy=policy, status_fn=status_fn, sleep=sleep)
    raise AssertionError("unreachable")


def gpu_need_for_params(billions: float, *, bytes_per_param: int = 2,
                        overhead: float = 4.0) -> int:
    """GPU memory for inference with a model of ``billions`` parameters: weights in bf16
    plus 15% and ``overhead`` GB for activations and the CUDA context."""
    return int((billions * bytes_per_param * 1.15 + overhead) * GB)


def params_from_model_id(model_id: str) -> float | None:
    """'Qwen/Qwen3-VL-8B-Instruct' -> 8.0; None when the id gives no size."""
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)[Bb](?![a-zA-Z])", model_id.split("/")[-1])
    return float(m.group(1)) if m else None


# --- entry points -------------------------------------------------------------------------

def exit_on_resource_error(main: Callable[..., int]) -> Callable[..., int]:
    """Wrap a ``main``: a disk-space or GPU problem prints one clear line and returns exit
    code 74 or 75 instead of a traceback. Other errors pass through unchanged."""

    @functools.wraps(main)
    def wrapper(*args, **kwargs) -> int:
        try:
            return main(*args, **kwargs)
        except (DiskSpaceError, GpuBusyError) as e:
            print(f"error: {e}", file=sys.stderr, flush=True)
            return e.exit_code
        except Exception as e:
            if is_disk_full(e):
                print(f"error: no space left on device: {e}. Free some space and rerun the "
                      "same command: finished work is kept.", file=sys.stderr, flush=True)
                return EXIT_NO_DISK
            if is_oom(e):
                print(f"error: out of GPU memory: {str(e).splitlines()[0][:300]}. Another "
                      "process is probably using the GPU; stop it or rerun later.",
                      file=sys.stderr, flush=True)
                return EXIT_GPU_BUSY
            raise

    return wrapper
