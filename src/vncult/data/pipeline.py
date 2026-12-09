"""Run the Phase 2 dataset pipeline, step by step, printing live progress.

    python -m vncult.data.pipeline                         # every step
    python -m vncult.data.pipeline --from filter           # filter and the steps after it
    python -m vncult.data.pipeline --only caption          # one step
    python -m vncult.data.pipeline --data-root data/smoke --limit-per-concept 4   # smoke test

Steps: fetch, dedupe, filter, caption, split, datasheet. Each saves its outputs before the
next starts (see ``vncult.data.manifest``), so a failed or interrupted run continues with
``--from <step>``. The long steps resume on their own too: downloads, embeddings and
captions are cached.

To keep a log while watching it live:

    python -m vncult.data.pipeline 2>&1 | tee data/pipeline.log

Each run records how it ended in ``data/processed/pipeline_status.json``. With
``--resume``, a run starts at the step that failed last time (if it lies in the chosen
range), so a retry after a full disk or a busy GPU skips the steps already done. Exit codes:
74 not enough disk space, 75 GPU unavailable (see ``vncult.resources``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from vncult.data import caption, datasheet, dedupe, fetch_commons, split
from vncult.data import filter as filter_step
from vncult.data.manifest import DEFAULT_ROOT, Paths, add_common_args, write_json
from vncult.data.util import fmt_duration, utf8_stdout
from vncult.resources import EXIT_GPU_BUSY, EXIT_NO_DISK, exit_on_resource_error, release_gpu

STAGES = {
    "fetch": fetch_commons.main,
    "dedupe": dedupe.main,
    "filter": filter_step.main,
    "caption": caption.main,
    "split": split.main,
    "datasheet": datasheet.main,
}
STATUS_FILE = "pipeline_status.json"
HINTS = {
    EXIT_NO_DISK: "not enough disk space: free some, then rerun with --resume",
    EXIT_GPU_BUSY: "the GPU was unavailable: rerun with --resume once it is free",
}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Phase 2 dataset pipeline.")
    add_common_args(p)
    p.add_argument("--from", dest="first", choices=STAGES, default="fetch")
    p.add_argument("--to", dest="last", choices=STAGES, default="datasheet")
    p.add_argument("--only", choices=STAGES, help="run just this step")
    p.add_argument("--resume", action="store_true",
                   help="start at the step that failed last time, if it is in the range")
    p.add_argument("--limit-per-concept", type=int, help="fetch: at most N images per concept")
    p.add_argument("--refresh", action="store_true", help="fetch: query Commons again")
    p.add_argument("--device", default="auto", help="models: auto, cuda, xpu or cpu")
    p.add_argument("--caption-model", help="caption: VLM id (default: the config's)")
    p.add_argument("--caption-dtype", default="auto", help="caption: model dtype")
    p.add_argument("--datasheet-out", type=Path,
                   help="datasheet directory (default: datasheet/, or <data-root>/datasheet "
                        "for another data root)")
    return p.parse_args(argv)


def stage_argv(name: str, args: argparse.Namespace) -> list[str]:
    argv = ["--config", str(args.config), "--data-root", str(args.data_root)]
    if name == "fetch":
        if args.limit_per_concept:
            argv += ["--limit-per-concept", str(args.limit_per_concept)]
        if args.refresh:
            argv.append("--refresh")
    if name in ("dedupe", "filter", "caption"):
        argv += ["--device", args.device]
    if name == "caption":
        argv += ["--dtype", args.caption_dtype]
        if args.caption_model:
            argv += ["--model", args.caption_model]
    if name == "datasheet":
        out = args.datasheet_out or (Path("datasheet") if args.data_root == DEFAULT_ROOT
                                     else args.data_root / "datasheet")
        argv += ["--out", str(out)]
    return argv


def resume_step(status: dict | None, names: list[str], first: str, last: str) -> str:
    """Where a --resume run starts: the step that failed last time, if it lies between
    ``first`` and ``last``; otherwise ``first``."""
    failed = (status or {}).get("failed_step")
    if failed in names and names.index(first) <= names.index(failed) <= names.index(last):
        return failed
    return first


def read_status(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@exit_on_resource_error
def main(argv: list[str] | None = None) -> int:
    utf8_stdout()
    args = parse_args(argv)
    names = list(STAGES)
    status_path = Paths(args.data_root).processed / STATUS_FILE
    first = args.first
    if args.resume and not args.only:
        status = read_status(status_path)
        first = resume_step(status, names, args.first, args.last)
        if first != args.first:
            print(f"Resuming at {first}: it failed last time (exit {status.get('exit_code')}, "
                  f"{status.get('time')}). Steps before it are done.", flush=True)
    chosen = [args.only] if args.only else names[names.index(first): names.index(args.last) + 1]
    timings: dict[str, float] = {}
    start = time.perf_counter()
    for n, name in enumerate(chosen, 1):
        print(f"\n===== step {n}/{len(chosen)}: {name} =====", flush=True)
        t0 = time.perf_counter()
        try:
            code = STAGES[name](stage_argv(name, args))
        except BaseException:  # a crash or Ctrl-C: record where, so --resume starts there
            write_json(status_path, {"status": "failed", "failed_step": name,
                                     "exit_code": None, "time": _now()})
            raise
        finally:
            release_gpu()  # the next step may need the memory this one's models held
        timings[name] = round(time.perf_counter() - t0, 1)
        print(f"===== {name} {'done' if code == 0 else f'FAILED (exit {code})'} in "
              f"{fmt_duration(timings[name])} =====", flush=True)
        if code != 0:
            write_json(status_path, {"status": "failed", "failed_step": name,
                                     "exit_code": code, "time": _now()})
            if code in HINTS:
                print(f"Stopped at {name}: {HINTS[code]}.", flush=True)
            return code
    total = time.perf_counter() - start
    print("\n===== pipeline finished =====", flush=True)
    for name, seconds in timings.items():
        print(f"  {name:<10} {fmt_duration(seconds):>8}", flush=True)
    print(f"  {'total':<10} {fmt_duration(total):>8}", flush=True)
    write_json(Paths(args.data_root).processed / "pipeline_timing.json",
               {"steps": timings, "total_seconds": round(total, 1)})
    write_json(status_path, {"status": "finished", "steps": chosen, "time": _now()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
