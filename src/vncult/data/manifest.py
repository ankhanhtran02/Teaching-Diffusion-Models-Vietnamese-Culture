"""Shared plumbing for the Phase 2 dataset pipeline: the config, where files go, and the
manifest snapshot that each step saves.

The steps run in order, and each one reads the snapshot the previous step saved:

    data/processed/steps/1_fetch/manifest.parquet    + report.json + the step's artifacts
    data/processed/steps/2_dedupe/manifest.parquet   ...
    data/processed/steps/3_filter/...
    data/processed/steps/4_caption/...
    data/processed/steps/5_split/...
    data/processed/manifest.parquet                   the final manifest (a copy of 5_split's)

So every intermediate result stays on disk, and any step can be rerun on its own.

Rows are never deleted. A step that rejects an image writes the reason into its own
``<step>_drop`` column, so the manifest accounts for every file that was ever listed, and the
datasheet can report why each one was left out.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from vncult.eval.prompts import DEFAULT_PROMPTS, load_prompt_set

if TYPE_CHECKING:
    import pandas as pd

STEPS = ("fetch", "dedupe", "filter", "caption", "split")
DROP_COLUMNS = ("fetch_drop", "dedupe_drop", "filter_drop")
DEFAULT_CONFIG = Path("configs/data.yaml")
DEFAULT_ROOT = Path("data")


class Paths:
    """Where the pipeline reads and writes, relative to one data root (default ``data/``)."""

    def __init__(self, root: str | Path = DEFAULT_ROOT):
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.cache = self.root / "cache"
        self.processed = self.root / "processed"
        self.manifest = self.processed / "manifest.parquet"

    def step_dir(self, step: str) -> Path:
        return self.processed / "steps" / f"{STEPS.index(step) + 1}_{step}"

    def image(self, relpath: str) -> Path:
        """The absolute path of an image whose manifest ``path`` is ``relpath``."""
        return self.root / relpath


def load_config(path: str | Path = DEFAULT_CONFIG, prompts: str | Path = DEFAULT_PROMPTS) -> dict:
    """Read configs/data.yaml and check it against the canonical prompt set.

    Adds ``name`` (the concept's display name, e.g. "áo dài") to every concept entry. Raises
    ``ValueError`` describing the first problem.
    """
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")  # noqa: TRY004
    for key in ("commons", "concepts", "clip_model", "dedupe", "filter", "caption", "split"):
        if key not in cfg:
            raise ValueError(f"{path}: {key!r} is missing")
    targets = {c.id: c for c in load_prompt_set(prompts).targets}
    concepts = cfg["concepts"]
    unknown = [cid for cid in concepts if cid not in targets]
    if unknown:
        raise ValueError(f"{path}: concepts {unknown} are not target concepts in {prompts}")
    for cid, entry in concepts.items():
        if not entry.get("categories") and not entry.get("searches"):
            raise ValueError(f"{path}: concept {cid!r} has no categories or searches")
        if not entry.get("clip_prompts") or not entry.get("gloss"):
            raise ValueError(f"{path}: concept {cid!r} needs clip_prompts and a gloss")
        entry["name"] = targets[cid].name
        entry.setdefault("searches", [])
        entry.setdefault("exclude_categories", [])
        entry.setdefault("confusions", [])
    return cfg


def active(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of the rows no step has dropped so far."""
    import pandas as pd

    mask = pd.Series(True, index=df.index)
    for col in DROP_COLUMNS:
        if col in df.columns:
            mask &= df[col].isna()
    return mask


def read_step(paths: Paths, step: str) -> pd.DataFrame:
    """The manifest snapshot that ``step`` saved."""
    import pandas as pd

    path = paths.step_dir(step) / "manifest.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist: run `python -m vncult.data.{_module(step)}` first"
        )
    return pd.read_parquet(path)


def read_previous(paths: Paths, step: str) -> pd.DataFrame:
    """The snapshot of the step before ``step``: the input of ``step``."""
    return read_step(paths, STEPS[STEPS.index(step) - 1])


def write_step(paths: Paths, step: str, df: pd.DataFrame, report: dict, seconds: float) -> Path:
    """Save ``step``'s manifest snapshot and report.json; returns the step directory.

    Rows are sorted by id, so rerunning a step on the same input saves the same manifest.
    The report gets the row counts, the per-concept count of images still in, and the timing.
    """
    out = paths.step_dir(step)
    out.mkdir(parents=True, exist_ok=True)
    df = df.sort_values("id", kind="stable").reset_index(drop=True)
    _atomic_parquet(df, out / "manifest.parquet")
    keep = active(df)
    full = {
        "step": step,
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "rows": len(df),
        "active": int(keep.sum()),
        "active_per_concept": {str(k): int(v) for k, v in
                               df[keep].groupby("concept").size().items()} if len(df) else {},
        **report,
    }
    write_json(out / "report.json", full)
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_jsonable) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _jsonable(obj):
    if hasattr(obj, "item"):  # numpy scalars
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def _module(step: str) -> str:
    return "fetch_commons" if step == "fetch" else step


def add_common_args(parser) -> None:
    """The arguments every step takes."""
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="data config YAML")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT,
                        help="root of raw/, cache/ and processed/ (default: data)")
