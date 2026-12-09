"""Helpers the dataset steps share: live progress lines, image loading, contact sheets, a
key-value cache that survives interruptions, and grouping by union-find."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

EXIF_ORIENTATION = 274
_SWAPS_AXES = {5, 6, 7, 8}  # EXIF orientations that rotate by 90 degrees


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


class Progress:
    """Print a progress line with the rate and an ETA, at most every ``every`` seconds and
    always for the last item. Lines go to stdout and are flushed, so a log file or a
    terminal watching it sees them as they happen.

        [caption] 120/950 (13%)  31.2 s/img  elapsed 1h02m  ETA 7h11m  ao_dai/123.jpg
    """

    def __init__(self, label: str, total: int, unit: str = "img", every: float = 10.0):
        self.label, self.total, self.unit, self.every = label, total, unit, every
        self.done = 0
        self.start = self._last = time.perf_counter()
        print(f"[{label}] starting: {total} {unit}", flush=True)

    def update(self, n: int = 1, note: str = "") -> None:
        self.done += n
        now = time.perf_counter()
        if now - self._last >= self.every or self.done >= self.total:
            self._last = now
            print(self.line(note), flush=True)

    def line(self, note: str = "") -> str:
        elapsed = time.perf_counter() - self.start
        pct = 100 * self.done / self.total if self.total else 100
        parts = [f"[{self.label}] {self.done}/{self.total} ({pct:.0f}%)"]
        if self.done:
            per = elapsed / self.done
            parts.append(f"{per:.2f} s/{self.unit}" if per >= 1 else f"{1 / per:.1f} {self.unit}/s")
            parts.append(f"elapsed {fmt_duration(elapsed)}")
            if self.done < self.total:
                parts.append(f"ETA {fmt_duration(per * (self.total - self.done))}")
        if note:
            parts.append(note)
        return "  ".join(parts)

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.start


def log(step: str, message: str) -> None:
    print(f"[{step}] {message}", flush=True)


def oriented_size(img: Image.Image) -> tuple[int, int]:
    """Width and height after applying the EXIF orientation, without decoding pixels."""
    w, h = img.size
    try:
        orientation = img.getexif().get(EXIF_ORIENTATION, 1)
    except Exception:  # noqa: BLE001 - broken EXIF is common and harmless here
        orientation = 1
    return (h, w) if orientation in _SWAPS_AXES else (w, h)


def load_rgb(path: str | Path, max_side: int | None = None) -> Image.Image:
    """Open an image upright in RGB. With ``max_side``, JPEGs are decoded at a reduced scale
    (much faster for 1920 px files) and the result fits within ``max_side``."""
    img = Image.open(path)
    if max_side and img.format == "JPEG":
        img.draft("RGB", (max_side, max_side))
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGBA").convert("RGB") if "A" in img.getbands() or img.mode == "P" \
            else img.convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


class JsonlCache:
    """A dict persisted as one JSON line per entry. ``set`` appends and flushes at once, so
    an interrupted run keeps everything finished before the interruption. A later line for
    the same key wins."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data: dict[str, object] = {}
        # A last line cut short (a crash or a full disk) has no newline; the next entry
        # must start on a line of its own, or it would be lost with the broken one.
        self._newline_first = False
        if self.path.exists():
            text = self.path.read_text(encoding="utf-8")
            self._newline_first = bool(text) and not text.endswith("\n")
            for line in text.splitlines():
                try:
                    entry = json.loads(line)
                except ValueError:  # a line cut short by an interruption
                    continue
                self.data[entry["key"]] = entry["value"]

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def set(self, key: str, value) -> None:
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as f:
            f.write("\n" + line if self._newline_first else line)
        self._newline_first = False


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> list[int]:
        """The group of every element, as the smallest index in the group."""
        return [self.find(i) for i in range(len(self.parent))]


def contact_sheet(
    rows: Sequence[Sequence[tuple[Path | None, Sequence[str]]]],
    out: Path,
    title: str = "",
    thumb: int = 220,
    max_cols: int = 8,
) -> Path | None:
    """Lay images out in a grid with a few lines of text under each, and save it as JPEG.

    ``rows`` is a list of rows, each a list of ``(image path, label lines)``; a row longer
    than ``max_cols`` wraps. Returns None (and writes nothing) when there are no images.
    """
    from vncult.eval.gallery import font

    grid: list[list[tuple[Path | None, Sequence[str]]]] = []
    for row in rows:
        for i in range(0, len(row), max_cols):
            grid.append(list(row[i : i + max_cols]))
    if not grid:
        return None
    small, big = font(12), font(18, bold=True)
    line_h, pad = 15, 6
    n_lines = max(len(lines) for row in grid for _, lines in row)
    cell_w, cell_h = thumb + pad, thumb + n_lines * line_h + 2 * pad
    cols = max(len(row) for row in grid)
    title_h = 34 if title else 0
    sheet = Image.new("RGB", (cols * cell_w + pad, title_h + len(grid) * cell_h + pad), "white")
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((pad, 8), title, fill=(20, 20, 20), font=big)
    for r, row in enumerate(grid):
        for c, (path, lines) in enumerate(row):
            x, y = pad + c * cell_w, title_h + pad + r * cell_h
            try:
                img = load_rgb(path, max_side=thumb) if path else None
            except Exception:  # noqa: BLE001 - show a grey cell for an unreadable file
                img = None
            if img is None:
                draw.rectangle((x, y, x + thumb, y + thumb), fill=(225, 225, 225))
            else:
                sheet.paste(img, (x + (thumb - img.width) // 2, y + (thumb - img.height) // 2))
            for i, text in enumerate(lines):
                draw.text((x, y + thumb + 2 + i * line_h), _fit(text, small, thumb),
                          fill=(40, 40, 40), font=small)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    return out


def _fit(text: str, fnt, width: int) -> str:
    if fnt.getlength(text) <= width:
        return text
    while text and fnt.getlength(text + "…") > width:
        text = text[:-1]
    return text + "…"


def size_problem(width: int, height: int, min_short_side: int, max_aspect: float) -> str | None:
    """Why an image of this size can't be used for SDXL training, or None if it can."""
    short, long = min(width, height), max(width, height)
    if short < min_short_side:
        return f"small:{width}x{height}"
    if long / short > max_aspect:
        return f"aspect:{long / short:.2f}"
    return None


def chunks(items: Sequence, size: int) -> Iterable[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def utf8_stdout() -> None:
    """Print Vietnamese text on consoles that default to another encoding (Windows)."""
    for stream in (sys.stdout, sys.stderr):
        if (getattr(stream, "encoding", "") or "").lower().replace("-", "") != "utf8":
            try:
                stream.reconfigure(encoding="utf-8")
            except (AttributeError, ValueError):
                pass
