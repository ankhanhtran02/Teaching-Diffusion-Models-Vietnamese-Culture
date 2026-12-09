"""Build the Phase 1 failure gallery from images rendered by ``vncult.infer.generate``.

    python -m vncult.eval.gallery
    python -m vncult.eval.gallery --renders outputs/base --seed 1

Writes:
- ``reports/figures/failure_gallery.png``: one row per concept (the controls below them),
  one column per template, all at one seed, with each concept's annotation under its row.
- ``reports/figures/failure_gallery/<concept>.png``: one sheet per rendered concept, with
  templates as rows and seeds as columns, for judging how consistent the drift is.

The annotations are one line per concept describing the drift, read from
``reports/failure_annotations.yaml``. Images that haven't been rendered yet show as grey
"not rendered" cells. Needs only Pillow, not torch.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

from vncult.eval.prompts import DEFAULT_PROMPTS, Concept, PromptSet, load_prompt_set

PAD = 10
LABEL_W = 210
BG, INK, MUTED, RULE, EMPTY = "white", (20, 20, 20), (105, 105, 105), (200, 200, 200), (232, 232, 232)


@dataclass
class Row:
    label: str
    cells: list[Path | None]  # None: the concept has no prompt for this column
    sublabel: str = ""
    note: str = ""
    section: str = ""  # when set, a section heading is drawn above this row


@cache
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """A font that has the Vietnamese letters (ế, ộ, ư, đ). Matplotlib ships DejaVu Sans,
    so it is found on every machine where the project is installed."""
    candidates = []
    try:
        import matplotlib

        ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        candidates.append(ttf / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    except ImportError:
        pass
    candidates += [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def wrap(text: str, fnt: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Split ``text`` into lines no wider than ``width`` pixels (long words stay whole)."""
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}".strip()
            if line and fnt.getlength(candidate) > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return [ln for ln in lines if ln] if text.strip() else []


def make_grid(rows: list[Row], col_labels: list[str], title: str, thumb: int = 256,
              subtitle: str = "") -> Image.Image:
    """Lay out ``rows`` of image cells under ``col_labels``, with a title on top."""
    f_title, f_sub = font(26, bold=True), font(16)
    f_col, f_label, f_small, f_note = font(18, bold=True), font(20, bold=True), font(14), font(15)
    ncols = len(col_labels)
    width = PAD + LABEL_W + ncols * (thumb + PAD)
    note_w = width - 2 * PAD
    line_h = 20

    sub_lines = wrap(subtitle, f_sub, width - 2 * PAD)
    head_h = PAD + 34 + 22 * len(sub_lines) + 30
    heights = []
    for row in rows:
        h = (44 if row.section else 0) + thumb + PAD
        h += len(wrap(row.note, f_note, note_w)) * line_h + (PAD if row.note else 0)
        heights.append(h)
    canvas = Image.new("RGB", (width, head_h + sum(heights) + PAD), BG)
    draw = ImageDraw.Draw(canvas)

    y = PAD
    draw.text((PAD, y), title, font=f_title, fill=INK)
    y += 34
    for line in sub_lines:
        draw.text((PAD, y), line, font=f_sub, fill=MUTED)
        y += 22
    for c, label in enumerate(col_labels):
        x = PAD + LABEL_W + c * (thumb + PAD)
        draw.text((x + thumb / 2, y + 12), label, font=f_col, fill=INK, anchor="mm")
    y = head_h

    for row, h in zip(rows, heights):
        if row.section:
            draw.line((PAD, y + 12, width - PAD, y + 12), fill=RULE, width=2)
            draw.text((PAD, y + 20), row.section, font=f_col, fill=MUTED)
            y += 44
        label_lines = wrap(row.label, f_label, LABEL_W - PAD)
        ly = y + 4
        for line in label_lines:
            draw.text((PAD, ly), line, font=f_label, fill=INK)
            ly += 26
        for line in wrap(row.sublabel, f_small, LABEL_W - PAD):
            draw.text((PAD, ly), line, font=f_small, fill=MUTED)
            ly += 18
        for c, cell in enumerate(row.cells):
            x = PAD + LABEL_W + c * (thumb + PAD)
            if cell is None:
                continue
            if cell.exists():
                with Image.open(cell) as img:
                    tile = ImageOps.contain(img.convert("RGB"), (thumb, thumb))
                canvas.paste(tile, (x + (thumb - tile.width) // 2, y + (thumb - tile.height) // 2))
            else:
                draw.rectangle((x, y, x + thumb - 1, y + thumb - 1), fill=EMPTY)
                draw.text((x + thumb / 2, y + thumb / 2), "not rendered", font=f_small,
                          fill=MUTED, anchor="mm")
        ny = y + thumb + PAD // 2
        for line in wrap(row.note, f_note, note_w):
            draw.text((PAD, ny), line, font=f_note, fill=INK)
            ny += line_h
        y += h - (44 if row.section else 0)
    return canvas


def load_annotations(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(k): str(v or "").strip() for k, v in data.items()}


def render_info(renders: Path) -> dict:
    """Settings recorded in the first sidecar found, for the gallery's subtitle."""
    for sidecar in sorted(renders.glob("*/*.json")):
        try:
            return json.loads(sidecar.read_text(encoding="utf-8")).get("settings", {})
        except (OSError, ValueError):
            continue
    return {}


def gallery_rows(ps: PromptSet, renders: Path, seed: int, notes: dict[str, str]) -> list[Row]:
    rows = []
    for i, concept in enumerate(ps.targets + ps.controls):
        is_control = concept.role == "control"
        sub = f"control for {ps.concept(concept.pairs_with).name}" if is_control else ""
        rows.append(Row(
            label=concept.name,
            sublabel=sub,
            cells=[_cell(renders, concept, t, seed) for t in ps.templates],
            note=notes.get(concept.id, ""),
            section="Controls: neighbouring cultures, for comparison"
            if is_control and i == len(ps.targets) else "",
        ))
    return rows


def concept_sheet_rows(ps: PromptSet, concept: Concept, renders: Path) -> list[Row]:
    return [
        Row(label=template, cells=[_cell(renders, concept, template, s) for s in ps.generation.seeds],
            note=f"“{prompt}”")
        for template, prompt in concept.prompts.items()
    ]


def _cell(renders: Path, concept: Concept, template: str, seed: int) -> Path | None:
    if template not in concept.prompts:
        return None
    return renders / concept.id / f"{template}__seed{seed}.png"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the Phase 1 failure gallery.")
    p.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    p.add_argument("--renders", type=Path, default=Path("outputs/base"),
                   help="directory written by vncult.infer.generate")
    p.add_argument("--annotations", type=Path, default=Path("reports/failure_annotations.yaml"))
    p.add_argument("--seed", type=int, default=None,
                   help="seed shown in the main gallery (default: the prompt set's first)")
    p.add_argument("--thumb", type=int, default=256, help="cell size in pixels")
    p.add_argument("--out", type=Path, default=Path("reports/figures/failure_gallery.png"))
    p.add_argument("--no-sheets", action="store_true", help="skip the per-concept seed sheets")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ps = load_prompt_set(args.prompts)
    seed = ps.generation.seeds[0] if args.seed is None else args.seed
    notes = load_annotations(args.annotations)

    model = str(render_info(args.renders).get("model", "")).split("/")[-1]
    g = ps.generation
    settings = f"{g.steps} steps, CFG {g.guidance_scale:g}, {g.scheduler}, {g.width}x{g.height}"
    subtitle = ", ".join(filter(None, [model, f"seed {seed}", settings]))

    rows = gallery_rows(ps, args.renders, seed, notes)
    cells = [c for row in rows for c in row.cells if c is not None]
    found = sum(c.exists() for c in cells)
    if not found:
        print(f"No renders found under {args.renders}. Run `python -m vncult.infer.generate` "
              "first.", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    make_grid(rows, list(ps.templates), "Failure gallery", args.thumb, subtitle).save(args.out)
    print(f"{args.out}: {found} of {len(cells)} cells rendered")

    if not args.no_sheets:
        sheet_dir = args.out.with_suffix("")
        for concept in ps.concepts:
            sheet = concept_sheet_rows(ps, concept, args.renders)
            n = sum(c.exists() for row in sheet for c in row.cells if c is not None)
            if not n:
                continue
            sheet_dir.mkdir(parents=True, exist_ok=True)
            path = sheet_dir / f"{concept.id}.png"
            seeds = [f"seed {s}" for s in g.seeds]
            sub = "\n".join(filter(None, [", ".join(filter(None, [model, settings])),
                                          notes.get(concept.id, "")]))
            make_grid(sheet, seeds, concept.name, args.thumb, sub).save(path)
            print(f"{path}: {n} images")
    return 0


if __name__ == "__main__":
    sys.exit(main())
