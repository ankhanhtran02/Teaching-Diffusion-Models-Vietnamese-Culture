"""Load and validate the canonical prompt set (prompts.yaml) and expand it into render jobs.

Every phase that renders images (failure gallery, LoRA validation, evaluation) goes
through ``load_prompt_set`` so that they all use the same prompts, seeds and settings.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PROMPTS = Path(__file__).with_name("prompts.yaml")

TARGET, CONTROL = "target", "control"
_ID = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class GenerationParams:
    seeds: tuple[int, ...]
    steps: int
    guidance_scale: float
    height: int
    width: int
    scheduler: str
    negative_prompt: str


@dataclass(frozen=True)
class Concept:
    id: str
    name: str
    role: str  # TARGET or CONTROL
    prompts: dict[str, str]  # template id -> prompt text
    pairs_with: str | None = None


@dataclass(frozen=True)
class Job:
    """One image to render: a concept's prompt for one template, at one seed."""

    concept: Concept
    template: str
    seed: int

    @property
    def prompt(self) -> str:
        return self.concept.prompts[self.template]

    @property
    def relpath(self) -> str:
        """Where the image goes inside a render directory, without the file extension."""
        return f"{self.concept.id}/{self.template}__seed{self.seed}"


@dataclass(frozen=True)
class PromptSet:
    version: int
    generation: GenerationParams
    templates: dict[str, str]  # template id -> description, in display order
    concepts: tuple[Concept, ...]  # targets first, then controls

    @property
    def targets(self) -> tuple[Concept, ...]:
        return tuple(c for c in self.concepts if c.role == TARGET)

    @property
    def controls(self) -> tuple[Concept, ...]:
        return tuple(c for c in self.concepts if c.role == CONTROL)

    def concept(self, concept_id: str) -> Concept:
        for c in self.concepts:
            if c.id == concept_id:
                return c
        raise KeyError(f"unknown concept {concept_id!r}; known: {[c.id for c in self.concepts]}")

    def jobs(
        self,
        concepts: list[str] | None = None,
        templates: list[str] | None = None,
        seeds: list[int] | None = None,
    ) -> list[Job]:
        """Expand concepts x templates x seeds. A ``None`` filter means all of them.

        A template that a concept doesn't define (controls have only some) is skipped for
        that concept.
        """
        chosen = [self.concept(cid) for cid in concepts] if concepts else list(self.concepts)
        for t in templates or []:
            if t not in self.templates:
                raise KeyError(f"unknown template {t!r}; known: {list(self.templates)}")
        return [
            Job(concept, template, seed)
            for concept in chosen
            for template in (templates or self.templates)
            if template in concept.prompts
            for seed in (seeds if seeds is not None else self.generation.seeds)
        ]


def strip_diacritics(text: str) -> str:
    """Remove Vietnamese diacritics: ``"đình làng"`` becomes ``"dinh lang"``."""
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def load_prompt_set(path: str | Path = DEFAULT_PROMPTS) -> PromptSet:
    """Read a prompt-set YAML file. Raises ``ValueError`` describing the first problem."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")  # noqa: TRY004

    gen = _mapping(raw, "generation", path)
    try:
        generation = GenerationParams(
            seeds=tuple(int(s) for s in gen["seeds"]),
            steps=int(gen["steps"]),
            guidance_scale=float(gen["guidance_scale"]),
            height=int(gen["height"]),
            width=int(gen["width"]),
            scheduler=str(gen["scheduler"]),
            negative_prompt=str(gen.get("negative_prompt") or ""),
        )
    except KeyError as e:
        raise ValueError(f"{path}: generation.{e.args[0]} is missing") from None
    if not generation.seeds or len(set(generation.seeds)) != len(generation.seeds):
        raise ValueError(f"{path}: generation.seeds must be a non-empty list of distinct ints")

    templates = {str(k): str(v) for k, v in _mapping(raw, "templates", path).items()}

    concepts: list[Concept] = []
    for role, key in ((TARGET, "concepts"), (CONTROL, "controls")):
        for entry in raw.get(key) or []:
            concepts.append(_concept(entry, role, templates, path))

    ids = [c.id for c in concepts]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"{path}: duplicate concept ids {dupes}")
    target_ids = {c.id for c in concepts if c.role == TARGET}
    for c in concepts:
        if c.role == TARGET and set(c.prompts) != set(templates):
            missing = [t for t in templates if t not in c.prompts]
            raise ValueError(f"{path}: concept {c.id!r} is missing templates {missing}")
        if c.role == CONTROL and c.pairs_with not in target_ids:
            raise ValueError(
                f"{path}: control {c.id!r} pairs_with {c.pairs_with!r}, which is not a concept"
            )

    return PromptSet(
        version=int(raw.get("version", 0)),
        generation=generation,
        templates=templates,
        concepts=tuple(concepts),
    )


def _mapping(raw: dict, key: str, path: Path) -> dict:
    value = raw.get(key)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{path}: {key!r} must be a non-empty mapping")
    return value


def _concept(entry: dict, role: str, templates: dict[str, str], path: Path) -> Concept:
    cid = str(entry.get("id", ""))
    if not _ID.match(cid):
        raise ValueError(f"{path}: concept id {cid!r} must be lowercase snake_case")
    if not entry.get("name"):
        raise ValueError(f"{path}: concept {cid!r} has no name")
    prompts = entry.get("prompts")
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError(f"{path}: concept {cid!r} has no prompts")
    unknown = [t for t in prompts if t not in templates]
    if unknown:
        raise ValueError(f"{path}: concept {cid!r} uses unknown templates {unknown}")
    # Keep the templates' display order, whatever order the YAML lists them in.
    ordered = {t: str(prompts[t]).strip() for t in templates if t in prompts}
    empty = [t for t, text in ordered.items() if not text]
    if empty:
        raise ValueError(f"{path}: concept {cid!r} has empty prompts for {empty}")
    return Concept(
        id=cid,
        name=str(entry["name"]),
        role=role,
        prompts=ordered,
        pairs_with=entry.get("pairs_with"),
    )
