"""The caption schema: the tag vocabulary, and the checks every caption must pass.

The captioning VLM answers with five fields (see ``FIELDS``). ``validate`` turns an answer
into the two caption styles the Phase 3 ablation compares:

- tags:     ``"<concept>, <subject>, <setting>, <time/lighting>, <photo style>"``
- sentence: one natural-language sentence

A caption is valid when:
- every field is present and non-empty, and subject and setting are short;
- time/lighting and photo style come from the vocabulary below (common synonyms are mapped);
- the sentence names the concept exactly as the prompt set spells it ("áo dài"). A spelling
  without diacritics ("ao dai") or in other capitals is repaired first, not rejected;
- no field uses one of the concept's confusable terms (e.g. "qipao" for áo dài), because
  those are exactly the associations the LoRA has to unlearn.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass

from vncult.eval.prompts import strip_diacritics

TIME_LIGHTING = ("daylight", "overcast", "golden hour", "dusk", "night", "indoor lighting",
                 "studio lighting")
PHOTO_STYLES = ("portrait photo", "candid photo", "street photo", "close-up photo",
                "wide shot", "food photo", "architecture photo", "event photo",
                "black-and-white photo", "vintage photo")
SYNONYMS = {
    "day": "daylight", "daytime": "daylight", "sunny": "daylight", "natural light": "daylight",
    "natural daylight": "daylight", "bright daylight": "daylight", "cloudy": "overcast",
    "sunset": "golden hour", "sunrise": "golden hour", "evening": "dusk", "twilight": "dusk",
    "nighttime": "night", "night time": "night", "indoor": "indoor lighting",
    "indoors": "indoor lighting", "artificial lighting": "indoor lighting",
    "studio": "studio lighting",
    "portrait": "portrait photo", "candid": "candid photo", "street": "street photo",
    "street photography": "street photo", "close-up": "close-up photo",
    "closeup": "close-up photo", "close up photo": "close-up photo", "wide": "wide shot",
    "wide-angle shot": "wide shot", "wide angle shot": "wide shot", "landscape photo": "wide shot",
    "food": "food photo", "food photography": "food photo", "architecture": "architecture photo",
    "architectural photo": "architecture photo", "event": "event photo",
    "documentary photo": "event photo", "black and white photo": "black-and-white photo",
    "black-and-white": "black-and-white photo", "black and white": "black-and-white photo",
    "vintage": "vintage photo", "historical photo": "vintage photo",
}
FIELDS = ("subject", "setting", "time_lighting", "photo_style", "sentence")
MAX_FIELD_WORDS = 10
SENTENCE_WORDS = (8, 60)


@dataclass(frozen=True)
class Caption:
    tags: str
    sentence: str


class CaptionError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def parse_answer(text: str) -> dict:
    """The JSON object in a VLM answer, which may come wrapped in a ```json fence."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise CaptionError(["the answer has no JSON object"])
    try:
        data = json.loads(match.group(0))
    except ValueError as e:
        raise CaptionError([f"the JSON does not parse ({e.msg})"]) from None
    if not isinstance(data, dict):
        raise CaptionError(["the answer is not a JSON object"])
    return data


def repair_concept(text: str, name: str) -> str:
    """Respell the concept as the prompt set does: "ao dai" or "Áo Dài" become "áo dài"."""
    text = unicodedata.normalize("NFC", text)
    for variant in {name, strip_diacritics(name)}:
        text = re.sub(rf"(?<!\w){re.escape(variant)}(?!\w)", name, text, flags=re.IGNORECASE)
    return text


def vocab(value: str, allowed: tuple[str, ...]) -> str | None:
    v = re.sub(r"\s+", " ", value.strip().lower().rstrip("."))
    if v in allowed:
        return v
    return SYNONYMS.get(v) if SYNONYMS.get(v) in allowed else None


def clean_field(value: str) -> str:
    """One tag: no commas (they separate tags), no trailing period, single spaces."""
    v = re.sub(r"[,;]+", " ", value.strip().rstrip("."))
    return re.sub(r"\s+", " ", v).strip()


def found_confusions(text: str, confusions: list[str]) -> list[str]:
    return [t for t in confusions
            if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text, flags=re.IGNORECASE)]


def check(raw: dict, name: str, confusions: list[str]) -> tuple[dict[str, str], list[str]]:
    """The cleaned fields that pass, and the problems with the rest."""
    good: dict[str, str] = {}
    problems: list[str] = []
    for field in FIELDS:
        value = raw.get(field)
        if not isinstance(value, str) or not value.strip():
            problems.append(f'"{field}" is missing or empty')
            continue
        value = repair_concept(value, name)
        if field in ("subject", "setting"):
            value = clean_field(value)
            if len(value.split()) > MAX_FIELD_WORDS:
                problems.append(f'"{field}" is longer than {MAX_FIELD_WORDS} words')
                continue
        elif field == "time_lighting":
            mapped = vocab(value, TIME_LIGHTING)
            if mapped is None:
                problems.append(f'"time_lighting" must be one of: {", ".join(TIME_LIGHTING)}')
                continue
            value = mapped
        elif field == "photo_style":
            mapped = vocab(value, PHOTO_STYLES)
            if mapped is None:
                problems.append(f'"photo_style" must be one of: {", ".join(PHOTO_STYLES)}')
                continue
            value = mapped
        field_problems = []
        if field == "sentence":
            value = re.sub(r"\s+", " ", value.strip())
            n = len(value.split())
            if not SENTENCE_WORDS[0] <= n <= SENTENCE_WORDS[1]:
                field_problems.append(f'"sentence" must have {SENTENCE_WORDS[0]} to '
                                      f"{SENTENCE_WORDS[1]} words, not {n}")
            if name.lower() not in value.lower():
                field_problems.append(f'"sentence" must contain the exact words "{name}"')
        bad = found_confusions(value, confusions)
        if bad:
            field_problems.append(f'"{field}" uses {", ".join(repr(b) for b in bad)}; '
                                  f"call it {name} instead")
        if field_problems:
            problems += field_problems
            continue
        good[field] = value
    return good, problems


def validate(raw: dict, name: str, confusions: list[str]) -> Caption:
    """Both caption styles from a VLM answer, or ``CaptionError`` listing every problem."""
    good, problems = check(raw, name, confusions)
    if problems:
        raise CaptionError(problems)
    tags = ", ".join([name, good["subject"], good["setting"], good["time_lighting"],
                      good["photo_style"]])
    return Caption(tags=tags, sentence=good["sentence"])


def fallback(raw: dict | None, name: str, confusions: list[str]) -> Caption:
    """A caption built from whatever fields pass, for an answer that stays invalid."""
    good, _ = check(raw or {}, name, confusions)
    tags = ", ".join([name, *(good[f] for f in FIELDS[:4] if f in good)])
    sentence = good.get("sentence") or (
        f"a photo of {name}"
        + (f", {good['subject']}" if "subject" in good else "")
        + (f", {good['setting']}" if "setting" in good else "")
    )
    return Caption(tags=tags, sentence=sentence)
