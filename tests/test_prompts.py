import re

import pytest

from vncult.eval.prompts import CONTROL, TARGET, load_prompt_set, strip_diacritics

TEMPLATES = ["bare", "scene", "vietnamese", "no_diacritics"]


@pytest.fixture(scope="module")
def ps():
    return load_prompt_set()


def test_canonical_set_has_the_planned_concepts(ps):
    assert [c.id for c in ps.targets] == [
        "ao_dai", "non_la", "tet", "banh_chung", "hoi_an", "dinh_lang"
    ]
    assert [c.id for c in ps.controls] == [
        "qipao", "kimono", "hanbok", "chinese_new_year", "japanese_temple"
    ]
    assert all(c.role == TARGET for c in ps.targets)
    assert all(c.role == CONTROL for c in ps.controls)


def test_every_target_fills_every_template_in_order(ps):
    assert list(ps.templates) == TEMPLATES
    for c in ps.targets:
        assert list(c.prompts) == TEMPLATES, c.id


def test_templates_differ_from_scene_by_one_change(ps):
    for c in ps.targets:
        p = c.prompts
        assert p["bare"] == c.name
        assert c.name in p["scene"]
        assert p["no_diacritics"] == strip_diacritics(p["scene"])
        assert p["no_diacritics"].isascii()
        assert p["no_diacritics"] != p["scene"], f"{c.id} has no diacritics to strip"
        assert "Vietnam" in p["vietnamese"] and "Vietnam" not in p["scene"]


def _around(prompt, name):
    """The prompt's text before and after ``name``, ignoring the article ("a"/"an")."""
    before, after = prompt.split(name)
    return re.sub(r"\ban?\s*$", "", before), after


def test_control_scene_matches_its_pair_except_the_concept(ps):
    for c in ps.controls:
        pair = ps.concept(c.pairs_with)
        assert c.prompts["bare"] == c.name
        assert _around(c.prompts["scene"], c.name) == _around(pair.prompts["scene"], pair.name)


def test_generation_settings(ps):
    g = ps.generation
    assert g.seeds == (0, 1, 2, 3)
    assert (g.steps, g.guidance_scale, g.width, g.height) == (30, 7.0, 1024, 1024)
    assert g.scheduler == "euler"


def test_jobs_expand_and_filter(ps):
    assert len(ps.jobs()) == (6 * 4 + 5 * 2) * 4
    jobs = ps.jobs(["ao_dai"], ["scene"], [0])
    assert len(jobs) == 1
    job = jobs[0]
    assert job.relpath == "ao_dai/scene__seed0"
    assert job.prompt == "a photo of a young woman wearing an áo dài, standing in a park"
    # A control has only some templates; the rest are skipped, not errors.
    assert [j.template for j in ps.jobs(["qipao"], ["scene", "vietnamese"], [0])] == ["scene"]


def test_jobs_reject_unknown_ids(ps):
    with pytest.raises(KeyError):
        ps.jobs(["aodai"])
    with pytest.raises(KeyError):
        ps.jobs(templates=["closeup"])


@pytest.mark.parametrize("text, expected", [
    ("áo dài", "ao dai"), ("Tết", "Tet"), ("bánh chưng", "banh chung"),
    ("Hội An", "Hoi An"), ("đình làng", "dinh lang"), ("Đà Nẵng", "Da Nang"), ("nón lá", "non la"),
])
def test_strip_diacritics(text, expected):
    assert strip_diacritics(text) == expected


BASE = """
version: 1
generation: {seeds: [0], steps: 2, guidance_scale: 5, height: 64, width: 64, scheduler: euler}
templates: {bare: x, scene: y}
"""


def _write(tmp_path, body):
    path = tmp_path / "p.yaml"
    path.write_text(BASE + body, encoding="utf-8")
    return path


def test_missing_template_is_an_error(tmp_path):
    path = _write(tmp_path, "concepts:\n  - {id: a, name: a, prompts: {bare: a}}\n")
    with pytest.raises(ValueError, match="missing templates"):
        load_prompt_set(path)


def test_duplicate_ids_are_an_error(tmp_path):
    entry = "  - {id: a, name: a, prompts: {bare: a, scene: a b}}\n"
    with pytest.raises(ValueError, match="duplicate"):
        load_prompt_set(_write(tmp_path, "concepts:\n" + entry + entry))


def test_control_must_pair_with_a_concept(tmp_path):
    body = ("concepts:\n  - {id: a, name: a, prompts: {bare: a, scene: a b}}\n"
            "controls:\n  - {id: c, name: c, pairs_with: zz, prompts: {bare: c}}\n")
    with pytest.raises(ValueError, match="pairs_with"):
        load_prompt_set(_write(tmp_path, body))


def test_unknown_template_is_an_error(tmp_path):
    body = "concepts:\n  - {id: a, name: a, prompts: {bare: a, scene: b, closeup: c}}\n"
    with pytest.raises(ValueError, match="unknown templates"):
        load_prompt_set(_write(tmp_path, body))
