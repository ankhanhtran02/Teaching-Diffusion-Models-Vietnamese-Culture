"""Unit tests for the Phase 2 dataset pipeline. None of them need the network or a model,
except the last, which checks the real final manifest for leakage when one exists."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from vncult.data import caption, dedupe, fetch_commons, schema, split
from vncult.data import filter as filter_step
from vncult.data.manifest import Paths, active, load_config, read_step, write_step
from vncult.data.util import JsonlCache, contact_sheet, fmt_duration, size_problem
from vncult.eval.prompts import load_prompt_set

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "data.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


# --- config -------------------------------------------------------------------------------

def test_config_covers_every_target_concept(cfg):
    targets = {c.id: c.name for c in load_prompt_set().targets}
    assert {cid: e["name"] for cid, e in cfg["concepts"].items()} == targets
    assert cfg["dedupe"]["phash_max_distance"] < cfg["split"]["group_phash_max_distance"]
    assert cfg["dedupe"]["clip_min_cosine"] > cfg["split"]["group_clip_min_cosine"]
    assert set(cfg["commons"]["licenses"]) == {"cc0", "pd", "cc-by", "cc-by-sa"}


# --- fetch ----------------------------------------------------------------------------------

@pytest.mark.parametrize("code, short, expected", [
    ("cc-by-sa-4.0", None, "cc-by-sa"),
    ("cc-by-2.0", None, "cc-by"),
    ("cc0", None, "cc0"),
    ("pd", "Public domain", "pd"),
    ("pd-old-100", None, "pd"),
    ("cc-by-nc-sa-2.0", None, "nc"),
    ("cc-by-nd-4.0", None, "nd"),
    ("gfdl", "GFDL", "other"),
    (None, "CC BY-SA 3.0", "cc-by-sa"),
    ("fal", "Free Art License", "other"),
])
def test_normalize_license(code, short, expected):
    assert fetch_commons.normalize_license(code, short) == expected


def _page(license_code="cc-by-sa-3.0", short_name="CC BY-SA 3.0", mime="image/jpeg",
          width=4000, height=3000, thumb=(1920, 1440)):
    return {
        "pageid": 25521179,
        "title": "File:Banh chung 1.JPG",
        "imageinfo": [{
            "width": width, "height": height, "mime": mime, "sha1": "abc",
            "thumbwidth": thumb[0], "thumbheight": thumb[1],
            "thumburl": "https://upload.wikimedia.org/thumb/1920px-B.JPG?utm_source=x",
            "url": "https://upload.wikimedia.org/B.JPG?utm_source=commons",
            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Banh_chung_1.JPG",
            "extmetadata": {
                "License": {"value": license_code},
                "LicenseShortName": {"value": short_name},
                "Artist": {"value": '<a href="//commons.wikimedia.org/wiki/User:T">T&amp;R</a>'},
                "AttributionRequired": {"value": "true"},
                "Categories": {"value": "Bánh chưng|Self-published work"},
            },
        }],
    }


def test_row_from_page_records_provenance(cfg):
    row = fetch_commons.row_from_page(_page(), "banh_chung", "bánh chưng",
                                      "Category:Bánh chưng", 0, cfg)
    assert row["id"] == "commons_25521179"
    assert row["fetch_drop"] is None
    assert row["license_code"] == "cc-by-sa" and row["attribution_required"] is True
    assert row["author"] == "T&R"
    assert row["file_url"] == "https://upload.wikimedia.org/thumb/1920px-B.JPG"
    assert row["original_url"] == "https://upload.wikimedia.org/B.JPG"
    assert (row["orig_width"], row["orig_height"]) == (4000, 3000)


@pytest.mark.parametrize("kwargs, reason", [
    ({"license_code": "cc-by-nc-4.0", "short_name": "CC BY-NC 4.0"}, "license:nc"),
    ({"license_code": "gfdl", "short_name": "GFDL"}, "license:other"),
    ({"mime": "image/tiff"}, "mime:image/tiff"),
    ({"width": 1000, "height": 600, "thumb": (1000, 600)}, "small:1000x600"),
    ({"width": 4000, "height": 1500, "thumb": (1920, 720)}, "small:1920x720"),
    ({"width": 1900, "height": 800, "thumb": (1900, 800)}, "aspect:2.38"),
])
def test_row_from_page_drops_unusable_files(cfg, kwargs, reason):
    row = fetch_commons.row_from_page(_page(**kwargs), "banh_chung", "bánh chưng", "c", 0, cfg)
    assert row["fetch_drop"] == reason


def test_size_problem():
    assert size_problem(1024, 1024, 768, 2.0) is None
    assert size_problem(1920, 960, 768, 2.0) is None
    assert size_problem(700, 1400, 768, 2.0) == "small:700x1400"
    assert size_problem(2000, 800, 768, 2.0) == "aspect:2.50"


def test_listing_key_changes_with_sources(cfg):
    key = fetch_commons.listing_key(cfg, 300)
    assert key == fetch_commons.listing_key(cfg, 300)
    assert key != fetch_commons.listing_key(cfg, 12)
    changed = {**cfg, "concepts": {**cfg["concepts"],
                                   "ao_dai": {**cfg["concepts"]["ao_dai"], "categories": ["X"]}}}
    assert key != fetch_commons.listing_key(changed, 300)


def test_user_agent_has_contact_only_when_given(monkeypatch):
    monkeypatch.delenv(fetch_commons.CONTACT_ENV, raising=False)
    agent, identified = fetch_commons.user_agent()
    assert not identified and agent.startswith("vncult-dataset-builder/")
    monkeypatch.setenv(fetch_commons.CONTACT_ENV, "https://github.com/someone/vncult")
    agent, identified = fetch_commons.user_agent()
    assert identified and "(https://github.com/someone/vncult)" in agent
    # The README's placeholder, or a value that would break the header, is not a contact.
    for bad in ("you@example.org", "me (at) home", "line\nbreak"):
        monkeypatch.setenv(fetch_commons.CONTACT_ENV, bad)
        agent, identified = fetch_commons.user_agent()
        assert not identified and bad not in agent


@pytest.mark.parametrize("contact, ok", [
    ("someone.name02@gmail.com", True),
    ("https://github.com/someone/vncult", True),
    ("User:Someone", True),
    ("", False),
    ("you@example.org", False),
    ("someone@example.com", False),
    ("not a contact", False),
    ("someone@gmail", False),
    ("a@b.com (lab)", False),
])
def test_contact_problem(contact, ok):
    assert (fetch_commons.contact_problem(contact) is None) == ok


# --- dedupe ---------------------------------------------------------------------------------

def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_similar_pairs_fires_on_either_test():
    hashes = np.array([0x0, 0x7, 0xFFFF0000, 0xFFFFFFFF00000000], dtype=np.uint64)
    emb = _unit([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.05, 0, 1]])
    pairs = dedupe.similar_pairs(hashes, emb, max_bits=6, min_cos=0.95)
    # 0-1: 3 bits apart (pHash); 2-3: cosine 0.999 (CLIP); nothing else.
    assert [(a, b) for a, b, *_ in pairs] == [(0, 1), (2, 3)]
    assert pairs[0][2] == 3 and pairs[1][3] > 0.99


def test_groups_are_transitive_and_keeper_is_best():
    groups = dedupe.groups_from_pairs(5, [(0, 1), (1, 2)])
    assert groups == [0, 0, 0, 3, 4]
    ids = ["commons_3", "own_ao_dai_x", "commons_1"]
    order = dedupe.keeper_order(ids, ["commons", "own", "commons"], [4_000_000, 100, 4_000_000])
    assert order == [1, 2, 0]  # own photo first, then most pixels, then smallest id


# --- filter ---------------------------------------------------------------------------------

def test_zero_shot_probabilities():
    img = _unit([[1, 0], [0, 1]])
    pos, neg = _unit([[1, 0]]), _unit([[0, 1]])
    p = filter_step.zero_shot(img, pos, neg, scale=100.0)
    assert p[0] > 0.99 and p[1] < 0.01


def test_decide_reports_the_first_failing_check(cfg):
    rules = cfg["filter"]
    ok = {"id": "commons_1", "width": 1920, "height": 1440, "nsfw_prob": 0.01,
          "commons_watermark": False, "watermark_prob": 0.1, "junk_prob": 0.05, "clip_sim": 0.3}
    assert filter_step.decide(ok, rules, {}) is None
    assert filter_step.decide({**ok, "width": 700, "height": 700}, rules, {}).startswith("size:")
    assert filter_step.decide(ok, rules, {"commons_1": "not an áo dài"}) == "manual:not an áo dài"
    assert filter_step.decide({**ok, "nsfw_prob": 0.9}, rules, {}).startswith("nsfw:")
    assert filter_step.decide({**ok, "commons_watermark": True}, rules, {}).startswith("watermark")
    assert filter_step.decide({**ok, "junk_prob": 0.8}, rules, {}).startswith("offtopic:junk")
    assert filter_step.decide({**ok, "clip_sim": 0.1}, rules, {}).startswith("offtopic:simil")


# --- caption schema -------------------------------------------------------------------------

GOOD = {
    "subject": "young woman in a white ao dai",
    "setting": "park with trees, bench",
    "time_lighting": "Daylight",
    "photo_style": "portrait",
    "sentence": "A young woman in a flowing white Ao Dai stands under green trees in a park.",
}


def test_validate_repairs_spelling_and_builds_both_styles():
    cap = schema.validate(GOOD, "áo dài", ["qipao"])
    assert cap.tags == ("áo dài, young woman in a white áo dài, park with trees bench, "
                        "daylight, portrait photo")
    assert cap.sentence.startswith("A young woman in a flowing white áo dài stands")


def test_validate_rejects_confusions_and_bad_vocab():
    bad = {**GOOD, "sentence": "A woman in a red qipao poses in a park on a sunny day today.",
           "photo_style": "selfie"}
    with pytest.raises(schema.CaptionError) as e:
        schema.validate(bad, "áo dài", ["qipao"])
    text = " ".join(e.value.problems)
    assert "qipao" in text and "photo_style" in text


def test_validate_needs_the_concept_in_the_sentence():
    with pytest.raises(schema.CaptionError, match="exact words"):
        schema.validate({**GOOD, "sentence": "A woman stands in a park under tall green trees."},
                        "áo dài", [])


def test_repair_concept_handles_tet_without_touching_other_words():
    assert schema.repair_concept("Tet decorations at a TET market", "Tết") == \
        "Tết decorations at a Tết market"
    assert schema.repair_concept("Tetris", "Tết") == "Tetris"


def test_parse_answer_accepts_fenced_json():
    assert schema.parse_answer('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(schema.CaptionError):
        schema.parse_answer("no json here")


def test_finalize_ok_retried_and_fallback():
    good, bad = json.dumps(GOOD), '{"subject": "a qipao"}'
    assert caption.finalize([good], "áo dài", ["qipao"])["status"] == "ok"
    assert caption.finalize([bad, good], "áo dài", ["qipao"])["status"] == "retried"
    result = caption.finalize([bad, bad], "áo dài", ["qipao"])
    assert result["status"] == "fallback"
    assert result["tags"] == "áo dài" and result["sentence"] == "a photo of áo dài"
    assert "qipao" not in result["sentence"]


def test_prompt_states_the_concept_and_its_banned_words(cfg):
    entry = cfg["concepts"]["ao_dai"]
    prompt = caption.build_prompt(entry["name"], entry["gloss"], entry["confusions"])
    assert '"áo dài" is the ground-truth label' in prompt
    assert "Never use these words: qipao" in prompt
    for word in schema.TIME_LIGHTING + schema.PHOTO_STYLES:
        assert word in prompt


# --- split ----------------------------------------------------------------------------------

def test_assign_is_stratified_group_aware_and_deterministic():
    ids = [f"commons_{i}" for i in range(40)]
    concepts = ["a"] * 20 + ["b"] * 20
    groups = list(range(40))
    groups[1] = groups[2] = groups[3] = 1  # a group of three related "a" images
    first = split.assign(ids, concepts, groups, 0.15, seed=0)
    assert first == split.assign(ids, concepts, groups, 0.15, seed=0)
    assert first != split.assign(ids, concepts, groups, 0.15, seed=1)
    for c in "ab":
        assert sum(s == "test" for s, cc in zip(first, concepts) if cc == c) == 3
    assert len({first[1], first[2], first[3]}) == 1


def test_own_photo_ids_are_file_name_safe():
    assert fetch_commons.own_photo_id("ao_dai", Path("IMG 0001 (copy).JPG")) == \
        "own_ao_dai_IMG-0001-copy-"


def test_dataset_records_have_the_shared_fields():
    rows = pd.DataFrame([{
        "id": "commons_2", "path": "raw/images/commons_2.jpg", "concept": "tet",
        "concept_name": "Tết", "caption_nl": "a family celebrating Tết", "caption_tags": "Tết, family",
        "caption_status": "ok", "width": 1920.0, "height": 1440.0, "license": "CC BY 4.0",
        "license_url": "u", "author": "A", "page_url": "p", "source": "commons"}])
    (line,) = split.dataset_records(rows)
    assert line["id"] == "commons_2" and line["image"] == "raw/images/commons_2.jpg"
    assert line["caption"] == "a family celebrating Tết" and line["tags"] == "Tết, family"
    assert (line["width"], line["height"]) == (1920, 1440)
    assert line["source_url"] == "p"


def test_cross_split_pairs_finds_leaks():
    hashes = np.array([0, 1, 0xFFFF, 0xFFFF0000], dtype=np.uint64)
    emb = _unit(np.eye(4))
    assert split.cross_split_pairs(hashes, emb, ["train", "test", "train", "test"], 6, 0.95) \
        == [(0, 1, 1, 0.0)]
    assert split.cross_split_pairs(hashes, emb, ["train", "train", "test", "test"], 6, 0.95) \
        == []


# --- manifest and helpers ---------------------------------------------------------------------

def test_write_step_sorts_and_reports(tmp_path):
    paths = Paths(tmp_path)
    df = pd.DataFrame({"id": ["b", "a", "c"], "concept": ["x", "x", "y"],
                       "fetch_drop": [None, None, "license:nc"]})
    write_step(paths, "fetch", df, {"extra": 1}, seconds=2.0)
    back = read_step(paths, "fetch")
    assert back["id"].tolist() == ["a", "b", "c"]
    assert active(back).tolist() == [True, True, False]
    report = json.loads((paths.step_dir("fetch") / "report.json").read_text())
    assert report["active_per_concept"] == {"x": 2} and report["extra"] == 1
    assert paths.step_dir("caption").name == "4_caption"


def test_jsonl_cache_survives_restart_and_partial_lines(tmp_path):
    path = tmp_path / "c.jsonl"
    cache = JsonlCache(path)
    cache.set("k", {"v": 1})
    cache.set("k", {"v": 2})
    with path.open("a") as f:
        f.write('{"key": "half')  # an interrupted write
    again = JsonlCache(path)
    assert again.get("k") == {"v": 2} and "half" not in again


def test_contact_sheet_writes_a_grid(tmp_path):
    files = []
    for i in range(3):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (300, 200), (i * 80, 0, 0)).save(p)
        files.append(p)
    out = contact_sheet([[(f, ["id", "áo dài"]) for f in files], [(None, ["missing"])]],
                        tmp_path / "sheet.jpg", title="test", thumb=100, max_cols=2)
    with Image.open(out) as img:
        assert img.width > 200 and img.height > 300
    assert contact_sheet([], tmp_path / "none.jpg") is None


def test_fmt_duration():
    assert fmt_duration(5) == "5s"
    assert fmt_duration(125) == "2m05s"
    assert fmt_duration(3 * 3600 + 120) == "3h02m"


# --- the real dataset -----------------------------------------------------------------------

def test_no_near_duplicates_across_train_and_heldout(cfg):
    """The plan's leakage test, on the real final manifest (skipped until it exists)."""
    paths = Paths(ROOT / "data")
    if not paths.manifest.exists():
        pytest.skip("no final manifest yet: run python -m vncult.data.pipeline")
    from vncult.data.embed import ClipEmbedder

    df = pd.read_parquet(paths.manifest)
    final = df[df["split"].notna()]
    hashes = np.array([int(h, 16) for h in final["phash"]], dtype=np.uint64)
    emb = ClipEmbedder(cfg["clip_model"], paths.cache).images(
        final["sha256"].tolist(), [paths.image(p) for p in final["path"]])
    rules = cfg["dedupe"]
    leaks = split.cross_split_pairs(hashes, emb, final["split"].tolist(),
                                    rules["phash_max_distance"], rules["clip_min_cosine"])
    assert leaks == []
    assert final["license_code"].isin(cfg["commons"]["licenses"] + ["cc-by"]).all()
    assert final[["author", "license", "page_url"]].notna().all().all()
