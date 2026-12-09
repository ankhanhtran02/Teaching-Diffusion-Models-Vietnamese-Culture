import json

import pytest

from vncult.eval.prompts import load_prompt_set
from vncult.infer.generate import main, needs_render, render_settings


@pytest.fixture
def job_and_settings():
    ps = load_prompt_set()
    job = ps.jobs(["ao_dai"], ["scene"], [0])[0]
    settings = render_settings(job, ps.generation, model="m", variant="fp16", dtype="float16",
                               text_encoder_dtype="float32", prompt_set_version=ps.version)
    return job, settings


def _render(tmp_path, settings, image=True):
    sidecar = tmp_path / "scene__seed0.json"
    sidecar.write_text(json.dumps({"settings": settings}), encoding="utf-8")
    if image:
        sidecar.with_suffix(".png").write_bytes(b"png")
    return sidecar


def test_settings_record_what_determines_the_pixels(job_and_settings):
    job, s = job_and_settings
    assert s["prompt"] == job.prompt and s["seed"] == 0
    assert (s["steps"], s["guidance_scale"], s["scheduler"], s["dtype"]) == (
        30, 7.0, "euler", "float16")
    assert "device" not in s


def test_missing_render_is_rendered(tmp_path, job_and_settings):
    assert needs_render(tmp_path / "scene__seed0.json", job_and_settings[1])


def test_up_to_date_render_is_skipped(tmp_path, job_and_settings):
    sidecar = _render(tmp_path, job_and_settings[1])
    assert not needs_render(sidecar, job_and_settings[1])
    assert needs_render(sidecar, job_and_settings[1], force=True)


def test_changed_setting_rerenders(tmp_path, job_and_settings):
    sidecar = _render(tmp_path, job_and_settings[1])
    assert needs_render(sidecar, {**job_and_settings[1], "steps": 4})
    assert needs_render(sidecar, {**job_and_settings[1], "dtype": "bfloat16"})


def test_sidecar_without_image_or_unreadable_rerenders(tmp_path, job_and_settings):
    sidecar = _render(tmp_path, job_and_settings[1], image=False)
    assert needs_render(sidecar, job_and_settings[1])
    sidecar.with_suffix(".png").write_bytes(b"png")
    sidecar.write_text("{not json", encoding="utf-8")
    assert needs_render(sidecar, job_and_settings[1])


def test_dry_run_lists_jobs_without_loading_a_model(capsys):
    assert main(["--concepts", "ao_dai,qipao", "--templates", "scene", "--seeds", "0,1",
                 "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "ao_dai/scene__seed1: a photo of a young woman wearing an áo dài" in out
    assert "qipao/scene__seed0" in out
    assert "4 images" in out


def test_unknown_concept_is_a_usage_error(capsys):
    assert main(["--concepts", "aodai", "--dry-run"]) == 2
    assert "unknown concept" in capsys.readouterr().err
