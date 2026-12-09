"""Disk-space and GPU guards (vncult.resources), the preflight check, and how the
entry points use them. Everything runs without a GPU: the GPU is faked."""

import errno
import json
import os

import pytest
from PIL import Image

from vncult import preflight, resources
from vncult.data import fetch_commons, pipeline
from vncult.data.manifest import Paths
from vncult.data.util import JsonlCache
from vncult.resources import (
    GB,
    DiskSpaceError,
    GpuBusyError,
    GpuProcess,
    GpuStatus,
    ensure_disk,
    exit_on_resource_error,
    is_disk_full,
    is_oom,
    parse_compute_apps,
    retry_on_oom,
    wait_for_gpu,
)


class OutOfMemoryError(RuntimeError):
    """Stands in for torch.OutOfMemoryError (matched by class name)."""


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def statuses(*items):
    """A status function returning ``items`` in turn, then the last one forever."""
    items = list(items)

    def status():
        return items.pop(0) if len(items) > 1 else items[0]
    return status


def free(gb, others=()):
    return GpuStatus(int(gb * GB), 128 * GB, True, list(others))


OTHER = GpuProcess(4242, "/usr/bin/python3", None)


# --- disk ---------------------------------------------------------------------------------

def test_ensure_disk_keeps_the_reserve_free(tmp_path, monkeypatch):
    monkeypatch.setenv("VNCULT_MIN_FREE_DISK_GB", "2")
    ensure_disk(tmp_path, 1 * GB, free_fn=lambda p: 3 * GB)
    with pytest.raises(DiskSpaceError, match="rerun the same command"):
        ensure_disk(tmp_path, int(1.5 * GB), free_fn=lambda p: 3 * GB)


def test_ensure_disk_checks_a_directory_not_made_yet(tmp_path):
    ensure_disk(tmp_path / "a" / "b" / "c", 0)  # measures tmp_path's disk


def test_is_disk_full_follows_the_cause_chain():
    full = OSError(errno.ENOSPC, "No space left on device")
    try:
        try:
            raise full
        except OSError as e:
            raise RuntimeError("could not save") from e
    except RuntimeError as wrapped:
        assert is_disk_full(wrapped)
    assert not is_disk_full(OSError(errno.ENOENT, "missing"))
    assert not is_disk_full(ValueError("x"))


# --- GPU ----------------------------------------------------------------------------------

def test_parse_compute_apps_skips_this_process_and_handles_unknown_memory():
    text = "123, /usr/bin/python3, 2048\n456, ollama, [N/A]\n789, me, 100\n"
    procs = parse_compute_apps(text, own_pid=789)
    assert [(p.pid, p.name, p.used_mb) for p in procs] == [
        (123, "/usr/bin/python3", 2048.0), (456, "ollama", None)]
    assert str(procs[0]) == "python3 (pid 123, 2.0 GB)"


def test_wait_returns_at_once_when_memory_is_free():
    clock = FakeClock()
    status = wait_for_gpu(10 * GB, "x", "cuda", policy="wait", status_fn=statuses(free(50)),
                          sleep=clock.sleep, clock=clock)
    assert status.free == 50 * GB and clock.sleeps == []


def test_wait_waits_until_memory_frees_up():
    clock = FakeClock()
    wait_for_gpu(10 * GB, "x", "cuda", policy="wait", timeout=600, poll=30,
                 status_fn=statuses(free(2, [OTHER]), free(5, [OTHER]), free(40)),
                 sleep=clock.sleep, clock=clock)
    assert clock.sleeps == [30, 30]


def test_wait_shares_the_gpu_when_memory_is_enough_but_exclusive_waits():
    clock = FakeClock()
    wait_for_gpu(10 * GB, "x", "cuda", policy="wait", status_fn=statuses(free(50, [OTHER])),
                 sleep=clock.sleep, clock=clock)
    assert clock.sleeps == []
    wait_for_gpu(10 * GB, "x", "cuda", policy="exclusive", timeout=600, poll=30,
                 status_fn=statuses(free(50, [OTHER]), free(50)), sleep=clock.sleep, clock=clock)
    assert clock.sleeps == [30]


def test_wait_gives_up_after_the_timeout_and_fail_policy_does_not_wait():
    clock = FakeClock()
    with pytest.raises(GpuBusyError, match="gave up after 2 min"):
        wait_for_gpu(10 * GB, "x", "cuda", policy="wait", timeout=120, poll=30,
                     status_fn=statuses(free(2, [OTHER])), sleep=clock.sleep, clock=clock)
    clock = FakeClock()
    with pytest.raises(GpuBusyError, match="VNCULT_GPU_POLICY=fail"):
        wait_for_gpu(10 * GB, "x", "cuda", policy="fail", status_fn=statuses(free(2)),
                     sleep=clock.sleep, clock=clock)
    assert clock.sleeps == []


def test_wait_does_nothing_off_cuda_or_when_ignored():
    def boom():
        raise AssertionError("must not query the GPU")
    assert wait_for_gpu(10 * GB, "x", "cpu", policy="wait", status_fn=boom) is None
    assert wait_for_gpu(10 * GB, "x", "cuda", policy="ignore", status_fn=boom) is None


def test_policy_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("VNCULT_GPU_POLICY", "sometimes")
    with pytest.raises(ValueError, match="VNCULT_GPU_POLICY"):
        resources.gpu_policy()


def test_is_oom_recognizes_torch_and_cuda_messages():
    assert is_oom(OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert is_oom(RuntimeError("CUDA error: out of memory"))
    assert is_oom(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate"))
    assert not is_oom(RuntimeError("shape mismatch"))
    assert not is_oom(ValueError("out of memory"))


def test_retry_on_oom_retries_then_succeeds():
    calls, clock = [], FakeClock()

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OutOfMemoryError("CUDA out of memory")
        return "ok"
    out = retry_on_oom(flaky, what="x", device="cuda", headroom=GB, policy="wait",
                       backoff=10, sleep=clock.sleep, status_fn=statuses(free(50)))
    assert out == "ok" and len(calls) == 3 and clock.sleeps == [10, 20]


def test_retry_on_oom_gives_up_and_leaves_other_errors_alone():
    def always():
        raise OutOfMemoryError("CUDA out of memory")
    with pytest.raises(GpuBusyError, match="after 2 tries"):
        retry_on_oom(always, what="x", device="cuda", headroom=GB, retries=1, policy="wait",
                     sleep=lambda s: None, status_fn=statuses(free(50)))
    with pytest.raises(GpuBusyError, match="after 1 tries"):
        retry_on_oom(always, what="x", device="cuda", headroom=GB, policy="fail")

    def broken():
        raise RuntimeError("shape mismatch")
    with pytest.raises(RuntimeError, match="shape mismatch"):
        retry_on_oom(broken, what="x", device="cuda", headroom=GB, policy="wait")


def test_model_size_from_its_id():
    assert resources.params_from_model_id("Qwen/Qwen3-VL-8B-Instruct") == 8.0
    assert resources.params_from_model_id("Qwen/Qwen3-VL-2B-Instruct") == 2.0
    assert resources.params_from_model_id("org/model-1.5B") == 1.5
    assert resources.params_from_model_id("openai/clip-vit-large-patch14") is None
    assert 20 * GB < resources.gpu_need_for_params(8) < 25 * GB


# --- entry points -------------------------------------------------------------------------

def test_exit_codes_for_resource_errors(capsys):
    @exit_on_resource_error
    def main(exc):
        raise exc

    assert main(DiskSpaceError("full")) == 74
    assert main(OSError(errno.ENOSPC, "No space left on device")) == 74
    assert main(GpuBusyError("busy")) == 75
    assert main(OutOfMemoryError("CUDA out of memory")) == 75
    with pytest.raises(KeyError):
        main(KeyError("other errors pass through"))
    assert "No space left" in capsys.readouterr().err


def test_resume_starts_at_the_failed_step_inside_the_range():
    names = list(pipeline.STAGES)
    failed = {"status": "failed", "failed_step": "caption"}
    assert pipeline.resume_step(failed, names, "fetch", "datasheet") == "caption"
    assert pipeline.resume_step(failed, names, "dedupe", "datasheet") == "caption"
    assert pipeline.resume_step(failed, names, "fetch", "filter") == "fetch"
    assert pipeline.resume_step({"status": "finished"}, names, "dedupe", "datasheet") == "dedupe"
    assert pipeline.resume_step(None, names, "fetch", "datasheet") == "fetch"


def test_pipeline_records_the_failed_step_and_resumes_there(tmp_path, monkeypatch):
    ran = []

    def stage(name, code=0):
        def main(argv):
            ran.append(name)
            return code
        return main

    stages = {n: stage(n) for n in pipeline.STAGES}
    stages["caption"] = stage("caption", 75)
    monkeypatch.setattr(pipeline, "STAGES", stages)
    root = tmp_path / "data"
    assert pipeline.main(["--data-root", str(root)]) == 75
    assert ran == ["fetch", "dedupe", "filter", "caption"]
    status = json.loads((Paths(root).processed / pipeline.STATUS_FILE).read_text())
    assert status["failed_step"] == "caption" and status["exit_code"] == 75

    ran.clear()
    stages["caption"] = stage("caption")
    assert pipeline.main(["--data-root", str(root), "--resume"]) == 0
    assert ran == ["caption", "split", "datasheet"]
    status = json.loads((Paths(root).processed / pipeline.STATUS_FILE).read_text())
    assert status["status"] == "finished"


class FakeClient:
    def __init__(self, error=None):
        self.error, self.calls = error, 0

    def download(self, url):
        self.calls += 1
        if self.error:
            raise self.error
        img = Image.new("RGB", (800, 600), "red")
        import io
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return buf.getvalue()


def _rows(n):
    return [{"id": f"commons_{i}", "mime": "image/jpeg", "file_url": f"https://x/{i}.jpg",
             "concept": "ao_dai", "fetch_drop": None} for i in range(n)]


def test_download_stops_on_a_full_disk_instead_of_failing_every_file(tmp_path):
    client = FakeClient(OSError(errno.ENOSPC, "No space left on device"))
    rows = _rows(5)
    with pytest.raises(DiskSpaceError, match="filled up"):
        fetch_commons.download_all(client, rows, Paths(tmp_path))
    assert client.calls == 1 and all(r["fetch_drop"] is None for r in rows)
    assert not list((tmp_path / "raw" / "images").glob("*"))  # no .part left behind


def test_download_checks_free_space_before_starting(tmp_path, monkeypatch):
    monkeypatch.setenv("VNCULT_MIN_FREE_DISK_GB", str(10**9))  # more than any disk
    client = FakeClient()
    with pytest.raises(DiskSpaceError, match="downloading 3 images"):
        fetch_commons.download_all(client, _rows(3), Paths(tmp_path))
    assert client.calls == 0


def test_download_still_records_ordinary_failures(tmp_path):
    rows = _rows(2)
    failures = fetch_commons.download_all(FakeClient(ConnectionError("reset")), rows,
                                          Paths(tmp_path))
    assert len(failures) == 2 and rows[0]["fetch_drop"].startswith("download:ConnectionError")


def test_jsonl_cache_starts_a_new_line_after_a_cut_short_one(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"key": "a", "value": 1}\n{"key": "b", "val', encoding="utf-8")
    cache = JsonlCache(path)
    cache.set("c", 3)
    again = JsonlCache(path)
    assert again.get("a") == 1 and again.get("c") == 3 and "b" not in again


# --- preflight ----------------------------------------------------------------------------

def test_models_for_each_phase_and_device():
    cfg = {"clip_model": "openai/clip-vit-large-patch14",
           "filter": {"nsfw_model": "Falconsai/nsfw_image_detection"},
           "caption": {"model": "Qwen/Qwen3-VL-8B-Instruct",
                       "cpu_model": "Qwen/Qwen3-VL-2B-Instruct"}}
    gpu = preflight.models_for({1, 2}, "cuda", cfg)
    assert [m.repo for m in gpu] == [preflight.SDXL_REPO, "openai/clip-vit-large-patch14",
                                     "Falconsai/nsfw_image_detection",
                                     "Qwen/Qwen3-VL-8B-Instruct"]
    assert preflight.models_for({2}, "cpu", cfg)[-1].repo == "Qwen/Qwen3-VL-2B-Instruct"
    assert sum(m.download_bytes for m in gpu) == pytest.approx(26.54 * GB, rel=1e-3)


def test_missing_bytes_counts_what_is_already_cached(tmp_path):
    model = preflight.Model("Falconsai/nsfw_image_detection", 2, "NSFW filter", "transformers")
    assert preflight.missing_bytes(model, tmp_path) == model.download_bytes
    blobs = tmp_path / "models--Falconsai--nsfw_image_detection" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc.incomplete").write_bytes(b"x" * 1000)
    assert preflight.missing_bytes(model, tmp_path) == model.download_bytes - 1000


def test_phase1_counts_renders_not_made_yet(tmp_path):
    assert preflight.phase1_missing_renders(tmp_path, smoke=False) == (136, 136)
    (tmp_path / "ao_dai").mkdir()
    (tmp_path / "ao_dai" / "scene__seed0.png").write_bytes(b"png")
    assert preflight.phase1_missing_renders(tmp_path, smoke=True) == (0, 1)
    assert preflight.phase1_missing_renders(tmp_path, smoke=False) == (135, 136)


def test_needs_on_one_disk_are_added_up(tmp_path):
    needs = [preflight.Need("a", tmp_path / "x", 3 * GB), preflight.Need("b", tmp_path, GB)]
    disks = preflight.group_by_disk(needs, free_fn=lambda p: 100 * GB)
    assert len(disks) == 1 and disks[0]["need"] == 4 * GB
    assert os.path.ismount(disks[0]["path"])


# --- Phase 1 renderer ---------------------------------------------------------------------

def test_render_is_retried_after_running_out_of_memory(tmp_path, monkeypatch):
    """generate.main end to end with a fake SDXL on a fake GPU: the first render runs
    out of memory, the retry starts from the same seed, and image and sidecar are saved."""
    from vncult import sdxl
    from vncult.infer import generate

    seeds = []

    class FakePipe:
        calls = 0

        def __call__(self, generator, callback_on_step_end, **kwargs):
            seeds.append(generator.initial_seed())
            FakePipe.calls += 1
            if FakePipe.calls == 1:
                raise OutOfMemoryError("CUDA out of memory. Tried to allocate 1.00 GiB")
            for step in range(3):
                callback_on_step_end(self, step, 0, {})
            return type("Out", (), {"images": [Image.new("RGB", (64, 64), "blue")]})()

    monkeypatch.setenv("VNCULT_GPU_POLICY", "ignore")
    monkeypatch.setattr(resources.time, "sleep", lambda s: None)
    monkeypatch.setattr(sdxl, "load_sdxl", lambda *a, **k: FakePipe())
    monkeypatch.setattr(sdxl, "use_sdpa", lambda pipe: False)
    monkeypatch.setattr(sdxl, "set_scheduler", lambda pipe, name: "EulerDiscreteScheduler")
    monkeypatch.setattr(sdxl, "PromptEncoder", lambda pipe: lambda prompt, negative: {})
    monkeypatch.setattr(sdxl, "synchronize", lambda device: None)
    monkeypatch.setattr(sdxl, "device_name", lambda device: "Fake GPU")

    out = tmp_path / "renders"
    code = generate.main(["--out-dir", str(out), "--concepts", "ao_dai", "--templates", "scene",
                          "--seeds", "0", "--device", "cuda"])
    assert code == 0 and seeds == [0, 0]
    png, sidecar = out / "ao_dai" / "scene__seed0.png", out / "ao_dai" / "scene__seed0.json"
    assert Image.open(png).size == (64, 64)
    record = json.loads(sidecar.read_text())
    assert record["runtime"]["device"] == "cuda" and record["runtime"]["gpu_shared_with"] == []
    assert not list(out.rglob("*.part"))
