"""Step 4 of the dataset pipeline: caption every kept image with a local vision-language
model (VLM), in the two styles the Phase 3 ablation compares.

    python -m vncult.data.caption
    python -m vncult.data.caption --model Qwen/Qwen3-VL-2B-Instruct --dtype bfloat16

- ``caption_tags``: ``"<concept>, <subject>, <setting>, <time/lighting>, <photo style>"``
- ``caption_nl``:   one natural-language sentence

VLMs share the base model's blind spot: they may call an áo dài a qipao. So the VLM never
decides what the concept is. The concept comes from the image's source category, and the
prompt states it as ground truth with a short gloss. The VLM describes only the subject,
setting, lighting and style. ``schema.py`` checks every answer (see its docstring). An
invalid answer is sent back once with its problems listed. If the retry is invalid too, the
caption is built from the fields that pass (``caption_status = "fallback"``).

Model: ``--model``, or the config's ``caption.model`` on a CUDA GPU and
``caption.cpu_model`` elsewhere (an 8B VLM takes minutes per image on a CPU). Answers are
cached per image, concept, model and prompt version in data/cache/captions/, so an
interrupted run resumes where it stopped and a rerun takes seconds.

Outputs: the captions go into the dataset files the split step writes
(data/processed/dataset/train.jsonl and test.jsonl), which caption and split share.
In data/processed/steps/4_caption/:
  manifest.parquet   the full table: adds caption_tags, caption_nl, caption_status,
                     caption_model and caption_problems
  report.json        status counts per concept, seconds per image, model and device
The VLM's raw answers stay in the cache, data/cache/captions/<model>.jsonl.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from functools import partial

from vncult.data.embed import slug
from vncult.data.manifest import (
    Paths,
    active,
    add_common_args,
    load_config,
    read_previous,
    write_step,
)
from vncult.data.schema import (
    PHOTO_STYLES,
    TIME_LIGHTING,
    CaptionError,
    fallback,
    parse_answer,
    validate,
)
from vncult.data.util import JsonlCache, Progress, load_rgb, log, utf8_stdout
from vncult.resources import (
    GB,
    ensure_disk,
    exit_on_resource_error,
    gpu_need_for_params,
    is_cuda,
    params_from_model_id,
    retry_on_oom,
    wait_for_gpu,
)

STEP = "caption"
PROMPT_VERSION = 1  # bump when the prompt changes, so cached answers are redone

PROMPT = """\
This photo comes from a collection about {name}: {gloss}.
"{name}" is the ground-truth label. The photo shows {name}, even where it resembles \
something from another culture.

Describe the photo as a JSON object with exactly these keys:
"subject": who or what is shown, at most 8 words
"setting": where it is, at most 8 words
"time_lighting": one of: {time_lighting}
"photo_style": one of: {photo_styles}
"sentence": one sentence of 12 to 40 words describing the photo, as a caption for training \
an image generator. It must use the exact words "{name}".{banned}

Describe only what is visible. Answer with the JSON object only."""

# What one caption needs on top of the loaded weights: the vision encoder at 512 px and a
# KV cache of under 1,000 tokens.
VLM_HEADROOM = 4 * GB


def vlm_gpu_need(model_id: str) -> int:
    """GPU memory to load and run ``model_id``, from the size in its name (24 GB if none)."""
    billions = params_from_model_id(model_id)
    return gpu_need_for_params(billions) if billions else 24 * GB


RETRY = "Your answer had these problems: {problems}. Answer again with the corrected JSON object only."


def build_prompt(name: str, gloss: str, confusions: list[str]) -> str:
    banned = (f" Never use these words: {', '.join(confusions)}." if confusions else "")
    return PROMPT.format(name=name, gloss=" ".join(gloss.split()), banned=banned,
                         time_lighting=", ".join(TIME_LIGHTING),
                         photo_styles=", ".join(PHOTO_STYLES))


def finalize(answers: list[str], name: str, confusions: list[str]) -> dict:
    """Captions from the VLM's answers: the first valid one, else a fallback."""
    problems: list[str] = []
    raw = None
    for i, answer in enumerate(answers):
        try:
            raw = parse_answer(answer)
            cap = validate(raw, name, confusions)
            return {"tags": cap.tags, "sentence": cap.sentence,
                    "status": "ok" if i == 0 else "retried", "problems": problems}
        except CaptionError as e:
            problems = e.problems
    cap = fallback(raw, name, confusions)
    return {"tags": cap.tags, "sentence": cap.sentence, "status": "fallback", "problems": problems}


class Captioner:
    def __init__(self, model_id: str, device: str, dtype, max_new_tokens: int):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device, self.max_new_tokens = device, max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)
        if is_cuda(device):
            # Straight onto the GPU: no second copy of the weights in CPU memory, which on
            # the GB10's shared memory would briefly need twice the model's size.
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=dtype, device_map=device)
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
            self.model.to(device)
        self.model.eval()

    def ask(self, messages: list[dict]) -> str:
        import torch

        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()

    def caption(self, image, prompt: str, name: str, confusions: list[str]) -> list[str]:
        """The VLM's answers: one, or two when the first is invalid."""
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": prompt}]}]
        first = self.ask(messages)
        if finalize([first], name, confusions)["status"] == "ok":
            return [first]
        problems = finalize([first], name, confusions)["problems"]
        messages += [
            {"role": "assistant", "content": [{"type": "text", "text": first}]},
            {"role": "user", "content": [{"type": "text", "text": RETRY.format(
                problems="; ".join(problems))}]},
        ]
        return [first, self.ask(messages)]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 4: caption the kept images with a local VLM.")
    add_common_args(p)
    p.add_argument("--model", help="VLM id (default: the config's, by device)")
    p.add_argument("--device", default="auto", help="auto, cuda, xpu or cpu")
    p.add_argument("--dtype", default="auto",
                   help="auto (bf16 on cuda, fp16 on xpu, fp32 on cpu), bfloat16, float16, float32")
    p.add_argument("--limit", type=int, help="caption at most N new images (timing tests)")
    return p.parse_args(argv)


@exit_on_resource_error
def main(argv: list[str] | None = None) -> int:
    utf8_stdout()
    args = parse_args(argv)
    start = time.perf_counter()
    cfg = load_config(args.config)
    paths = Paths(args.data_root)
    df = read_previous(paths, STEP)
    for col in ("caption_tags", "caption_nl", "caption_status", "caption_model",
                "caption_problems"):
        df[col] = None
    idx = df.index[active(df)].tolist()
    sub = df.loc[idx]

    import torch

    from vncult.sdxl import default_dtype, resolve_device

    device = resolve_device(args.device)
    dtype = default_dtype(device) if args.dtype == "auto" else getattr(torch, args.dtype)
    model_id = args.model or cfg["caption"]["model" if is_cuda(device) else "cpu_model"]
    side = cfg["caption"]["max_image_side"]
    cache = JsonlCache(paths.cache / "captions" / f"{slug(model_id)}.jsonl")

    def key(row) -> str:
        return f"{row['sha256']}|{row['concept']}|v{PROMPT_VERSION}|{side}"

    todo = [r for r in sub.to_dict("records") if key(r) not in cache]
    cached = len(sub) - len(todo)
    skipped = 0
    if args.limit is not None:
        skipped = max(0, len(todo) - args.limit)
        todo = todo[: args.limit]
    log(STEP, f"{len(sub)} images: {cached} cached, {len(todo)} to caption"
              + (f", {skipped} left for later (--limit)" if skipped else "")
              + f" with {model_id} on {device} ({str(dtype).removeprefix('torch.')})")
    load_seconds = 0.0
    if todo:
        ensure_disk(cache.path.parent, len(todo) * 4000, "the caption cache")
        wait_for_gpu(vlm_gpu_need(model_id), f"caption model ({model_id})", device)
        t0 = time.perf_counter()
        captioner = Captioner(model_id, device, dtype, cfg["caption"]["max_new_tokens"])
        load_seconds = time.perf_counter() - t0
        log(STEP, f"model loaded in {load_seconds:.0f} s")
        progress = Progress(STEP, len(todo))
        for row in todo:
            entry = cfg["concepts"][row["concept"]]
            t0 = time.perf_counter()
            image = load_rgb(paths.image(row["path"]), max_side=side)
            prompt = build_prompt(entry["name"], entry["gloss"], entry["confusions"])
            answers = retry_on_oom(
                partial(captioner.caption, image, prompt, entry["name"], entry["confusions"]),
                what=f"caption {row['id']}", device=device, headroom=VLM_HEADROOM)
            seconds = time.perf_counter() - t0
            cache.set(key(row), {"answers": answers, "seconds": round(seconds, 2),
                                 "device": device, "dtype": str(dtype)})
            status = finalize(answers, entry["name"], entry["confusions"])["status"]
            progress.update(note=f"{seconds:.1f} s {status} {row['id']}")

    captioned, seconds = 0, []
    for i, row in zip(idx, sub.to_dict("records")):
        cached = cache.get(key(row))
        if cached is None:  # skipped by --limit
            continue
        entry = cfg["concepts"][row["concept"]]
        result = finalize(cached["answers"], entry["name"], entry["confusions"])
        df.loc[i, ["caption_tags", "caption_nl", "caption_status", "caption_model",
                   "caption_problems"]] = [result["tags"], result["sentence"], result["status"],
                                           model_id, "; ".join(result["problems"]) or None]
        seconds.append(cached["seconds"])
        captioned += 1

    out = paths.step_dir(STEP)
    status = {str(cid): rows["caption_status"].value_counts().to_dict()
              for cid, rows in df.loc[idx].groupby("concept")}
    report = {
        "model": model_id,
        "device": device,
        "dtype": str(dtype).removeprefix("torch."),
        "prompt_version": PROMPT_VERSION,
        "max_image_side": side,
        "images": len(idx),
        "captioned": captioned,
        "uncaptioned": len(idx) - captioned,
        "status_per_concept": status,
        "timing": {
            "model_load_seconds": round(load_seconds, 1),
            "new_captions": len(todo),
            "seconds_per_image_median": round(statistics.median(seconds), 2) if seconds else None,
            "seconds_per_image_mean": round(statistics.fmean(seconds), 2) if seconds else None,
            "torch_threads": torch.get_num_threads(),
        },
    }
    write_step(paths, STEP, df, report, time.perf_counter() - start)
    log(STEP, f"captioned {captioned} of {len(idx)} images -> {out}")
    if captioned < len(idx):
        log(STEP, f"warning: {len(idx) - captioned} images have no caption yet; "
                  "the split step needs them all, so run this step again without --limit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
