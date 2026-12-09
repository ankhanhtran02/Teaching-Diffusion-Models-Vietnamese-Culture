"""Step 3 of the dataset pipeline: keep images that are big enough, on topic, safe and
free of watermarks, plus a manual pass.

    python -m vncult.data.filter

Checks, in order; the first one that fails goes into ``filter_drop``:
1. size       the short side is at least ``min_short_side`` and the aspect ratio at most
              ``max_aspect`` (wider images fall outside SDXL's training buckets);
2. manual     the id is listed in configs/manual_rejects.yaml;
3. nsfw       an NSFW image classifier gives a probability above ``max_nsfw_prob``;
4. watermark  the Commons file is in a watermark category, or CLIP zero-shot ("a photo with
              a watermark" vs "a photo") gives a probability above ``max_watermark_prob``;
5. offtopic   CLIP zero-shot puts the image in a junk class (map, diagram, page of text,
              logo, drawing, ...) with probability above ``max_junk_prob``, or the image's
              CLIP similarity to its concept's best prompt is below ``min_concept_similarity``.

The manual pass: open the contact sheets, add the ids to drop to
configs/manual_rejects.yaml with a reason, and rerun this step. Every score is cached, so a
rerun takes seconds. The sheets list kept images least on-topic first, so the doubtful
ones come first.

Outputs (data/processed/steps/3_filter/):
  remaining.txt                   ids of the images that remain, one per line
  removed.csv                     the removed images: id, concept, reason, and every score
  contact_sheets/<concept>_kept.jpg, <concept>_dropped.jpg
  manifest.parquet                the full table: adds clip_sim, junk_prob, watermark_prob,
                                  nsfw_prob, commons_watermark and filter_drop
  clip_similarity.png             CLIP similarity histogram per concept, threshold marked
  report.json                     kept and dropped per concept and reason, timings
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from vncult.data.embed import ClipEmbedder, slug
from vncult.data.manifest import (
    Paths,
    active,
    add_common_args,
    load_config,
    read_previous,
    write_step,
)
from vncult.data.util import (
    JsonlCache,
    Progress,
    contact_sheet,
    load_rgb,
    log,
    size_problem,
    utf8_stdout,
)
from vncult.resources import GB, exit_on_resource_error, retry_on_oom, wait_for_gpu

STEP = "filter"
NSFW_GPU_NEED = 1 * GB  # a ViT-base classifier and a batch of 16
SCORE_COLUMNS = ["clip_sim", "junk_prob", "watermark_prob", "nsfw_prob", "commons_watermark"]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def zero_shot(img: np.ndarray, positive: np.ndarray, negative: np.ndarray, scale: float) -> np.ndarray:
    """Probability mass CLIP puts on the ``positive`` prompts when choosing among all of them.
    ``img`` is (n, d); the prompt arrays are (k, d); all L2-normalized."""
    logits = scale * np.concatenate([img @ positive.T, img @ negative.T], axis=1)
    return softmax(logits)[:, : len(positive)].sum(axis=1)


def decide(row: dict, rules: dict, manual: dict[str, str]) -> str | None:
    """The first failing check for one image, or None if it passes them all."""
    problem = size_problem(int(row["width"]), int(row["height"]),
                           rules["min_short_side"], rules["max_aspect"])
    if problem:
        return f"size:{problem}"
    if row["id"] in manual:
        return f"manual:{manual[row['id']]}"
    if row["nsfw_prob"] > rules["max_nsfw_prob"]:
        return f"nsfw:{row['nsfw_prob']:.2f}"
    if row["commons_watermark"]:
        return "watermark:commons category"
    if row["watermark_prob"] > rules["max_watermark_prob"]:
        return f"watermark:{row['watermark_prob']:.2f}"
    if row["junk_prob"] > rules["max_junk_prob"]:
        return f"offtopic:junk {row['junk_prob']:.2f}"
    if row["clip_sim"] < rules["min_concept_similarity"]:
        return f"offtopic:similarity {row['clip_sim']:.3f}"
    return None


class NsfwScorer:
    """Probability that an image is NSFW, from an image classifier, cached by file sha256."""

    def __init__(self, model_id: str, cache_dir: Path, device: str = "auto", batch_size: int = 16):
        self.model_id, self.device_name, self.batch_size = model_id, device, batch_size
        self.cache = JsonlCache(Path(cache_dir) / "nsfw" / f"{slug(model_id)}.jsonl")

    def scores(self, keys: list[str], files: list[Path]) -> list[float]:
        todo = list({k: f for k, f in zip(keys, files) if k not in self.cache}.items())
        if todo:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            from vncult.sdxl import resolve_device

            device = resolve_device(self.device_name)
            wait_for_gpu(NSFW_GPU_NEED, f"NSFW classifier ({self.model_id})", device)
            processor = AutoImageProcessor.from_pretrained(self.model_id)
            model = AutoModelForImageClassification.from_pretrained(self.model_id).to(device).eval()
            labels = {i: name.lower() for i, name in model.config.id2label.items()}
            nsfw = [i for i, name in labels.items() if "nsfw" in name or "porn" in name]
            if not nsfw:
                raise ValueError(f"{self.model_id} has no NSFW label: {labels}")
            progress = Progress(f"{STEP}:nsfw", len(todo))
            for i in range(0, len(todo), self.batch_size):
                batch = todo[i : i + self.batch_size]
                inputs = processor(images=[load_rgb(f, max_side=448) for _, f in batch],
                                   return_tensors="pt")

                def classify(inputs=inputs):
                    with torch.inference_mode():
                        logits = model(**inputs.to(device)).logits
                    return logits.float().softmax(-1)[:, nsfw].sum(-1).tolist()

                probs = retry_on_oom(classify, what=f"{STEP}: NSFW batch", device=device,
                                     headroom=NSFW_GPU_NEED)
                for (k, _), p in zip(batch, probs):
                    self.cache.set(k, round(p, 5))
                progress.update(len(batch))
        return [float(self.cache.get(k)) for k in keys]


def load_manual_rejects(path: str | Path) -> dict[str, str]:
    path = Path(path)
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of id -> reason")  # noqa: TRY004
    return {str(k): str(v) for k, v in data.items()}


def write_histograms(sub, threshold: float, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    concepts = sorted(sub["concept"].unique())
    fig, axes = plt.subplots(len(concepts), 1, figsize=(7, 1.8 * len(concepts) + 0.6),
                             sharex=True, squeeze=False)
    bins = np.linspace(0.05, 0.40, 36)
    for ax, cid in zip(axes[:, 0], concepts):
        rows = sub[sub["concept"] == cid]
        kept = rows["filter_drop"].isna()
        ax.hist([rows.loc[kept, "clip_sim"], rows.loc[~kept, "clip_sim"]], bins=bins,
                stacked=True, color=["#3a7d44", "#c44536"], label=["kept", "dropped"])
        ax.axvline(threshold, color="black", linestyle="--", linewidth=1)
        ax.set_ylabel(cid, rotation=0, ha="right", va="center")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    axes[-1, 0].set_xlabel("CLIP cosine similarity to the concept's best prompt "
                           f"(dashed: threshold {threshold})")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 3: filter by size, topic, safety and watermarks.")
    add_common_args(p)
    p.add_argument("--device", default="auto", help="device for the models: auto, cuda, xpu or cpu")
    return p.parse_args(argv)


@exit_on_resource_error
def main(argv: list[str] | None = None) -> int:
    utf8_stdout()
    args = parse_args(argv)
    start = time.perf_counter()
    cfg = load_config(args.config)
    rules = cfg["filter"]
    paths = Paths(args.data_root)
    df = read_previous(paths, STEP)
    for col in [*SCORE_COLUMNS, "filter_drop"]:
        df[col] = None
    idx = df.index[active(df)].tolist()
    sub = df.loc[idx].copy()
    files = [paths.image(p) for p in sub["path"]]
    keys = sub["sha256"].tolist()

    t0 = time.perf_counter()
    clip = ClipEmbedder(cfg["clip_model"], paths.cache, device=args.device)
    emb = clip.images(keys, files, label=STEP)
    clip_sim = np.zeros(len(idx))
    junk_prob = np.zeros(len(idx))
    if len(idx):
        junk = clip.texts(rules["junk_prompts"])
        scale = clip.logit_scale
        for cid in sub["concept"].unique():
            mask = (sub["concept"] == cid).to_numpy()
            prompts = clip.texts(cfg["concepts"][cid]["clip_prompts"])
            clip_sim[mask] = (emb[mask] @ prompts.T).max(axis=1)
            junk_prob[mask] = zero_shot(emb[mask], junk, prompts, scale)
        watermark_prob = zero_shot(emb, clip.texts(rules["watermark_prompts"]),
                                   clip.texts(rules["clean_prompts"]), scale)
    else:
        watermark_prob = np.zeros(0)
    clip_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    nsfw = NsfwScorer(rules["nsfw_model"], paths.cache, device=args.device).scores(keys, files)
    nsfw_seconds = time.perf_counter() - t0

    sub["clip_sim"] = clip_sim.round(4)
    sub["junk_prob"] = junk_prob.round(4)
    sub["watermark_prob"] = watermark_prob.round(4)
    sub["nsfw_prob"] = np.round(nsfw, 4)
    sub["commons_watermark"] = sub["commons_categories"].fillna("").str.lower() \
        .str.contains("watermark")
    manual = load_manual_rejects(rules["manual_rejects"])
    sub["filter_drop"] = [decide(r, rules, manual) for r in sub.to_dict("records")]
    for col in [*SCORE_COLUMNS, "filter_drop"]:
        df.loc[idx, col] = sub[col].astype(object)

    out = paths.step_dir(STEP)
    sheets = out / "contact_sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for old in sheets.glob("*.jpg"):  # sheets of concepts or reasons that are now empty
        old.unlink()
    removed = sub[sub["filter_drop"].notna()].sort_values("id")
    removed.rename(columns={"filter_drop": "reason"}).to_csv(
        out / "removed.csv", index=False,
        columns=["id", "concept", "reason", *SCORE_COLUMNS, "width", "height", "title"])
    remaining = sorted(sub.loc[sub["filter_drop"].isna(), "id"])
    (out / "remaining.txt").write_text("".join(f"{i}\n" for i in remaining), encoding="utf-8")
    (out / "scores.csv").unlink(missing_ok=True)  # replaced by removed.csv
    for cid, rows in sub.groupby("concept"):
        kept = rows[rows["filter_drop"].isna()].sort_values("clip_sim")
        dropped = rows[rows["filter_drop"].notna()].sort_values("filter_drop")
        for name, part, reason in (("kept", kept, False), ("dropped", dropped, True)):
            items = [(paths.image(r["path"]), [
                r["id"],
                f"sim {r['clip_sim']:.3f}  junk {r['junk_prob']:.2f}",
                f"wm {r['watermark_prob']:.2f}  nsfw {r['nsfw_prob']:.2f}",
                *([str(r["filter_drop"])] if reason else []),
            ]) for r in part.to_dict("records")]
            contact_sheet([items], sheets / f"{cid}_{name}.jpg",
                          title=f"{cid}: {len(items)} {name}"
                                + ("" if reason else " (least on-topic first)"))
    if len(sub):
        write_histograms(sub, rules["min_concept_similarity"], out / "clip_similarity.png")

    unknown = sorted(set(manual) - set(df["id"]))
    if unknown:
        log(STEP, f"warning: manual_rejects lists ids not in the manifest: {unknown[:5]}")
    reasons = {str(cid): dict(Counter(str(r).split(":")[0] for r in rows["filter_drop"].dropna()))
               for cid, rows in sub.groupby("concept")}
    quantiles = {str(cid): {q: round(float(rows["clip_sim"].quantile(q)), 3)
                            for q in (0.05, 0.25, 0.5, 0.75)}
                 for cid, rows in sub.groupby("concept")}
    report = {
        "thresholds": {k: v for k, v in rules.items() if not k.endswith("prompts")},
        "images_checked": len(idx),
        "dropped": int(sub["filter_drop"].notna().sum()),
        "dropped_per_concept_by_reason": reasons,
        "clip_similarity_quantiles": quantiles,
        "manual_rejects": len(manual),
        "timing": {"clip_seconds": round(clip_seconds, 1), "nsfw_seconds": round(nsfw_seconds, 1),
                   "nsfw_model": rules["nsfw_model"], "clip_model": cfg["clip_model"]},
    }
    write_step(paths, STEP, df, report, time.perf_counter() - start)
    log(STEP, f"kept {len(idx) - report['dropped']} of {len(idx)} images "
              f"({report['dropped']} dropped) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
