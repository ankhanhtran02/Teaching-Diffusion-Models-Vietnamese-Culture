"""Step 5 of the dataset pipeline: split the captioned images into a training set (about
85%) and a test set (about 15%), stratified by concept, and write the final dataset. The
test images are held out: never trained on, and Phase 6 uses them as the real-image
reference for KID/FID.

    python -m vncult.data.split

Related images, such as the same scene shot twice or the same building from a step to the
side, stay on the same side of the split. Two images are related when their pHash distance
is at most ``group_phash_max_distance`` or their CLIP cosine is at least
``group_clip_min_cosine``. These thresholds are looser than the dedupe ones. Relations are
grouped transitively, and each group goes wholly to train or wholly to test. Within a
concept, groups are shuffled by a hash of the seed and the group's first id, so the split
doesn't depend on row order. Groups are then moved to test until it reaches its share.

The leakage check then compares every train image with every test image using the dedupe
thresholds. Any pair that fires fails the step, so a leaky split is never saved.

Outputs (the caption and split steps share the dataset files):
  data/processed/dataset/train.jsonl, test.jsonl
      one line per image: id, image (path from the data root), concept, caption, tags,
      caption status, size, license, author and source URL
  data/processed/manifest.parquet     the final full table (a copy of the step's)
  data/processed/steps/5_split/
    manifest.parquet     adds split ("train" / "test") and split_group
    leakage_check.json   cross-split pairs found under the dedupe thresholds (must be 0)
    report.json          images per concept and split
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time

import numpy as np

from vncult.data.dedupe import groups_from_pairs, hamming, similar_pairs
from vncult.data.embed import ClipEmbedder
from vncult.data.manifest import (
    Paths,
    active,
    add_common_args,
    load_config,
    read_previous,
    write_json,
    write_step,
)
from vncult.data.util import log, utf8_stdout
from vncult.resources import exit_on_resource_error

STEP = "split"
TRAIN, TEST = "train", "test"
# Dataset fields: output name -> manifest column.
FIELDS = {
    "id": "id", "image": "path", "concept": "concept", "concept_name": "concept_name",
    "caption": "caption_nl", "tags": "caption_tags", "caption_status": "caption_status",
    "width": "width", "height": "height", "license": "license", "license_url": "license_url",
    "author": "author", "source_url": "page_url", "source": "source",
}


def assign(ids: list[str], concepts: list[str], groups: list[int], fraction: float,
           seed: int) -> list[str]:
    """``"train"`` or ``"test"`` per image. Whole groups move to test, per concept, in a
    seeded order, until each concept's test share reaches ``fraction``."""
    members: dict[int, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    by_concept: dict[str, list[list[int]]] = {}
    for local in members.values():
        first = min(local, key=lambda i: ids[i])
        by_concept.setdefault(concepts[first], []).append(local)
    split = [TRAIN] * len(ids)
    for _concept, groups_c in sorted(by_concept.items()):
        size = sum(len(g) for g in groups_c)
        target = round(fraction * size)
        order = sorted(groups_c, key=lambda g: hashlib.sha256(
            f"{seed}:{min(ids[i] for i in g)}".encode()).hexdigest())
        held = 0
        for g in order:
            if held >= target:
                break
            if held + len(g) <= target:
                for i in g:
                    split[i] = TEST
                held += len(g)
    return split


def cross_split_pairs(hashes: np.ndarray, emb: np.ndarray, split: list[str], max_bits: int,
                      min_cos: float) -> list[tuple[int, int, int, float]]:
    """``(train index, test index, pHash distance, cosine)`` for every train/test pair that
    the dedupe thresholds call duplicates. A correct split has none."""
    s = np.array(split)
    tr, te = np.nonzero(s == TRAIN)[0], np.nonzero(s == TEST)[0]
    if not len(tr) or not len(te):
        return []
    dist = hamming(np.asarray(hashes, dtype=np.uint64))[np.ix_(tr, te)]
    cos = emb[tr] @ emb[te].T
    a, b = np.nonzero((dist <= max_bits) | (cos >= min_cos))
    return [(int(tr[i]), int(te[j]), int(dist[i, j]), float(cos[i, j])) for i, j in zip(a, b)]


def dataset_records(rows) -> list[dict]:
    """The dataset file lines for ``rows`` (a DataFrame), sorted by id."""
    out = []
    for rec in rows.sort_values("id").to_dict("records"):
        line = {name: rec[col] for name, col in FIELDS.items()}
        line["width"], line["height"] = int(line["width"]), int(line["height"])
        out.append(line)
    return out


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 5: stratified, group-aware train/test split.")
    add_common_args(p)
    return p.parse_args(argv)


@exit_on_resource_error
def main(argv: list[str] | None = None) -> int:
    utf8_stdout()
    args = parse_args(argv)
    start = time.perf_counter()
    cfg = load_config(args.config)
    paths = Paths(args.data_root)
    df = read_previous(paths, STEP)
    df["split"] = None
    df["split_group"] = None
    keep = active(df)
    missing = keep & df["caption_nl"].isna()
    if missing.any():
        log(STEP, f"error: {int(missing.sum())} kept images have no caption; "
                  "run `python -m vncult.data.caption` to finish captioning first")
        return 1
    idx = df.index[keep].tolist()
    sub = df.loc[idx]
    ids, concepts = sub["id"].tolist(), sub["concept"].tolist()
    hashes = np.array([int(h, 16) for h in sub["phash"]], dtype=np.uint64)
    # Every kept image was embedded by dedupe, so this reads the cache and loads no model.
    emb = ClipEmbedder(cfg["clip_model"], paths.cache).images(
        sub["sha256"].tolist(), [paths.image(p) for p in sub["path"]], label=STEP)

    rules = cfg["split"]
    related = similar_pairs(hashes, emb, rules["group_phash_max_distance"],
                            rules["group_clip_min_cosine"])
    groups = groups_from_pairs(len(idx), related)
    split = assign(ids, concepts, groups, rules["test_fraction"], cfg["seed"])
    df.loc[idx, "split"] = split
    df.loc[idx, "split_group"] = [ids[g] for g in groups]

    dd = cfg["dedupe"]
    leaks = cross_split_pairs(hashes, emb, split, dd["phash_max_distance"], dd["clip_min_cosine"])
    out = paths.step_dir(STEP)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "leakage_check.json", {
        "thresholds": dd,
        "train": split.count(TRAIN),
        "test": split.count(TEST),
        "cross_split_duplicate_pairs": len(leaks),
        "pairs": [{"train": ids[a], "test": ids[b], "phash_distance": d,
                   "clip_cosine": round(c, 4)} for a, b, d, c in leaks],
    })
    if leaks:
        log(STEP, f"error: {len(leaks)} near-duplicate pairs straddle the split "
                  f"(see {out / 'leakage_check.json'}); the group thresholds must be looser "
                  "than the dedupe thresholds")
        return 1

    final = df.loc[idx]
    dataset = paths.processed / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    for name in (TRAIN, TEST):
        with (dataset / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for line in dataset_records(final[final["split"] == name]):
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
    counts = {str(cid): {s: int((rows["split"] == s).sum()) for s in (TRAIN, TEST)}
              for cid, rows in final.groupby("concept")}
    sizes = [groups.count(g) for g in set(groups)]
    report = {
        "test_fraction": rules["test_fraction"],
        "seed": cfg["seed"],
        "images": len(idx),
        "per_concept": counts,
        "totals": {TRAIN: split.count(TRAIN), TEST: split.count(TEST)},
        "related_pairs": len(related),
        "groups": len(sizes),
        "largest_group": max(sizes, default=0),
        "cross_split_duplicate_pairs": 0,
        "dataset": str(dataset),
    }
    step_dir = write_step(paths, STEP, df, report, time.perf_counter() - start)
    shutil.copyfile(step_dir / "manifest.parquet", paths.manifest)
    log(STEP, f"train {report['totals'][TRAIN]}, test {report['totals'][TEST]}, "
              f"no cross-split duplicates -> {dataset}/{{train,test}}.jsonl")
    for cid, c in counts.items():
        log(STEP, f"  {cid:<11} train {c[TRAIN]:>4}  test {c[TEST]:>4}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
