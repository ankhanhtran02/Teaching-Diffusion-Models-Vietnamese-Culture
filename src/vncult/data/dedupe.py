"""Step 2 of the dataset pipeline: remove duplicate and near-duplicate images.

    python -m vncult.data.dedupe

Two images count as duplicates when either test fires:
- their perceptual hashes (pHash, 64 bits) differ in at most ``phash_max_distance`` bits:
  the same photo re-encoded or resized;
- the cosine similarity of their CLIP image embeddings is at least ``clip_min_cosine``:
  crops, recolours, and the same scene shot twice in a row.

Duplicates are grouped transitively, across all concepts at once. Each group keeps one image
(own photos first, then the most pixels, then the smallest id), and the others get
``dedupe_drop = "duplicate:<kept id>"``. Because this runs before the train/test
split, no duplicate pair can end up on both sides of it.

Outputs (data/processed/steps/2_dedupe/):
  remaining.txt         ids of the images that remain, one per line
  duplicate_pairs.csv   every duplicate pair: id_a, id_b, their pHash distance (bits) and
                        CLIP cosine similarity, and the id their group kept
  duplicates.jpg        one row per group, the kept image first
  manifest.parquet      the full table: adds phash, dup_group, dup_of and dedupe_drop
  report.json           pairs and groups found, images dropped per concept, timings
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from vncult.data.embed import ClipEmbedder
from vncult.data.manifest import (
    Paths,
    active,
    add_common_args,
    load_config,
    read_previous,
    write_step,
)
from vncult.data.util import Progress, UnionFind, contact_sheet, log, load_rgb, utf8_stdout
from vncult.resources import exit_on_resource_error

STEP = "dedupe"


def phash(path) -> int:
    import imagehash

    return int(str(imagehash.phash(load_rgb(path, max_side=256))), 16)


def hamming(hashes: np.ndarray) -> np.ndarray:
    """Pairwise bit distances between 64-bit hashes, as an (n, n) matrix."""
    h = np.asarray(hashes, dtype=np.uint64)
    return np.bitwise_count(h[:, None] ^ h[None, :]).astype(np.int16)


def similar_pairs(hashes: np.ndarray, emb: np.ndarray, max_bits: int,
                  min_cos: float) -> list[tuple[int, int, int, float]]:
    """``(i, j, phash distance, cosine)`` for every pair i < j that fires either test."""
    n = len(hashes)
    if n < 2:
        return []
    dist = hamming(hashes)
    cos = emb @ emb.T
    hit = (dist <= max_bits) | (cos >= min_cos)
    i, j = np.nonzero(np.triu(hit, k=1))
    return [(int(a), int(b), int(dist[a, b]), float(cos[a, b])) for a, b in zip(i, j)]


def groups_from_pairs(n: int, pairs) -> list[int]:
    uf = UnionFind(n)
    for a, b, *_ in pairs:
        uf.union(a, b)
    return uf.groups()


def keeper_order(ids, sources, pixels) -> list[int]:
    """Indices sorted best first: own photos, then the most pixels, then the smallest id."""
    return sorted(range(len(ids)), key=lambda i: (sources[i] != "own", -pixels[i], ids[i]))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 2: remove duplicate and near-duplicate images.")
    add_common_args(p)
    p.add_argument("--device", default="auto", help="device for CLIP: auto, cuda, xpu or cpu")
    return p.parse_args(argv)


@exit_on_resource_error
def main(argv: list[str] | None = None) -> int:
    utf8_stdout()
    args = parse_args(argv)
    start = time.perf_counter()
    cfg = load_config(args.config)
    paths = Paths(args.data_root)
    df = read_previous(paths, STEP)
    for col in ("phash", "dup_group", "dup_of", "dedupe_drop"):
        df[col] = None
    idx = df.index[active(df)].tolist()
    sub = df.loc[idx]
    files = [paths.image(p) for p in sub["path"]]

    progress = Progress(f"{STEP}:phash", len(files))
    hashes = []
    for f in files:
        hashes.append(phash(f))
        progress.update()
    phash_seconds = progress.seconds
    t0 = time.perf_counter()
    embedder = ClipEmbedder(cfg["clip_model"], paths.cache, device=args.device)
    emb = embedder.images(sub["sha256"].tolist(), files, label=STEP)
    clip_seconds = time.perf_counter() - t0

    rules = cfg["dedupe"]
    pairs = similar_pairs(np.array(hashes, dtype=np.uint64), emb,
                          rules["phash_max_distance"], rules["clip_min_cosine"])
    groups = groups_from_pairs(len(idx), pairs)
    ids, sources = sub["id"].tolist(), sub["source"].tolist()
    pixels = (sub["width"] * sub["height"]).tolist()

    members: dict[int, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    sheet_rows = []
    for g, local in members.items():
        ranked = [local[k] for k in keeper_order([ids[i] for i in local],
                                                 [sources[i] for i in local],
                                                 [pixels[i] for i in local])]
        keep = ranked[0]
        for i in local:
            df.at[idx[i], "dup_group"] = ids[keep]
        if len(local) == 1:
            continue
        row = [(files[keep], ["KEEP", ids[keep], sub["concept"].iloc[keep]])]
        for i in ranked[1:]:
            df.at[idx[i], "dup_of"] = ids[keep]
            df.at[idx[i], "dedupe_drop"] = f"duplicate:{ids[keep]}"
            row.append((files[i], ["drop", ids[i], sub["concept"].iloc[i]]))
        sheet_rows.append(row)
    for i, h in zip(idx, hashes):
        df.at[i, "phash"] = f"{h:016x}"

    import pandas as pd

    out = paths.step_dir(STEP)
    out.mkdir(parents=True, exist_ok=True)
    group_of = dict(zip(idx, df.loc[idx, "dup_group"]))
    pd.DataFrame(
        [{"id_a": ids[a], "id_b": ids[b], "phash_distance": d, "clip_cosine": round(c, 4),
          "kept": group_of[idx[a]], "concept_a": sub["concept"].iloc[a],
          "concept_b": sub["concept"].iloc[b]}
         for a, b, d, c in pairs],
        columns=["id_a", "id_b", "phash_distance", "clip_cosine", "kept", "concept_a",
                 "concept_b"],
    ).to_csv(out / "duplicate_pairs.csv", index=False)
    remaining = sorted(df.loc[idx][df.loc[idx, "dedupe_drop"].isna()]["id"])
    (out / "remaining.txt").write_text("".join(f"{i}\n" for i in remaining), encoding="utf-8")
    sheet = contact_sheet(sheet_rows, out / "duplicates.jpg",
                          title=f"Duplicate groups: {len(sheet_rows)} (kept image first)")
    if sheet is None:
        (out / "duplicates.jpg").unlink(missing_ok=True)

    dropped = df[df["dedupe_drop"].notna()]
    report = {
        "thresholds": rules,
        "images_checked": len(idx),
        "pairs": len(pairs),
        "pairs_by_test": {
            "phash": sum(d <= rules["phash_max_distance"] for _, _, d, _ in pairs),
            "clip": sum(c >= rules["clip_min_cosine"] for *_, c in pairs),
        },
        "groups_with_duplicates": len(sheet_rows),
        "dropped": len(dropped),
        "dropped_per_concept": {str(k): int(v) for k, v in dropped.groupby("concept").size().items()},
        "cross_concept_pairs": sum(sub["concept"].iloc[a] != sub["concept"].iloc[b]
                                   for a, b, *_ in pairs),
        "timing": {"phash_seconds": round(phash_seconds, 1),
                   "clip_seconds": round(clip_seconds, 1),
                   "clip_model": cfg["clip_model"]},
    }
    write_step(paths, STEP, df, report, time.perf_counter() - start)
    log(STEP, f"{len(pairs)} similar pairs in {len(sheet_rows)} groups: dropped {len(dropped)} "
              f"of {len(idx)} images -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
