"""Step 1 of the dataset pipeline: list and download images from Wikimedia Commons, plus
the author's own photos.

    python -m vncult.data.fetch_commons
    python -m vncult.data.fetch_commons --limit-per-concept 5   # smoke test: 5 images each
    python -m vncult.data.fetch_commons --refresh               # query Commons again

For each concept in configs/data.yaml, the step walks the listed Commons categories
breadth-first (down to ``max_depth`` subcategory levels), then adds the results of any
full-text file searches. It records every file's URL, author, license and source category.
Only files under the licenses in the config (CC0, public domain, CC BY, CC BY-SA) and of a
usable size are downloaded. Every other file stays in the manifest with the reason in
``fetch_drop``. A file found under two concepts goes to the one where it sits closer to a
listed category.

Requests go one at a time. Wikimedia limits clients that don't identify themselves to about
10 API requests a minute; setting VNCULT_WIKIMEDIA_CONTACT (an email address, a URL or
"User:<name>") puts it in the User-Agent and allows a much higher rate. A 429 or 503 answer
is waited out as its Retry-After header says, and a 429 also halves the request rate.

Every image gets an id that is also its file name: ``commons_<pageid>`` for Commons files
and ``own_<concept>_<file stem>`` for own photos (no ":" or "/", so the names work on
Windows too).

Outputs:
  data/raw/images/<id>.<ext>         every image, named by its id (reruns skip files
                                     already there; own photos are copied in)
  data/raw/commons/listing.json      the API answers (a snapshot of Commons), reused by
                                     reruns until the sources change or --refresh is given
  data/processed/steps/1_fetch/
    manifest.parquet                 one row per listed file
    report.json                      counts per concept, drop reasons, licenses, requests
    failures.csv                     downloads that failed (retried on the next run)
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, deque
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from vncult.data.manifest import Paths, add_common_args, load_config, write_json, write_step
from vncult.data.util import Progress, log, oriented_size, size_problem, utf8_stdout
from vncult.resources import (
    DiskSpaceError,
    disk_full_error,
    ensure_disk,
    exit_on_resource_error,
    is_disk_full,
)

STEP = "fetch"
CONTACT_ENV = "VNCULT_WIKIMEDIA_CONTACT"
CLIENT = "vncult-dataset-builder/0.1"
EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
# Disk per downloaded image: 1920 px thumbnails measured 0.81 MB on average.
IMAGE_BYTES = 1_200_000
MAX_IMAGE_BYTES = 20_000_000  # room for one large file
OWN_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
IMAGEINFO_BATCH = 50  # the API's limit on page ids per request for ordinary clients
EXTMETADATA = ("Artist|Credit|LicenseShortName|License|LicenseUrl|UsageTerms|"
               "AttributionRequired|Categories|ImageDescription|DateTimeOriginal|DateTime")
OVERSAMPLE = 3  # with --limit-per-concept N, list about 3N files to have N usable ones
IMAGES_DIR = "raw/images"  # every image, as <id>.<ext>, relative to the data root

COLUMNS = [
    "id", "concept", "concept_name", "source", "title", "page_url", "file_url",
    "original_url", "source_category", "depth", "license", "license_code", "license_url",
    "author", "credit", "attribution_required", "description", "commons_categories", "date",
    "mime", "orig_width", "orig_height", "orig_sha1", "path", "width", "height", "bytes",
    "sha256", "fetch_drop",
]


# --- licenses and metadata ------------------------------------------------------------------

def normalize_license(code: str | None, short_name: str | None = None) -> str:
    """Map Commons license metadata to one of cc0, pd, cc-by, cc-by-sa, nc, nd or other.

    ``code`` is extmetadata's ``License`` (e.g. "cc-by-sa-4.0"); ``short_name`` is
    ``LicenseShortName`` (e.g. "CC BY-SA 4.0") and is used when the code is unrecognized.
    """
    for raw in (code, short_name):
        if not raw:
            continue
        s = re.sub(r"[\s_]+", "-", raw.strip().lower())
        tokens = s.split("-")
        if "nc" in tokens:
            return "nc"
        if "nd" in tokens:
            return "nd"
        if s.startswith(("cc0", "cc-zero")):
            return "cc0"
        if s.startswith(("pd", "public-domain")):
            return "pd"
        if s.startswith("cc-by-sa"):
            return "cc-by-sa"
        if s.startswith("cc-by"):
            return "cc-by"
    return "other"


def html_to_text(value: str | None) -> str:
    """Commons returns authors and descriptions as HTML; keep the visible text."""
    text = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def strip_query(url: str) -> str:
    """Drop the tracking query string Commons appends to file URLs."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def row_from_page(page: dict, concept: str, concept_name: str, source_category: str,
                  depth: int, cfg: dict) -> dict:
    """One manifest row from an API page with imageinfo. Sets ``fetch_drop`` when the file
    must not be downloaded (license, file type or size)."""
    ii = (page.get("imageinfo") or [{}])[0]
    meta = {k: (v.get("value") if isinstance(v, dict) else v)
            for k, v in (ii.get("extmetadata") or {}).items()}
    mime = ii.get("mime", "")
    width, height = int(ii.get("width") or 0), int(ii.get("height") or 0)
    dl_width = int(ii.get("thumbwidth") or width)
    dl_height = int(ii.get("thumbheight") or height)
    code = normalize_license(meta.get("License"), meta.get("LicenseShortName"))
    commons, filt = cfg["commons"], cfg["filter"]

    drop = None
    if not ii:
        drop = "missing:no imageinfo"
    elif code not in commons["licenses"]:
        drop = f"license:{code}"
    elif mime not in commons["mimes"]:
        drop = f"mime:{mime}"
    else:
        drop = size_problem(dl_width, dl_height, filt["min_short_side"], filt["max_aspect"])

    return {
        "id": f"commons_{page['pageid']}",
        "concept": concept,
        "concept_name": concept_name,
        "source": "commons",
        "title": page.get("title", ""),
        "page_url": ii.get("descriptionurl", ""),
        "file_url": strip_query(ii.get("thumburl") or ii.get("url", "")),
        "original_url": strip_query(ii.get("url", "")),
        "source_category": source_category,
        "depth": depth,
        "license": meta.get("LicenseShortName") or "",
        "license_code": code,
        "license_url": meta.get("LicenseUrl") or "",
        "author": html_to_text(meta.get("Artist")),
        "credit": html_to_text(meta.get("Credit")),
        "attribution_required": str(meta.get("AttributionRequired", "")).lower() == "true",
        "description": html_to_text(meta.get("ImageDescription"))[:1000],
        "commons_categories": meta.get("Categories") or "",
        "date": html_to_text(meta.get("DateTimeOriginal") or meta.get("DateTime")),
        "mime": mime,
        "orig_width": width,
        "orig_height": height,
        "orig_sha1": ii.get("sha1", ""),
        "fetch_drop": drop,
    }


# --- HTTP -------------------------------------------------------------------------------------

# Wikimedia's User-Agent policy asks for "a username on a Wikimedia site, an email address,
# or a URL". Commons doesn't check it, but a request with an unusable one is unidentified.
CONTACT_FORMS = {
    "email address": re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}"),
    "URL": re.compile(r"https?://[^\s/]+\.[^\s]+"),
    "Wikimedia user page": re.compile(r"User:\S.*"),
}
PLACEHOLDER = re.compile(r"(^you@|@example\.(org|com|net)$|\bexample\.(org|com|net)/)", re.I)


def contact_problem(contact: str) -> str | None:
    """Why ``contact`` can't go in the User-Agent, or None if it can."""
    if not contact:
        return f"{CONTACT_ENV} is not set"
    if any(ord(c) < 32 or c in "()" for c in contact):
        return "it contains a control character or a parenthesis, which would break the header"
    if not any(form.fullmatch(contact) for form in CONTACT_FORMS.values()):
        return "it is not an email address, a URL, or User:<your Commons user name>"
    if PLACEHOLDER.search(contact):
        return "it is the README's placeholder, not a real contact"
    return None


def contact_kind(contact: str) -> str | None:
    return next((k for k, form in CONTACT_FORMS.items() if form.fullmatch(contact)), None)


def user_agent() -> tuple[str, bool]:
    """The User-Agent to send, and whether it carries usable contact details."""
    import requests

    contact = os.environ.get(CONTACT_ENV, "").strip()
    lib = f"python-requests/{requests.__version__}"
    if contact and contact_problem(contact) is None:
        return f"{CLIENT} ({contact}) {lib}", True
    return f"{CLIENT} (dataset curation for a research project) {lib}", False


class RateLimiter:
    """At most ``per_minute`` requests a minute, evenly spaced."""

    def __init__(self, per_minute: float):
        self.interval = 60.0 / per_minute
        self._next = 0.0

    def wait(self) -> None:
        delay = self._next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next = time.monotonic() + self.interval

    def slow_down(self) -> None:
        self.interval = min(self.interval * 2, 30.0)

    @property
    def per_minute(self) -> float:
        return 60.0 / self.interval


class CommonsClient:
    def __init__(self, api: str, agent: str, api_per_minute: float,
                 download_per_minute: float, retries: int = 6):
        import requests

        self.api_url = api
        self.session = requests.Session()
        self.session.headers["User-Agent"] = agent
        self.limits = {"api": RateLimiter(api_per_minute),
                       "download": RateLimiter(download_per_minute)}
        self.retries = retries
        self.stats: Counter[str] = Counter()

    def _get(self, kind: str, url: str, params: dict | None = None):
        import requests

        error = None
        for attempt in range(self.retries):
            self.limits[kind].wait()
            try:
                r = self.session.get(url, params=params, timeout=60)
            except requests.RequestException as e:
                self.stats[f"{kind}_network_errors"] += 1
                error = e
                time.sleep(5 * 2**attempt)
                continue
            self.stats[f"{kind}_requests"] += 1
            if r.status_code == 429 or r.status_code >= 500:
                self.stats[f"{kind}_http_{r.status_code}"] += 1
                wait = _retry_after(r) or 5 * 2**attempt
                if r.status_code == 429:
                    self.limits[kind].slow_down()
                log(STEP, f"HTTP {r.status_code} from {urlsplit(url).netloc}: waiting "
                          f"{wait:.0f} s, then {self.limits[kind].per_minute:.1f} requests/min")
                time.sleep(wait)
                error = RuntimeError(f"HTTP {r.status_code}")
                continue
            r.raise_for_status()
            return r
        raise RuntimeError(f"giving up after {self.retries} attempts: {error}")

    def api(self, **params) -> dict:
        params = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
        for attempt in range(self.retries):
            data = self._get("api", self.api_url, params).json()
            error = data.get("error")
            if error and error.get("code") == "maxlag":
                self.stats["api_maxlag"] += 1
                time.sleep(5 * 2**attempt)
                continue
            if error:
                raise RuntimeError(f"Commons API error {error.get('code')}: {error.get('info')}")
            return data
        raise RuntimeError("Commons API stayed lagged; try again later")

    def query(self, **params) -> Iterator[dict]:
        """Yield the ``query`` part of each page of a continued API query."""
        cont: dict = {}
        while True:
            data = self.api(action="query", **params, **cont)
            yield data.get("query", {})
            if "continue" not in data:
                return
            cont = data["continue"]

    def download(self, url: str) -> bytes:
        return self._get("download", url).content


def _retry_after(response) -> float | None:
    try:
        return float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None


# --- listing --------------------------------------------------------------------------------

def category_members(client: CommonsClient, category: str, want: int) -> tuple[list, list[str]]:
    """Files (as ``(pageid, title)``) and subcategory names directly in ``category``. Stops
    paging once ``want`` files are found."""
    files, subcats = [], []
    for q in client.query(list="categorymembers", cmtitle=f"Category:{category}",
                          cmtype="file|subcat", cmlimit="500", cmprop="ids|title|type"):
        for m in q.get("categorymembers", []):
            if m["type"] == "file":
                files.append((m["pageid"], m["title"]))
            else:
                subcats.append(m["title"].removeprefix("Category:"))
        if len(files) >= want:
            break
    return files, subcats


def search_files(client: CommonsClient, query: str, want: int) -> list:
    data = client.api(action="query", list="search", srsearch=query, srnamespace="6",
                      srlimit=str(min(max(want, 1), 500)), srprop="")
    return [(r["pageid"], r["title"]) for r in data.get("query", {}).get("search", [])]


def list_concept(client: CommonsClient, cid: str, entry: dict, commons: dict,
                 want: int) -> list[dict]:
    """Up to ``want`` files for one concept, breadth-first, each with the category (or
    search) it was found in and its depth below the listed categories."""
    patterns = [re.compile(p) for p in commons.get("exclude_category_patterns", [])]
    excluded = set(entry["exclude_categories"])
    max_depth, max_cats = commons["max_depth"], commons["max_categories_per_concept"]
    queue = deque((c, 0) for c in entry["categories"])
    seen_cats: set[str] = set()
    seen: set[int] = set()
    found: list[dict] = []
    while queue and len(found) < want and len(seen_cats) < max_cats:
        category, depth = queue.popleft()
        if category in seen_cats:
            continue
        seen_cats.add(category)
        files, subcats = category_members(client, category, want - len(found))
        new = [(p, t) for p, t in files if p not in seen]
        for pageid, title in new:
            seen.add(pageid)
            found.append({"pageid": pageid, "title": title,
                          "source_category": f"Category:{category}", "depth": depth})
        if depth < max_depth:
            queue.extend((s, depth + 1) for s in subcats
                         if s not in excluded and not any(p.search(s) for p in patterns))
        log(STEP, f"{cid}: Category:{category} (depth {depth}): {len(new)} files, "
                  f"{len(subcats)} subcategories; {len(found)} files so far")
    for query in entry["searches"]:
        if len(found) >= want:
            break
        hits = [(p, t) for p, t in search_files(client, query, want - len(found)) if p not in seen]
        for pageid, title in hits:
            seen.add(pageid)
            found.append({"pageid": pageid, "title": title, "source_category": f"search:{query}",
                          "depth": max_depth + 1})
        log(STEP, f"{cid}: search {query}: {len(hits)} new files; {len(found)} files so far")
    return found[:want]


def imageinfo(client: CommonsClient, pageids: list[int], thumb_width: int) -> dict[int, dict]:
    pages: dict[int, dict] = {}
    for i in range(0, len(pageids), IMAGEINFO_BATCH):
        batch = pageids[i : i + IMAGEINFO_BATCH]
        for q in client.query(pageids="|".join(map(str, batch)), prop="imageinfo",
                              iiprop="url|size|mime|sha1|extmetadata",
                              iiurlwidth=str(thumb_width), iiextmetadatafilter=EXTMETADATA,
                              iiextmetadatalanguage="en"):
            for page in q.get("pages", []):
                if "imageinfo" in page:
                    pages.setdefault(page["pageid"], page)
        log(STEP, f"metadata: {min(i + IMAGEINFO_BATCH, len(pageids))}/{len(pageids)} files")
    return pages


def listing_key(cfg: dict, want: int) -> str:
    """Changes when anything that decides which files are listed changes."""
    commons = {k: cfg["commons"][k] for k in ("api", "thumb_width", "max_depth",
                                              "max_categories_per_concept",
                                              "exclude_category_patterns")}
    sources = {cid: {k: e[k] for k in ("categories", "searches", "exclude_categories")}
               for cid, e in cfg["concepts"].items()}
    blob = json.dumps({"commons": commons, "sources": sources, "want": want}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def build_listing(client: CommonsClient, cfg: dict, want: int) -> dict:
    """Query Commons for every concept. A file found under several concepts is kept for the
    one where it is shallowest (ties go to the concept listed first in the config)."""
    found = {cid: list_concept(client, cid, entry, cfg["commons"], want)
             for cid, entry in cfg["concepts"].items()}
    order = {cid: i for i, cid in enumerate(cfg["concepts"])}
    best: dict[int, tuple[int, int]] = {}
    for cid, files in found.items():
        for f in files:
            rank = (f["depth"], order[cid])
            best[f["pageid"]] = min(best.get(f["pageid"], rank), rank)
    pageids = sorted(best)
    pages = imageinfo(client, pageids, cfg["commons"]["thumb_width"])
    concepts = {}
    for cid, files in found.items():
        concepts[cid] = [
            {**f, "page": pages[f["pageid"]]} for f in files
            if best[f["pageid"]] == (f["depth"], order[cid]) and f["pageid"] in pages
        ]
    return {"concepts": concepts}


# --- downloading ----------------------------------------------------------------------------

def file_facts(path: Path) -> dict:
    """Width, height (upright) and sha256 of a downloaded file; raises if it isn't an image."""
    from PIL import Image

    data = path.read_bytes()
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        width, height = oriented_size(img)
    return {"width": width, "height": height, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def download_all(client: CommonsClient, rows: list[dict], paths: Paths) -> list[dict]:
    """Download every row without a ``fetch_drop``; returns the failures."""
    todo = [r for r in rows if r["fetch_drop"] is None]
    images_dir = paths.image(IMAGES_DIR)
    missing = sum(not paths.image(f"{IMAGES_DIR}/{r['id']}{EXTENSIONS[r['mime']]}").exists()
                  for r in todo)
    ensure_disk(images_dir, missing * IMAGE_BYTES, f"downloading {missing} images")
    progress = Progress(f"{STEP}:download", len(todo), unit="file")
    failures = []
    for row in todo:
        rel = f"{IMAGES_DIR}/{row['id']}{EXTENSIONS[row['mime']]}"
        dest = paths.image(rel)
        tmp = dest.with_suffix(dest.suffix + ".part")
        note = "cached"
        try:
            if not dest.exists():
                note = "downloaded"
                ensure_disk(images_dir, MAX_IMAGE_BYTES, f"downloading {row['id']}")
                data = client.download(row["file_url"])
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(data)
                os.replace(tmp, dest)
            row.update(file_facts(dest), path=rel)
        except DiskSpaceError:
            raise
        except Exception as e:  # noqa: BLE001 - record it and carry on with the rest
            dest.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
            # A full disk is not this file's fault: stop, rather than fail every file left.
            if is_disk_full(e):
                raise disk_full_error(images_dir, f"downloading {row['id']}") from e
            row["fetch_drop"] = f"download:{type(e).__name__}: {e}"[:200]
            failures.append({"id": row["id"], "url": row["file_url"], "error": row["fetch_drop"]})
            note = "failed"
        progress.update(note=f"{note} {row['concept']}/{row['id']}")
    return failures


def own_photo_id(concept: str, path: Path) -> str:
    """``own_<concept>_<stem>``, with anything but letters, digits, "-" and "_" replaced."""
    return f"own_{concept}_{re.sub(r'[^A-Za-z0-9_-]+', '-', path.stem)}"


def own_photo_rows(cfg: dict, paths: Paths) -> list[dict]:
    """Rows for data/raw/own/<concept>/*, the author's own photos, each copied to
    data/raw/images/<id><ext>."""
    own = cfg.get("own_photos") or {}
    base = paths.root / own.get("dir", "raw/own")
    rows = []
    for cid, entry in cfg["concepts"].items():
        folder = base / cid
        files = sorted(p for p in folder.glob("*") if p.suffix.lower() in OWN_SUFFIXES) \
            if folder.is_dir() else []
        if files and not own.get("author"):
            raise ValueError(f"{folder} has photos: set own_photos.author and license in the config")
        for p in files:
            image_id = own_photo_id(cid, p)
            rel = f"{IMAGES_DIR}/{image_id}{p.suffix.lower()}"
            row = {c: None for c in COLUMNS} | {
                "id": image_id, "concept": cid, "concept_name": entry["name"],
                "source": "own", "title": p.name, "source_category": f"own:{cid}", "depth": 0,
                "license": own.get("license", ""), "license_code": own.get("license_code", ""),
                "author": own["author"], "credit": "Own work", "attribution_required": True,
                "path": rel, "mime": "", "page_url": "", "file_url": "", "original_url": "",
            }
            try:
                dest = paths.image(rel)
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)
                row.update(file_facts(dest))
            except Exception as e:  # noqa: BLE001
                row["fetch_drop"] = f"unreadable:{e}"[:200]
            rows.append(row)
    return rows


# --- main ------------------------------------------------------------------------------------

def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 1: list and download images from Commons.")
    add_common_args(p)
    p.add_argument("--limit-per-concept", type=int, default=None,
                   help="download at most N images per concept (smoke test)")
    p.add_argument("--refresh", action="store_true", help="query Commons even if a listing exists")
    p.add_argument("--no-download", action="store_true", help="list only; download nothing")
    return p.parse_args(argv)


@exit_on_resource_error
def main(argv: list[str] | None = None) -> int:
    utf8_stdout()
    args = parse_args(argv)
    start = time.perf_counter()
    cfg = load_config(args.config)
    paths = Paths(args.data_root)
    commons = cfg["commons"]
    limit = args.limit_per_concept
    want = min(commons["max_candidates_per_concept"], limit * OVERSAMPLE) if limit \
        else commons["max_candidates_per_concept"]

    agent, identified = user_agent()
    rates = commons["rate_limits"]["identified" if identified else "unidentified"]
    client = CommonsClient(commons["api"], agent, rates["api"], rates["download"])
    log(STEP, f"User-Agent: {agent}")
    if not identified:
        problem = contact_problem(os.environ.get(CONTACT_ENV, "").strip())
        log(STEP, f"unidentified client ({problem}): {rates['api']} API requests/min. Set "
                  f"{CONTACT_ENV} to your email address, a URL or User:<Commons name> for the "
                  "faster identified limit.")

    listing_path = paths.raw / "commons" / "listing.json"
    key = listing_key(cfg, want)
    listing = None
    if listing_path.exists() and not args.refresh:
        cached = json.loads(listing_path.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            listing = cached
            log(STEP, f"reusing {listing_path} (queried {cached['queried']}); --refresh re-queries")
    t_list = time.perf_counter()
    if listing is None:
        listing = build_listing(client, cfg, want)
        listing.update(key=key, queried=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        write_json(listing_path, listing)
    list_seconds = time.perf_counter() - t_list
    list_requests = client.stats["api_requests"]

    rows = []
    for cid, files in listing["concepts"].items():
        if cid not in cfg["concepts"]:
            continue
        name = cfg["concepts"][cid]["name"]
        kept = 0
        for f in files:
            row = {c: None for c in COLUMNS} | row_from_page(
                f["page"], cid, name, f["source_category"], f["depth"], cfg)
            if row["fetch_drop"] is None and limit is not None:
                if kept >= limit:
                    row["fetch_drop"] = "limit:--limit-per-concept"
                kept += row["fetch_drop"] is None
            rows.append(row)

    t_dl = time.perf_counter()
    if args.no_download:
        for row in rows:
            row["fetch_drop"] = row["fetch_drop"] or "limit:--no-download"
        failures = []
    else:
        failures = download_all(client, rows, paths)
    dl_seconds = time.perf_counter() - t_dl
    rows += own_photo_rows(cfg, paths)

    import pandas as pd

    # Nullable integers: rows that were never downloaded have no size, and a plain int
    # column with gaps would turn into floats (1920.0).
    df = pd.DataFrame(rows, columns=COLUMNS).astype(
        {c: "Int64" for c in ("depth", "orig_width", "orig_height", "width", "height", "bytes")})
    out = paths.step_dir(STEP)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(failures, columns=["id", "url", "error"]).to_csv(out / "failures.csv", index=False)
    downloaded = df[df["fetch_drop"].isna()]
    per_concept = {}
    for cid, group in df.groupby("concept"):
        reasons = Counter(str(r).split(":")[0] for r in group["fetch_drop"].dropna())
        per_concept[cid] = {"listed": len(group), "kept": int(group["fetch_drop"].isna().sum()),
                            "dropped": dict(sorted(reasons.items()))}
    new_files = client.stats["download_requests"]
    report = {
        "limit_per_concept": limit,
        "user_agent_identified": identified,
        "rate_limits_per_minute": rates,
        "listing": {"reused": list_requests == 0, "seconds": round(list_seconds, 1),
                    "api_requests": list_requests, "queried": listing.get("queried")},
        "download": {
            "files_in_manifest": len(downloaded),
            "requests": new_files,
            "seconds": round(dl_seconds, 1),
            "seconds_per_request": round(dl_seconds / new_files, 2) if new_files else None,
            "megabytes": round(float(downloaded["bytes"].fillna(0).sum()) / 1e6, 1),
            "failures": len(failures),
        },
        "per_concept": per_concept,
        "licenses_kept": dict(Counter(downloaded["license_code"])),
        "http": dict(client.stats),
    }
    write_step(paths, STEP, df, report, time.perf_counter() - start)
    log(STEP, f"{len(downloaded)} images kept of {len(df)} listed "
              f"({len(failures)} download failures) -> {out}")
    for cid, c in per_concept.items():
        log(STEP, f"  {cid:<11} listed {c['listed']:>4}  kept {c['kept']:>4}  dropped {c['dropped']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
