# Teaching Diffusion Models Vietnamese Culture

Base text-to-image models flatten Vietnamese culture into neighbouring cultures: *áo dài*
drifts toward qipao, *Tết* toward Chinese New Year. This project shows the failure, fixes
it with an SDXL LoRA, measures the fix, and explains it at the tokenizer, text-encoder
and cross-attention level. See [PLAN.md](PLAN.md) for the full project plan.

**Status:** Phase 1 (failure gallery) and Phase 2 (dataset pipeline) are implemented. The
later phases are in the plan.

---

## Running Phase 1 and Phase 2 on the GB10

One script sets up the machine and runs both phases. It works on the GB10 (aarch64, CUDA 13
driver) and on any Linux machine with an NVIDIA GPU and driver 580 or newer.

```bash
export VNCULT_WIKIMEDIA_CONTACT="<your email address>"   # or a URL, or User:<Commons name>
scripts/run_gb10.sh --smoke    # first: 1 render and a 24-image dataset, with measured timings
scripts/run_gb10.sh            # then the full run
```

It runs five steps. Each is safe to rerun, because finished work is kept and a rerun resumes:

1. **Setup:** creates `.venv`, installs PyTorch's CUDA 13 build (`--index-url
   https://download.pytorch.org/whl/cu130`, which has aarch64 wheels), and pins it so the
   project's dependencies can't replace it. Then it installs the project.
2. **Checks:** `python -m vncult.envcheck` checks CUDA, the kernels for the GPU, bf16 and
   SDPA. `python -m vncult.preflight check` then checks the Wikimedia contact, the disk
   space each phase still needs (per disk), and the GPU's free memory and other users.
3. **Models:** downloads all models up front (26.5 GB in total), so a failed download shows
   up before hours of other work.
4. **Phase 1:** renders the 136 images and builds the gallery. Phase 2's fetch runs at the
   same time in the background, because it uses the network but not the GPU.
5. **Phase 2:** dedupe, filter, caption (Qwen3-VL-8B on the GPU), split, datasheet.

Everything goes to `logs/run_<time>.log`, and the background fetch to
`logs/fetch_<time>.log`. `scripts/run_gb10.sh --help` lists the options. To run in the
project container instead of a venv: `scripts/docker_run.sh scripts/run_gb10.sh --no-setup`.

**Competing GPU use and low disk space** (code in
[`src/vncult/resources.py`](src/vncult/resources.py)):

| Situation | What happens |
|---|---|
| Another process holds the GPU memory a model needs | The step waits for it, printing who holds the GPU every 5 min, for up to `--gpu-wait` minutes (default 60). Then it exits with 75. |
| Other processes use the GPU but leave enough memory | The step warns that it will run slower and goes ahead. Phase 1 records them in each image's JSON file (`gpu_shared_with`), since they skew its timings. `--gpu-policy exclusive` waits for the GPU to be free instead. |
| The GPU runs out of memory mid-run | The image or batch is retried once memory is free again, up to 3 times. Then the step exits with 75. |
| The kernel's out-of-memory killer ends a step (exit 137) | On the GB10, CPU and GPU share 128 GB, so other processes' memory counts against the GPU. |
| After a 75 or a 137 | The script waits `--retry-wait` seconds and reruns the phase, up to `--retries` times (default 2). The phase resumes where it stopped: Phase 2 starts again at the failed step. |
| A disk would fall below `--min-free-gb` free (default 2) | Each step checks before it writes anything large, and stops with exit 74 before the disk is full. A write that fails with "no space left" is reported the same way; before, a full disk during fetch marked every remaining image as a failed download. The script stops, shows what uses the space, and says how to resume. |
| A second copy of the script starts | A lock file (`.run.lock`) stops it. |

The steps read these settings from the environment, so they also apply when you run a step
by hand: `VNCULT_GPU_POLICY` (`wait`, `exclusive`, `fail` or `ignore`),
`VNCULT_GPU_WAIT_MIN`, `VNCULT_MIN_FREE_DISK_GB`.

**Time and space (estimated, not measured on the GB10):** about 25–40 min for Phase 1 and
2–3 h for Phase 2, most of it captioning. The fetch runs during Phase 1. `--smoke` prints
measured rates and scales them up to a full run. Outputs take about 2 GB (Phase 1 0.25 GB,
Phase 2 1.2–1.6 GB). The models take 26.5 GB in the Hugging Face cache, and the venv a few
more.

---

## Phase 1: failure gallery (prompting the base model)

Phase 1 renders the **canonical prompt set** with SDXL base and lays the results out as a
gallery that shows the drift. Every later phase reuses the same prompts, seeds and
settings, so its numbers compare directly with these images.

**The prompt set** ([`src/vncult/eval/prompts.yaml`](src/vncult/eval/prompts.yaml)):

- Six concepts: áo dài, nón lá, Tết, bánh chưng, Hội An and đình làng. Each has four
  templates, and each template changes one thing relative to `scene`:

  | Template | Example (áo dài) |
  |---|---|
  | `bare` | `áo dài` |
  | `scene` | `a photo of a young woman wearing an áo dài, standing in a park` |
  | `vietnamese` | `… wearing a Vietnamese áo dài, …` |
  | `no_diacritics` | `… wearing an ao dai, …` |

- Five controls (qipao, kimono, hanbok, Chinese New Year, Japanese temple), each with
  `bare` and `scene`. A control's `scene` prompt matches its paired concept's word for
  word, except for the concept itself.
- Fixed settings: seeds 0–3, 30 steps, CFG 7.0, Euler, 1024×1024. In total that is
  (6 × 4 + 5 × 2) × 4 = 136 images.

### Render

```bash
python -m vncult.infer.generate --concepts ao_dai --templates scene --seeds 0   # one image
python -m vncult.infer.generate                                                 # all 136
python -m vncult.infer.generate --dry-run                                       # list only
```

- **Output:** each image goes to `outputs/base/<concept>/<template>__seed<N>.png`. A JSON
  file beside it records the prompt, the seed, every setting, the device and the timing.
- **Skipping:** a run skips images that are already rendered with the same settings, so
  you can stop it and run it again to continue. Changing a setting re-renders the affected
  images.
- **Device:** `--device auto` picks CUDA, then an Intel GPU (XPU), then the CPU. The
  precision follows the device: bf16 on CUDA, fp16 on an Intel GPU and fp32 on the CPU.
  On an Intel GPU the two text encoders run on the CPU in fp32 (see below).

Render the gallery on one machine. Each image's starting noise depends only on its seed,
but different devices still produce slightly different pixels.

### Build the gallery

```bash
python -m vncult.eval.gallery
```

This writes two kinds of figure:

- `reports/figures/failure_gallery.png`: one row per concept with the controls below, one
  column per template, at seed 0.
- `reports/figures/failure_gallery/<concept>.png`: every seed of one concept.

Look at the per-concept sheets and write one line per concept describing the drift in
[`reports/failure_annotations.yaml`](reports/failure_annotations.yaml). Then rebuild the
gallery, which prints each line under its concept's row.

### Running on Windows with an Intel Arc GPU

This path runs SDXL on an Intel Arc iGPU (for example, a Core Ultra laptop) instead of the
GB10. On a Core Ultra 7 155H, one 1024² image takes about 5 minutes (about 8.3 s per
denoising step), so the full set of 136 takes about 11 hours. Because runs resume, you
can render it in sessions.

1. From WSL, copy the code to Windows: `scripts/sync_to_windows.sh`. It goes to
   `%USERPROFILE%\Coding\<repo>`. Run it again after every code change, and edit code in
   WSL only, because each sync overwrites the Windows copy.
2. On Windows, install Python 3.12 (`winget install Python.Python.3.12`) and an up-to-date
   Intel graphics driver.
3. In PowerShell, from the Windows copy of the repo, run the setup script:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_xpu.ps1
   ```
   It creates `.venv`, installs PyTorch's Intel GPU build
   (`--index-url https://download.pytorch.org/whl/xpu`), pins that build so the project's
   dependencies can't replace it, and finishes by printing `XPU available: True`.
4. Render:
   ```powershell
   .venv\Scripts\python.exe -m vncult.infer.generate --concepts ao_dai --templates scene --seeds 0
   ```
   The first run downloads SDXL (about 7 GB) and compiles GPU kernels, so it is slower
   than later runs.

**Why the text encoders run on the CPU:** on the Meteor Lake iGPU (Intel driver
32.0.101.8801, torch 2.15.0+xpu), advanced indexing like `hidden[arange, idx]` crashes the
GPU with `UR_RESULT_ERROR_DEVICE_LOST`. Sometimes the crash shows up instead as
`OUT_OF_DEVICE_MEMORY` on the next allocation. CLIP uses exactly that operation for its
pooled output, so the two text encoders run on the CPU in fp32 instead, which adds about
2.5 s per image. The UNet and VAE stay on the GPU. To retest after a driver update, run
with `--text-encoder-device xpu`.

---

## Phase 2: dataset pipeline

Phase 2 builds the training and test images from Wikimedia Commons, plus your own
photos if you add any. It runs six steps in order: fetch, dedupe, filter, caption, split
and datasheet. The sources, thresholds and models are all set in
[`configs/data.yaml`](configs/data.yaml). It runs on a CPU; a GPU only speeds up the model
steps.

### Run it

```bash
# Install torch first, then the project. On a CPU-only machine:
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# ...or on an NVIDIA GPU such as the GB10 (CUDA 13):
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev]"

# Recommended: identify yourself to Wikimedia, which raises the API limit from about
# 10 to 200 requests a minute. Use an email address, a URL or "User:<your Commons name>".
export VNCULT_WIKIMEDIA_CONTACT="<your email address>"

# Smoke test: 4 images per concept, in a separate data root
python -m vncult.data.pipeline --data-root data/smoke --limit-per-concept 4

# Full run, keeping a log
python -m vncult.data.pipeline 2>&1 | tee data/pipeline.log
```

Each step can also run on its own (`python -m vncult.data.<step> --help`), or from a given
step onward (`python -m vncult.data.pipeline --from filter`). After a failed run,
`python -m vncult.data.pipeline --resume` starts at the step that failed.

### What each step saves

Every image has an id that is also its file name: `commons_<pageid>` for Commons files, and
`own_<concept>_<name>` for your own photos. All images are in `data/raw/images/<id>.jpg`.

| After | Output | Contents |
|---|---|---|
| 1 fetch | `data/raw/images/<id>.jpg` | every downloaded image, named by its id |
| | `steps/1_fetch/failures.csv` | downloads that failed (retried on the next run) |
| 2 dedupe | `steps/2_dedupe/remaining.txt` | ids of the images that remain, one per line |
| | `steps/2_dedupe/duplicate_pairs.csv` | each duplicate pair: `id_a`, `id_b`, pHash distance, CLIP cosine similarity, and the id their group kept |
| | `steps/2_dedupe/duplicates.jpg` | one row per duplicate group, kept image first |
| 3 filter | `steps/3_filter/remaining.txt` | ids of the images that remain |
| | `steps/3_filter/removed.csv` | each removed image: `id`, concept, reason, and the scores behind it |
| | `steps/3_filter/contact_sheets/` | kept and dropped images per concept, for the manual pass |
| 4 caption + 5 split | `data/processed/dataset/train.jsonl`, `test.jsonl` | one line per image: `id`, `image` (path), `concept`, `caption`, `tags`, `caption_status`, size, license, author, `source_url` |
| | `steps/5_split/leakage_check.json` | train/test pairs that look like duplicates (must be 0) |
| 6 datasheet | `datasheet/` | `stats.json`, `figures/`, `ATTRIBUTION.csv`, and the generated block of `DATASHEET.md` |

The `steps/` folders are in `data/processed/`. Each also holds a `report.json` (counts and
timings) and a `manifest.parquet`. The manifest is the full table behind the lists above:
one row per listed file, never deleted. A rejected image keeps its row, with the reason in
the `*_drop` column of the step that dropped it. That is what the datasheet's funnel and the
leakage test read. Caption and split write one shared output, the dataset files. Captioning
is slow and splitting is instant, so they still run as separate steps.

The model outputs (CLIP embeddings, NSFW scores, captions and the VLM's raw answers) are
cached in `data/cache/` by file content. An interrupted run resumes where it stopped, and
rerunning a step on the same input gives the same manifest.

### Watching progress

Every long loop prints a progress line at least every 10 seconds, with its rate and an ETA:

```
[fetch:download] 412/1450 (28%)  3.05 s/file  elapsed 21m00s  ETA 52m46s  downloaded hoi_an/commons_90818005
[caption] 120/950 (13%)  31.20 s/img  elapsed 1h02m  ETA 7h11m  29.8 s ok commons_17890644
```

Each step starts with `===== step n/6: <step> =====` and ends with its duration. At the end,
the pipeline prints a timing table and saves it to `data/processed/pipeline_timing.json`.
To watch a run from another terminal:

```bash
tail -f data/pipeline.log | grep --line-buffered -E '^\[|====='
```

### The manual pass

After the filter step, open `data/processed/steps/3_filter/contact_sheets/`. Each image is
labelled with its id (its file name in `data/raw/images/`) and its scores. The kept sheets put the least on-topic images first, and
the dropped sheets give each reason. Add every id to drop, with a reason, to
[`configs/manual_rejects.yaml`](configs/manual_rejects.yaml). Then rerun from the filter
step; the scores are cached, so this takes seconds:

```bash
python -m vncult.data.pipeline --from filter
```

Check `clip_similarity.png` too. If good images sit just below the dashed threshold, lower
`filter.min_concept_similarity`. On the smoke test, CLIP gave a real áo dài 0.17 against a
threshold of 0.18: CLIP shares the base model's blind spot, which is why the manual pass
exists.

### How long it takes on a CPU

Measured on the smoke test, on an Intel Core Ultra 7 155H under WSL2 (4 torch threads,
19 GB RAM, no GPU). Then scaled to a full run, assuming about 1,400 images downloaded and
about 1,000 left to caption: the config caps each concept at 300 candidates, bánh chưng has
fewer than 100 on Commons, and the smoke test dropped about 20% at the filter.

| Step | Measured rate | Full run |
|---|---|---|
| fetch: listing (≈ 100–150 API requests) | 6.7 s/request (9 per min, unidentified) | 11–17 min (about 1 min identified) |
| fetch: download | 3.05 s/file (20 per min, unidentified) | 60–75 min (12–20 min identified) |
| dedupe: pHash + CLIP ViT-L/14 | 35 img/s + 0.5–0.9 s/img | 12–21 min |
| filter: NSFW classifier (CLIP is cached) | 0.13 s/img | 3–4 min |
| caption: Qwen3-VL-2B, fp32 | 18 s/img (13–30 s; slower once the laptop is hot) | **4.5–6.5 h** |
| split + datasheet | about 1 s | under 1 min |
| **Total** | | **about 6–8.5 h unidentified, 5–7 h with `VNCULT_WIKIMEDIA_CONTACT` set** |

Notes:

- **Captioning is about 80% of the time.** The CPU step runs Qwen3-VL-2B because an 8B VLM
  would take minutes per image. fp32 is the fastest choice here: bf16 measured 54 s per
  image, because this CPU has no native bf16. 8 threads ran slower than 4 (hyperthreads).
- **Model downloads come once, on top:** CLIP ViT-L/14 1.7 GB, the NSFW classifier 0.35 GB
  and Qwen3-VL-2B 4.3 GB. If a Hugging Face download stalls, rerun it with
  `HF_HUB_DISABLE_XET=1`; the Xet client hung for hours on this connection.
- **Interruptions cost little:** downloads, embeddings and captions are cached, so a
  stopped run picks up where it left off (`python -m vncult.data.pipeline --from caption`).
- **The manual pass reruns from filter in seconds,** because the captions of images that
  stay in are cached too. Only newly kept images are captioned again.
- **The smoke test itself** (`--limit-per-concept 4`: 24 downloaded, 19 captioned) took
  about 10 minutes, once the models were downloaded.

---

## Repository layout

```
PLAN.md                  project plan (all phases)
Dockerfile               NGC PyTorch base + project dependencies
pyproject.toml           package and dependency list (install torch first: see Phase 2, "Run it")
scripts/
  run_gb10.sh            set up the GB10 and run Phase 1 and Phase 2 (see the top of this file)
  docker_run.sh          run a command in the container with the GPU, repo and HF cache
  sync_to_windows.sh     copy the repo from WSL to Windows
  setup_windows_xpu.ps1  Windows + Intel Arc GPU environment
src/vncult/
  envcheck.py            GPU environment check (python -m vncult.envcheck)
  smoke.py               SDXL smoke test: timing and attention backend
  sdxl.py                SDXL loading (device-dependent precision, SDPA), used by every phase
  resources.py           disk-space and GPU guards used by every phase
  preflight.py           checks before a run (contact, disk, GPU) and model downloads
  eval/prompts.yaml      canonical prompt set, seeds and generation settings
  eval/prompts.py        prompt-set loader and validation
  eval/gallery.py        Phase 1 failure-gallery figures
  infer/generate.py      render the prompt set (resumable, JSON sidecar per image)
  data/                  Phase 2 dataset pipeline (see "Phase 2" above)
configs/data.yaml        Phase 2 sources, thresholds and models
configs/manual_rejects.yaml   images dropped in the manual pass
datasheet/               DATASHEET.md, stats, figures, ATTRIBUTION.csv
tests/                   unit tests that run without a GPU
outputs/                 renders (gitignored)
data/                    Phase 2 raw images, caches and step outputs (gitignored)
logs/                    run_gb10.sh logs (gitignored)
reports/env/             envcheck and smoke-test reports (created on first run)
reports/figures/         gallery figures
reports/failure_annotations.yaml   one line per concept describing the drift
```
