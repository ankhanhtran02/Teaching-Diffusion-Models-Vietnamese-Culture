# Project Plan: Teaching Diffusion Models Vietnamese Culture

## Context

**Why:** This is a portfolio project for a diffusion and generative-imaging role. It is one
end-to-end project that covers all three JD bullets: dataset curation, generation and
editing (fine-tuning, ControlNet, inpainting), and CLIP/text-encoder and attention depth.
It ends with an interpretability analysis that draws on an ablation-research background.

**Problem it frames:** Base text-to-image models flatten Vietnamese culture into
neighbouring cultures. *Áo dài* drifts toward qipao, and *Tết* drifts toward Chinese New
Year. The project shows the failure, fixes it with a LoRA, measures the fix, and explains
*why* the failure happens at the tokenizer, embedding and attention level.

**Outcome:** A public GitHub repo, a Hugging Face model card and dataset card, a Gradio
demo, an evaluation report and a before/after grid for LinkedIn. A small from-scratch
DDPM/VAE notebook shows that the author knows the math underneath.

**Repo state today:** greenfield. It holds only `README.md` and one commit.

---

## Key decisions (defaults; change before starting if needed)

| Decision | Choice | Reason |
|---|---|---|
| Base model | **SDXL base 1.0** | It has two CLIP text encoders (CLIP ViT-L/14 + OpenCLIP bigG), so the tokenizer and embedding analysis applies directly. The UNet has clean `attn2` cross-attention, which makes attention maps simple. SDXL has mature ControlNet and inpainting checkpoints, and its OpenRAIL++ license allows publishing a LoRA. FLUX is a **stretch goal** only (see end). |
| Hardware | GB10 box (ARM64, 128 GB unified memory) for training and eval. Write the code on the WSL machine and sync it by git. | |
| Attention backend | PyTorch **SDPA** (`AttnProcessor2_0`, the diffusers default). **No xformers and no bitsandbytes.** | Those packages have painful ARM64 builds. 128 GB of memory means 8-bit Adam is not needed. |
| Precision | bf16 autocast, fp32 master weights for the LoRA params | |
| Environment | NGC PyTorch container (ARM64 + Blackwell support) with pip extras on top | It is the safest way to get a CUDA-enabled aarch64 torch. |
| Experiment tracking | TensorBoard (or W&B if preferred) | |
| Package name | `vncult` (under `src/`) | |

---

## Target repo layout

```
README.md                  # before/after grid at the top, quickstart, results table
PLAN.md
pyproject.toml             # diffusers, transformers, peft, accelerate, torchmetrics[image],
                           # torch-fidelity, open_clip_torch, imagehash, opencv-python-headless,
                           # gradio, datasets, huggingface_hub, pandas, pyarrow
configs/                   # one YAML per experiment (train + eval)
data/                      # gitignored: raw/, processed/, latents_cache/
datasheet/DATASHEET.md
src/vncult/
  data/   fetch_commons.py  dedupe.py  filter.py  caption.py  schema.py  split.py
  train/  dataset.py  train_lora.py  buckets.py
  infer/  generate.py  controlnet.py  inpaint.py
  interp/ tokenize_viz.py  embeddings.py  cross_attn.py
  eval/   prompts.yaml  fid_kid.py  clipscore.py  bleed.py  memorization.py  ab_analysis.py
app/      demo.py  ab_test.py           # Gradio: public demo + blind A/B rating app
notebooks/
  00_failure_gallery.ipynb
  10_attention_analysis.ipynb
  20_ddpm_from_scratch.ipynb
  21_vae_from_scratch.ipynb
reports/  REPORT.md  figures/
docs/     interview_notes.md
```

---

## Phase 1: Failure gallery (Day 1)

- Write `src/vncult/eval/prompts.yaml`, the **canonical prompt set** that every later phase
  reuses:
  - Concepts: áo dài, nón lá, Tết, bánh chưng, Hội An, đình làng.
  - About 4 templates per concept. Examples: the bare concept; the concept in a scene; the
    concept with "Vietnamese"; the concept spelled **without diacritics** (`ao dai`), which
    links to the tokenizer analysis.
  - **Control prompts** for concept-bleed checks later: qipao, kimono, hanbok, Chinese New
    Year, Japanese temple.
- Use 4 fixed seeds, a fixed scheduler, fixed CFG and fixed steps. Save `{prompt, seed,
  params}` JSON next to every image.
- Build a grid image, `reports/figures/failure_gallery.png`, and add one line of
  annotation per concept describing the drift (qipao collar, red lanterns or dragons,
  generic pagoda, and so on).
- Start recruiting raters **today** (10–20 Vietnamese raters) for the Day 12 A/B test.
- In parallel, do Phase 5a/5b (tokenizer and embeddings). Neither needs a LoRA.

## Phase 2: Dataset (Days 2–4)

Each step is an idempotent script (`python -m vncult.data.<step>`, or all of them with
`python -m vncult.data.pipeline`), configured by `configs/data.yaml`. Every step saves its
outputs before the next one starts:

- **fetch:** every image as `data/raw/images/<id>.jpg`. The id (`commons_<pageid>`) is also
  the file name.
- **dedupe:** the remaining ids, plus the duplicate pairs with their pHash distance and
  CLIP similarity.
- **filter:** the remaining ids, plus the removed ids with the reason for each.
- **caption + split:** one shared output, `data/processed/dataset/train.jsonl` and
  `test.jsonl`, with id, image, caption, tags, license and attribution.

Behind these, each step folder (`data/processed/steps/<n>_<step>/`) also holds a
`report.json` and a full manifest snapshot. Rows are never deleted: a rejected image keeps
its row, with the reason in that step's `*_drop` column.

1. **`fetch_commons.py`** pulls from the Wikimedia Commons API by category (Áo dài, Conical
   straw hats in Vietnam, Tết, Bánh chưng, Hoi An Old Town, Communal houses, …), plus the
   author's own photos.
   - Record the source URL, author, license and source category for every image.
   - Keep CC0, PD, CC BY and CC BY-SA. **Drop NC and ND.**
   - Make one request at a time and honour `Retry-After`. Wikimedia allows about 10 API
     requests a minute from clients without contact details in the User-Agent. Setting
     `VNCULT_WIKIMEDIA_CONTACT` sends them and raises the limit to 200.
   - Save the API answers as a snapshot, so reruns don't query Commons again.
2. **`dedupe.py`** removes duplicates in two passes:
   - pHash (`imagehash`), dropping pairs with Hamming distance ≤ ~6.
   - CLIP-embedding cosine > ~0.95, which catches near-duplicates (crops and recolours).
   - Run the dedupe **across** the train and held-out sets too, to prevent leakage.
3. **`filter.py`** applies these filters:
   - Short side ≥ 768 px; aspect ratios beyond SDXL's bucket range are dropped.
   - CLIP score against the concept text is above a threshold.
   - NSFW and watermark checks.
   - A final **manual pass** using contact sheets.
4. **`caption.py`** captions every image with a local VLM through transformers:
   Qwen3-VL-8B on a GPU, or Qwen3-VL-2B on a CPU.
   - **Important:** VLMs share the same blind spot, and may call an áo dài a qipao. So the
     concept label comes from the **source category** (ground truth) and is injected into
     the VLM prompt. The VLM describes only the subject, setting, lighting and style.
   - It produces two caption styles for the ablation:
     - (a) structured tags: `concept, subject, setting, time/lighting, photo style`
     - (b) a natural-language sentence
   - `schema.py` defines the tag vocabulary and validates every caption.
5. **`split.py`** makes a stratified split by concept: about 85% train and **about 15%
   held out**. The held-out images are never trained on and serve as the FID/KID reference.
   - Target: 300–1,000 images, about 80–150 per concept.
6. **Datasheet** (`datasheet/DATASHEET.md`, following Gebru et al.'s *Datasheets for
   Datasets* template):
   - Sections: motivation, composition, collection process, preprocessing, uses,
     distribution, maintenance.
   - **Known skews:** Commons over-represents tourist and heritage shots, Hà Nội and Hội
     An, and festival imagery. It under-represents contemporary urban life and regional
     variation across the North, Centre and South.
   - Figures: counts per concept, a resolution histogram and a license breakdown.
   - The same content becomes the HF dataset card. The card publishes metadata and
     attribution, plus the images where their licenses allow.

## Phase 3: LoRA training loop (Days 5–7)

**`src/vncult/train/train_lora.py` is written by hand on top of diffusers components; it
does not wrap kohya.** The diffusers `train_dreambooth_lora_sdxl.py` example serves as a
correctness reference only.

- **Components:** `AutoencoderKL`, `UNet2DConditionModel`, `CLIPTextModel` +
  `CLIPTextModelWithProjection` with both tokenizers, and `DDPMScheduler`.
- **Caching:** precompute the VAE latents once into `data/latents_cache/`. When the text
  encoder is frozen, cache the text embeddings as well. GB10's unified memory has modest
  bandwidth, so caching is the main speed-up.
- **SDXL specifics:** aspect-ratio bucketing (`buckets.py`), and micro-conditioning
  `add_time_ids` built from `original_size`, `crop_coords` and `target_size`. The model
  uses the pooled text embedding from encoder 2.
- **LoRA:** applied with `peft.LoraConfig`.
  - UNet targets: `["to_q","to_k","to_v","to_out.0"]`, the attention projections.
  - Optional text-encoder targets: `q_proj`, `k_proj`, `v_proj` and `out_proj`.
- **Objective:** ε-prediction MSE, since SDXL base is an ε-model, with optional Min-SNR-γ
  weighting.
- **Optimizer and schedule:**
  - Fused `torch.optim.AdamW` with a learning rate of about 1e-4 for the UNet and about
    5e-6 for the text encoder.
  - Cosine schedule with warmup.
  - Batch size 4–8, with gradient checkpointing only if it's needed.
- **Validation:** every N steps, render the canonical prompts with fixed seeds and log the
  grid.
- **Saving:** write diffusers/kohya-compatible safetensors with
  `StableDiffusionXLPipeline.save_lora_weights`. Loading it into a stock pipeline then
  proves the format is correct.
- **Sanity check first:** overfit on about 10 images. The loss should drop and the model
  should reproduce the training images. Only then start the real runs.

**Ablations** change one factor at a time from a baseline: rank 16, natural-language
captions, text encoder frozen, about 1.5k steps.

| Run | Rank | Captions | TE LoRA |
|---|---|---|---|
| R0 baseline | 16 | NL | off |
| R1 / R2 | 4 / 64 | NL | off |
| R3 | 16 | structured tags | off |
| R4 | 16 | NL | **on** |

Score each run with held-out KID, CLIPScore, a bleed score (from Phase 6) and a visual
grid. Choose the **final LoRA**, then do one longer training run on that config.

## Phase 4: ControlNet + editing (Days 8–9)

- **`infer/controlnet.py`** uses `StableDiffusionXLControlNetPipeline` with
  `load_lora_weights(final_lora)`.
  - Canny: `diffusers/controlnet-canny-sdxl-1.0`, with OpenCV preprocessing.
  - Depth: `diffusers/controlnet-depth-sdxl-1.0`, with depth maps from Depth Anything V2
    via transformers. This avoids `controlnet_aux` on ARM64.
  - Pose: an SDXL OpenPose ControlNet, included only if the pose estimator installs cleanly
    on aarch64. Otherwise the demo uses depth and canny only.
  - Demo grid: the same pose or depth, with the LoRA off and on. A generic street photo's
    canny edges render as Hội An with the LoRA on.
- **`infer/inpaint.py`** handles outfit editing ("put this person in an áo dài"):
  - Masks come from CLIPSeg (`CIDAS/clipseg-rd64-refined`), with a manual mask override.
  - Uses `StableDiffusionXLInpaintPipeline` with the LoRA, and tests both the SDXL
    inpainting checkpoint and base SDXL at high strength. Keep whichever transfers the LoRA
    better.
  - Optionally add depth ControlNet to preserve the body pose.
  - Use only the author's own photos or photos of consenting subjects.
- Outputs go to `reports/figures/controlnet_*.png` and `inpaint_demo.png`.

## Phase 5: Attention analysis, the differentiator (Days 10–11; 5a/5b can run on Days 1–4)

Lives in `notebooks/10_attention_analysis.ipynb`, backed by `src/vncult/interp/`.

- **5a Tokenization (`tokenize_viz.py`):**
  - Show the CLIP byte-level BPE pieces for `áo dài`, `ao dai`, `nón lá`, `bánh chưng`,
    `Tết` and `đình làng`. Compare them with `qipao`, `cheongsam`, `kimono` and `hanbok`.
  - Present a table of token counts and the fragments themselves. Diacritics break into
    byte pieces, while `kimono` stays a single token.
  - Check both SDXL tokenizers.
- **5b Embedding geometry (`embeddings.py`):**
  - Feed templated prompts (`"a woman wearing a {X}"`, about 10 templates, averaged) into
    both text encoders.
  - Compute cosine-similarity heatmaps of the pooled embeddings and of the per-concept
    token states for X ∈ {áo dài, ao dai, qipao, cheongsam, kimono, hanbok, sari,
    "Vietnamese dress"}.
  - Compare before and after the TE-LoRA (run R4): does áo dài move away from qipao?
- **5c Cross-attention maps (`cross_attn.py`):**
  - A custom processor on `attn2` layers computes the softmax(QKᵀ) maps explicitly; SDPA
    doesn't return weights. `attn1` stays on SDPA.
  - Aggregate the maps over heads, layers (per resolution) and timesteps, then upsample.
    The method follows DAAM (Tang et al.) and Prompt-to-Prompt (Hertz et al.).
  - Produce per-token heatmaps for the `áo` and `dài` sub-tokens, base vs LoRA.
  - **Quantify:** compute an *attention localization score*, the share of attention mass
    inside the CLIPSeg garment mask, averaged over seeds and compared base vs LoRA.
  - **Ablation tie-in:** zero out or swap the token embedding for `dài` and measure how the
    output changes. This applies the author's ablation-research methods to the question.
  - **Sanity check:** an unambiguous token (`cat`, `hat`) must localize correctly before
    any culture-related conclusion is drawn.

## Phase 6: Evaluation (Days 12–13)

**Quantitative** (`src/vncult/eval/`):

- **KID (primary) and FID:** compare held-out real images per concept against images
  generated from the **held-out captions**, for base, the ablation runs and the final LoRA.
  - Use torchmetrics with torch-fidelity.
  - KID is the headline number because the held-out set is small (about 50–150 per concept)
    and FID is biased at that size. Report FID with that caveat.
  - Bootstrap the confidence intervals.
  - Sanity check: a real-vs-real split must give near-zero scores.
- **CLIPScore** (torchmetrics, ViT-L/14) on the canonical prompts.
  - **Evaluator-validity check:** run CLIP zero-shot "áo dài vs qipao" classification on
    the *real* held-out images. If CLIP can't tell them apart, CLIPScore can't reward a
    fix. This finding gets reported, not hidden.
- **Concept bleed (`bleed.py`):** after the LoRA, qipao, kimono and Chinese New Year
  prompts must still render correctly. Measure this with CLIP or VLM classification of the
  control prompts, base vs LoRA.
- **Memorization (`memorization.py`):** for each generated image, find its nearest
  training image in CLIP space and flag pairs above a threshold. This also guards the CC
  licensing.

**Qualitative blind A/B test** (`app/ab_test.py`, a Gradio app):

- Show 30–40 pairs of base vs final LoRA images, rendered with the same seed and prompt,
  with left/right order randomized.
- For each pair, raters give cultural accuracy (1–5), aesthetics (1–5), a preference
  (A, B or tie) and an optional note on "what's wrong".
- The only optional demographic is region (North, Centre or South), because cultural
  details vary by region. No other personal data is collected. Responses are written to
  CSV.
- **`ab_analysis.py`** computes:
  - the win rate with a binomial CI;
  - a Wilcoxon signed-rank test on the Likert scores;
  - inter-rater agreement (Krippendorff's α).

**Failure taxonomy:** tag every failure image, base and LoRA, with one category and report
the counts per category.

| Category | Examples |
|---|---|
| Cross-cultural confusion | qipao or hanfu collar, Chinese New Year décor, Japanese architecture |
| Stereotype | rural-poverty default, nón lá on everyone, rice-paddy backgrounds |
| Anachronism | modern items in a historical scene, or the reverse |
| Rendering artifacts | anatomy errors, garbled signage text |
| Memorization | near-copies of training images |
| Concept bleed | Vietnamese features leaking into other cultures' prompts |

**Output:** `reports/REPORT.md`. It covers the problem (the failure gallery), the data
(datasheet summary), the method, the ablation table, the quantitative results with CIs,
the A/B results, the taxonomy, the attention findings, and limitations.

## Phase 7: Ship (Day 14)

- **GitHub:** the README leads with the before/after grid, followed by the quickstart, the
  results table, and links to the report, model card and demo.
- **HF model card:**
  - Base model, training config, link to the dataset card, intended use and out-of-scope
    use.
  - Limitations and biases, taken from the taxonomy, and the eval results.
  - License: OpenRAIL++-M plus data attribution.
- **HF dataset card:** the datasheet with per-image attribution.
- **Gradio demo (`app/demo.py`)** has three tabs:
  1. text-to-image with a LoRA on/off toggle and a LoRA-scale slider;
  2. ControlNet (canny or depth);
  3. inpaint outfit editing.
  It goes on HF Spaces if GPU hosting is available; otherwise it runs locally and is shown
  in a recorded GIF in the README.
- **LinkedIn post** with the before/after grid, linking the repo and the report.

---

## Quick extras (after Day 14, or interleaved during long training runs)

- **`notebooks/20_ddpm_from_scratch.ipynb`:** a small UNet on 64×64 images, using the
  project dataset downsampled.
  - It implements the forward process, linear vs cosine schedules, and ε- vs
    v-prediction.
  - Sampling covers both DDPM and DDIM, plus classifier-free guidance via class (concept)
    conditioning with label dropout.
- **`notebooks/21_vae_from_scratch.ipynb`:** a small VAE on the same 64×64 data. It shows
  the ELBO derivation, reconstructions and latent interpolation. Optionally, train the
  DDPM in its latent space (a "mini latent diffusion").
- **`docs/interview_notes.md`:** one section per topic, each pointing to where the repo
  demonstrates it.
  - Latent diffusion end to end; classifier-free guidance; noise schedules and
    v-prediction.
  - Why LoRA targets the attention projections.
  - ControlNet's zero convolutions; CLIP's contrastive training.

## Stretch (only if ahead of schedule)

- **FLUX LoRA comparison:** FLUX uses a T5 SentencePiece tokenizer and MMDiT joint
  attention. That gives a second data point for the tokenizer analysis: does T5 fragment
  "áo dài" differently?

---

## Schedule

| Day | Work | Deliverable |
|---|---|---|
| 1 | Failure gallery, prompt set, start rater recruiting, 5a | `failure_gallery.png`, `prompts.yaml` |
| 2–4 | Dataset pipeline, captions, split, datasheet, 5b | `manifest.parquet`, `DATASHEET.md` |
| 5–7 | Training loop, overfit test, R0–R4 ablations, final LoRA | LoRA safetensors, ablation table |
| 8–9 | ControlNet + inpainting | Demo figures |
| 10–11 | Cross-attention maps, localization score, token ablation | Attention notebook + figures |
| 12–13 | KID/FID, CLIPScore, bleed, memorization, A/B test, taxonomy | `REPORT.md` |
| 14 | Ship | Repo, HF cards, Gradio demo, LinkedIn post |

## Mapping to the JD

| JD requirement | Evidence in the repo |
|---|---|
| Dataset curation | Phase 2 pipeline + `DATASHEET.md` |
| Generation and editing (fine-tuning, ControlNet, inpainting) | Phases 3–4: hand-written LoRA loop, ablations, ControlNet and inpaint demos |
| CLIP/text encoders, attention mechanisms | Phase 5: tokenizer, embedding and cross-attention analysis; evaluator-validity check |
| (Implicit) evaluation rigor | Phase 6: KID with CIs, blind A/B with agreement statistics, failure taxonomy |

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| ARM64 packages fail to build | Use the NGC container, SDPA only, and transformers-native preprocessors (Depth Anything, CLIPSeg) |
| Training runs slowly on unified memory | Cache latents and text embeddings; keep ablation runs short; run the final config long once |
| Small held-out set makes FID noisy | Make KID primary, bootstrap CIs, report FID with a caveat |
| CLIP-based metrics share the cultural blind spot | Run the evaluator-validity check; rely on the human A/B test as ground truth |
| Raters are hard to recruit | Start recruiting on Day 1; keep the test under 15 minutes |
| Licensing or memorization problems | Track licenses per image; drop NC and ND; run the nearest-neighbour memorization check |
| LoRA over-Vietnamizes other cultures | Track the concept-bleed metric during ablation selection |

---

## Verification (definition of done per phase)

- **Data:**
  - Rerunning any step gives the same manifest.
  - A unit test confirms there are no pHash or CLIP near-duplicate pairs **across** train
    and held-out.
  - Every row has a license, author and URL.
- **Training:**
  - The overfit test reproduces the training images.
  - The saved LoRA loads into a stock `StableDiffusionXLPipeline` via
    `load_lora_weights`.
  - Validation grids get visibly better over the steps.
- **ControlNet/inpaint:** the LoRA-on output keeps the control structure (edges, depth,
  mask) and changes the culture-specific content.
- **Interp:** the control-token sanity check localizes correctly, and the localization
  score is computed over at least 8 seeds with CIs.
- **Eval:**
  - The real-vs-real KID is near zero.
  - The A/B app is tested end to end with 1–2 pilot raters before full rollout.
  - Every number in `REPORT.md` can be regenerated with a script and its config.
- **Ship:** a fresh clone, `pip install -e .`, and `python app/demo.py` all work on the GB10
  box. The model card renders on HF.
