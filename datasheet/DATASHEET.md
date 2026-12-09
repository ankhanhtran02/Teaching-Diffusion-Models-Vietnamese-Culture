# Datasheet: Vietnamese Culture Concepts (vncult)

This datasheet follows *Datasheets for Datasets* (Gebru et al., 2021). Its text also serves
as the Hugging Face dataset card. The figures and tables between the `stats` markers are
regenerated from the final manifest by `python -m vncult.data.datasheet`. Everything else
is written by hand.

## Motivation

**Why was the dataset created?** Base text-to-image models such as SDXL fail to render render Vietnamese cultural concepts. *Áo dài* comes out as a top and pants and they cannot generate the correct patterns for *Tết*. This dataset is the training and evaluation data for a LoRA that corrects six such concepts, and for measuring that correction.

**Who created it?** ankhanhtran02@gmail.com

## Composition

**What do the instances represent?** Each instance is one photograph of one of six
Vietnamese cultural concepts. Its id (e.g. `commons_25521179`, from the Commons page id) is
also its file name. Each comes with two captions (a sentence and structured tags), its
license and attribution, and its provenance.

| Concept id | Name | What it is |
|---|---|---|
| `ao_dai` | áo dài | the national dress: a long, close-fitting tunic with high side slits over trousers |
| `non_la` | nón lá | the conical palm-leaf hat |
| `tet` | Tết | the Lunar New Year festival: blossoms, kumquat trees, decorations, offerings |
| `banh_chung` | bánh chưng | the square glutinous-rice cake wrapped in dong leaves |
| `hoi_an` | Hội An | the old trading-port town: yellow shophouses, lanterns, the Thu Bồn river |
| `dinh_lang` | đình làng | the village communal house with its sweeping tiled roof |

<!-- stats:begin -->
*Run `python -m vncult.data.datasheet` to fill in this section.*
<!-- stats:end -->

**Is there a label?** Yes. The concept label comes from the Wikimedia Commons category the
image was found in, and it is never predicted by a model. Captions are machine-generated
(see Preprocessing).

**Are there recommended splits?** Yes: `train` (about 85%) and `test` (about 15%),
stratified by concept, in `train.jsonl` and `test.jsonl`. Related images, such as the same
scene or the same shoot, are kept on one side, so no near-duplicate pair straddles the
split. The test images are held out: they are the real-image reference for KID/FID and must
not be trained on.

**Known skews.** The dataset is not a representative sample of Vietnamese life, and models
trained on it inherit these skews:

- **Tourist and heritage bias.** Commons over-represents landmark and festival photography:
  Hội An's old town, temples, staged áo dài portraits. Everyday contemporary use is rare,
  such as áo dài as a school or office uniform, or nón lá worn for farm work.
- **Regional imbalance.** Hà Nội, Hội An and Huế are over-represented. Southern and
  highland variation (regional áo dài cuts, Mekong Delta communal houses) is thin. The
  dataset carries no region label, so the imbalance cannot be corrected by re-weighting (give the rare group higher weights). **TO-DO: Consider manually assigning region labels**
- **Photographer concentration.** A few prolific Commons contributors supply a large share
  of some concepts (see "Top author's share" above), so their framing and post-processing
  style is over-weighted.
- **Small concepts.** Commons has few freely licensed photos of bánh chưng. That concept is
  topped up by full-text search, which is noisier than category membership created by Commons.
- **Time.** Recent photography dominates. Historical áo dài styles appear mostly in black-and-white archive photos.

**Does it contain people?** Yes. Áo dài, nón lá and Tết images often show people. All
are photos their authors published on Commons under free licenses; the dataset adds no
identity labels. It contains no images collected from people without a public free
license, except the author's own photos, which carry the author's consent.

**Is anything offensive or sensitive?** Images are screened with an NSFW classifier and
reviewed by hand on contact sheets. Religious and ancestral-worship scenes (Tết altars,
communal-house shrines) are included as cultural practice.

## Collection process

- **Source.** Wikimedia Commons, through the MediaWiki Action API. For each concept, the
  pipeline walks the listed categories breadth-first, at most two subcategory levels deep,
  and skips subcategories of maps, logos, drawings, videos and similar. The exact
  categories, searches and exclusions are in `configs/data.yaml`, and the API answers are
  saved as a snapshot (`data/raw/commons/listing.json`). The author's own photos can be
  added under `data/raw/own/<concept>/`.
- **Licenses.** Only CC0, public-domain, CC BY and CC BY-SA files are kept. NC, ND, GFDL-only
  and other licenses are dropped before download, and the manifest records each dropped
  file and why.
- **Requests.** One request at a time within Wikimedia's API rate limits. Retry-After is
  honoured, and thumbnails are fetched at the standard 1920 px width.
- **When.** The listing snapshot records its query date (see `stats.json`).

## Preprocessing, cleaning and labelling

The steps run in order, and each one saves a manifest snapshot and a report in
`data/processed/steps/<n>_<step>/`:

1. **fetch:** listing, license check, size pre-check (short side ≥ 768 px, aspect ≤ 2:1),
   download.
2. **dedupe:** perceptual hash (pHash, ≤ 6 of 64 bits) or CLIP ViT-L/14 image cosine
   (≥ 0.95), grouped across all concepts. Each group keeps its largest image.
3. **filter:** size, then the manual rejects (`configs/manual_rejects.yaml`), an NSFW
   classifier, watermarks (the Commons watermark category plus CLIP zero-shot), and
   off-topic images (CLIP zero-shot junk classes such as maps or text, plus a minimum CLIP
   similarity to the concept). Then a manual pass on contact sheets.
4. **caption:** a local vision-language model writes two captions per image: structured
   tags (`concept, subject, setting, time/lighting, photo style`) and one sentence. VLMs
   share the base model's blind spot, so the concept is given to the VLM as ground truth,
   and every caption is validated (`src/vncult/data/schema.py`). It must name the concept
   with its diacritics and must not use confusable terms such as "qipao" for áo dài.
5. **split:** the stratified, group-aware train/test split, checked for leakage. With the
   captions, it produces the dataset files `train.jsonl` and `test.jsonl`.

The raw images are kept unmodified, at the size Commons serves them. Resizing and cropping
happen at training time.

## Uses

- **Intended:** fine-tuning and evaluating text-to-image models on these six concepts;
  studying how text encoders and cross-attention handle Vietnamese terms.
- **Not suitable for:** representing Vietnamese people or culture as a whole (see the
  skews above); identifying or profiling the people pictured; any use that the individual
  image licenses don't allow.

## Distribution

The metadata, captions and per-image attribution (`ATTRIBUTION.csv`) are published with
this card. Images are redistributed only under their own licenses: CC BY and CC BY-SA
require attribution, and CC BY-SA requires that adaptations be shared alike. Each record
carries its author, license, license URL and Commons page.

## Maintenance

The dataset is maintained by the repository author. To report an image that should be
removed (wrong concept, license problem, a person who wants out), open an issue on the
GitHub repository; it will be added to `configs/manual_rejects.yaml` and the dataset will be
rebuilt.
