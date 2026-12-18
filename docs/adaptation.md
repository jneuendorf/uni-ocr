# Adapting the models to *your* notes

The representative samples and every later review correction are used to steer the models.
Below are the options from cheapest to most expensive. Climb only as far as the numbers require.

| # | Technique | Effort | Gain | Applies to |
|---|-----------|--------|------|-----------|
| 1 | Threshold calibration | trivial | Better accept/review split. Doesn't change OCR quality, but reduces review load the most. | all |
| 2 | Per-course prompt: context + **glossary learned from your corrections** | low | Medium | reader B (general VLM) |
| 3 | **Few-shot with your corrected crops** | low | Medium, especially handwriting quirks | reader B |
| 4 | Constrained post-correction | medium | Small–medium on text | text blocks only |
| 5 | **LoRA fine-tune on your corrections** | medium–high | Largest, once a few hundred blocks are verified | reader B |

## 0. Model roles: who does what, and why only one model gets adapted

The earlier caveat ("specialist models are hard to fine-tune on a Mac") doesn't contradict
fine-tuning. It decides **which** model we fine-tune. We use several models with different jobs:

| Role | Model (pilot decides) | Job | Adapted? |
|------|------------------------|-----|----------|
| **A: parser** | specialist, e.g. PaddleOCR-VL 1.8 (0.9B) | layout (block boxes, types, reading order) **+ first reading** of every block | **No.** Fixed task prompts, fine-tuning is CUDA/Paddle-first, and its layout skill is generic anyway. |
| **B: reader** | general VLM, e.g. Qwen3-VL-4B (4-bit) | second reading of each block, with course prompt, glossary, few-shot, LoRA | **Yes.** Everything in this doc targets B. |
| **C: cheap checker** (per kind) | Apple Vision (text, German), TexTeller (formulas) | third opinion, nearly free | No |

A (~1 GB) and B (~3 GB at 4-bit, ~6 GB for 8B) fit in 16 GB **together**, easily in the recommended 24 GB, so both stay loaded and run one
after the other per block. On one GPU, real parallelism doesn't help anyway.

### Combining readings → proposal + confidence

Per block, after normalization (whitespace, LaTeX canonicalization, Unicode NFC so that umlauts compare equal):

| Situation | Result |
|-----------|--------|
| A, B (and C if run) agree, output valid | `auto_accepted` with that text |
| 2 of 3 agree, output valid | `auto_accepted` with the majority text, *if* calibration shows majority votes are reliable for this kind. Otherwise `needs_review`. |
| All disagree / invalid | `needs_review`. The proposal shown in the UI is the reader with the best holdout accuracy **for this block kind**, with the disagreeing spots highlighted. |

Agreement isn't proof: models trained on similar data make similar mistakes. The spot-check rate
in [review.md](review.md) measures how often "all agree" is still wrong.

**After fine-tuning**, B gets better than A on *your* handwriting. That's expected and fine:
- The "proposal" choice above is per-kind and data-driven, so B automatically becomes the
  proposal for text/formulas once its holdout accuracy beats A's. A remains the layout engine.
- Agreement keeps working as a signal, because A and B are still different models with independent errors.
- Optionally drop C for kinds where A+B agreement alone already reaches the target false-accept rate,
  which saves time.

## 1. Calibration (always)

Run all readers on the pilot set and compare against ground truth. Choose per-kind thresholds so
that **false accepts ≤ ~2%** (wrong blocks that would skip review). Report the resulting review
rate. That's the number that decides how many hours you'll spend reviewing. Recalibrate after
every adapter or glossary change (see staleness rules in [review.md](review.md)).

**Block-level truth.** The ground truth is per page; `just calibrate <layout run>` lets every
layout block claim the span of its page's truth it reads best, exact readings and longer ones first,
and no two blocks the same text. A block counts as wrong if any character differs, or if truth text
no block read touches its span in the same truth block: a reading that stops early or skips a line
matches what it kept exactly, only the text left over shows the omission. T1 is the block's token
probability, T2 its agreement with a second reader on the same crop (`--with`). The block table,
with why each wrong block is wrong, goes to `pilot/cache/blocks-<run>.csv`. Usage:
[pilot.md](pilot.md#steps).

**Strict until the data vouches for it.** A threshold pair only qualifies if the *upper* 95%
confidence bound of its false-accept rate stays ≤ 2%, not the measured rate. With few blocks that
bound is high, so the first thresholds accept nothing or very little; they loosen by themselves as
blocks pile up. Zero errors among n accepted blocks bound the rate at about 3/n, so a kind needs
**≥ 149 correct accepted blocks** before any of its blocks skips review (one error: ~240). The pilot's
16 pages have ~290 blocks, of which ~160 text, ~100 formula and one each of code and table: they
can't certify 2% for any kind, so every block is reviewed until more data arrives. Rare kinds (code,
tables) may never reach it in the pilot and stay "review all" until review data does.

**Dev pages tune, the holdout measures.** Thresholds fit on the same pages they're scored on look
better than they are. Dev pages (scans named `dev*.pdf`, [ground-truth.md](ground-truth.md#dev-pages-and-holdout))
choose the thresholds; the holdout reports the false-accept and review rates. If a kind has too few
dev blocks to vouch for the target on its own, `calibrate` fits on all pages and cross-validates
automatically: each page is scored with thresholds fit on the other pages only (blocks of one page
are correlated, so pages, not blocks, are left out). The same rule chooses the readers: pick them on
dev pages, read the holdout once, and don't re-tune after looking at it.

**In the pipeline, per course.** The same rule runs on the course's own reviewed blocks: every
approved or edited block is block-level truth (`dataset/`), and the spot checks of auto-accepted blocks
([review.md](review.md)) measure the rate where it matters, since reviewed blocks are mostly ones
that weren't accepted. Different handwriting or notation means different error rates, so **a new
course starts with "review all"** and gets thresholds once its own blocks vouch for them; the pilot's
thresholds are only the starting point for the pilot's courses. Recalibration runs after each batch
of reviews, so the review rate falls as the course goes on.

## 2. Per-course prompt with a glossary learned from your corrections

Prompt template for reader B, per block kind, filled from `course.toml` + the learned glossary:

```
These are handwritten German lecture notes for the course "Analysis I" (math, 2014).
Transcribe exactly; keep original spelling, do not translate or correct.
Math as LaTeX. Notation used in this course: \mathbb{N} for natural numbers, ε-δ, ...
Terms that occur in this course: Cauchy-Folge, Häufungspunkt, gleichmäßig stetig, Weierstraß, ...
```

**Learning terms from review corrections:**
- When you edit a text block, the review step computes a word-level diff between the proposal and
  your correction, e.g. `Haufungspunkt → Häufungspunkt`, `stetiq → stetig`.
- The corrected words become **glossary candidates** for that course, stored in the database with a count.
  Pure typo-level fixes of common words ("und", "die") are ignored: anything in the general German
  dictionary with a high frequency is skipped.
- A candidate goes into the prompt glossary automatically once it was corrected **≥ 2 times**, or
  immediately if you press the "add to glossary" key in the review UI. You can always view/edit the list in
  `courses/<c>/glossary.txt` (plain text, one term per line, so it's editable by hand and diffable in git).
- **Cap**: the prompt carries at most ~50–100 terms (most frequently corrected first), ≈ 200–400
  tokens. Beyond that, extra prompt cost grows while gains shrink.
- The same glossary feeds the **dictionary hit-rate** signal and the post-correction pass (step 4),
  so a learned term stops counting as "unknown word".
- Optionally a course-independent `glossary-global.txt` for terms that recur across courses
  (e.g. "Beweis", "Satz", "Lemma", "o.B.d.A.", "Algorithmus").
- Confusion pairs (`q ↔ g`, `1 ↔ l`, `ß ↔ B`) are also recorded. They aren't put in the prompt, but are useful
  for the post-correction pass and for spotting which characters to prioritize in few-shot examples.

Changing the glossary changes B's config fingerprint. Only **unapproved** blocks get re-read.
Approved blocks are never touched (see staleness in [review.md](review.md)).

## 3. Few-shot with your corrected crops

General VLMs accept several images per prompt. Before the target crop we show 1–3
**example crops from your own notes with their verified transcription**.

### How examples are chosen

- Source: `dataset/train/` (all approved/edited blocks, corrected ones preferred because they show
  exactly where the model goes wrong). The holdout set is never used as examples.
- Same **kind** (text/formula/code) and preferably the same **course** (same handwriting period,
  same notation).
- Two strategies, which the pilot should compare:
  - **Fixed set per (course, kind)**: ~3 hand-picked or auto-picked representative examples.
    These can be cached (see below), so they're cheap.
  - **Nearest neighbors**: the 1–3 most similar crops by image embedding. Better matches, but
    the prompt changes every block, so there's no caching and it's slower.
- Examples are clearly delimited ("Example 1 image → Example 1 transcription … Now transcribe:"), so
  the model doesn't copy example text into the answer. The sanity check flags outputs that overlap
  heavily with an example's text.

### Performance trade-off

Cost lives almost entirely in **prefill** (processing the extra prompt). The output length
doesn't change. Qwen-family VLMs use ~1 visual token per 32×32 px of the crop (after resizing):

| Item | Approx. tokens |
|------|----------------|
| Formula/line crop ~600×150 px | ~100 |
| Paragraph crop ~1200×400 px | ~500 |
| Full page (for comparison) | ~1,500–2,500 |
| Transcription text per example | ~30–150 |
| Glossary (capped) | ~200–400 |

**Estimates to measure in the pilot** (Apple Silicon, 4-bit; prefill throughput is in the hundreds of
tokens/s, decoding tens of tokens/s):

| Setup per block | Extra prompt tokens | Extra time per block (4B) | Extra time per block (8B) |
|-----------------|---------------------|-----------------------------|-----------------------------|
| zero-shot + glossary | ~300 | ~0.5–1 s | ~1–2 s |
| + 1 example | ~+200–650 | ~+0.5–2 s | ~+1–4 s |
| + 3 examples | ~+600–2,000 | ~+1.5–6 s | ~+3–12 s |

Page impact (~15 blocks/page): 3-shot on **every** block of every page adds ~0.5–3 min/page, which
doubles or triples total runtime. So:

1. **First pass zero-shot** (with glossary) for everything.
2. **Few-shot only on blocks that failed** the first pass (typically 10–30%). That adds ~5–40 s/page.
3. **Fixed per-(course, kind) examples** where possible, so the KV-cache of the shared prompt prefix can be
   reused across blocks (prefix caching, which makes the examples ~free after the first block). Check whether
   the pilot `mlx-vlm` version supports reusing a prompt cache with images. If not, it's the nearest-neighbor
   cost every time.
4. Memory: a few thousand extra tokens of KV cache is negligible at 4B/8B on 16 GB.
5. Quality: measure per kind on the holdout (zero-shot vs 1-shot vs 3-shot). Keep few-shot only for kinds
   where it pays. If a LoRA adapter (step 5) later covers the same quirks, few-shot may become unnecessary.
   That's re-evaluated after each adapter, and if so, the speed comes back.

Whole-page few-shot (example pages instead of crops) is deliberately **not** used: ~2,000 tokens per
example page is too slow for the gain.

## 4. Constrained post-correction

A text-only LLM pass over low-confidence *text* blocks with glossary, dictionary and confusion pairs:
"fix only obvious OCR errors (character confusions, broken umlauts), return the same text otherwise".
**Risk**: confident-sounding "fixes" that change meaning. So this pass never auto-accepts. Its
suggestion is only the proposal shown in review. Never applied to math or code.

## 5. LoRA fine-tuning of reader B (the flywheel)

`mlx-vlm` ships a LoRA/QLoRA trainer supporting Qwen3-VL, so training runs **locally**.
QLoRA on a 4-bit 2B/4B model fits in 16 GB (batch size 1, gradient checkpointing). 8B is tight.

**Training data comes for free from review**: every approved or edited block is stored as
`(crop.png, kind, verified_text, course, prompt_used)` in `dataset/`. `verified_text` is the block's
Markdown with LaTeX math, the format the readers produce ([pipeline.md](pipeline.md#content-format-markdown--latex)),
so it's a training target as it is, with no conversion back from Typst.

```
dataset/
  train/   ← approved & edited blocks (edited ones weighted higher: they're where B was wrong)
  holdout/ ← ~10% frozen, never trained on and never used as few-shot, stratified by kind/course
```

Loop:
1. After every ~300–500 new corrections, queue a "train LoRA" job (overnight, same worker queue).
2. Evaluate new vs. current adapter on `holdout/`: per-kind accuracy, false-accept rate.
3. Switch only if better. Recalibrate thresholds and re-pick per-kind proposal model (section 0).
4. The adapter change makes B's fingerprint stale, so **only unapproved blocks** get re-read.
5. Train with the same prompt format (incl. glossary) used at inference, so the adapter and prompt
   don't fight each other.

Caveats:
- With only a few dozen examples LoRA overfits. Start with steps 1–3, and enable fine-tuning once
  corrections pile up.
- Keep adapters versioned (`models/adapters/2027-01-15-qwen3vl4b/`) and store the adapter id with each
  block, so results stay reproducible.

## Pilot ground truth: don't type from scratch

Draft each page from the readers' outputs and *correct* the draft against the scan
(`just truth-compare`, `just truth-draft`, see [ground-truth.md](ground-truth.md)). That's ~3–5× faster
than transcribing. Bias risk: you might accept plausible-but-wrong output. So read the ~10 holdout
pages carefully, ideally twice. Dev pages need the same accuracy (a slip makes a correct block count
as a false accept, or a wrong one a good example), but one careful pass is enough.

## Sources

- [mlx-vlm fine-tuning overview](https://www.mintlify.com/yocxy2/mlx-vlm/fine-tuning/overview) · [mlx-vlm LoRA](https://www.mintlify.com/yocxy2/mlx-vlm/fine-tuning/lora) (third-party mirror of the docs, so verify against the repo)
- [mlx-tune OCR fine-tuning](https://arahim3.github.io/mlx-tune/ocr.html)
- [Example: LaTeX-OCR LoRA on Qwen](https://huggingface.co/007superher/mlx_qwen_3.5_lora_latex) · [Qwen-VL 2B OCR LoRA](https://huggingface.co/graahand/qwen-vl-2b-lora)
- [Qwen3-VL technical report](https://arxiv.org/pdf/2511.21631)
