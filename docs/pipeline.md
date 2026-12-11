# Proposed pipeline

```
scan ──► preprocess ──► parse (layout + content) ──► score each block ──┬─► Typst block
                                                                        └─► image + review queue
          per course: assemble chapter files ──► typst compile (PDF/HTML) ──► search index
                                              └──► LLM correctness check per chapter ──► findings into review
```

Everything runs **course by course** and **page by page**. Every stage writes files and skips work
that's already done, so a multi-week run can be stopped and resumed at any time.

## 0. Capture (input format)

Since nothing is scanned yet, pick the format that's best for OCR and archiving:

| Setting | Choice | Why |
|---------|--------|-----|
| Resolution | **300 dpi**, 400 dpi for small/pencil handwriting | VLMs downscale anyway, and >400 dpi just wastes space. |
| Color | **Color** (or 8-bit gray if notes are single-color) | Colored pens/highlighting carry meaning, and binarizing too early destroys faint pencil. |
| File format | **Lossless PNG or TIFF (LZW), one file per page** | Lossless masters let us re-run better models in 2 years. Skip the scanner's own PDF and OCR. |
| Multi-page PDFs, sideways pages | Fine. Each embedded image is taken out at its own resolution and turned upright by its text direction (Apple Vision); several images on one page are stacked in reading order. Cached per page. | The scanner's PDF often wraps a JPEG, which is acceptable at high quality. Disable the scanner's OCR layer and "text enhancement" (both lossy). |
| Bound notebooks | Phone scan (iOS document mode) is acceptable | Page-level JPEG at max quality. |
| Naming | `NNNN.png` in scan order | Page order = filename order. |

The raw masters are **the archive**. Each course says where its masters live (`masters = "/Volumes/…"` in
`course.toml`), since semesters/courses are stored in different places; the pipeline only reads them. The "uses a lot less
space" goal is met by the derived output: a typical page goes from ~5–20 MB (PNG) to ~5–20 KB of Typst + a few
small figure files, and ~100 KB in the compiled PDF.

## Folder layout

```
uni-ocr/
  docs/                      # this
  pipeline/                  # our glue code (Python, uv)
  courses/
    _throwaway/              # sample course.toml to copy from; "_" folders are skipped by the pipeline
    2014ws-analysis-1/
      course.toml            # title, semester, language, lecturer, masters path, model overrides,
                             # category per document (`notes` / `pdf`)
                             # (raw scans are read from `masters`, wherever that course is stored)
      work/0001/             # per-page intermediate state, safe to delete & regenerate
        page.png             # preprocessed
        blocks.json          # parser output, one record per block (see "Block record" below)
        crops/b07.png        # crop for every non-text or low-confidence block
      overrides/0007/b07.typ # your approved/edited blocks (locked; re-processed only when stale)
      glossary.txt           # course terms learned from your corrections (fed into reader B's prompt)
      main.typ               # template + #include of the chapter files (generated)
      chapters/
        01-folgen-und-reihen.typ   # one file per chapter / main section (generated, read-only)
        02-stetigkeit.typ
      checks/
        01-folgen-und-reihen.json  # LLM correctness findings for that chapter
      out/analysis-1.pdf
  dataset/                   # verified (crop, transcription) pairs for fine-tuning, see adaptation.md
  uni-ocr.sqlite             # blocks, states, review decisions, job queue, stop log, FTS5 search index
```

### Block record

Every block keeps all readings and where they came from, so a reader can be swapped or re-run
per block, disagreements can be shown in review, and the corrections become a dataset:

```json
{
  "id": "p0012-b07", "page": 12, "kind": "formula", "bbox": [120, 340, 820, 420],
  "readings": [
    {"reader": "A", "model": "mlx-community/PaddleOCR-VL-1.8-4bit", "revision": "295df1a…",
     "prompt_fp": "…", "content": "\\sum_{i=1}^{n} x_i", "mean_token_prob": 0.97},
    {"reader": "C", "model": "OleehyO/TexTeller", "revision": "7b96df0…",
     "content": "\\sum_{i=1}^n x_i", "mean_token_prob": 0.99}
  ],
  "chosen": 0, "agreement": 1.0, "state": "auto_accepted"
}
```

The human version is not stored here but in `overrides/` (locked, wins at compile time), and the
state and review history live in SQLite. `blocks.json` is derived and can be regenerated; the
models' fingerprints (`ocr_fp`, [review.md](review.md#2-document-and-block-states-locking-and-staleness)) decide when.

## 1. Preprocess

- Turn upright (Apple Vision text direction, see below), deskew, crop borders, and optionally split
  double pages (ScanTailor Advanced in batch mode, or `unpaper`/OpenCV if fully scripted).
- No binarization for the OCR input. Binarize only later for figure crops.
- Printed-only material (handouts, exercise sheets): just run **OCRmyPDF** and store the
  searchable PDF. Re-typesetting printed handouts in Typst rarely pays off. You give each document
  the category `pdf` or `notes` in `course.toml` before a course starts; a triage check flags pages
  that don't fit their category ([review.md](review.md#documents-category-first-then-progress)).

## Cheap helpers: Apple Vision and classical CV

Not everything needs an AI model. These helpers run in milliseconds and cover the jobs around the reading:

| Job | Tool | Why not a VLM |
|-----|------|---------------|
| Turn pages upright | Apple Vision: text-line direction | Already in the pilot. Exact and ~0.15 s; VLMs read sideways text badly. |
| Third reading of text and code blocks (reader C) | Apple Vision | Different technology, so its errors are mostly independent of A's and B's. That is what makes a vote worth something. |
| Second coverage check | Apple Vision line boxes | A text line not inside any block = the layout step missed it (complements the ink mask in [review.md](review.md)). |
| Search text for image fallbacks | Apple Vision | See section 6. |
| Triage: blank / printed / handwritten, text density | Apple Vision line boxes + ink ratio and color | Blank pages skipped; a page that doesn't fit its document's category (`pdf` / `notes`) is flagged for you ([review.md](review.md#documents-category-first-then-progress)). |
| Ink mask, ruled-line removal, orphan detection | OpenCV (adaptive threshold, morphology, connected components) | Pixel-exact, so "no area left out" doesn't depend on a model ([review.md](review.md) §1). |
| Deskew, border crop, double-page split | OpenCV / `unpaper` | Geometry, no reading needed. |
| Duplicate scans | Perceptual hash (e.g. `imagehash`) | Same page scanned twice → skipped. |
| Colored ink / highlighter separation | Color thresholds (HSV) | Keeps colors as meaning; can also lift highlighter before reading. |
| Figure crops → small, crisp files | Binarize + `potrace` | See Figures. |

Not their job: reading formulas, describing figures, or block types and reading order beyond
"text line here". Classical CV can't read at all. Apple Vision reads text but no math, and in the
pilot its confidence was always 1.0 (accurate mode), so it isn't a confidence signal. Only its
**agreement** with A and B is.

## 2. Parse: layout + content per page

One call to the chosen document-parsing model (see [tools.md](tools.md)). We need it to return
**blocks with bounding boxes and a type**: `text`, `heading`, `formula` (LaTeX),
`table`, `figure`, `code`, plus reading order. PaddleOCR-VL, GLM-OCR and Docling all do this.

If the chosen parser has no `code` class, code shows up as `text`. A cheap heuristic (monospace look,
keywords, indentation) or a VLM yes/no question then reclassifies it, and we re-run the crop with a
"transcribe this code exactly, preserve indentation" prompt.

### 2b. Coverage check

The parser can miss regions, so any ink not covered by a block becomes an `orphan` block (image +
`needs_review`). That way 100% of the ink lands in the output. Details: [review.md](review.md#1-completeness-no-area-of-a-page-is-ever-left-out).

## 3. Score each block (confidence)

Several readers per block: **A** = the parser itself, **B** = general VLM (the one that gets
prompts/glossary/few-shot/LoRA), **C** = cheap per-kind checker (Apple Vision / TexTeller). Roles and
the voting rule: [adaptation.md](adaptation.md#0-model-roles-who-does-what-and-why-only-one-model-gets-adapted).
Document VLMs don't output a calibrated confidence, so we combine cheap signals:

| Signal | How | Applies to |
|--------|-----|-----------|
| Token log-probs | mean / min token probability from mlx-vlm generation | all |
| **Second opinion** | Run a second, different model on the crop (e.g. Qwen3-VL-4B, TexTeller for formulas, Apple Vision for text). Compute normalized edit distance after whitespace normalization. For formulas, compare what they **render** to instead (both through `tex2typst`, compiled, images compared), the idea behind UniMERNet's CDM metric: `\frac12` and `\frac{1}{2}` agree, `x_i` and `x^i` don't. | all, or only for borderline blocks |
| **Validity** | Formula → `tex2typst` succeeds **and** `typst compile` of the snippet succeeds. Code → parses (Python `ast`, `tree-sitter` for others). Table → rectangular. | formula, code, table |
| Dictionary hit rate | share of words in a German+English word list (hunspell) | text |
| Sanity | empty output, repeated-token loops, output much longer or shorter than the crop's ink area suggests | all |

Rule (thresholds tuned on the pilot set):
`accept` if valid AND log-prob ≥ T1 AND readers agree (≥ T2, or majority where calibrated), otherwise `fallback`.
Blocks that fail the zero-shot pass get one **few-shot retry** by reader B before falling back
(cost trade-off: [adaptation.md](adaptation.md#performance-trade-off)).

**fallback** = the block goes into its chapter file as the cropped image (so the document is complete
and readable) **plus** the OCR guess as a comment, and its state is set to `needs_review` in the database:

```typst
// REVIEW b07 (formula, logprob 0.61, disagree 0.34): \int_0^1 f(x) \, dx = …
#figure(image("work/0007/crops/b07.png", width: 60%))
```

Review happens asynchronously in the review UI, and the pipeline never waits for it. Approved blocks override
the generated ones at compile time. See [review.md](review.md) for the UI, block states, background
worker and **stop criteria**. See [adaptation.md](adaptation.md) for how reviewed blocks feed back into
prompting and fine-tuning.

## 4. Emit Typst

| Block | Typst |
|-------|-------|
| text / heading | Markup, with `= …` for headings. Escape `#`, `$`, `*`, `_`, `@`, `<`. |
| formula | `$ … $` from `tex2typst`. If conversion fails but LaTeX looks valid: `#mitex(`…`)` keeps the LaTeX. |
| inline math in text | Parser usually emits `$…$`/`\(…\)` inside text, so convert those spans the same way. |
| code | ```` ```lang … ``` ```` raw block, language guessed by the VLM. |
| table | `#table(columns: n, …)` |
| figure | see below |

Every block gets a label/comment with its page and block id, so search hits and review entries can
point back to the scan.

## Figures

Two tiers:

1. **Default (always)**: crop, binarize, and save as grayscale PNG/WebP. For pen sketches, `potrace`
   → SVG (few KB, crisp). Embed with `#figure(image(...), caption: …)`, where the VLM writes a short
   caption/description that is also indexed for search ("graph of sin(x) on [0, 2π]").
2. **Regenerate as Typst (optional, experimental, per figure type)**:
   - The VLM classifies the figure: `function-plot`, `automaton`, `graph/tree`, `commutative-diagram`,
     `table-like`, `other`.
   - For the known types, prompt it with a template (e.g. "output a `finite` `#automaton` transition table" or
     "output a `lilaq` plot of the functions with these axis ranges").
   - Accept only if: it compiles, and the rendered PNG is visually similar to the crop (rough check:
     SSIM/edge overlap after normalizing scale). Even then, mark it for **one-click human approval**
     (show both side by side). Keep the crop next to it in any case.
   - Start with automata and function plots, since they're the most structured and have the best payoff.

## 5. Assemble chapter files & compile per course

The Typst output is split into **one file per chapter / main section**. Each file is a unit you
can read, diff, and hand to an LLM as a whole (see §7).

### Chapter boundaries

Defined in `course.toml`. The pipeline *suggests* them, and you confirm:

```toml
[[chapter]]
title = "Folgen und Reihen"
pages = "1-34"

[[chapter]]
title = "Stetigkeit"
pages = "35-61"
```

- **Suggestion**: after parsing, `pipeline chapters suggest <course>` lists detected top-level headings
  (`heading` blocks with large size, "Kapitel", "§ 3", "3. …") with page numbers, plus
  a ready-to-paste `[[chapter]]` list. You fix and confirm it once per course.
- **Unconfirmed courses** get provisional chapters from detected headings, or fixed ~20-page chunks
  if none are found, so output exists before you look at it.
- **Size limit**: a chapter is split further at its sub-headings (`02a-…`, `02b-…`) if it exceeds
  ~40k tokens. German math notes are ~400–800 tokens of Typst per page, so this rarely triggers below
  ~50 pages. Splitting keeps every file comfortably inside an LLM's context with room for the prompt and answer.
- Boundaries are page-based. If a chapter starts mid-page, give `pages = "34b-61"` (from block `b`
  onwards). The pipeline splits at the first heading block on that page.

### Chapter file format

```typst
// chapter: 01 Folgen und Reihen · Analysis I (2014 WS) · pages 1–34
// generated from uni-ocr.sqlite — do not edit; change via review UI

= Folgen und Reihen

// @p0001-b01 text auto
Eine Folge $(a_n)_(n in NN)$ heißt *konvergent* gegen $a$, wenn ...
// @p0001-b02 formula approved
$ forall epsilon > 0 space exists N in NN space forall n >= N: |a_n - a| < epsilon $
// @p0001-b03 formula REVIEW (logprob 0.58) guess: \sum_{k=0}^{n} q^k = \frac{1-q^{n+1}}{1-q}
#figure(image("../work/0001/crops/b03.png", width: 60%))
// @p0002 ──────── page 2
...
```

- **Block-ID comments** (`// @p0001-b03 kind state`) before every block. These are the anchors that
  link an LLM finding, a search hit, or a review item back to the exact crop and scan. Comments don't
  render, so the PDF stays clean.
- **Page markers** keep the original page boundaries visible in the source.
- Fallback blocks keep the OCR guess in their comment, so the LLM sees *something* for them too.
- Files are **generated from the database** (best available version per block) and are read-only by
  convention. All edits go through the review UI, so a regenerate never loses work. (Later option, if
  wanted: `pipeline import-edits` that diffs a hand-edited chapter file against the generated one
  and turns the changes into per-block `edited` decisions, using the ID comments.)
- A chapter file is regenerated when any of its blocks changes. That's cheap, since it's only string assembly.

### Compile

- `main.typ` = template (title, semester, outline) + `#include "chapters/NN-….typ"` in order.
  Optionally a "source page" margin note linking to the scan.
- `typst compile main.typ out/<course>.pdf`. A single chapter can also be compiled on its own (each file
  imports the same template). Optionally `--features html` for HTML (still experimental in Typst 0.15,
  with MathML math).

## 6. Search index

After each course compiles, upsert its blocks into the FTS5 table in `uni-ocr.sqlite`: `course, page, block,
kind, text, crop_path`. Formulas are indexed as their LaTeX *and* Typst source. Figure captions
are indexed too. Querying is plain `sqlite3`, and a tiny CLI `search "Fourier"` prints course/page hits.
Blocks that are still image fallbacks (`needs_review`, `orphan`) are indexed with Apple Vision's rough text,
marked `approx`. So a page can be found before anyone has reviewed it.

## 7. LLM correctness check per chapter

OCR confidence only says "the models agree on what's written". It can't notice that a correctly
*read* but wrongly *recognized* `\leq` turned a theorem false, or that an index silently changed
between two lines. A strong LLM reading a whole chapter can. This is a separate, **optional** stage on
top. It never edits anything itself.

### What it checks

Prompt (stored as `pipeline/prompts/check-chapter.md`, versioned):

```
You get one chapter of German lecture notes (math/CS), transcribed by OCR into Typst.
Comments "// @pXXXX-bYY kind state" identify blocks; "REVIEW ... guess:" lines are uncertain OCR.
Find places that are likely wrong. For each, give:
  block id, category, severity, short explanation, suggested fix (Typst), and
  cause: "likely_ocr" (transcription error) or "likely_original" (the notes themselves are wrong)
  or "unsure".
Categories: math (wrong sign/relation/quantifier/index/bound, step doesn't follow), notation
inconsistency vs. rest of chapter, definition/theorem mismatch, code (doesn't do what text says,
syntax), text (garbled/missing words), structure (heading/order looks off).
Do NOT rewrite style, do NOT translate, do NOT report correct content. Output JSON only.
```

Output → `checks/<chapter>.json`, a list of findings keyed by block id.

### Running it, two ways

| Mode | How | When |
|------|-----|------|
| **Manual** | Open/attach `chapters/NN-….typ` in Claude (or any LLM) with the prompt above, then paste the JSON answer into `checks/NN-….json` (or use `pipeline check import`). | Works today, any model, no setup. |
| **Automated with your Claude subscription** | Background job runs Claude Code headless: `claude -p "$(cat prompt)" < chapters/NN-….typ --output-format json`. That uses your Pro/Max subscription, no API key. | Once the manual results look useful. |

Automation notes:
- Subscription usage limits apply. The job runs one chapter at a time, and on a rate-limit response it
  backs off and re-queues (not a stop criterion). Spreading a course's chapters over days is fine.
- Only re-check chapters whose content changed: each chapter stores a `check_fp` = hash of its
  generated text + prompt version. Unchanged chapter → skip.
- Run it after a chapter is mostly reviewed (e.g. ≥ 80% blocks human-approved or auto-accepted with no
  open `needs_review`), so the LLM isn't fed obvious OCR garbage that review will fix anyway.
  This threshold is configurable.
- Privacy: this sends your notes' content to the LLM provider, which is your explicit choice here. The
  phone notifications still never contain note content.

### What happens with findings

Each finding becomes a **review item** on the referenced block (state `flagged_semantic`). It shows
up in the same review screen with the LLM's explanation and suggested fix pre-filled as the proposal:

| Your decision | Effect |
|---------------|--------|
| Accept fix (Enter) | Block `edited`. Counts as a correction (glossary + dataset), since it was an OCR error. |
| **Original is wrong, keep as-is** (`O`) | Block unchanged, plus an optional margin note `#note[Fehler im Original: …]` rendered in the PDF. Not training data, because the OCR was right. |
| Dismiss (`X`) | Finding was wrong. Stored, so the same finding isn't raised again for this block. |

The crop is always shown, because only the scan can tell whether a finding is an OCR error or a
mistake in the original notes. The LLM can't know that; its `cause` field is just a hint.

## Runner

```
uv run pipeline run courses/2014ws-analysis-1        # all stages, resumable
uv run pipeline run courses/... --stage parse --pages 1-20
uv run pipeline worker                                # background job loop (launchd + caffeinate)
uv run pipeline review                                # review UI on localhost
uv run pipeline chapters suggest courses/...          # propose chapter boundaries for course.toml
uv run pipeline check courses/... [--chapter 02]      # LLM correctness check (queues jobs)
uv run pipeline resume                                # after a hard stop
```

`pipeline worker` runs the prep and GPU loops described in [Using the hardware well](#using-the-hardware-well-pipelining).
Done pages are skipped via one indexed query on page status + fingerprints. Approved blocks are
only re-processed when they're stale ([staleness rules](review.md#staleness-rules)). Plus the job queue and stop criteria in [review.md](review.md), that's the entire "orchestration".

## Using the hardware well (pipelining)

Apple Silicon has three engines that work in parallel: **GPU** (the MLX models), **Neural Engine** (Apple Vision)
and **CPU** (PDF extraction, OpenCV, Typst, potrace, SQLite). Measured on a 16 GB
Mac (PaddleOCR-VL, 6 pages, 2026-12-09). Every Apple Silicon Mac has one GPU, so expect the same elsewhere:

| Setup | Result |
|-------|--------|
| One model on the GPU | 34 s |
| **Two model processes on the GPU at the same time** | 66–68 s each, i.e. **zero gain**. One model already saturates the GPU (memory bandwidth). |
| One model on the GPU + Apple Vision in parallel | GPU job unchanged (34 s); Vision 0.25 s/page instead of 0.14. **The overlap is free.** |
| `batch_generate` (several crops in one pass) | Fails for PaddleOCR-VL in mlx-vlm 0.8.4. Qwen3-VL-4B: 1.7x faster only for same-size images, slower for real (mixed-size) crops. Not used. |

So "model A on page 2 while model B is still on page 1" doesn't pay off: both share one GPU and would
just take turns. What pays off:

1. **Pipeline across engines, not across models.** Two worker loops on the SQLite job table:
   - **prep** (CPU + Neural Engine): extract/upright, deskew, ink mask, layout crops, Apple Vision reading
     (reader C), runs up to ~20 pages ahead.
   - **gpu**: readers A and B on prepared blocks, both models loaded the whole time (~1 + ~3 GB), so nothing
     is ever reloaded.
   - Typst compile, search index and potrace run in the prep loop between pages.
   The GPU then never waits for preprocessing. No extra framework: a page's `status` column is the queue.
2. **Cascade instead of always running everything.** A (0.9B) and C (Vision, nearly free) read every
   block first. B (4B, several times slower) only reads blocks where A and C disagree, plus kinds C
   can't read (formulas, figures). If A and C agree on most text blocks, that removes most of B's time,
   which is the biggest single cost. Calibrate it like any other rule: A+C agreement must stay at ≤ ~2% false accepts.
3. ~~**Batching** same-kind crops in one pass (`batch_generate`)~~: dropped after the pilot test
   (Qwen3-VL-4B, mlx-vlm 0.8.4, 8 text crops from the synthetic pages, 16 GB Mac). The same crop 8 times: 15.2 s
   one by one vs 8.7 s batched (1.7x). Real crops differ in size, and there batching was slower:
   16.7 s vs 18.3 s for 8 crops, 6.2 s vs 6.6 s for 4. Padding them to one size made it worse
   (20.4 s, 0.83x), since the padded crops cost more to read. Outputs matched in 7 of 8 cases; the rest
   differed only in spacing. Retest if a later mlx-vlm batches mixed sizes better.
4. **Prefix caching** for B's long fixed prompt (course context + glossary + few-shot examples): mlx-vlm
   has it built in (APC), so the prompt is processed once per course and kind, not per block.

## Throughput estimate (24 GB Apple Silicon Mac)

| Setup | Per page | 3,000 pages (≈ 4 binders, upper bound) |
|-------|----------|-------------|
| 0.9B parser only | ~10–60 s | 8 h – 2 days |
| + second opinion on borderline blocks | ~1–2 min | 2–4 days |
| 8B parser + second opinion | ~3–5 min | 6–10 days |

These are guesses, so measure them in the pilot.
