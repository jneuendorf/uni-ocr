# Pilot: how to run it

Goal: pick the models (reader A/B), see what your handwriting does to them, and measure speed and
memory, before building the real pipeline. Plan and decisions: [todo.md](todo.md) Phase 1.

Shortcuts: `just` lists the recipes (`doctor`, `format`, `check` = ruff + ty, `typecheck`, `test`,
`run <model>`, `texteller <run>`, `truth-draft`, `truth-compare`, `eval`, `synthetic`, `clean` = runs + cache, `clean-models`). `just doctor` is the "all systems green?" check (hardware, packages,
GPU, Apple Vision, downloaded models, disk, sleep setting); `just run` runs it first and stops on a FAIL.

## Layout

```
pyproject.toml            # uv project: mlx-vlm, huggingface-hub, pillow, pypdfium2, pyobjc-framework-vision, rapidfuzz, scipy
pilot/
  scans/<page>.png        # your pilot scans: png/jpg/tif, or multi-page PDFs
  masters/<page>.png      # optional: 400 dpi color scans for the dpi/color experiment
  cache/                  # upright inputs (scans, PDF pages, master variants), rebuilt when the source changes
  truth/<page>.md         # ground truth for the same page name (Markdown, see below)
  runs/<model>/<page>.md  # model output   (written by run.py)
  runs/<model>/<page>.json  # model revision, seconds, tokens, peak memory, token-probability stats
  run.py                  # run one model over all inputs (skips pages already done)
  eval.py                 # score all runs against truth
  synthetic/build.sh      # rebuilds the synthetic test inputs below from their .typ sources
    0000-synthetic.typ    #   printed page            -> scans/0000-synthetic.png (200 dpi)
    0001-*.typ            #   3-page PDF -> scans/0001-multipage.pdf: p1 one upright scan; p2 two scans,
                          #   both sideways in opposite directions; p3 a landscape sheet with a diagram, sideways
    (0000 again)          #   at 400 dpi             -> masters/0002-master.png
```

Each model in `MODELS` (`pilot/run.py`) is pinned to a Hugging Face commit and lists its weight
license, so a rerun uses the same weights even if the repo changes. To test a newer upload, bump
the revision and rerun with `--force`. Each page's `.json` records the revision it was read with.

## Steps

1. **Scan ~30 pages** into `pilot/scans/` (300 dpi, PNG), named with a `p` so they sort and stay apart from
   the synthetic `000*` test pages: `p01-analysis-neat.png`, `p02-info2-code.png`, … Cover neat and messy
   handwriting, pencil, dense formulas, a function graph, an automaton, a table, handwritten plus printed
   code, and a few printed handouts and exercise sheets with your handwriting on them.
   Scans named `dev*` (e.g. `dev.pdf`) are **dev pages** for tuning thresholds and few-shot examples; all
   others are the holdout that only measures ([ground-truth.md](ground-truth.md#dev-pages-and-holdout)).
   **PDFs** can go into `scans/` as they are, and **sideways pages** are fine. `run.py` turns
   every input upright and caches it in `cache/`. The direction comes from Apple Vision, which reads text in
   any orientation and reports each line's direction. A pure drawing without text is left as it is.
   A PDF page becomes `cache/<pdf>-p001.png`: every embedded image is taken out at its own resolution (no
   resampling), turned upright, and stacked top to bottom in reading order. The page's truth file has the
   same name (`truth/<pdf>-p001.md`). Re-runs reuse the cache unless the source file changed.
   Every Apple Vision call has a 60 s limit: once, a request waited forever on the Neural Engine. On a Vision
   error or time-out `run.py` stops with a message; rerunning resumes (if it repeats, restart the Mac).
   Vision sometimes fails once and works on the next call, so `just doctor` retries its Vision check once
   (shown as a WARN) before failing.
   **dpi/color experiment**: put ~3 messy pages scanned at **400 dpi in color** into `masters/`. `run.py`
   derives `<page>@{400,300,200}-{color,gray}.png` and runs them all. `eval.py` scores every variant
   against the master's single `truth/<page>.md`, so `eval.py -v` shows directly what lower dpi or gray costs.
   (Downsampling by area-averaging is close to, but not exactly, what a scanner does at lower dpi.)
2. **Run the models** (each downloads once into `~/.cache/huggingface`):
   ```bash
   just run paddleocr-vl
   ```
   ```bash
   just run glm-ocr
   ```
   ```bash
   just run qwen3-vl-4b
   ```
   ```bash
   just run apple-vision
   ```
   ```bash
   just run qwen3-vl-8b
   ```
   ```bash
   just run ovisocr3
   ```
   ```bash
   just run granite-docling
   ```
   The sub-1B models also run at 8-bit and at full precision (`paddleocr-vl-8bit`, `paddleocr-vl-bf16`, …
   for `glm-ocr` and `ovisocr3` too): small models lose more to 4-bit than large ones, and they're compared
   with Granite at bf16. Qwen3-VL-8B also runs at 8-bit (`qwen3-vl-8b-8bit`, ~12 GB peak); its bf16 weights
   (17.5 GB) don't fit 24 GB. Precisions of one model count as one family.
   **Model quirks** live in `pilot/quirks.py`, each fix tied to a fingerprint (Hugging Face repo, plus
   `@<bits>bit` for a locally converted model) by a glob: Qwen3-VL's outer ```` ```markdown ```` fence
   around the whole page is removed, OvisOCR3's figure tags and HTML tables are converted, TexTeller's
   `\mbox` becomes `\text`. A new reader gets its own entry there instead of special cases in the
   pipeline or the scorer. After adding a fix, bring stored outputs up to date with
   `uv run python -m pilot.quirks --apply`.
   MLX builds, each pinned to a revision: PaddleOCR-VL's, GLM-OCR's and Qwen3-VL's developers publish
   none, so these come from `mlx-community` (the MLX project's community org, same conversion as
   `mlx_vlm.convert`); Granite-Docling's is IBM's own (`ibm-granite/granite-docling-v2-500m-mlx`, bf16);
   OvisOCR3 is converted from its original. In the quantized ones the vision encoder stays bf16, only
   the language model is quantized.
   OvisOCR3 has no MLX build from a known source, so its first run converts the pinned original weights
   to 4-bit MLX into `pilot/models/` (a few minutes, once). Its own task prompts are used: Markdown for
   whole pages, plain OCR and formula recognition per block in layout mode. Its figure references
   (`<img src="images/bbox_…">`) become `[FIGURE]`.
   Granite-Docling v2 reads whole pages only (it finds the layout itself, so no `--layout`) and writes
   DocLang, kept as `runs/granite-docling/<page>.doclang`. IBM's `docling-core` converts it to Markdown;
   it's in its own dependency group, which `just run` adds for this model only. Its density router picks
   more vision tokens for dense pages. Broken DocLang (1 of 16 pilot pages) is stripped of its tags
   instead, and the page's `.json` gets `"doclang_invalid": true`.
   Re-running skips finished pages (`--force` redoes them, `--pages '00*'` selects a subset).
   `--pages` is a glob over page names (`p-test-p001`; a PDF page gets `-p001` etc.), as in `eval`,
   `truth-draft` and `truth-compare`; in `run` it may also name the scan file (`p-test.pdf`).
   **Blank pages** are not read: readers invent text on them (Qwen3-VL-8B wrote a whole chapter on an
   empty grid page, at 0.994 mean token probability). A page counts as blank at most 300 dark pixels,
   measured at 1000 px width without the margins, grid lines and show-through (`ink_pixels` in
   `pipeline/pages.py`). It gets an empty `.md` and `"blank": true` in its `.json`. In the pilot the
   blank page had 83, the sparsest real one (a sketch with a caption) 2000. A single short line has about
   1400; a page with only a few characters can fall below the limit, so `--read-blank` reads them anyway
   (also pages an earlier run skipped as blank).
   **Layout mode** (`--layout`, for the specialists' real mode): PP-DocLayoutV3 finds the blocks first, then
   each block is read with the task prompt for its kind (`OCR:`, `Formula Recognition:`, `Table Recognition:`,
   `Chart Recognition:`; figures become `[FIGURE]`), and the blocks are joined in reading order. Output goes
   to `runs/<model>+layout/`, so `eval.py` shows both modes side by side. To check the detection, look at
   `cache/<page>.layout.png` (numbered boxes with label and score) and the crops in `cache/<page>/`.
   Tables come back in OTSL (`<fcel>…<nl>`, PaddleOCR-VL) or HTML (GLM-OCR, OvisOCR3 also on whole
   pages) and are converted to Markdown tables; merged cells stay empty. Page numbers (`number`) are left
   out, like in the truth. Boxes mostly inside a bigger box are dropped (inline formulas inside their
   paragraph), except inside an `image`: figures aren't read, so text the detector boxed there would be lost.
   On handwriting the labels are unreliable: on a dense formula sheet most lines came back as `formula`
   and were read with the formula prompt, prose included. There, layout-mode scores measure the detector
   as much as the reader; check `cache/<page>.layout.png` before blaming the model.
   **Detection score** (`--layout-conf`, default 0.3): handwritten blocks score lower than printed ones, and
   the detector's own default of 0.5 dropped most of them. Another value writes to
   `runs/<model>+layout@<conf>/` (layout cache and crops in `cache/<page>@<conf>…`), so thresholds can be
   compared side by side.
   **Loops**: a model sometimes repeats one line until it's stopped. Each block is capped at
   `--block-max-tokens` (default 1000; normal blocks needed at most ~400), and a block that hits the cap is
   flagged `hit_max_tokens` in the page's `.json`, along with its `generated_tokens`.
   ```bash
   just run paddleocr-vl --layout
   ```
   **Formula second opinion**: TexTeller re-reads the formula blocks of a layout run and writes
   `runs/<run>+texteller/` (other blocks unchanged, the layout model's reading kept as `base_text`), so
   `eval.py` compares `cer_math` directly. A re-read block's `hit_max_tokens` is TexTeller's own (the
   layout model's kept as `base_hit_max_tokens`), so a loop it replaced no longer counts in `loops`.
   Its `seconds` are what a pipeline with both readers would spend: the layout run without its formula
   blocks plus TexTeller (`base_seconds`, `texteller_seconds` kept); `self_conf` is the token-weighted
   mean over all blocks, and `peak_memory_gb` the larger of the two. It needs PyTorch (~0.6 GB),
   installed only for this command, and downloads the model (1.2 GB):
   ```bash
   just texteller paddleocr-vl+layout
   ```
3. **Ground truth**: for ~10 pages, `just truth-compare` shows each page image next to all outputs
   and lets you choose a draft per page, `just truth-draft` copies the choices into `pilot/truth/`, and
   you correct the drafts by hand. Steps and conventions (formulas, code, figures, unreadable spots):
   [ground-truth.md](ground-truth.md).
4. **Score** your pages only (`--pages 'p*'`; without it, the synthetic pages are averaged in too):
   ```bash
   just eval -v --pages 'p*'
   ```
   `--set holdout` (or `dev`) limits it to one page set ([ground-truth.md](ground-truth.md#dev-pages-and-holdout)).
5. **Calibrate** the accept thresholds of a layout run, per block kind, optionally with a second reader
   whose agreement on the same crop counts too:
   ```bash
   just calibrate paddleocr-vl+layout --with glm-ocr+layout
   ```
   Each block claims the span of its page's truth it reads best (no two blocks the same text) and counts
   as wrong if any character differs or if it left truth text next to it unread (`--tolerance` allows a
   share); the CSV's `why` column says which. The table shows per kind the thresholds T1 (token
   probability, `--signal p05|mean|min`) and T2 (agreement), and the accepted blocks, false accepts,
   their 95% upper bound and the review rate, measured on the holdout or cross-validated over pages
   while dev pages are too few. "review all": the data can't vouch for ≤ 2% (`--target`) yet. All blocks
   with their scores go to `pilot/cache/blocks-<run>.csv`. Why it works this way:
   [adaptation.md](adaptation.md#1-calibration-always).

## Reading the scores

| Column | Meaning |
|--------|---------|
| `cer_all` | Character error rate over the whole page (edits ÷ truth length; whitespace runs, table separator rows and horizontal rules normalized). Guess markers `[?…]` in the truth are removed, their content counts. Lower is better; 0 = perfect. Capped at 100% per page. In parentheses: the 95% bootstrap interval over pages; models whose intervals overlap a lot aren't told apart by this pilot. |
| `cer_blocks` | CER with the page's blocks (separated by blank lines) matched in **any order**, and the forgiving rules of `cer_text`/`cer_math`/`cer_code`. Swapped blocks cost nothing, wrong characters count fully. A reader that writes two blocks as one, or one as two, isn't charged twice. Never worse than the same comparison in reading order. The fair column for pages without a natural order, like cheat sheets. |
| `order` | Reading order on its own: the share of matched block pairs that are in the truth's relative order (100% = same order, 0% = reversed). Blocks that hardly match don't count; `—` below two blocks. |
| `cer_all_others` | `cer_all` on only the pages whose truth was drafted from another model family (sizes of one model, e.g. Qwen3-VL 4B and 8B, are one family; `pilot/truth/SOURCES.txt`), page count in parentheses. A draft keeps some of its reader's choices, so that reader scores too well on its own drafts; if it also wins here, the lead is real. |
| `cer_text` | Same, prose only (math, code, Markdown syntax removed). |
| `cer_math` | Same, on the concatenated LaTeX. Spacing commands are ignored, and equivalent spellings (`\ge`/`\geq`, `\epsilon`/`\varepsilon`, …) count as equal. |
| `cer_code` | Same, on fenced code. **100% if the model didn't mark code as code**, which matters because we need to know a block is code. |
| `words` | Share of the truth's prose words found exactly in the output, ignoring order and formatting. The fair column for readers without Markdown/LaTeX (Apple Vision): their plain-text formulas inflate `cer_text`, and their `cer_math`/`cer_code` are meaningless. |
| `umlaut_words` | Share of truth words with ä/ö/ü/ß that appear exactly in the output. This is the German-specific check. |
| `self_conf` | Model's own average confidence (VLMs: token probability; Apple Vision: line confidence). The pilot question: does a low value predict a high CER on *your* pages? If yes, it's a usable confidence signal. |
| `seconds`, `peak_memory_gb` | Per page. Multiply by your page count for the runtime estimate. |
| `loops` | Share of pages that hit the token cap, nearly always a repetition loop (the model's confidence stays high in one, so `self_conf` misses it). These pages are scored with each loop cut to one copy, as the pipeline would do; the rest of the page still counts. |

The CER columns average pages weighted by their truth length (a 30-character cover page counts 1/150 as
much as a 4500-character formula sheet); the other columns average pages equally. A page without math
(or code, or prose) in its truth still counts in that column if the reader wrote some anyway (prose as
LaTeX, a made-up code fence): at 100%, weighted by the invented part's length, capped at the page's
truth length.

Ground-truth files are page-level, so these scores compare **whole-page** transcription. Reading order
and formatting differences (e.g. "für alle" inside vs. outside a formula) show up as errors too. That
is fine for ranking models, but don't read 5% as "5% of characters are wrong".

## Smoke test result (synthetic printed page, 2026-12-09)

PaddleOCR-VL 1.8 (4-bit), whole page with prompt `OCR:`:

| cer_all | cer_text | cer_math | cer_code | umlaut_words | seconds | peak memory | mean token prob |
|---|---|---|---|---|---|---|---|
| 17.6% | 28.8% | 18.1% | 100% | 83.3% | 7.9 | 1.4 GB | 0.971 |

It confirms the harness works end to end. It says little about real quality: the page is printed, and
the specialist models are meant to run on per-block crops after a layout model, not on whole pages. Still visible:
- `Weierstraß` → `Weierstrahß`: exactly the kind of German-name error the glossary is for.
- Code not fenced, so the block type was lost.
- Display formulas emitted as inline `\(…\)`, and `für alle` moved out of the formula.

**PDF and variants** (same model):
- `0001-multipage`: all three pages, and all four images on them, come out upright and complete.
  - p1 scores the same as the PNG above.
  - p2 has 0.9% cer_text, but the model wrote `Ü` as `\ddot{U}` in one place: a real model error.
  - p3 has 1.6% cer_text. Its 52% cer_all is the missing diagram: the specialist model ignores drawings,
    and the truth file has a `[FIGURE: …]` description there.
- `0002-master` variants: 400, 300 and 200 dpi, color or gray, all score within 2 points of each other
  on this clean printed page. Expected, since print is easy. Only real pencil and handwriting will show
  a difference.

**Apple Vision** (all 10 inputs, plain text):
- `words` 100% (PaddleOCR-VL: 96%), `umlaut_words` 100%, 0.1–0.2 s per page: on print it reads prose perfectly.
- It dropped one short line (`0.` at the end of page 2), wrote `ξ` as `§`, and `q_0` as `go`. Math is out of scope for it.
- `self_conf` was 1.0 on every line, so its confidence says nothing on print. On the 16 handwritten
  holdout pages it varies, but in three steps only (0.3, 0.5, 1.0; page means 0.61–1.0). Pages with a
  low mean read badly, but so do some at 1.0 (math it can't read), so a low value is a weak warning at
  best. Its **agreement** with the other readers stays the signal.

**Layout mode** (PaddleOCR-VL `--layout`, all 10 inputs, 2026-12-10):

| mode | cer_text | cer_math | words | umlaut_words | s/page |
|---|---|---|---|---|---|
| whole page | 23.1% | 18.4% | 96.4% | 81.7% | 5.7 |
| `--layout` | 19.9% | 18.2% | 98.5% | 93.3% | 5.1 |

- Detection was right on every page: heading, paragraphs, displayed formulas, the DFA as `image`.
  Inline formulas came as extra boxes inside their paragraphs; they are dropped (≥ 80% inside a bigger box),
  so nothing is read twice.
- Better prose and umlauts at the same speed. Formulas unchanged: errors are notation (`{\frac…}`, `\displaystyle`)
  plus spacing inside `\text{}` ("fürralle").
- Code lost its fence and indentation (see below).

## Not covered yet (next pilot steps)

- **Code blocks in layout mode**: the detector labeled the printed code as two separate `text` lines,
  not `algorithm`, so the output loses the fence and the indentation. Merging adjacent short lines with
  monospace/indent cues into one code block is a candidate fix; real pages will show how often it matters.
- Few-shot and glossary variants for Qwen3-VL ([adaptation.md](adaptation.md)).
- Thresholds that let blocks skip review: need the dev pages ([ground-truth.md](ground-truth.md#dev-pages-and-holdout)).

## Disk space

Model downloads (4-bit): PaddleOCR-VL 0.7 GB, GLM-OCR 1.3 GB, Qwen3-VL-4B 3.1 GB, Qwen3-VL-8B 5.8 GB, layout
model 0.1 GB, OvisOCR3 1.7 GB (original) plus 0.6 GB converted in `pilot/models/`, Granite-Docling v2 1.1 GB
(bf16); 8-bit: PaddleOCR-VL 1.1 GB, GLM-OCR 1.6 GB, Qwen3-VL-8B 9.9 GB, OvisOCR3 another ~1 GB converted; bf16:
PaddleOCR-VL 1.8 GB, GLM-OCR 2.2 GB, OvisOCR3 another ~1.7 GB converted; about 33 GB for all of them. Each is downloaded by its first `just run`. That run checks first
whether the disk can hold the download plus 2 GB, and stops before downloading if not. `just clean-models`
deletes downloaded models you've ruled out; delete converted ones in `pilot/models/` by hand.

Downloads go to the Hugging Face cache, `~/.cache/huggingface/hub` by default. To keep the models on
another disk, put the location into a `.env` file in the repository root (git-ignored; `just` reads it,
plain `uv run` doesn't):

```bash
HF_HUB_CACHE=/path/to/huggingface/hub
```

Copy or move the existing `hub` folder there to keep the downloaded models. Before each run, `just doctor`
checks the cache: a drive under `/Volumes` that isn't connected stops the run (no folder is created on the
internal disk instead), and a missing folder is created only after you confirm. The disk check then looks
at that disk for the downloads. Converted models (OvisOCR3) stay in `pilot/models/`.
