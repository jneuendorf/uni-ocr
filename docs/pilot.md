# Pilot: how to run it

Goal: pick the models (reader A/B), see what your handwriting does to them, and measure speed and
memory, before building the real pipeline. Plan and decisions: [todo.md](todo.md) Phase 1.

## Layout

```
pyproject.toml            # uv project: mlx-vlm, pillow, rapidfuzz
pilot/
  scans/<page>.png        # your pilot scans (any of png/jpg/tif)
  truth/<page>.md         # ground truth for the same page name (Markdown, see below)
  runs/<model>/<page>.md  # model output   (written by run.py)
  runs/<model>/<page>.json  # seconds, tokens, peak memory, token-probability stats
  run.py                  # run one model over all scans (skips pages already done)
  eval.py                 # score all runs against truth
  synthetic/0000-synthetic.typ  # printed smoke-test page (source of scans/0000-synthetic.png)
```

## Steps

1. **Scan ~30 pages** into `pilot/scans/` (300 dpi, PNG), named so they sort: `0001-analysis-neat.png`,
   `0002-info2-code.png`, … Cover neat and messy handwriting, pencil, dense formulas, a function graph, an
   automaton, a table, and handwritten plus printed code.
   Multi-page PDFs work too. Extract the embedded scans first (lossless, keeps the page number in the name):
   ```bash
   pdfimages -all -p notes.pdf pilot/scans/0100-analysis
   ```
   To settle dpi and color with numbers: scan 3 messy pages at 200/300/400 dpi, in color and in gray. Copy the same
   truth file under each variant's name, and compare `cer_*` in `eval.py -v`.
2. **Run the models** (each downloads once into `~/.cache/huggingface`):
   ```bash
   uv run pilot/run.py paddleocr-vl
   ```
   ```bash
   uv run pilot/run.py glm-ocr
   ```
   ```bash
   uv run pilot/run.py qwen3-vl-4b
   ```
   ```bash
   uv run pilot/run.py qwen3-vl-8b
   ```
   Re-running skips finished pages (`--force` redoes them, `--pages '00*'` selects a subset).
3. **Ground truth**: for ~10 pages, copy the best model's `.md` into `pilot/truth/` and correct it by
   hand. That's much faster than typing from scratch. Format: Markdown, math as `$…$` / `$$…$$`, code in
   fenced blocks, drawings as `[FIGURE: …]` (ignored by the scorer).
4. **Score**:
   ```bash
   uv run pilot/eval.py -v
   ```

## Reading the scores

| Column | Meaning |
|--------|---------|
| `cer_all` | Character error rate over the whole page (edits ÷ truth length). Lower is better; 0 = perfect. |
| `cer_text` | Same, prose only (math, code, Markdown syntax removed). |
| `cer_math` | Same, on the concatenated LaTeX. Spacing commands are ignored, and equivalent spellings (`\ge`/`\geq`, `\epsilon`/`\varepsilon`, …) count as equal. |
| `cer_code` | Same, on fenced code. **100% if the model didn't mark code as code**, which matters because we need to know a block is code. |
| `umlaut_words` | Share of truth words with ä/ö/ü/ß that appear exactly in the output. This is the German-specific check. |
| `mean_token_prob` | Model's own average confidence. The pilot question: does a low value predict a high CER on *your* pages? If yes, it's a usable confidence signal. |
| `seconds`, `peak_memory_gb` | Per page. Multiply by your page count for the runtime estimate. |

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

## Not covered yet (next pilot steps)

- **Specialist models in their real mode**: layout model (`pp_doclayout_v3`, supported by mlx-vlm) →
  per-block crops → `OCR:` / `Formula Recognition:` / `Table Recognition:` prompts. That gives block
  boxes and types, which the pipeline needs, and is a fairer test of PaddleOCR-VL / GLM-OCR.
- **Granite-Docling** outputs DocTags, not Markdown. Run it via the `docling` CLI and drop its
  Markdown into `pilot/runs/granite-docling/`, and `eval.py` picks it up.
- Few-shot and glossary variants for Qwen3-VL ([adaptation.md](adaptation.md)).
- Per-block confidence vs. error analysis (needs block-level truth, after the layout step).

## Disk space

The Mac had ~17 GB free at setup time. Model downloads: PaddleOCR-VL 4-bit and GLM-OCR 4-bit are ~1 GB each,
Qwen3-VL-4B 4-bit ~3 GB, and 8B 4-bit ~6 GB. Running all four needs ~11 GB. Free space first, or delete
models you've ruled out with `hf cache delete` (or remove their folder from `~/.cache/huggingface/hub`).
