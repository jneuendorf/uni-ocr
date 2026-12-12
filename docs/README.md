# uni-ocr: digitizing college notes into Typst

Turn handwritten and printed math/CS course material (text, formulas, figures, code) into
small, searchable, organized **Typst** documents, one course at a time, running locally on a
Mac. Anything the OCR isn't confident about goes in as an image **and** into a review queue.

| Doc | What's in it |
|-----|--------------|
| [tools.md](tools.md) | Research: which free/open-source tools and models exist, and which fit |
| [pipeline.md](pipeline.md) | Proposed pipeline: capture format, stages, file layout, confidence handling, figures |
| [review.md](review.md) | Completeness check, block states & staleness, minimal review UI, headless worker, stop criteria, phone notifications |
| [adaptation.md](adaptation.md) | Model roles (A/B/C), glossary learned from corrections, few-shot with your crops (incl. cost), LoRA flywheel |
| [pilot.md](pilot.md) | How to run the pilot benchmark (`pilot/run.py`, `pilot/eval.py`) and read its scores |
| [ground-truth.md](ground-truth.md) | How to write the pilot's ground truth: steps and transcription conventions |
| [todo.md](todo.md) | Open decisions and the step-by-step plan |

## TL;DR recommendation

1. **Capture**: sheet-fed duplex scanner, 300 dpi (400 for small or pencil handwriting), lossless
   PNG/TIFF masters, one folder per course. The raw scans are the archive and go on cold storage; the
   storage savings come from the derived output, which is about 100× smaller.
2. **Don't build an OCR engine.** Use a small document-parsing VLM that outputs *layout blocks
   with bounding boxes + content* (text / formula-as-LaTeX / table / figure / code), run locally via
   **MLX** (`mlx-vlm`). Shortlist: **PaddleOCR-VL** (1.8 in the pilot) and **GLM-OCR** (≈0.9B, top of OmniDocBench,
   both run under MLX), with **Qwen3-VL-8B (4-bit)** as the bigger fallback for messy handwriting.
   The pipeline needs at least 16 GB of memory (24 GB recommended); models up to ~8B at 4-bit run
   comfortably, both readers loaded at once. Since the notes are
   **mostly German**, favor the explicitly multilingual ones (PaddleOCR-VL, Qwen3-VL). GLM-OCR is
   Chinese/English-first, so the pilot has to prove it on German handwriting.
3. **Glue we write ourselves (small Python, `uv`)**: per page, run the parser, then score each
   block (token log-probs, a second model agreeing, does the formula/code actually parse/compile?).
   If a block passes, keep its Markdown. If not, crop it, embed it as `#image`, and mark it `needs_review`.
   Review is **asynchronous**: the PDF is always complete (best available version per block), approvals
   are locked and improve it, and only systemic problems stop the worker ([review.md](review.md)).
   Every correction becomes training data for few-shot prompting and later a local LoRA ([adaptation.md](adaptation.md)).
4. **Markdown first, Typst last**: blocks are read, reviewed and stored as Markdown with LaTeX math,
   the readers' own format, so review needs no Typst and corrections are training data as they are.
   One deterministic step emits Typst from it: math via `tex2typst` (or `tylax`, or pandoc's Typst
   writer), `mitex` if conversion fails, so nothing is lost. A better converter rebuilds everything
   without touching an approval. What Markdown can't express goes in as a ```` ```typst ```` block.
5. **Figures**: default is a cropped, binarized image (or a potrace SVG, a few KB). Optional stage:
   classify the figure, have the VLM write a small spec of it (states and transitions, functions and
   ranges), and turn that into Typst with a template (`lilaq`/`cetz-plot` for function graphs,
   `finite`/`fletcher` for automata and graphs). Checked by reading the rendered figure back into a
   spec and comparing, plus a VLM listing differences; a human approves it side by side.
6. **Chapter files + LLM check**: each course's Typst is split into one file per chapter (boundaries
   in `course.toml`, suggested from detected headings), with block-ID comments. That way you can hand a chapter
   to Claude (manually, or automated via headless `claude -p` on your subscription) to check
   mathematical/semantic correctness. Findings come back as review items, never auto-applied.
7. **Search**: the compiled PDFs are text-searchable, plus a SQLite FTS5 index over all `.typ`
   sources (course → page → block, with a link back to the scan). Typst HTML export works but is
   still experimental (0.15), so it's a nice extra, not something to rely on.
8. **Pilot first**: scan ~30 representative pages, hand-transcribe ~10 of them, and benchmark 3–4
   models before committing. The handwriting quality of the candidates is **not** well covered by
   public benchmarks (they're all measured on printed documents).

Rough throughput: 0.9B models do ~10–60 s/page on a recent Apple Silicon Mac, and an 8B model with a second-opinion pass takes
minutes per page. Your ≤ 3,000 pages (4 binders) therefore take from under a day to ~10 days, which fits the "weeks are fine" budget.
