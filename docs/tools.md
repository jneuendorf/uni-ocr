# Tool research (as of Dec 2026)

Hardware: an **Apple Silicon Mac, at least 16 GB unified memory (24 GB recommended)**. Everything must run with 16 GB:
- Use **MLX** (`mlx-vlm`) or llama.cpp/Ollama. vLLM/CUDA-only tooling (e.g. the
  official olmOCR runner) does not apply directly.
- Models up to ~8B at 4-bit fit. DeepSeek-OCR bf16 (~39 GB peak reported) does **not** fit.

Already installed locally: `typst 0.15.1`, `tesseract 5.5.5`, `uv`, `python3`, Homebrew.
Not installed: `pandoc`, `ollama`.

Benchmark numbers below come from vendor reports and secondary blogs. Treat them as relative
hints, not truth. **None of the public leaderboards measure handwritten math notes**, so
our own pilot benchmark (see [todo.md](todo.md)) is what decides.

## German

The notes are mostly German, and most OCR leaderboards are English/Chinese. Consequences:
- **PaddleOCR-VL** (109 languages) and **Qwen3-VL** are explicitly multilingual, so they're the safer bets.
- **GLM-OCR**, MinerU, and dots are Chinese/English-first. German *print* is usually fine, but German
  *handwriting* is a real risk, so the pilot must measure it, especially umlauts (ä ö ü), ß, and
  „German quotes“.
- **Apple Vision** supports German (`recognitionLanguages = ["de-DE", "en-US"]`), so it's a good
  second opinion for text blocks.
- Tesseract needs `deu` traineddata (`brew install tesseract-lang`) for OCRmyPDF (`-l deu+eng`).
- Extra confidence signal for text blocks: share of words found in a German+English dictionary
  (hunspell `de_DE`/`en_US`, or a word list built from the accepted blocks). Math and code
  blocks are excluded.
- VLM prompts should say "German lecture notes, keep original spelling, do not translate".
  General VLMs sometimes silently translate or "correct" text.

---

## 1. Capture & pre-processing

| Tool | Use | Notes |
|------|-----|-------|
| Any sheet-fed duplex scanner (e.g. ScanSnap, Brother ADS) | Bulk capture | By far the fastest option for loose sheets. For bound notebooks use a flatbed or phone. |
| macOS Image Capture / NAPS2 | Scanner front-end | Free. NAPS2 can save TIFF/PNG per page. |
| Phone document scan (iOS Notes / Files) | Bound notebooks | Gives dewarped, perspective-corrected pages, but the result is a lossy JPEG/PDF. OK for handwriting. |
| ScanTailor Advanced | Deskew, crop, split double pages, dewarp | GUI with batch mode. Great for book scans. |
| `unpaper`, OpenCV | Scripted deskew / border cleanup | If we want everything to be headless. |
| **OCRmyPDF** (+ Tesseract, JBIG2) | **Printed** handouts/scripts → searchable, tiny PDF/A | For purely printed material this alone may be "good enough". |

## 2. OCR / document-parsing models (the core)

### Shortlist: small document-parsing VLMs (layout + text + formulas + tables)

| Model | Size | License | Why it's interesting | Mac path |
|-------|------|---------|----------------------|----------|
| **PaddleOCR-VL 1.8** | ~0.9B | Apache-2.0 | Primary candidate. Vendor-reported ~97.4 on OmniDocBench v1.6 (1.6 had ~96.3), not yet independently confirmed. Layout stage (PP-DocLayout) detects text/table/formula/chart **with boxes** and reading order. | `mlx-community/PaddleOCR-VL-1.8-4bit` via mlx-vlm (pilot) |
| **GLM-OCR** (Z.ai) | 0.9B | MIT (weights), Apache-2.0 (code) | ~95.2 OmniDocBench. Claims handwriting and photographed notes. Uses PP-DocLayout-V3 then parallel region recognition. In one prescription-handwriting test it was ~10× better than Tesseract. | mlx-vlm; `mlx4ocr` (pre-alpha) wraps it |
| **MinerU 2.5 / 2.5-Pro** | 1.2B | Apache-2.0 (weights), own license for the MinerU code (not plain OSI) | ~95.8 OmniDocBench, strong on formulas and tables. Not in the pilot: unclear code license and no official Apple-Silicon path. | Only community MLX ports. |
| **Docling + Granite-Docling** (IBM) | 258M / v2 500M / 2B | Apache-2.0 / MIT | Full framework: DoclingDocument JSON with **provenance boxes per element**, exports Markdown/HTML. We keep our own block format and don't build on Docling. Granite-Docling v2 500M (Apache-2.0, German listed, claims handwriting) is in the pilot as the smallest reader, the one for 16 GB machines. It writes **DocLang** (successor of DocTags), converted to Markdown with `docling-core`. | Official MLX build `ibm-granite/granite-docling-v2-500m-mlx` via mlx-vlm (pilot) |
| **dots.ocr / dots.mocr** | ~3B | MIT-ish | ~84 olmOCR-Bench, single-model layout+content. | mlx-vlm lists DOTS OCR |
| **olmOCR 2** (AllenAI) | 7B | Apache-2.0 | ~82 olmOCR-Bench, clean Markdown. Official runner needs a GPU, but it's Qwen-VL-based so MLX 4-bit conversion is possible. | community MLX |
| **Chandra OCR 2** (Datalab) | ~9B | modified OpenRAIL (revenue cap, fine for personal use) | ~86 olmOCR-Bench, has a "handwritten notes" category, strong tables. | Tight at 16 GB, 4-bit only |
| **OvisOCR3** (late 2026) | 0.8B | Apache-2.0 | High reported OmniDocBench scores. Qwen3.5 architecture, so mlx-vlm runs it. The pilot converts the original weights itself (first `just run ovisocr3`) rather than use a build from an unknown uploader. | mlx-vlm, own 4-bit conversion |
| Newer (late 2026): TeleOCR, OvisOCR2 | ~1–2B | Apache-2.0 | Even higher reported OmniDocBench scores. Superseded by OvisOCR3 for the pilot. | mlx (community) |

### General VLMs (fallback / second opinion / figure-to-code)

| Model | Notes |
|-------|-------|
| **Qwen3-VL-8B** (4-bit MLX) | Best general reader for messy handwriting at this size. Can also follow custom prompts like "transcribe this code block" or "write this graph as lilaq code". Not tuned to a single OCR prompt. |
| Qwen3-VL-4B / 2B | Faster, use as a cheaper second opinion. |

### Specialized formula recognizers (second opinion for math)

| Tool | Notes |
|------|-------|
| **TexTeller** (Apache-2.0) | Image → LaTeX, trained on 80M formulas incl. handwritten, reported SOTA on handwritten and printed formulas. ~300M (ViT encoder + TrOCR decoder). Reader C for formulas. The pilot runs it with PyTorch on the GPU (`just texteller`, own dependency group): onnxruntime has no wheels for Python 3.15 yet and mlx-vlm lacks its architecture. If it wins, porting it to MLX (ViT + TrOCR decoder) drops the PyTorch dependency. |
| UniMERNet (Apache-2.0) | Strong printed formula recognizer, heavier. Its CDM metric compares rendered formulas instead of strings. **Fallback for TexTeller**: if TexTeller is weak on our formulas (pilot `cer_math`) or its project goes stale, UniMERNet takes over reader C for formulas. |
| pix2tex (LaTeX-OCR) | Classic, printed only. Superseded. |

### Classic OCR (cheap baseline, line boxes + confidences)

| Tool | Notes |
|------|-------|
| **Apple Vision** (`VNRecognizeTextRequest`) | Free, on-device, ~0.15 s/page, decent **handwriting** in English/German etc. Returns each line's text, corners (→ text direction, so it also detects sideways pages) and a confidence. In accurate mode that confidence was 1.0 on print and only 0.3, 0.5 or 1.0 on handwriting in the pilot, too coarse to be a signal. Can't do math. Used for orientation, as reader C, for the coverage check and for search text of image fallbacks (see [pipeline.md](pipeline.md)). Python access via `pyobjc-framework-vision`, which is in the pilot. |
| Tesseract 5 | Printed text only. Hopeless on handwriting. |
| PP-OCRv5 (PaddleOCR) | Tiny (5M), surprisingly good on handwriting in one benchmark. |
| Surya (Datalab) | Layout + line OCR + reading order. Also powers **Marker** (PDF → Markdown/JSON, optional LLM pass). |

### Layout detection only (if we split regions ourselves)

PP-DocLayout(-V3) (ships inside PaddleOCR-VL / GLM-OCR), DocLayout-YOLO, Surya layout.
Prefer whatever the chosen parser already uses rather than adding a separate one.

## 3. Conversion to Typst

| Tool | Use |
|------|-----|
| **tex2typst** (JS, Python wrapper on PyPI; Rust port `tex2typst-rs`) | LaTeX **math** → Typst math. The formula strings from the OCR go through this. |
| **tylax** (Rust, `pip install tylax`) | Bidirectional LaTeX ↔ Typst for **full documents** (math, tables, some TikZ). Alternative to the above. |
| **mitex** (Typst package) | Renders LaTeX math **inside** Typst (`#mi[...]`, `#mitex(...)`). Use it as the fallback when conversion fails, since the LaTeX string can be stored as-is and stays editable. |
| **pandoc** (has a Typst writer) | Markdown/HTML → Typst for whole pages, if we go the "parser emits Markdown" route. `brew install pandoc`. |

## 4. Typst packages for native figures

| Package | For |
|---------|-----|
| **lilaq** | Function graphs / data plots (matplotlib-like API). |
| **cetz** + **cetz-plot** | General drawing (TikZ-like) + plots (pgfplots-like). |
| **finite** | Finite automata from a transition table: `#automaton((q0: (q1: 0, q0: "0,1"), q1: ...))` with linear/circular/grid layouts. Perfect for state machines. |
| **fletcher** | Node/arrow diagrams: graphs, commutative diagrams, flowcharts, automata with manual layout. |
| flautomat | Automata via fletcher, imports FLACI JSON (useful if your uni used FLACI). |
| codly / built-in `raw` | Code listings with highlighting. |
| table (built-in) | Tables. |

Rebuilding figures is the speculative part: a VLM can read a clean automaton or function sketch into
its structure reasonably well, but freehand diagrams with dense labels will often be wrong. So the VLM
writes a small spec that a template turns into `finite`/`lilaq` code, and the result is checked by
reading the render back (see [pipeline.md](pipeline.md#figures)).

## 5. Figure images (when not regenerated)

| Tool | Use |
|------|-----|
| **potrace** (`brew install potrace`) | Bitmap → SVG. A binarized pen sketch becomes a few-KB vector that stays crisp at any zoom. |
| ImageMagick / Pillow | Crop, binarize (Otsu/Sauvola), convert to grayscale PNG/WebP/AVIF. |

## 6. Search

| Option | Notes |
|--------|-------|
| PDFs from Typst | Text layer already searchable in any PDF viewer, Spotlight, and Finder. Zero work. |
| **SQLite FTS5** (Python stdlib `sqlite3`) | One index over all blocks: `course, page, block_id, kind, text`. Grep-like search across all courses. No extra dependency. |
| ripgrep over `.typ` | Works today, no setup. |
| Pagefind | Static search over Typst HTML export, if/when we publish HTML. |

## 7. Orchestration

Nothing heavy is needed. Plain Python + `uv`, file-based state (one output folder per page,
skip if already done), run under `caffeinate -i` for multi-day runs. No Airflow/Prefect/Celery.
An alternative is a `Makefile`/`justfile` per course, which gets incremental builds for free.

---

## Sources

- [Roboflow – Best open-source OCR models 2026](https://blog.roboflow.com/best-open-source-ocr-models/)
- [LlamaIndex – Best OCR models 2026 (tables/charts)](https://www.llamaindex.ai/blog/best-ocr-models)
- [LlamaIndex – Best VLMs for document parsing](https://www.llamaindex.ai/insights/best-vision-language-models)
- [Spheron – PaddleOCR-VL, DeepSeek-OCR, dots.ocr, GOT-OCR compared](https://www.spheron.network/blog/best-open-source-ocr-vlm-self-host-gpu-cloud-2026/)
- [Docsumo – Best OCR models 2026](https://www.docsumo.com/blog/best-ocr-models)
- [Hugging Face – Supercharge your OCR pipelines with open models](https://huggingface.co/blog/ocr-open-models)
- [OvisOCR2 technical report](https://arxiv.org/pdf/2607.13639) · [OvisOCR2 MLX 4-bit](https://huggingface.co/st0722/OvisOCR2-MLX-4bit)
- [WildHandBench (handwriting benchmark for MLLMs)](https://arxiv.org/pdf/2608.22959)
- [Handwritten prescriptions OCR benchmark (PP-OCRv5, GLM-OCR vs Tesseract)](https://dev.to/kaniel_outis/how-well-can-ocr-read-doctor-handwriting-in-2026-54hn)
- [GLM-OCR write-up](https://rits.shanghai.nyu.edu/ai/glm-ocr-z-ais-0-9b-model-takes-the-top-spot-on-document-understanding-benchmarks/)
- [PaddleOCR-VL paper](https://arxiv.org/pdf/2510.14528v4) · [mlx-community/PaddleOCR-VL-1.6-4bit](https://huggingface.co/mlx-community/PaddleOCR-VL-1.6-4bit)
- [mlx4ocr](https://pypi.org/project/mlx4ocr/) · [mlx-vlm](https://pypi.org/project/mlx-vlm/0.4.3/)
- [Best local OCR for PC and server 2026](https://pasqualepillitteri.it/en/news/25568/best-local-ocr-pc-server-2026)
- [Docling VLM pipeline (Granite-Docling)](https://docling-project.github.io/docling/examples/minimal_vlm_pipeline) · [Docling vision models](https://docling-project.github.io/docling/usage/vision_models) · [IBM Granite-Docling announcement](https://ibm.com/new/announcements/granite-docling-end-to-end-document-conversion)
- [Granite Docling v2 on a Mac](https://pasqualepillitteri.it/en/news/38290/granite-docling-v2-convert-pdfs-scans-locally-mac)
- [TexTeller paper](https://arxiv.org/abs/2508.09220v1) · [UniMERNet/HMER discussion](https://arxiv.org/html/2602.17189)
- [tex2typst](https://github.com/qwinsi/tex2typst) · [tex2typst on PyPI](https://pypi.org/project/tex2typst/) · [tylax](https://pypi.org/project/tylax/) · [mitex](https://typst.app/universe/package/mitex)
- [lilaq](https://typst.app/universe/package/lilaq) · [cetz-plot](https://typst.app/universe/package/cetz-plot) · [fletcher](https://typst.app/universe/package/fletcher) · [finite](https://typst.app/universe/package/finite) · [flautomat](https://typst.app/universe/package/flautomat)
- [Typst HTML export reference](https://typst.app/docs/reference/html/) · [Typst 0.15 release notes summary](https://alternativeto.net/news/2026/6/typst-0-15-adds-variable-font-support-mathml-equation-export-and-bundle-export-target/) · [LWN on Typst 0.15](https://lwn.net/Articles/1092993/)
