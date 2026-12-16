# Decisions & TODO

## Open decisions (yours)

- [x] **Scanner**: a **sheet-fed duplex scanner** (the notes are in ring binders, so pages come out anyway;
      punch holes are fine). Phone only for anything bound.
- [x] **How many pages**: at most **4 DIN A4 ring binders**, less after sorting out → roughly 1,000–3,000
      pages. Small enough for the 8B model + second opinion everywhere (~3–5 min/page → about 2–10 days).
- [x] **Language**: mostly **German** (with English CS terms/code). Pilot must include German-heavy
      pages, and check umlauts/ß explicitly in the eval (see [tools.md](tools.md#german)).
- [x] **Printed handouts**: searchable PDF only (OCRmyPDF), no Typst. You give each document a category
      (`notes` / `pdf`) before a course starts; a triage check flags mismatches
      ([review.md](review.md#documents-category-first-then-progress)).
- [x] **Where raw masters live**: **configurable per course** (each semester/course lives in its own place):
      `masters = "/Volumes/…"` in `course.toml`. `just doctor` checks the path is reachable before a run.
- [x] **HTML output**: PDF now, HTML later from the same `.typ` files once Typst's export is stable.
- [x] **Review policy**: `needs_review` blocks + ~5% random spot checks of auto-accepted ones; the
      spot-check error rate decides how much auto-accept to trust ([review.md](review.md)).

## Phase 1: pilot (decides the tech stack)

- [ ] Scan ~30 representative pages: neat and messy handwriting, pencil, printed script, dense
      formulas, function graph, automaton, tree/graph, table, code (handwritten and printed), plus a few
      printed handouts and exercise sheets with your handwriting on them (for the triage signals).
- [x] `uv` project with `mlx-vlm`, pilot harness (`pilot/run.py`, `pilot/eval.py`), smoke-tested
      on a synthetic page. How to use it: [pilot.md](pilot.md).
- [ ] Draft the pilot pages from the readers (`just truth-compare`, `just truth-draft`), then **correct**
      the drafts into ground truth against the scan ([ground-truth.md](ground-truth.md)). Freeze ~10
      pages as holdout.
      Done for 16 holdout pages (`p-test`).
- [ ] Scan ~20–30 **dev pages** (`pilot/scans/dev*.pdf`) from the same courses, with as much code, tables
      and drawings as possible, and write their truth (one careful pass). They tune the thresholds and
      supply few-shot examples, so the holdout only measures ([ground-truth.md](ground-truth.md#dev-pages-and-holdout)).
- [ ] Run the candidates on the pilot set (`just run <model>`): PaddleOCR-VL 1.8, GLM-OCR, Qwen3-VL-4B and
      -8B (4-bit), Apple Vision, OvisOCR3 (converted locally), Granite-Docling v2 (DocLang → Markdown). `just doctor` shows missing models and
      whether the disk has room for them.
- [ ] Also try prompting + few-shot with your own crops on the general VLM ([adaptation.md](adaptation.md) steps 2–3).
- [x] Eval script: CER (all/text/math/code), umlaut words, seconds, peak memory, token probability.
- [x] Layout model + per-block mode, so the specialists are tested in their real mode:
  1. ~~Convert the weights~~: not needed. `mlx_vlm.utils.load_model()` on the raw
     `PaddlePaddle/PP-DocLayoutV3_safetensors` (133 MB) converts on load; `detect()` returns boxes, labels, reading
     order and scores, ~0.4 s/page. First look on the synthetic pages: inline formulas come as separate `formula` boxes
     *inside* `text` boxes (keep them in the text block, don't read them twice), code was labeled `text`, and the
     DFA drawing was correctly an `image`.
  2. ~~Detect, draw boxes, crop~~: `run.py --layout`, boxes in `cache/<page>.layout.png`, crops in `cache/<page>/`.
  3. ~~Read each crop with its task prompt~~: per-kind prompts for PaddleOCR-VL and GLM-OCR; figures → `[FIGURE]`.
  4. ~~Join into the page `.md`~~: `runs/<model>+layout/`. First result: better prose/umlauts, same speed
     ([pilot.md](pilot.md)).
- [ ] Layout mode: code detected as separate `text` lines loses fence and indentation; check on real pages
      whether merging adjacent monospace/indented lines into one code block is needed.
- [ ] Check: do the parsers give usable **block boxes + types**? Do log-probs separate good from bad
      blocks on our data?
- [x] Block-level truth and calibration: `just calibrate <layout run> [--with <run>]` matches blocks to
      the page truth and fits T1/T2 per kind under the upper bound of the false-accept rate, cross-validated
      while dev blocks are too few ([adaptation.md](adaptation.md#1-calibration-always)). On the 16 holdout
      pages alone no kind qualifies yet: every block is reviewed.
- [ ] Pick: primary parser, second-opinion model, thresholds T1/T2 (false-accept ≤ ~2%), initial
      stop-criterion thresholds. Pilot thresholds are provisional: the spot checks confirm them.
- [ ] Triage signals (line regularity, ink color, reader agreement, layout labels): how well do they separate
      printed-only from handwritten pages, and printed pages with handwriting on them?

- [x] ~~Test `batch_generate` on reader B (Qwen3-VL)~~: only faster for same-size images, slower for real
      mixed-size crops, so not used ([pipeline.md](pipeline.md)).
- [ ] Measure the cascade: how many text blocks A and C agree on, and the false-accept rate among them.

## Phase 2: minimal pipeline (one course end-to-end)

- [ ] Folder layout + `course.toml` with `masters` path (see [pipeline.md](pipeline.md#folder-layout)).
      ~~`doctor` checks each course's `course.toml`~~: done (`pipeline/course.py`), masters path reachable, only
      known keys and categories, every listed document exists ([review.md](review.md#documents-category-first-then-progress)).
- [x] `course.schema.json` for editor checks: `just prepare` adds the `#:schema` line, a self-test keeps its keys
      and categories equal to the code. Works in Zed.
- [ ] SQLite state store (blocks, states, decisions, jobs, stop log).
- [ ] Documents: ~~category per document in `course.toml`, `just prepare <course>` adds new ones with the
      default, course overview as counts~~ (done; states so far: new / ready). Still open, with the stage store:
      processing / review / done computed from pages and blocks, "waiting for you" with a reason, and the
      triage check at the start of processing, skipped once you confirmed a category after a flag
      ([review.md](review.md#documents-category-first-then-progress)).
- [ ] Stages: preprocess → parse → score → emit Typst → assemble → compile, each resumable. Blocks are
      stored as Markdown + LaTeX in one fixed dialect; Typst only from the emit stage
      ([pipeline.md](pipeline.md#content-format-markdown--latex)).
- [ ] Fallback path: crop + `#image` + `needs_review` state. Overrides win at compile time.
- [ ] Coverage check: ink mask minus block boxes → `orphan` blocks. Second check: Apple Vision lines outside all blocks.
- [ ] Image-fallback blocks get Apple Vision's rough text in the search index (`approx`).
- [ ] Worker: prep loop (CPU/Neural Engine) ahead of GPU loop, both models kept loaded. Every external call
      (Vision, models, Typst) has a time limit; a hang becomes a page quarantine + notification instead of a
      silent multi-day stall. Apple Vision errors and timeouts are retried after a wait (~2 min, ≤ 3 times)
      before a halt; prep stays a few pages ahead, so the GPU loop keeps working meanwhile
      ([review.md](review.md#apple-vision-outages)).
- [ ] Readers A/B/C + voting, as a cascade (B only on A/C disagreement or kinds C can't read). Fingerprints + staleness rules + fast "what's left" query.
- [ ] Glossary learning from edits (word diff → candidates → `glossary.txt` after ≥2 corrections or `G` key).
- [ ] Few-shot retry for failed blocks. Measure the per-kind gain and time cost on the holdout.
- [ ] Markdown → Typst emit: `tex2typst` in our own Markdown walker vs pandoc's Typst writer, compared on the
      pilot ground truth (compiled pages); `mitex` fallback; ```` ```typst ```` blocks verbatim.
- [ ] Figures: crop + binarize/potrace + VLM caption (`brew install potrace`).
- [ ] Review UI: the one screen (crop | editable Markdown proposal with disagreements highlighted | preview
      with KaTeX, Typst only for ```` ```typst ```` blocks), background Typst check, keyboard only, `P` for page
      context, undo. Approvals write overrides (`.md`) + `dataset/`.
- [ ] Headless setup: launchd agent, never sleep, restart after power loss, Tailscale for UI access.
- [ ] Stop criteria + ntfy notifications + daily digest + healthchecks.io heartbeat.
- [ ] Chapter files: `[[chapter]]` page ranges in `course.toml`, `chapters suggest`, block-ID comments,
      split at sub-headings above ~40k tokens.
- [ ] Run it on one small course and read the PDF critically. Tune thresholds.
- [ ] Try the LLM correctness check **manually** on 2–3 reviewed chapters (Claude + prompt from
      [pipeline.md §7](pipeline.md#7-llm-correctness-check-per-chapter)). Is the signal worth it?

## Phase 3: scale & polish

- [ ] FTS5 search + `search` command.
- [ ] Scan everything, let the worker run for weeks.
- [ ] Spot-check sampling of auto-accepted blocks → false-accept metric per course.
- [ ] Recalibrate per course from its reviewed blocks after each review batch (same rule as `just calibrate`):
      a new course starts with "review all" until its own blocks vouch for thresholds.
- [ ] LoRA flywheel: train adapter after ~300–500 corrections, evaluate on holdout, switch if better,
      re-run unapproved blocks.
- [ ] Figure pilot: ~20 automata and function plots from the scans, specs written by hand as truth.
      Measure how often the VLM's spec is right, and whether the round-trip check and the VLM judge agree
      with you ([pipeline.md](pipeline.md#checking-a-rebuilt-figure-against-the-scan)).
- [ ] Figure rebuild from specs: automata (`finite`) and function plots (`lilaq`) first, templates +
      round-trip check + side-by-side approval, if the figure pilot says it pays off.
- [ ] Automate the LLM check via headless `claude -p` (subscription), with `check_fp` skip, rate-limit
      backoff, findings → `flagged_semantic` review items.
- [ ] Optional HTML export + Pagefind.

## Deliberately skipped (add only if needed)

- Workflow engines (Airflow/Prefect), Redis/Celery, Docker. One worker + SQLite job table is enough
  for one machine that can only run one model at a time anyway.
- Multi-user review, real auth. It's reachable only via home LAN + token or Tailscale.
- Fancy review UI (dashboards, page overlays, swipe/onion-skin compare). One screen + keyboard.
- Signal/WhatsApp/SMS notifications. ntfy push (+ optional email) is enough.
- Auto-detecting lecture boundaries. Use a manual page-range list in `course.toml`.
