# Decisions & TODO

## Open decisions (yours)

- [ ] **Scanner**: buy/borrow a sheet-fed duplex scanner vs. phone scanning? (Depends on how many
      pages are loose sheets vs. bound notebooks.)
- [ ] **How many pages / courses** roughly? This sets whether we can afford the 8B model + second opinion
      everywhere.
- [x] **Language**: mostly **German** (with English CS terms/code). Pilot must include German-heavy
      pages, and check umlauts/ß explicitly in the eval (see [tools.md](tools.md#german)).
- [ ] **Printed handouts**: just keep them as searchable PDF (OCRmyPDF), or also convert to Typst?
      Recommendation: PDF only.
- [ ] **Where raw masters live** (external disk, NAS, cloud cold storage).
- [ ] Is HTML output needed now, or is PDF enough? (Typst HTML export is still experimental.)
- [ ] Review policy: review everything eventually, or only `needs_review` + spot-checks?
      (Decides how much auto-accept you're willing to trust, see [review.md](review.md).)

## Phase 1: pilot (decides the tech stack)

- [ ] Scan ~30 representative pages: neat and messy handwriting, pencil, printed script, dense
      formulas, function graph, automaton, tree/graph, table, code (handwritten and printed).
- [x] `uv` project with `mlx-vlm`, pilot harness (`pilot/run.py`, `pilot/eval.py`), smoke-tested
      on a synthetic page. How to use it: [pilot.md](pilot.md).
- [ ] Free disk space (~17 GB free; all pilot models need ~11 GB). Later: `brew install pandoc potrace`.
- [ ] Run the best-guess model on the pilot pages, then **correct** its output into ground truth
      (Label Studio OCR template for now, or a first cut of the review UI). Freeze ~10 pages as holdout.
- [ ] Run candidates on the pilot set: PaddleOCR-VL 1.6, GLM-OCR, Docling (Granite-Docling v2),
      Qwen3-VL-8B 4-bit, plus one newer model (OvisOCR2/TeleOCR) if an MLX build exists.
- [ ] Also try prompting + few-shot with your own crops on the general VLM ([adaptation.md](adaptation.md) steps 2–3).
- [x] Eval script: CER (all/text/math/code), umlaut words, seconds, peak memory, token probability.
- [ ] Layout model (`pp_doclayout_v3`) + per-block specialist prompts, so the specialists are tested in their real mode.
- [ ] Check: do the parsers give usable **block boxes + types**? Do log-probs separate good from bad
      blocks on our data?
- [ ] Pick: primary parser, second-opinion model, thresholds T1/T2 (false-accept ≤ ~2%), initial
      stop-criterion thresholds.

- [ ] Test `batch_generate` on reader B (Qwen3-VL); it fails for PaddleOCR-VL in mlx-vlm 0.8.4.
- [ ] Measure the cascade: how many text blocks A and C agree on, and the false-accept rate among them.

## Phase 2: minimal pipeline (one course end-to-end)

- [ ] Folder layout + `course.toml` (see [pipeline.md](pipeline.md#folder-layout)).
- [ ] SQLite state store (blocks, states, decisions, jobs, stop log).
- [ ] Stages: preprocess → parse → score → emit Typst → assemble → compile, each resumable.
- [ ] Fallback path: crop + `#image` + `needs_review` state. Overrides win at compile time.
- [ ] Coverage check: ink mask minus block boxes → `orphan` blocks. Second check: Apple Vision lines outside all blocks.
- [ ] Image-fallback blocks get Apple Vision's rough text in the search index (`approx`).
- [ ] Worker: prep loop (CPU/Neural Engine) ahead of GPU loop, both models kept loaded. Every external call
      (Vision, models, Typst) has a time limit; a hang becomes a page quarantine + notification, and a
      repeated Vision hang a halt (it needs a restart), instead of a silent multi-day stall.
- [ ] Readers A/B/C + voting, as a cascade (B only on A/C disagreement or kinds C can't read). Fingerprints + staleness rules + fast "what's left" query.
- [ ] Glossary learning from edits (word diff → candidates → `glossary.txt` after ≥2 corrections or `G` key).
- [ ] Few-shot retry for failed blocks. Measure the per-kind gain and time cost on the holdout.
- [ ] LaTeX→Typst via `tex2typst`, `mitex` fallback.
- [ ] Figures: crop + binarize/potrace + VLM caption.
- [ ] Review UI: the one screen (crop | editable proposal with disagreements highlighted | preview),
      keyboard only, `P` for page context, undo. Approvals write overrides + `dataset/`.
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
- [ ] LoRA flywheel: train adapter after ~300–500 corrections, evaluate on holdout, switch if better,
      re-run unapproved blocks.
- [ ] Experimental figure regeneration: automata (`finite`) and function plots (`lilaq`) first,
      with side-by-side approval.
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
