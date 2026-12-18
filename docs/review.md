# Review, approval, background jobs, stop criteria & notifications

Goal: the pipeline **never waits for you**. You review whenever you like, and every approval
improves the output immediately. Only *systemic* problems stop the machine, and then it tells you on
your phone, because the Mac runs headless.

## 1. Completeness: no area of a page is ever left out

Layout detectors miss things: marginal notes, faint pencil, arrows between blocks, a formula squeezed
between lines. So completeness is checked against the page's **ink**, not trusted from the parser:

1. **Ink mask**: binarize the preprocessed page (adaptive threshold), remove specks smaller than
   a few pixels, and ignore the scanner border. Ruled/grid paper lines are removed with a morphological line
   filter, so they don't count as ink.
2. **Covered mask**: union of all block boxes, each dilated by a small margin (~10 px).
3. **Uncovered ink** = ink mask minus covered mask, then group it into connected components, merging nearby
   ones (dilate, then label).
4. Every uncovered component above a minimum size becomes an **`orphan` block**: cropped, embedded as an
   image at its position in reading order (sorted by y, then x), with state `needs_review`.

So **100% of the ink ends up in the output by construction**: either as transcribed content, or as an
image. Extra safeguards:

| Check | Catches | Action |
|-------|---------|--------|
| Uncovered-ink ratio per page (before orphan creation) | Parser missed a lot | Logged as a metric. Above ~5% the page gets a `layout_suspect` flag in the UI. |
| Overlapping blocks (IoU > 0.5) | Same content twice | Merge/keep the higher-confidence one, flag. |
| Output length vs. ink amount inside a block | Block found but only half transcribed (truncation) | `needs_review` (already part of the sanity signal). |
| Typst compile of the page | Broken markup silently dropping content | Offending block falls back to its image. |
| Each page in the PDF carries a small link/ID to its source scan | Last-resort human check | Open the scan from the PDF in one click. |

## 2. Document and block states, locking and staleness

### Documents: category first, then progress

A **document** is one scanned file in a course's `masters` folder (usually one scanner batch, as PDF
or images). Before a course starts, you give every document a **category**:

| Category | Route |
|----------|-------|
| `notes` | Full pipeline → Typst. Anything with handwriting, including printed sheets you wrote on. |
| `pdf` | OCRmyPDF only → searchable PDF. Purely printed handouts and exercise sheets. |

Categories live in `course.toml`, so they're plain files like the overrides and survive a lost database:

```toml
default_category = "notes"   # pre-filled for new documents; you confirm the list once

[documents]
"2014-10-17-vorlesung.pdf" = "notes"
"uebungsblatt-03.pdf"      = "pdf"
```

`pipeline prepare <course>` adds documents it hasn't seen yet with the default category, so you only
edit the exceptions. A course starts only when every document has a category.

`courses/_throwaway/` is a commented sample to copy from. Course folders starting with `_` are skipped
by the pipeline (doctor, runs); `just check` keeps the sample valid.

**Checked before every run.** `course.toml` is a hand-edited file, so `just doctor` (before every run) and
`pipeline prepare` check it and refuse to start a course that fails. The allowed categories are one
constant in the pipeline code; the check reads the file with `tomllib` (stdlib), no extra dependency.

| Problem | Example | Result |
|---------|---------|--------|
| Unknown category | `"uebungsblatt-03.pdf" = "pfd"` | Error naming the file and the allowed values |
| Unknown or misspelled key | `default_categroy = "notes"` | Error (would otherwise be silently ignored) |
| Listed document missing from `masters` | File renamed after categorizing | Error naming the file |
| `masters` not reachable | External drive not mounted | Error |
| Document in `masters` but not listed | A new scan | No error: it's **new**, waiting for a category |

**Optional: checked while you type.** A JSON Schema (`course.schema.json` in the repo root) plus this
first line in each `course.toml` (relative to that file; `just prepare` adds it if missing):

```toml
#:schema ../../course.schema.json
```

Editors whose TOML support uses the Taplo language server then mark unknown keys and wrong categories
and suggest the allowed values. Confirmed in Zed; VS Code's "Even Better TOML" should work the same way. A self-test checks that the schema's allowed categories equal the
constant in the code, so adding a category fails `just test` until both agree.

**Store your decisions, compute the progress.** Pages and blocks already record how far they are
(read, quarantined, `needs_review`, accepted), so a document's progress is computed from them. A stored
"done" next to a reopened block could contradict it; a computed one can't.

| State | Stored or computed | Meaning |
|-------|-------------------|---------|
| **new** | computed: not in `[documents]` | Waiting for your category |
| **ready** | stored: the category | Waiting for the worker |
| **processing** | computed: some pages not read yet | |
| **review** | computed: all pages read, some blocks need review | |
| **done** | computed: every block accepted, PDF built | |
| **waiting for you** | stored, with a reason | Skipped until you act: triage mismatch, course paused, halt |

A **course** shows counts, not one word, so a single stuck document stays visible:
"12 done · 3 review · 20 processing · 1 waiting for you".

**Triage check: catch a wrong category once.** At the start of processing, before any model reads
a page, cheap per-page signals compare each page with its document's category:

| Signal | Printed | Handwritten |
|--------|---------|-------------|
| Apple Vision line boxes | Even heights, straight baselines, even spacing, straight left margin | Uneven heights and spacing, wavy baselines |
| Ink color (color scan) | Black/gray toner | Often blue ink or pencil gray |
| Two readers agree (Apple Vision vs reader A) | Almost exactly | Noticeably less |
| Layout labels | Header, footer, page number, footnote | Rarely |

- A `pdf` document with handwriting on any page (e.g. your solutions on an exercise sheet) → **waiting
  for you**: "handwriting found on page 3". This matters most: Tesseract can't read handwriting, so on
  the `pdf` route it would stay an unsearchable image.
- A `notes` document where every page looks printed → **waiting for you**: "looks printed-only". Missing
  this one only costs processing time.
- You confirm or change the category. The document then gets a note **confirmed after a flag**: the
  triage check never runs on it again, so your decision is final. The overview can show the note, e.g.
  "processing (2nd attempt)".
- When unsure, keep `notes`: the full pipeline reads printed text easily, it just takes longer.

The signals' thresholds are measured on the pilot pages, like every other threshold. Since a flag only
asks you, a wrong flag costs one decision.

### Best available version (what goes into the PDF)

```
human-approved/edited  >  auto-accepted OCR  >  fallback (cropped image + OCR guess as comment)
```

The PDF is complete from day one and improves as you review.

### States

```
            ┌─► auto_accepted ──(spot-check sample)──┐
parsed ─────┤                                         ├─► approved | edited | kept_as_image
            └─► needs_review ─────────────────────────┘
                                    any state ──(staleness rule / "reopen")──► stale ─► re-processed
```

- `flagged_semantic`: the per-chapter LLM check found a likely error here
  ([pipeline.md §7](pipeline.md#7-llm-correctness-check-per-chapter)). It enters the same review queue,
  including for already-approved blocks. The decision options are accept fix / original is wrong (`O`) / dismiss (`X`).
- `approved`: proposal was correct. `edited`: you fixed it (feeds glossary + training data,
  see [adaptation.md](adaptation.md)). `kept_as_image`: not worth transcribing.
- **Approved/edited/kept_as_image are locked**: normal re-runs skip them. They are only
  re-processed when they become **stale** (rules below). The old human version is then kept and shown
  as "previous" next to the new proposal, so nothing you did is lost.

### Staleness rules

Each block stores fingerprints of what produced it. Different changes invalidate different things:

| What changed | Fingerprint | Effect |
|--------------|-------------|--------|
| Raw scan file (re-scanned page) | `scan_hash` | Whole page stale, **including approvals** |
| Preprocessing params (crop/deskew) | `prep_fp` | Page re-parsed. Approvals re-attached to the new block with IoU > 0.7, otherwise stale. |
| Model / adapter / prompt / glossary / thresholds | `ocr_fp` (per kind) | **Only non-human blocks** (`parsed`, `auto_accepted`, `needs_review`) re-read |
| Markdown → Typst converter, figure templates, chapter template | `emit_fp` | Re-emit + recompile only: no OCR, no review, approvals stay valid |
| Chapter text or check prompt changed | `check_fp` (per chapter) | LLM check is stale for that chapter only, re-checked when the check job runs |
| Typst / package versions | `build_fp` | Recompile only |
| You press **reopen** on a block, page or course | `stale` flag | Re-processed like `needs_review`, previous human version kept for comparison |

### Skipping done pages fast

A `pages` table holds per page: `status` (`todo` / `processed` / `reviewed` / `stale`), `scan_hash`,
and the fingerprints its blocks were produced with. "What's left to do?" is one indexed
query, so no page files are opened:

```sql
SELECT page FROM pages
WHERE course = :c
  AND (status IN ('todo','stale') OR prep_fp != :prep_fp OR ocr_fp != :ocr_fp);
```

`scan_hash` is checked cheaply by file size + mtime first, and the full hash only when those changed.
Ten thousand pages are checked in milliseconds.

## 3. State store

One SQLite database (`uni-ocr.sqlite`, WAL mode): pages, blocks, states, decisions, fingerprints,
job queue, stop log, glossary candidates, FTS search index. WAL lets the worker write while the review
UI reads/writes. Human versions (Markdown, [pipeline.md](pipeline.md#content-format-markdown--latex)) are also mirrored to `courses/<c>/overrides/<page>/<block>.md`
(and `glossary.txt`), so they're plain files, git-friendly, and survive a lost database.

## 4. Background worker (headless)

- `uv run pipeline worker`: two loops that take the next job. A **prep** loop (CPU + Neural Engine:
  extraction, preprocessing, Apple Vision, compile, index) runs ahead of a **GPU** loop (readers A/B,
  LoRA training). One GPU job at a time, because two at once measured no faster
  ([pipeline.md](pipeline.md#using-the-hardware-well-pipelining)).
- Started by a **launchd** user agent (`KeepAlive`, `RunAtLoad`), so it restarts after crashes and reboots.
  Set the Mac to restart after power failure and to never sleep (Energy settings / `pmset`).
- Approving blocks enqueues a cheap "compile" job, so the PDF updates within seconds.
- The prep loop stays a few pages ahead of the GPU loop (a small queue of upright, preprocessed
  pages), so a short pause in prep, e.g. an Apple Vision outage, doesn't idle the GPU.

## 5. Review UI: as simple as possible

A single local web page served by the worker machine. No framework, one HTML file + a few lines of JS,
Python stdlib `http.server` (or FastAPI if it gets bigger). Since the Mac is headless, you open it from
your laptop/tablet: either on the home LAN (with a token in the URL), or from anywhere via **Tailscale**
(free for personal use, no ports opened).

### The one screen

```
┌──────────────────────────────────────────────────────────┐
│  [crop of the block, scaled to fit]                      │
├──────────────────────────────────────────────────────────┤
│  proposal, editable Markdown + LaTeX — spots where the   │
│  models disagreed are highlighted                        │
├──────────────────────────────────────────────────────────┤
│  rendered preview (updates as you type)                  │
└──────────────────────────────────────────────────────────┘
  Analysis I · p.37 · formula · 212 left
  Enter = approve   (type, then Enter) = edit+approve   I = keep as image
  G = add corrected word to glossary   S = skip   U = undo last
  (LLM findings only:  O = original is wrong, keep + note   X = dismiss finding)
```

That's it:
- **Queue order**: course, then block kind (stay in one mode: all formulas, then all text), then
  lowest confidence first. Spot-check samples (2–5% of auto-accepted) are mixed in, with a small "spot-check" label.
- **Page context on demand**: press `P` to see the whole scan with the current block outlined. No
  permanent page view, no overlays, no swipe/onion-skin compare.
- **Preview** = the block's Markdown rendered in the browser, math with KaTeX: instant, no server
  round trip. Only ```` ```typst ```` blocks and figure specs need Typst: their preview is a
  `typst compile` of the snippet to SVG (~100 ms), on the server or in the browser with
  [typst.ts](https://github.com/Myriad-Dreamin/typst.ts) (Typst compiled to WebAssembly).
- **Typst check in the background**: KaTeX accepts LaTeX that the Typst conversion can't handle. Each
  edit is also converted and compiled ([validity](pipeline.md#3-score-each-block-confidence)); a failure
  shows under the preview, and Enter then needs a second press, so a block that would fall back to its
  image in the PDF isn't approved by accident.
- **Undo** exists because Enter-to-approve is fast and mistakes happen.
- **Review time** per block (from showing it to approving it, idle time over ~2 min cut off) is stored
  with the decision. Minutes of review per finished page is the measure that matters in the end: it
  compares readers and adapters better than CER (a model that makes obvious mistakes can be faster to
  review than a slightly more accurate one that silently changes a formula), and it shows when
  adaptation pays off.
- The figure review (crop vs. figure rebuilt from its spec) reuses the same screen: the editor holds
  the spec, the preview shows the rendered figure under the crop, and the VLM judge's list of
  differences sits below it ([pipeline.md](pipeline.md#checking-a-rebuilt-figure-against-the-scan)).
  Enter accepts, I keeps the image.

Explicitly **not** in the UI: dashboards, charts, multi-user, settings pages. Status/stops are a single
text line at the top ("worker running · 1,204/5,000 pages · 0 stops"), and details live in the notification messages.

### Build vs. reuse

| Option | Verdict |
|--------|---------|
| Label Studio (OCR template: bbox + text per region) | Not needed: pilot ground truth is corrected in the editor next to the scan. For the pipeline it can't render Typst, has no locking or staleness, and would be a second state store. |
| eScriptorium / OCR4all | Line-based handwriting platforms. No formulas, code, or Typst. Not a fit. |
| **Custom one-page app** | **Recommended.** The screen above is a few hundred lines and fits the workflow exactly. |

## 6. Stop criteria

Three severities, so a single bad page never blocks the run:

| Severity | Effect |
|----------|--------|
| **Halt** | Worker stops all work, notifies you. Needs `pipeline resume`. |
| **Pause course** | This course stops (its documents are **waiting for you**). The worker continues with other courses. Notifies you. |
| **Quarantine page** | Page skipped and flagged in the UI. Everything else continues. Shows up only in the daily digest. |

### Halt (systemic: data-loss risk or garbage at scale)

| Criterion | Why |
|-----------|-----|
| Free disk < threshold (e.g. 20 GB) | Avoid corrupted half-written outputs or database |
| Raw scan checksum mismatch / unreadable master | Never build on a damaged archive |
| N consecutive page failures (e.g. 5): crash, OOM, model load failure | Something is broken globally |
| Fingerprint changed mid-course without an explicit re-run job | No course half with one config, half with another |
| SQLite integrity check fails | The database is the source of truth for decisions |
| Apple Vision still fails after its retries (see below) | Orientation and reader C need it; the notification says to restart the Mac |

### Pause course (the model doesn't fit this material)

| Criterion (rolling window, e.g. last 20 pages) | Why |
|-----------|-----|
| needs_review + orphan + fallback rate > ~50% | You'd be transcribing by hand. Adapt first (glossary/few-shot/LoRA), then resume. |
| **Spot-check false-accept rate > ~5%** | Auto-accept can't be trusted for this course. Switch it to "review everything" or recalibrate. (Thresholds start strict per course and loosen as its reviewed blocks vouch for them: [adaptation.md](adaptation.md#1-calibration-always).) |
| Wrong-language rate > ~10% (English output on a German page) | Model is translating/hallucinating |
| Generation-loop / empty-output rate spikes | Model degenerates on this handwriting |
| Course doesn't compile | Stop publishing (parsing may continue) |
| Review backlog for this course > N (optional, soft) | No point OCR-ing 3,000 more pages if the next adapter will re-read them anyway |

### Quarantine page (input problems)

Blurry (variance of Laplacian), blank / too dark / too light, orientation not fixable, < 250 dpi
effective, content cut off at the edge, duplicate (perceptual hash), missing page (gap in page
numbers), page timeout, uncovered-ink ratio extreme (> ~30%, so the layout is unusable).

All thresholds live in one config file and get tuned on the pilot. Every stop is logged with its reason.

### Apple Vision outages

Apple Vision runs on the Neural Engine, which failed on the development Mac more than once (2026-12):
a request that never answered (fixed by killing the stuck process), and a runtime error
(`e5rtError 13`) on every request. Both errors seen were while macOS was compiling Neural Engine
models in the background (after a restart or long GPU runs), and Vision worked again a few minutes
later. A third failure (in a self-test, same day) came with no compile running and passed on the
rerun, so the compile is at most one trigger. Either way, a Vision failure is treated as temporary first:

1. Error or time limit (60 s): the prep loop waits ~2 min, then retries the page, up to 3 times.
   The GPU loop keeps working through the pages already prepared.
2. Still failing: **halt**, with a notification "Apple Vision unavailable, restart the Mac". Course,
   page and counts only, as always. After the restart, the first requests can take up to a minute
   while macOS recompiles its models.

Re-measure on the pipeline machine: if Vision never fails there, the retries cost nothing.

## 7. Notifications to another device

Easiest options, in order:

| Option | Setup | Verdict |
|--------|-------|---------|
| **ntfy** | Install the ntfy app (iOS/Android), subscribe to a long random topic name. Sending = one HTTP POST (`urllib` in stdlib, or `curl -d "msg" ntfy.sh/<topic>`). | **Recommended.** Real push notifications, no account, 5 minutes to set up. Topic name works as the password, so make it long and random. Messages pass through the public ntfy.sh server unless you self-host. |
| **Email** via SMTP | Python `smtplib` (stdlib) + an app password from your mail provider | Zero new apps. Slower to notice than a push. Good as a second channel for the daily digest. |
| Telegram bot | Create a bot via BotFather, one HTTP call per message | Also easy, if you use Telegram. |
| Signal (`signal-cli`), WhatsApp, SMS (Twilio) | Needs an extra phone number, the Business API, or a paid account | Too much hassle for this. |

Privacy rule: messages contain only **course name, page number, stop reason and counts**, never note
content, since it goes through a third-party server.

What gets sent:
- **Immediately**: halt, pause course, course finished, LoRA adapter trained (better/worse).
- **Daily digest** (one message): pages done / left, review backlog per course, documents waiting for you, quarantined pages,
  ETA.

**Dead-man's switch**: if the Mac loses power or freezes, it can't send anything. Silence looks like
"all good". So the worker also pings a heartbeat URL every few minutes on a free monitor like
**healthchecks.io**, which alerts you (email/ntfy/Telegram) when the pings *stop*. The missing daily
digest is the poor man's version of this.

## Sources

- [Label Studio OCR with Tesseract](https://labelstud.io/integrations/machine-learning/tesseract) · [Label Studio OCR tutorial](https://docs.humansignal.com/tutorials/tesseract)
- [eScriptorium / OCR4all comparison (CEUR)](https://ceur-ws.org/Vol-3814/paper7.pdf) · [eScriptorium review](https://texlibris.lib.utexas.edu/?p=12779)
- [ntfy](https://ntfy.sh) · [healthchecks.io](https://healthchecks.io) · [Tailscale](https://tailscale.com)
