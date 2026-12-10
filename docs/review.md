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

## 2. Block states, locking and staleness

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
| Typst emitting code / template | `emit_fp` | Re-emit + recompile only, no OCR |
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
UI reads/writes. Human versions are also mirrored to `courses/<c>/overrides/<page>/<block>.typ`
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
│  proposal, editable — spots where the models disagreed   │
│  are highlighted                                         │
├──────────────────────────────────────────────────────────┤
│  rendered preview (updates when you stop typing)         │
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
- **Preview** = `typst compile` of the one-block snippet to SVG (~100 ms).
- **Undo** exists because Enter-to-approve is fast and mistakes happen.
- The figure-regeneration review (crop vs. generated `finite`/`lilaq` figure) reuses the same screen:
  the preview shows the generated figure under the crop. Enter accepts, I keeps the image.

Explicitly **not** in the UI: dashboards, charts, multi-user, settings pages. Status/stops are a single
text line at the top ("worker running · 1,204/5,000 pages · 0 stops"), and details live in the notification messages.

### Build vs. reuse

| Option | Verdict |
|--------|---------|
| Label Studio (OCR template: bbox + text per region) | OK for **pilot ground truth** with zero UI code. It can't render Typst, has no locking or staleness, and would be a second state store. |
| eScriptorium / OCR4all | Line-based handwriting platforms. No formulas, code, or Typst. Not a fit. |
| **Custom one-page app** | **Recommended.** The screen above is a few hundred lines and fits the workflow exactly. |

## 6. Stop criteria

Three severities, so a single bad page never blocks the run:

| Severity | Effect |
|----------|--------|
| **Halt** | Worker stops all work, notifies you. Needs `pipeline resume`. |
| **Pause course** | This course stops. The worker continues with other courses. Notifies you. |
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
| **Spot-check false-accept rate > ~5%** | Auto-accept can't be trusted for this course. Switch it to "review everything" or recalibrate. |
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
later; that's two incidents, not proof. So a Vision failure is treated as temporary first:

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
- **Daily digest** (one message): pages done / left, review backlog per course, quarantined pages,
  ETA.

**Dead-man's switch**: if the Mac loses power or freezes, it can't send anything. Silence looks like
"all good". So the worker also pings a heartbeat URL every few minutes on a free monitor like
**healthchecks.io**, which alerts you (email/ntfy/Telegram) when the pings *stop*. The missing daily
digest is the poor man's version of this.

## Sources

- [Label Studio OCR with Tesseract](https://labelstud.io/integrations/machine-learning/tesseract) · [Label Studio OCR tutorial](https://docs.humansignal.com/tutorials/tesseract)
- [eScriptorium / OCR4all comparison (CEUR)](https://ceur-ws.org/Vol-3814/paper7.pdf) · [eScriptorium review](https://texlibris.lib.utexas.edu/?p=12779)
- [ntfy](https://ntfy.sh) · [healthchecks.io](https://healthchecks.io) · [Tailscale](https://tailscale.com)
