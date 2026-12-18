# Writing the ground truth

The ground truth is the correct transcription of a test page, written by hand. `just eval` scores every
reader against it, so it decides which models to use for a stack of notes. Most pages are the
**holdout** ([adaptation.md](adaptation.md)): never used as few-shot examples, for training or for
tuning thresholds, only for measuring. Tuning needs pages of its own, the dev pages (see
[below](#dev-pages-and-holdout)). The steps are the same for the first pilot and for any later stack (another course, another
handwriting): scan a sample, run the readers, write its ground truth, score.

Ground truth stays local: `pilot/truth/` is git-ignored (except the synthetic test pages), because it
contains the content of real notes.

## Before you start

- The sample's scans are in `pilot/scans/`, and the readers have run on them (`just run <reader>`,
  [pilot.md](pilot.md#steps)). The more readers ran, the better the suggested drafts.
- Page names: every page has a name like `<scan>-p003` (for PDFs) or the image's file name. The upright
  page image is `pilot/cache/<page>.png`, the truth file will be `pilot/truth/<page>.md`.
- An editor that shows an image and Markdown side by side (e.g. Zed).

## Steps

1. **Pick the pages.** About 10, covering every kind of content in the stack: neat and messy
   handwriting, dense formulas, a table, code, a drawing, a printed page with handwriting on it. Blank
   pages have no draft and nothing to score. More pages make the ranking more reliable. Below, `--pages`
   selects them by name, e.g. `--pages 'p-test*'` (a glob; without it: all pages).

2. **Choose a draft for each page.** Copying one reader's output and correcting it is much faster
   than typing. Open the comparison of all readers' outputs:
   ```bash
   just truth-compare --pages 'p-test*'
   ```
   It writes `pilot/cache/compare.html` and prints how to open it. Each page shows its image next to all
   readers' outputs, the suggested one first (★). Switch readers with the buttons or ← → while the mouse
   is over the page; formulas render if the KaTeX library loads from its CDN (only the library is
   fetched, your text stays local). Look at least at the pages marked *"weak: readers disagree a lot"*.

   The suggestion is the reader whose output agrees most with the other readers (their mistakes differ,
   so the output closest to all of them is usually the cleanest). It also rotates between readers:
   errors you miss while correcting count in favor of the reader the draft came from, so no reader is
   suggested for more than its even share + 1 pages (`--max-per-reader` changes that).

   On each page, press **Enter** (or "choose this") on the closest output: the page collapses and the
   next open one follows, so the open pages are the ones left to check (click a collapsed page to look
   again, "undo" reopens it). The panel at the bottom right counts the chosen pages, lists every page
   where you chose against the suggestion and shows one command for all of them. The browser keeps your choices across reloads where it allows storage for local files.

3. **Copy the drafts** with the command from the panel, e.g.:
   ```bash
   just truth-draft --pages 'p-test*' --pick p-test-p003=qwen3-vl-8b --pick p-test-p011=glm-ocr
   ```
   Pages without a pick get the suggestion shown in the comparison; `just truth-draft --pages 'p-test*'`
   alone accepts all suggestions. Which reader each page came from goes into `pilot/truth/SOURCES.txt`,
   so the bias can be checked later. Existing truth files are never overwritten, so it's safe to run
   again after adding pages. To replace a draft later, press "replace draft with this" on another reader
   in a fresh comparison: the panel's command then carries `--force`, which replaces only the picked
   pages' files (and the corrections in them). `--readers a,b` limits both commands to some readers. Apple Vision is
   left out by default: plain text without formulas is a poor draft.

4. **Correct each draft against the image**, line by line, following the conventions below. Read what
   is *written*, not what is *meant*: a reader that "fixes" a mistake of the author's is wrong.
   Run the comparison again to see your corrected file next to the image and the readers:
   ```bash
   just truth-compare --pages 'p-test*'
   ```
   It also prints each truth file's path next to its page image, to open them side by side. On pages
   with a truth file, **Enter** or "mark corrected" on the truth tab collapses the page, so the open
   pages are the ones left to check. That mark lives in the browser only and changes no file. Enter does
   nothing on a reader's tab there: replacing a draft takes the small red button, on purpose.

5. **Read each holdout page a second time**, ideally on another day. A plausible but wrong formula is easy to
   miss on the first pass, and a mistake in the truth punishes every reader that got it right.

6. **Score:**
   ```bash
   just eval -v --pages 'p-test*'
   ```
   A page where *every* reader scores badly is worth one more look: often the truth has a mistake there,
   or a convention below was applied inconsistently. A draft keeps some of its reader's choices even
   after correcting, so a reader scores too well on pages drafted from it. `cer_all_others` leaves
   those pages out: if a reader that supplied many drafts wins there too, its lead is real.

## Dev pages and holdout

Pages that tune something can't also measure it fairly: thresholds fit on the pages they're scored
on, or few-shot examples taken from them, make the result look better than it is. So the truth pages
are split by scan file name (`page_set` in `pilot/truth.py`):

| Set | Pages | Used for |
|-----|-------|----------|
| **dev** | from scans named `dev*.pdf` (e.g. `pilot/scans/dev.pdf` → `dev-p001`, …) | choosing the accept thresholds (`just calibrate`), few-shot examples, trying prompts |
| **holdout** | all other real scans (e.g. `p-test.pdf`) | measuring only: readers, thresholds, few-shot gain |
| synthetic | `0000-…` test pages | smoke tests, never in calibration |

Dev pages are written the same way and need the same accuracy: a slip in a dev truth makes a
correct block count as a false accept, or teaches a wrong example. One careful pass is enough; the
second reading (step 5) is for the holdout. Aim for ~20–30 dev pages from the same courses as the
holdout, with as many of the rare kinds as you can find (code, tables, drawings): calibration needs
~150 correct blocks of a kind before it lets any of them skip review
([adaptation.md](adaptation.md#1-calibration-always)). `just eval --set holdout` scores the holdout
alone; once dev pages exist, choose readers on `--set dev` and look at the holdout once.

## Conventions

**Format: Markdown with LaTeX math, nothing else.** No Typst (not even ```` ```typst ```` blocks), no
HTML, no Unicode bullets (`•`). The truth is what a perfect reader would output, and readers output
Markdown + LaTeX: anything else counts as an error for every reader. Content that only Typst could
express goes in as the readers would write it: drawings, function graphs and automata as
`[FIGURE: …]`, merged table cells as empty cells. ```` ```typst ```` blocks belong to the later
pipeline, where reviewers may use them ([pipeline.md](pipeline.md#content-format-markdown--latex)).

Which convention doesn't matter much. Applying it the same way on every page does. The scorer compares
characters, so every inconsistency counts as an error for some readers. The forgiving rules below
(whitespace, LaTeX spellings, figure descriptions, Markdown syntax) apply to `cer_text`, `cer_math` and
`cer_code`; `cer_all` compares the raw page (only whitespace runs, table separator rows and horizontal rules normalized), so read the split columns first.

| Content | Write it as | Why / note |
|---------|-------------|------------|
| Text | As written: spelling, abbreviations (`unabh.`), umlauts, punctuation. Don't expand or correct. | Readers that "improve" the text must not get credit for it. |
| Line breaks within a paragraph | Don't matter. Separate paragraphs with a blank line. | All whitespace is normalized before scoring. |
| Blocks and their order | Separate blocks (paragraph, formula, table, code, figure) with a blank line. Order them as you'd read the page; where there's no natural order (cheat sheets, scattered boxes), any order. | `cer_blocks` matches blocks in any order; `order` shows the reading order separately. The plain CERs charge a different order as errors. |
| Headings | `#`, `##`, … for titles and underlined or boxed headings. | `cer_all` counts the `#`, `cer_text` ignores it. |
| Horizontal rules, section breaks | Optional: `---` on its own line if it helps you read the truth (e.g. before a section without a heading). Otherwise a blank line. | Layout, not content: `---`, `***`, `___` lines don't count in any score, so readers that draw or skip them are equal. |
| Bold, underline, colors | Leave out (except headings). | Readers can't agree on emphasis in handwriting. |
| Lists | `- item` or `1. item`, as the page numbers them. Circled numbers (①, ②) as `1.`, `2.`; a reference to one in the text as `(2)`. | `cer_text` counts `①`, `1.`, `1)` and `(1)` as equal, so a reader isn't penalized for either style; a wrong or missing number still counts. |
| Inline formula | `$…$` | |
| Formula on its own line | `$$…$$`, one block per line; matrices as `\begin{pmatrix}…\end{pmatrix}`. | |
| Words next to a formula | Outside the `$`, as prose (`für alle $n \ge N$`); inside only with `\text{…}` if they're clearly part of the formula. | Words inside vs. outside math show up as errors in both `cer_text` and `cer_math`. |
| LaTeX spelling | Anything standard. `\ge`/`\geq`, `\epsilon`/`\varepsilon`, `\frac`/`\dfrac`, `\mid`/`\vert`/`\|`, `\implies`/`\Rightarrow`, `\land`/`\wedge`, `\dots`/`\ldots`/`...`, spacing commands, delimiter sizes (`\left(`, `\big(`, `\Bigl(` … = `(`) count as equal in `cer_math` (`\cdots`/`\ldots` don't), and so do braces around a single letter, digit or command (`\bigcup_n` = `\bigcup_{n}`, `\frac12` = `\frac{1}{2}`; but `x_{10}` ≠ `x_10`), sub/superscripts in either order (`x^2_i` = `x_i^2`), and alignment: `\begin{aligned}`, `align`, `gathered` with their `&` and `\\` equal separate formulas (inside a matrix, `cases` or `array` they count). Write separate formulas, no `&`. | `norm_math` in `pilot/eval.py`. |
| Single letter in a sentence | Either `$R$` or `R` (`$X$ ist super key von $R$`). | A formula that is one letter counts as prose in `cer_text` (`unwrap_letters` in `pilot/eval.py`), so both are equal; anything longer (`$R_1$`) stays math. |
| Arrows and symbols in prose | As Unicode (`→`, `⇒`, `≤`) outside formulas; as LaTeX inside. | |
| Quotes | Any style: `„gutes“`, `"gutes"`, `“gutes”`, `»gutes«`. | All double quotes count as equal in `cer_text`, all single ones too (`‚‘'`); double vs. single still differs. |
| Code | Fenced (```` ``` ````), indentation as written; the language tag doesn't matter. | Unfenced code scores 100% `cer_code`: knowing a block is code matters. Indentation counts by level, not width: 2 or 4 spaces or a tab are equal, a missing or extra level is an error. Blank lines don't count. |
| Tables | Markdown table, first row as the header; merged cells left empty. | Same as the readers' converted tables. The separator row (`\|---\|`, `\| :-- \|`, any width) doesn't count, padding spaces in cells neither. |
| Drawing, diagram, graph | `[FIGURE: short description]` in the notes' language, labels inside the drawing go into the description as written. | Ignored by `cer_text` and `cer_math`, math in the description included. Same language as the page, so a later search for the description finds it. |
| Crossed-out text | Leave out. | |
| Margin notes | Where they belong in the reading order (after the paragraph they refer to), otherwise at the end. | |
| Hard to read | Legible: write it normally, however faint. Unsure: your guess in a guess marker, `[?Ereignisse]`, also around math (`[?$m \cdot r$]`) or, for one unsure symbol in a longer formula, inside it (`$\sigma > [?0]$`). Traces but no guess at all: `[?]`. Gone (washed out, no ink left): leave out, an empty cell in a table. Don't reconstruct from what the formula should be. | A guess scores like plain text: the marker is removed, the content counts. It only marks where the truth is unsure, for a later check. Inside a formula, compare.html shows the marker as literal `[?0]`. `[?]` counts as an error for every reader, so use it rarely. |
| Cut off (scan edge, torn) | What's visible, nothing added. If that leaves LaTeX broken, close the open `{`, `\left`, `\begin{…}` with nothing in it: `\frac{r}{` → `\frac{r}{}`. An open `(` is valid LaTeX and stays: `P(B`. | Closing braces is structure, not content; a reader that completes the formula from knowledge gets no credit. |
| Page numbers | Leave out. Other header or footer text the author wrote: keep. | |

## Notes

- **dpi/color variants** (`pilot/masters/`) share one truth file: `truth/<page>.md` is used for all
  `<page>@300-gray` etc.
- The scores compare whole pages, so reading order counts too. A margin note placed elsewhere than in the
  truth costs a reader points without being wrong; that's fine for ranking, but don't read the CER as
  "share of wrong characters" ([pilot.md](pilot.md#reading-the-scores)).
- Changing a convention later means going through all truth pages again, so settle doubtful cases early
  and add them to the table above.
