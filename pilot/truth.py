"""Start the ground truth from the readers' outputs: suggest a draft per page, compare, copy.

    uv run python -m pilot.truth compare [--pages GLOB] [--readers A,B]   # or: just truth-compare
    uv run python -m pilot.truth draft [--pages GLOB] [--readers A,B]     # or: just truth-draft
    uv run python -m pilot.truth draft --pick PAGE=READER ... [--force]   # your choice for PAGE
    uv run python -m pilot.truth --selftest

The suggestion for a page is the reader whose output agrees most with the other readers' outputs:
their mistakes differ, so the output closest to all of them is usually the cleanest. Readers of
the same model family (paddleocr-vl, paddleocr-vl+layout, ...+texteller) count as one voter, so
near-identical runs don't vote for each other. To spread the bias of starting from one reader's
output, no family is suggested for more than --max-per-reader pages (default: an even share + 1).

`compare` writes pilot/cache/compare.html: each page's image next to every reader's output, the
suggestion first. Choosing other readers there collects them into one `draft --pick ...` command.
`draft` copies outputs to pilot/truth/<page>.md and notes the source in pilot/truth/SOURCES.txt;
picks replace the suggestion of their page only, so the other pages get what compare showed.
Existing truth files are never overwritten without --force (which only affects picked pages).
How to use them: docs/ground-truth.md.
"""

import argparse
import fnmatch
import html
import json
import math
import re
import shlex
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from pilot.run import CACHE, PILOT, VARIANT_DPI, VISION

RUNS = PILOT / "runs"
TRUTH = PILOT / "truth"
SOURCES = TRUTH / "SOURCES.txt"
# a master's dpi/color variants share one truth; the draft comes from the best variant
PREFERRED_VARIANT = f"@{VARIANT_DPI[0]}-color"
# plain text without Markdown or LaTeX: a poor draft, so not a candidate unless asked for
NOT_A_DRAFT = {VISION}
# below this, the readers disagree a lot: the suggestion is a weak guess, compare by eye
WEAK_AGREEMENT = 0.5


@dataclass
class Candidate:
    reader: str  # run folder name, e.g. "paddleocr-vl+layout"
    stem: str  # output file name without .md (page, or page@variant)
    text: str
    agreement: float = 0.0  # mean best similarity to the other families' outputs, 0..1
    flag: str = ""  # why it's a poor draft (loop, broken markup), shown in compare


def family(reader: str) -> str:
    """Model family of a run, sizes of one model counted as one family:
    'paddleocr-vl+layout@0.5+texteller' -> 'paddleocr-vl', 'qwen3-vl-8b' -> 'qwen3-vl',
    'glm-ocr-8bit' -> 'glm-ocr' (quantizations too)."""
    run = reader.split("+")[0].split("@")[0]
    return re.sub(r"(?:-\d+(?:\.\d+)?b)?(?:-(?:\d+bit|bf16))?$", "", run)


def page_of(stem: str) -> str:
    return stem.split("@")[0]


# Which pages tune and which only measure (docs/ground-truth.md): pages of a scan named dev*.pdf
# are dev pages (thresholds, few-shot examples), the synthetic test pages (0000-...) are neither,
# all others are the holdout.
PAGE_SETS = ("dev", "holdout", "synthetic")
DEV_PREFIX = "dev"
SYNTHETIC_RE = re.compile(r"\d{4}-")


def page_set(page: str) -> str:
    if page.startswith(DEV_PREFIX):
        return "dev"
    return "synthetic" if SYNTHETIC_RE.match(page) else "holdout"


def readers(selected: str | None) -> list[str]:
    runs = sorted(p.name for p in RUNS.glob("*") if p.is_dir())
    if selected:
        wanted = selected.split(",")
        missing = sorted(set(wanted) - set(runs))
        if missing:
            sys.exit(f"no such run in {RUNS}: {', '.join(missing)}")
        return wanted
    return [r for r in runs if r not in NOT_A_DRAFT]


def candidates(page_glob: str, reader_names: list[str]) -> dict[str, list[Candidate]]:
    """page -> one candidate per reader that has a non-empty output for it."""
    pages: dict[str, list[Candidate]] = {}
    for reader in reader_names:
        by_page: dict[str, list[Path]] = {}
        for md in sorted((RUNS / reader).glob("*.md")):
            if fnmatch.fnmatch(page_of(md.stem), page_glob):
                by_page.setdefault(page_of(md.stem), []).append(md)
        for page, mds in by_page.items():
            # the page itself, else its best variant, else any variant
            md = min(mds, key=lambda m: (m.stem != page, PREFERRED_VARIANT not in m.stem, m.stem))
            text = md.read_text().strip()
            if not text:  # blank page, or nothing read
                continue
            meta_file = md.with_suffix(".json")
            meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
            flag = ", ".join(
                label
                for key, label in (
                    ("hit_max_tokens", "hit the token cap (loop?)"),
                    ("doclang_invalid", "broken DocLang"),
                )
                if meta.get(key)
            )
            pages.setdefault(page, []).append(Candidate(reader, md.stem, text, flag=flag))
    return dict(sorted(pages.items()))


def score_agreement(cands: list[Candidate]) -> None:
    """Each candidate's agreement: for every other family, the similarity to that family's closest
    output, averaged. A single family can't be compared, so it gets 0."""
    norm = [" ".join(c.text.split()) for c in cands]
    for i, c in enumerate(cands):
        best: dict[str, float] = {}
        for j, other in enumerate(cands):
            f = family(other.reader)
            if f == family(c.reader):
                continue
            sim = Levenshtein.normalized_similarity(norm[i], norm[j])
            best[f] = max(best.get(f, 0.0), sim)
        c.agreement = sum(best.values()) / len(best) if best else 0.0
        if c.flag:  # a loop or broken markup can still look similar; never prefer it
            c.agreement /= 2


def suggest(
    pages: dict[str, list[Candidate]], used: Counter[str], max_per_family: int
) -> dict[str, Candidate]:
    """page -> suggested candidate. Pages where the choice matters most (clear winner) pick first;
    a family that reached max_per_family (counting `used`, the drafts already taken) is skipped
    while another candidate is left."""
    for cands in pages.values():
        score_agreement(cands)
        cands.sort(key=lambda c: -c.agreement)

    def margin(cands: list[Candidate]) -> float:
        return cands[0].agreement - (cands[1].agreement if len(cands) > 1 else 0.0)

    picks: dict[str, Candidate] = {}
    for page, cands in sorted(pages.items(), key=lambda kv: -margin(kv[1])):
        free = [c for c in cands if used[family(c.reader)] < max_per_family]
        pick = (free or cands)[0]
        used[family(pick.reader)] += 1
        picks[page] = pick
    return dict(sorted(picks.items()))


def read_sources() -> dict[str, str]:
    if not SOURCES.exists():
        return {}
    pairs = (line.split(maxsplit=1) for line in SOURCES.read_text().splitlines() if line.strip())
    return {p[0]: p[1].strip() for p in pairs if len(p) == 2}


def write_sources(sources: dict[str, str]) -> None:
    TRUTH.mkdir(parents=True, exist_ok=True)
    SOURCES.write_text("".join(f"{p} {r}\n" for p, r in sorted(sources.items())))


def plan(args: argparse.Namespace) -> tuple[dict[str, list[Candidate]], dict[str, Candidate]]:
    """Candidates of all pages and the suggestion for those without truth yet."""
    pages = candidates(args.pages, readers(args.readers))
    if not pages:
        sys.exit(f"no reader outputs in {RUNS} for pages matching {args.pages!r}")
    todo = {p: c for p, c in pages.items() if not (TRUTH / f"{p}.md").exists()}
    # drafts already taken count toward the per-family limit
    used = Counter(family(r) for p, r in read_sources().items() if p in pages)
    families = {family(c.reader) for cands in pages.values() for c in cands}
    cap = args.max_per_reader or math.ceil(len(pages) / max(1, len(families))) + 1
    return pages, suggest(todo, used, cap)


def parse_picks(values: list[str] | None) -> dict[str, str]:
    """['p3=qwen3-vl-8b', ...] -> {'p3': 'qwen3-vl-8b'}; the last pick of a page wins."""
    picks: dict[str, str] = {}
    for value in values or []:
        page, sep, reader = value.partition("=")
        if not (sep and page and reader):
            sys.exit(f"--pick wants PAGE=READER, e.g. p-test-p003=qwen3-vl-8b; got {value!r}")
        picks[page] = reader
    return picks


def cmd_draft(args: argparse.Namespace) -> None:
    sources = read_sources()
    chosen = parse_picks(args.pick)
    # the suggestions don't depend on the picks, so unpicked pages get what compare showed
    _, picks = plan(args)
    for page, reader in chosen.items():
        readers(reader)  # exits if there's no such run
        cands = candidates(page, [reader]).get(page)
        if not cands:
            sys.exit(f"{reader} has no output for page {page}")
        picks[page] = cands[0]
    copied = 0
    for page, c in sorted(picks.items()):
        dest = TRUTH / f"{page}.md"
        if dest.exists() and not args.force:
            print(f"{page}: truth exists, kept (--force replaces it)")
            continue
        TRUTH.mkdir(parents=True, exist_ok=True)
        dest.write_text(c.text + "\n")
        sources[page] = c.reader
        copied += 1
        if page in chosen:
            print(f"{page}: draft from {c.reader} (your pick)")
            continue
        notes = [c.flag] if c.flag else []
        if c.agreement < WEAK_AGREEMENT:
            notes.append("readers disagree a lot: compare by eye")
        note = f" ({'; '.join(notes)})" if notes else ""
        print(f"{page}: draft from {c.reader}, agreement {c.agreement:.2f}{note}")
    write_sources(sources)
    if copied:
        print(f"{copied} draft(s) in {TRUTH}, sources in {SOURCES.name}.")
        print("Now correct them against the page images (docs/ground-truth.md).")


def draft_command(args: argparse.Namespace) -> str:
    """The `just truth-draft` call that reproduces compare's suggestions (same pages and readers)."""
    cmd = ["just", "truth-draft"]
    if args.pages != "*":
        cmd += ["--pages", args.pages]
    if args.readers:
        cmd += ["--readers", args.readers]
    if args.max_per_reader:
        cmd += ["--max-per-reader", str(args.max_per_reader)]
    return shlex.join(cmd)


PAGE_HTML = """<!doctype html>
<html lang="de"><head><meta charset="utf-8"><title>Ground truth: reader outputs</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16/dist/contrib/auto-render.min.js"></script>
<style>
body {{ font: 14px/1.45 system-ui, sans-serif; margin: 0 0 50vh; color: #222; }}
header {{ padding: 8px 16px; background: #f3f3f3; border-bottom: 1px solid #ccc; position: sticky;
  top: 0; z-index: 2; }}
section {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px;
  padding: 16px; border-bottom: 3px solid #ccc; }}
section img {{ width: 100%; position: sticky; top: 64px; border: 1px solid #ccc; }}
h2 {{ grid-column: 1 / -1; margin: 0; font-size: 16px; }}
section {{ scroll-margin-top: 80px; }}
section.done {{ padding: 6px 16px; background: #eef8f1; border-bottom-width: 1px; }}
section.done > :not(h2) {{ display: none; }}
section.done h2 {{ cursor: pointer; font-weight: normal; }}
h2 .mark {{ color: #2a7; font-weight: 600; }}
h2 .mark small {{ color: #666; font-weight: normal; }}
h2 button {{ margin-left: 8px; font-size: 12px; cursor: pointer; }}
.tabs button {{ margin: 0 4px 4px 0; padding: 3px 8px; border: 1px solid #aaa; background: #fff;
  border-radius: 4px; cursor: pointer; }}
.tabs button.on {{ background: #222; color: #fff; }}
.tabs button.chosen {{ outline: 3px solid #2a7; }}
.out {{ display: none; white-space: pre-wrap; font-family: ui-monospace, monospace; font-size: 13px;
  border: 1px solid #ccc; padding: 8px; }}
.out.on {{ display: block; }}
.meta {{ color: #666; margin-bottom: 4px; font-family: system-ui, sans-serif; }}
.flag {{ color: #b00; }}
button.choose {{ padding: 1px 8px; cursor: pointer; }}
button.choose.replace {{ padding: 0 6px; font-size: 11px; color: #b00; background: none;
  border: 1px solid #d99; border-radius: 3px; }}
#result {{ position: fixed; right: 12px; bottom: 12px; z-index: 3; width: min(640px, 90vw);
  max-height: 45vh; overflow: auto; background: #fff; border: 2px solid #2a7; border-radius: 6px;
  padding: 8px 12px; box-shadow: 0 2px 12px #0003; }}
#result summary {{ cursor: pointer; font-weight: 600; }}
#result table {{ border-collapse: collapse; margin: 6px 0; }}
#result td {{ padding: 1px 8px 1px 0; }}
#result pre {{ white-space: pre-wrap; word-break: break-all; background: #eee; padding: 6px;
  margin: 4px 0; user-select: all; }}
.warn {{ color: #b00; }}
</style></head><body data-cmd="{cmd}">
<header>{count} page(s). <b>Pages without truth:</b> choose the closest draft, <b>Enter</b> or
"choose this" picks the reader shown. <b>Pages with truth:</b> check your file against the image,
<b>Enter</b> or "mark corrected" on the truth tab marks it done (kept in this browser only; files are
not changed). Either collapses the page and moves on to the next open one (click a collapsed page to
look again). ← → switch reader in the page under the mouse; ★ = suggested. The panel at the bottom
right collects your choices into one command. Formulas render if the KaTeX CDN loads (only the
library is fetched; your text stays local).</header>
{sections}
<details id="result" open><summary></summary><div></div></details>
<script>
// Choices are kept in the browser's localStorage under this file's path, so they survive reloads
// and a regenerated compare.html. Each remembers whether the page had a truth file when it was
// made: once `truth-draft` has written one, older picks for that page are void (they would
// overwrite your corrections).
const KEY = "truth-choices:" + location.pathname;
const store = (() => {{ try {{ return window.localStorage; }} catch {{ return null; }} }})();
let saved = {{}};
try {{ saved = JSON.parse(store?.getItem(KEY) || "{{}}"); }} catch {{}}
let stored = false;
const persist = () => {{
  try {{ store.setItem(KEY, JSON.stringify(saved)); stored = true; }} catch {{ stored = false; }}
}};
persist();
const sections = [...document.querySelectorAll("section")];
const quote = s => /^[\\w.+@=,*-]+$/.test(s) ? s : "'" + s.replace(/'/g, "'\\\\''") + "'";
const esc = s => s.replace(/[&<>"]/g, c => ({{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}}[c]));
const tabsOf = sec => [...sec.querySelectorAll(".tabs button")];
const fallback = sec => sec.dataset.truth ? "" : sec.dataset.suggested;
// the page's saved choice, if it still applies; a page with one is done (collapsed)
const entryOf = sec => {{
  const c = saved[sec.id];
  const valid = c && typeof c === "object" && c.truth === !!sec.dataset.truth &&
    tabsOf(sec).some(b => b.dataset.reader === c.reader);
  return valid ? c : null;
}};
const choiceOf = sec => entryOf(sec)?.reader ?? fallback(sec);
const label = (sec, reader) => !sec.dataset.truth ? reader : reader ? "replace draft with " + reader : "corrected";
function render() {{
  const rows = [], picks = [];
  let overwrite = false;
  let done = 0;
  for (const sec of sections) {{
    const choice = choiceOf(sec), entry = entryOf(sec);
    tabsOf(sec).forEach(b => b.classList.toggle("chosen", b.dataset.reader === choice));
    done += !!entry;
    sec.classList.toggle("done", !!entry && !sec.peek);
    sec.querySelector("h2 .mark").innerHTML = entry ? `✓ ${{esc(label(sec, choice))}}` +
      `<button class="undo">undo</button>` + (sec.peek ? "" : " <small>(click to look again)</small>") : "";
    const undo = sec.querySelector("h2 .undo");
    if (undo) undo.onclick = e => {{ e.stopPropagation(); delete saved[sec.id]; sec.peek = false; persist(); render(); }};
    if (choice === fallback(sec)) continue;
    const was = sec.dataset.truth ? "your truth file" : sec.dataset.suggested + " ★";
    const now = choice || "your truth file (unchanged)";
    if (choice) {{
      picks.push("--pick " + quote(sec.id + "=" + choice));
      if (sec.dataset.truth) overwrite = true;
    }}
    rows.push(`<tr><td><a href="#${{esc(sec.id)}}">${{esc(sec.id)}}</a></td><td>${{esc(was)}}</td>` +
      `<td>→</td><td><b>${{esc(now)}}</b></td></tr>`);
  }}
  const todo = sections.filter(s => !s.dataset.truth).length;
  const truths = sections.length - todo;
  const count = f => sections.filter(f).length;
  const chosen = count(s => !s.dataset.truth && entryOf(s));
  const corrected = count(s => s.dataset.truth && entryOf(s)?.reader === "");
  const box = document.querySelector("#result div");
  const parts = [];
  if (todo) parts.push(`${{chosen}} of ${{todo}} draft(s) chosen`);
  if (truths) parts.push(`${{corrected}} of ${{truths}} truth file(s) marked corrected`);
  parts.push(`${{rows.length}} differ from the default`);
  document.querySelector("#result summary").textContent = parts.join(" · ");
  let html = rows.length ? `<table>${{rows.join("")}}</table>` :
    "<p>All pages use the default (suggestion, or your truth file).</p>";
  if (todo || picks.length) {{
    const cmd = [document.body.dataset.cmd, ...picks, ...(overwrite ? ["--force"] : [])].join(" ");
    html += `<p>Run (drafts the ${{todo}} page(s) without truth as suggested` +
      `${{picks.length ? ", your picks instead where you chose" : ""}}):</p>` +
      `<pre>${{esc(cmd)}}</pre><button id="copy">copy</button> `;
    if (overwrite) html += `<p class="warn">--force replaces the truth file of the picked pages
      that have one: corrections made there are lost.</p>`;
  }} else html += "<p>Nothing to run: every page has its truth file.</p>";
  if (done) html += '<button id="reset">reset all choices</button>';
  html += stored ? "<p class=meta>Choices are saved in this browser and survive reloads.</p>" :
    '<p class="warn">This browser does not allow storage for local files: choices are lost on ' +
    "reload. Copy the command before closing the page.</p>";
  box.innerHTML = html;
  const copy = document.getElementById("copy");
  if (copy) copy.onclick = () => navigator.clipboard.writeText(box.querySelector("pre").textContent)
    .then(() => copy.textContent = "copied", () => copy.textContent = "select the text and copy");
  const reset = document.getElementById("reset");
  if (reset) reset.onclick = () => {{
    for (const k in saved) delete saved[k];
    sections.forEach(sec => sec.peek = false);
    persist();
    render();
    sections.forEach(showChosen);
  }};
}}
// switch a page to the tab of its chosen reader
const showChosen = sec => sec.show(tabsOf(sec).findIndex(b => b.dataset.reader === choiceOf(sec)));
function choose(sec, reader) {{
  saved[sec.id] = {{reader, truth: !!sec.dataset.truth}};
  sec.peek = false;
  persist();
  render();
  // continue with the next page that has no choice yet
  const i = sections.indexOf(sec);
  const next = [...sections.slice(i + 1), ...sections.slice(0, i)].find(s => !entryOf(s));
  if (next) {{ hovered = next; next.scrollIntoView({{block: "start"}}); }}
}}
sections.forEach(sec => {{
  const btns = tabsOf(sec), outs = sec.querySelectorAll(".out");
  const show = i => {{
    btns.forEach((b, k) => b.classList.toggle("on", k === i));
    outs.forEach((o, k) => o.classList.toggle("on", k === i));
    sec.dataset.i = i;
  }};
  btns.forEach((b, i) => b.onclick = () => show(i));
  outs.forEach((o, i) => o.querySelector("button.choose").onclick = () => choose(sec, btns[i].dataset.reader));
  sec.show = show;
  sec.querySelector("h2").onclick = () => {{
    if (!entryOf(sec)) return;
    sec.peek = !sec.peek;
    render();
  }};
  showChosen(sec);
}});
let hovered = null;
sections.forEach(s => s.onmouseenter = () => hovered = s);
document.onkeydown = e => {{
  if (!hovered || hovered.classList.contains("done") || e.target.closest("#result")) return;
  const btns = tabsOf(hovered);
  if (e.key === "Enter") {{
    const reader = btns[+hovered.dataset.i].dataset.reader;
    // on a page with truth, Enter only marks the truth corrected; replacing it needs the button
    if (!hovered.dataset.truth || reader === "") choose(hovered, reader);
    return;
  }}
  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const i = (+hovered.dataset.i + (e.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length;
  btns[i].click();
}};
render();
window.addEventListener("load", () => window.renderMathInElement && renderMathInElement(
  document.body, {{delimiters: [{{left: "$$", right: "$$", display: true}},
  {{left: "$", right: "$", display: false}}, {{left: "\\\\[", right: "\\\\]", display: true}},
  {{left: "\\\\(", right: "\\\\)", display: false}}], throwOnError: false}}));
</script></body></html>
"""


def page_image(page: str, cands: list[Candidate]) -> Path | None:
    """The page's rendered image in the cache; a variant's if the master has none."""
    stems = (page, *(c.stem for c in cands))
    return next((CACHE / f"{s}.png" for s in stems if (CACHE / f"{s}.png").exists()), None)


def rel(path: Path) -> str:
    """Path relative to the repository, as typed in a terminal there."""
    return str(path.relative_to(PILOT.parent))


def section(page: str, cands: list[Candidate], pick: Candidate | None, sources: dict) -> str:
    esc = html.escape
    truth = TRUTH / f"{page}.md"
    shown = sorted(cands, key=lambda c: (c is not pick, -c.agreement))
    has_truth = truth.exists()
    choose = (
        '<button class="choose replace" title="--pick … --force: your corrections in the truth '
        'file are lost">replace draft with this</button>'
        if has_truth
        else '<button class="choose">choose this</button>'
    )
    tabs, outs = [], []
    if has_truth:  # the truth in progress first, to check it against the image
        tabs.append('<button data-reader="">truth</button>')
        src = sources.get(page, "?")
        outs.append(
            f'<div class="out"><div class="meta">pilot/truth/{esc(page)}.md (draft from '
            f'{esc(src)}) · <button class="choose">mark corrected</button></div>'
            f"{esc(truth.read_text())}</div>"
        )
    for c in shown:
        star = " ★" if c is pick else ""
        tabs.append(f'<button data-reader="{esc(c.reader)}">{esc(c.reader)}{star}</button>')
        flag = f' · <span class="flag">{esc(c.flag)}</span>' if c.flag else ""
        outs.append(
            f'<div class="out"><div class="meta">agreement {c.agreement:.2f}{flag} · {choose}'
            f"</div>{esc(c.text)}</div>"
        )
    image = (page_image(page, shown) or CACHE / f"{page}.png").stem
    status = "truth exists" if has_truth else f"suggested: {pick.reader}" if pick else ""
    if pick and not has_truth and pick.agreement < WEAK_AGREEMENT:
        status += " (weak: readers disagree a lot, compare by eye)"
    suggested = pick.reader if pick else ""
    data = ' data-truth="1"' if has_truth else f' data-suggested="{esc(suggested)}"'
    return (
        f'<section id="{esc(page)}"{data}><h2>{esc(page)} <small>{esc(status)}</small> '
        '<span class="mark"></span></h2>'
        f'<img src="{esc(image)}.png" loading="lazy" alt="{esc(page)}">'
        f'<div><div class="tabs">{"".join(tabs)}</div>{"".join(outs)}</div></section>'
    )


def cmd_compare(args: argparse.Namespace) -> None:
    pages, picks = plan(args)
    for page, cands in pages.items():  # pages with truth weren't scored by plan()
        if page not in picks:
            score_agreement(cands)
    sources = read_sources()
    body = "\n".join(section(p, c, picks.get(p), sources) for p, c in pages.items())
    out = CACHE / "compare.html"
    CACHE.mkdir(parents=True, exist_ok=True)
    cmd = html.escape(draft_command(args))
    out.write_text(PAGE_HTML.format(count=len(pages), sections=body, cmd=cmd))
    print(f"{len(pages)} page(s), {len(picks)} without truth. Open it with:\n  open {out}")
    pairs = [(TRUTH / f"{p}.md", page_image(p, c)) for p, c in pages.items()]
    pairs = [(t, i) for t, i in pairs if t.exists()]
    if pairs:
        print("Truth files and their page images:")
        width = max(len(rel(t)) for t, _ in pairs)
        for t, i in pairs:
            print(f"  {rel(t):<{width}}  {rel(i) if i else '(no image in pilot/cache)'}")


def selftest() -> None:
    def cand(reader: str, text: str, flag: str = "") -> Candidate:
        return Candidate(reader, "p", text, flag=flag)

    assert [page_set(p) for p in ("dev-p001", "p-test-p003", "0001-multipage-p002")] == [
        "dev",
        "holdout",
        "synthetic",
    ]
    assert family("paddleocr-vl+layout@0.5+texteller") == "paddleocr-vl"
    assert family("qwen3-vl-4b") == family("qwen3-vl-8b+layout") == "qwen3-vl"
    assert family("ovisocr3") == family("ovisocr3-8bit+layout") == "ovisocr3"
    assert family("qwen3-vl-8b-8bit") == "qwen3-vl"
    assert family("glm-ocr-bf16") == "glm-ocr"
    good = "Eine Folge heißt konvergent, wenn für jedes epsilon ein N existiert."
    # two near-identical runs of one family must not out-vote the others
    pages = {
        "p1": [
            cand("a", good),
            cand("a+layout", good + " xx"),
            cand("b", good.replace("Folge", "Folqe")),
            cand("c", good.replace("heißt", "heisst")),
            cand("d", "völlig anderer Text ohne jeden Bezug zum Original."),
        ]
    }
    picks = suggest(pages, Counter(), max_per_family=9)
    assert picks["p1"].reader in {"a", "b", "c"}, picks["p1"].reader
    assert pages["p1"][-1].reader == "d"  # least agreement last
    # a flagged output (loop) is never preferred over an equal unflagged one
    pages = {"p1": [cand("a", good, flag="loop"), cand("b", good), cand("c", good)]}
    assert suggest(pages, Counter(), 9)["p1"].reader != "a"
    # the per-family limit spreads the drafts
    pages = {
        f"p{i}": [cand("a", good), cand("b", good + "!"), cand("c", good + "?")] for i in range(6)
    }
    counts = Counter(family(c.reader) for c in suggest(pages, Counter(), 2).values())
    assert max(counts.values()) == 2, counts
    assert parse_picks(["p1=a", "p2=b+layout", "p1=c"]) == {"p1": "c", "p2": "b+layout"}
    ns = argparse.Namespace(pages="p-test*", readers=None, max_per_reader=0)
    assert draft_command(ns) == "just truth-draft --pages 'p-test*'", draft_command(ns)
    print("selftest ok")


def main() -> None:
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("compare", "draft"):
        p = sub.add_parser(name)
        p.add_argument("--pages", default="*", help="page glob, e.g. 'p-test*' (default: all)")
        p.add_argument(
            "--readers",
            help=f"comma-separated runs to consider (default: all in pilot/runs except "
            f"{', '.join(sorted(NOT_A_DRAFT))})",
        )
        p.add_argument(
            "--max-per-reader",
            type=int,
            default=0,
            help="most pages one model family is suggested for (default: even share + 1)",
        )
        if name == "draft":
            p.add_argument(
                "--pick",
                action="append",
                metavar="PAGE=READER",
                help="use READER's output for PAGE instead of the suggestion (repeatable)",
            )
            p.add_argument(
                "--force",
                action="store_true",
                help="let picks replace existing truth files (suggestions never do)",
            )
    args = ap.parse_args()
    (cmd_compare if args.cmd == "compare" else cmd_draft)(args)


if __name__ == "__main__":
    main()
