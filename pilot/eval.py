"""Compare model transcriptions against hand-made ground truth.

    just eval                 # summary table, one row per model
    just eval -v              # plus one row per page
    just eval --pages 'p*'    # only pages matching the glob, e.g. without the synthetic 000*
    just eval --set holdout   # only the holdout pages (or dev, synthetic), see page_set()
    uv run python -m pilot.eval --selftest

Ground truth: pilot/truth/<page>.md, also used for variants <page>@300-gray etc. (Markdown, math as $...$ / $$...$$, code fenced).
Model output: pilot/runs/<model>/<page>.md (+ .json from run.py).
Lower CER is better; 0 = perfect, 100% = as bad as it gets (capped: a repetition loop on a page with
little text would otherwise score thousands of percent and swamp the mean of all pages).
A page that hit the token cap is scored with its loops cut to one copy (cut_loops), and the loops
column shows how often that happened. CER means are weighted by truth length, with a 95% bootstrap
interval for cer_all. A page whose truth has no math (or code, or prose) but whose output has some
still counts in that column, at 100%, weighted by the invented part's length up to the page's truth
length (weights()).

A truth page drafted from a reader's output keeps some of that reader's choices (line breaks, what
sits inside $...$, small slips missed while correcting), so that reader scores too well on it.
cer_all_others is cer_all on only the pages whose truth was drafted from another model family
(pilot/truth/SOURCES.txt; pages without an entry count as others'), with the page count in
parentheses. If a reader wins there as well, its lead is not an artifact of the drafts.

cer_blocks ignores the reading order: the page's blocks (separated by blank lines) are matched in
any order, with the forgiving rules of cer_text/cer_math/cer_code. order reports the reading order
on its own (1 = as in the truth). On pages without a natural order (cheat sheets) read cer_blocks.

Guess markers: [?text] in the truth is a guess at faint or damaged writing; it is scored as plain
text (the marker itself is removed, the content counts like any other), and may contain math:
[?$m \\cdot r$]. A bare [?] (nothing legible) stays and counts as an error for every reader.
"""

import argparse
import fnmatch
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
from scipy.optimize import linear_sum_assignment

from pilot.truth import PAGE_SETS, family, page_set, read_sources

PILOT = Path(__file__).parent

# math never spans a blank line: a stray $ then stays a character instead of turning the rest of
# the page inside out (prose as math, math as prose)
_IN = r"((?:(?!\n[ \t]*\n).)+?)"
MATH_RE = re.compile(rf"\$\${_IN}\$\$|\${_IN}\$|\\\[{_IN}\\\]|\\\({_IN}\\\)", re.DOTALL)
CODE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
# a figure stub, [FIGURE] or [FIGURE: description]: not text; dropped before math is split out,
# so math in a description ($x$-Achse) doesn't count in cer_math either
FIGURE_RE = re.compile(r"\[FIGURE(?::[^\]]*)?\]")
GERMAN_RE = re.compile(r"[äöüÄÖÜß]")
# Numbering: circled numbers (①..⑳, as handwritten), "1.", "1)" and "(1)" are the same label, so at
# a line start all become "1. " and elsewhere a circled number becomes "(1)". Only the number counts.
CIRCLED = "".join(chr(0x2460 + i) for i in range(20))  # ①..⑳
LIST_NUM_RE = re.compile(rf"^([ \t]*)(?:\((\d+)\)|(\d+)[.)]|([{CIRCLED}]))[ \t]+", re.MULTILINE)


def norm_numbering(md: str) -> str:
    def label(m: re.Match) -> str:
        n = m[2] or m[3] or str(CIRCLED.index(m[4]) + 1)
        return f"{m[1]}{n}. "

    md = LIST_NUM_RE.sub(label, md)
    return re.sub(f"[{CIRCLED}]", lambda m: f"({CIRCLED.index(m[0]) + 1})", md)


# LaTeX that changes spacing/sizing but not meaning: \left( \big( \Bigl( \middle| ... all become the bare
# delimiter. The lookahead keeps \leftarrow, \bigcup, \Bigoplus etc. intact.
MATH_NOISE_RE = re.compile(
    r"\\(left|right|middle|(?:big|Big|bigg|Bigg)[lrm]?|displaystyle|textstyle|quad|qquad)"
    r"(?![a-zA-Z])|\\[,;:! ]|\s+"
)


# Spellings that map to one canonical form; applied longest-first.
# \ge/\geq, \le/\leq, \ne/\neq, \to/\rightarrow, \lbrace/\{ are true aliases (LaTeX's fontmath.ltx:
# \let\ge=\geq), so they cannot change meaning. \varepsilon/\epsilon, \varphi/\phi and \dfrac/\tfrac are
# glyph/size variants of the same symbol: ignored when *scoring*; the pipeline keeps the author's variant.
# \mbox/\hbox/\textrm put upright text in a formula just like \text (TexTeller writes \mbox).
# \mid, \vert, \lvert, \rvert and | draw the same bar (\mid only adds spacing, which is ignored anyway);
# \Vert etc. the double bar. \implies/\Longrightarrow and \Rightarrow differ only in arrow length,
# which nobody writes deliberately by hand. \cdots/\ldots stay different: the dots sit elsewhere.
# amsmath's \dots picks its height from context; it's mostly used in lists (1, \dots, n), so it counts
# as \ldots, like \dotsc/\dotso; \dotsb/\dotsm/\dotsi (between operators) count as \cdots.
MATH_SYNONYMS = {
    r"\mid": "|",
    r"\vert": "|",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\Vert": r"\|",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
    r"\lnot": r"\neg",
    r"\land": r"\wedge",
    r"\lor": r"\vee",
    r"\gets": r"\leftarrow",
    r"\implies": r"\Rightarrow",
    r"\Longrightarrow": r"\Rightarrow",
    r"\impliedby": r"\Leftarrow",
    r"\Longleftarrow": r"\Leftarrow",
    r"\iff": r"\Leftrightarrow",
    r"\Longleftrightarrow": r"\Leftrightarrow",
    r"\dots": r"\ldots",
    r"\dotsc": r"\ldots",
    r"\dotso": r"\ldots",
    r"\mathellipsis": r"\ldots",
    r"\dotsb": r"\cdots",
    r"\dotsm": r"\cdots",
    r"\dotsi": r"\cdots",
    r"\mbox": r"\text",
    r"\hbox": r"\text",
    r"\textrm": r"\text",
    r"\varepsilon": r"\epsilon",
    r"\varphi": r"\phi",
    r"\geq": r"\ge",
    r"\leq": r"\le",
    r"\neq": r"\ne",
    r"\rightarrow": r"\to",
    r"\dfrac": r"\frac",
    r"\tfrac": r"\frac",
    r"\lbrace": r"\{",
    r"\rbrace": r"\}",
}


# Braces around one letter, digit or command change nothing: \bigcup_{n} = \bigcup_n,
# \frac{1}{2} = \frac12, \mathbb{R} = \mathbb R. Escaped braces \{ \} and groups of more than one
# token (x_{10} is not x_10) stay; nor punctuation, since {,} changes spacing (1{,}5).
SINGLE_BRACE_RE = re.compile(r"(?<!\\)\{([A-Za-z0-9]|\\[A-Za-z]+)(?<!\\)\}")


def script_end(m: str, i: int) -> int:
    """End of the sub/superscript argument starting at m[i]: a {group}, a \\command or one char."""
    if i >= len(m):
        return i
    if m[i] == "{":
        depth = 0
        while i < len(m):
            if m[i] == "\\":
                i += 2  # \{ \} \\ don't count as braces
                continue
            depth += {"{": 1, "}": -1}.get(m[i], 0)
            i += 1
            if depth == 0:
                return i
        return i
    if m[i] == "\\":
        cmd = re.match(r"\\(?:[A-Za-z]+|.)", m[i:])
        return i + (len(cmd[0]) if cmd else 1)
    return i + 1


def order_scripts(m: str) -> str:
    """x^2_i -> x_i^2: subscript first, as both orders render the same."""
    out, i = [], 0
    while i < len(m):
        if m[i] == "\\":  # a command (or \^ \_), copied whole
            j = script_end(m, i)
            out.append(m[i:j])
            i = j
            continue
        if m[i] == "^":
            j = script_end(m, i + 1)
            if j < len(m) and m[j] == "_":
                k = script_end(m, j + 1)
                sub, sup = order_scripts(m[j + 1 : k]), order_scripts(m[i + 1 : j])
                out.append("_" + sub + "^" + sup)
                i = k
                continue
        out.append(m[i])
        i += 1
    return "".join(out)


# dots typed as characters: "..." and "…" are low dots, "⋯" centered ones
DOT_CHARS = {"...": r"\ldots ", "…": r"\ldots ", "⋯": r"\cdots "}


# alignment environments only lay out lines: aligned and separate formulas are the same content
ALIGN_ENV_RE = re.compile(
    r"\\(?:begin|end)\{(?:aligned|alignedat|align|alignat|gathered|gather|split|eqnarray)\*?\}"
    r"(?:\{\d+\})?"
)


def strip_alignment(m: str) -> str:
    """Drop alignment environments and their & and \\\\ (line break); inside a matrix, array or
    cases they separate cells and stay. An escaped \\& is a literal ampersand and stays too."""
    m = ALIGN_ENV_RE.sub(" ", m)
    out, depth, i = [], 0, 0
    while i < len(m):
        if m.startswith("\\\\", i):
            if depth:
                out.append("\\\\")
            i += 2
        elif m[i] == "\\":
            name = re.match(r"\\([a-zA-Z]+|.?)", m[i:])
            cmd = name.group(0) if name else "\\"
            depth += {"\\begin": 1, "\\end": -1}.get(cmd, 0)
            out.append(cmd)
            i += len(cmd)
        elif m[i] == "&":
            if depth:
                out.append("&")
            i += 1
        else:
            out.append(m[i])
            i += 1
    return "".join(out)


def norm_math(m: str) -> str:
    m = strip_alignment(m)
    for k, v in DOT_CHARS.items():
        m = m.replace(k, v)
    for k in sorted(MATH_SYNONYMS, key=len, reverse=True):
        m = re.sub(re.escape(k) + r"(?![a-zA-Z])", lambda _, v=MATH_SYNONYMS[k]: v, m)
    m = MATH_NOISE_RE.sub("", m)
    while True:  # {{n}} -> {n} -> n
        m, n = SINGLE_BRACE_RE.subn(r"\1", m)
        if not n:
            return order_scripts(m)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


# a table's separator row (|---|:--:|): pure formatting, its dashes and colons aren't text
TABLE_RULE_RE = re.compile(r"^(?=[^\n]*\|)(?=[^\n]*-)[ \t|:-]+$", re.MULTILINE)
# a horizontal rule (---, ***, _ _ _): layout between sections, like a table's separator row
HRULE_RE = re.compile(r"^ {0,3}([-*_])[ \t]*(?:\1[ \t]*){2,}$", re.MULTILINE)


def drop_rules(md: str) -> str:
    """Table separator rows and horizontal rules removed: layout, not text."""
    return HRULE_RE.sub(" ", TABLE_RULE_RE.sub(" ", md))


def norm_all(md: str) -> str:
    """The whole page for cer_all: whitespace runs as one space, table separator rows and
    horizontal rules dropped (|---| and |------------| are the same table)."""
    return norm(drop_rules(md))


def unmark(md: str) -> str:
    """Remove guess markers: [?text] -> text. Brackets inside the guess are matched ([?$[a,b]$]),
    escaped ones (\\[, \\]) skipped. A bare [?] and an unclosed [? stay as they are."""
    out, i = [], 0
    while (start := md.find("[?", i)) != -1:
        depth, j = 1, start + 2
        while j < len(md) and depth:
            if md[j] == "\\":
                j += 2
                continue
            depth += {"[": 1, "]": -1}.get(md[j], 0)
            j += 1
        if depth or j == start + 3:  # unclosed, or "[?]"
            out.append(md[i : start + 2])
            i = start + 2
            continue
        out.append(md[i:start] + md[start + 2 : j - 1])
        i = j
    return "".join(out) + md[i:]


def norm_code(block: str) -> str:
    """Code with indentation as levels, not widths: 2- and 4-space styles compare equal (handwritten
    widths are a guess), a missing or extra level costs one character per line. Blank lines and
    trailing spaces don't count; other whitespace runs become one space."""
    lines, stack = [], [0]
    for line in block.expandtabs(4).splitlines():
        text = line.strip()
        if not text:
            continue
        width = len(line) - len(line.lstrip())
        while width < stack[-1]:
            stack.pop()
        if width > stack[-1]:
            stack.append(width)
        lines.append("\t" * (len(stack) - 1) + re.sub(r"\s+", " ", text))
    return "\n".join(lines)


# Quote styles: German „…“ and ‚…‘, English “…” and ‘…’, guillemets and ASCII are the same quote,
# double or single. Readers pick a style, not the content.
QUOTES = str.maketrans({c: '"' for c in "„“”‟«»＂"} | {c: "'" for c in "‚‘’‛‹›"})


def norm_prose(prose: str) -> str:
    prose = norm_numbering(drop_rules(prose)).translate(QUOTES)
    prose = re.sub(r"[#*_>|`]", "", prose)  # markdown syntax; delete, don't leave a space
    return norm(prose)


def math_body(m: re.Match) -> str:
    return next(g for g in m.groups() if g is not None)


def unwrap_letters(md: str) -> str:
    """A formula that is a single letter ($R$, \\(a\\)) becomes that letter in the prose: whether a
    variable named in a sentence is set as math is a style choice, readers write it both ways."""
    return MATH_RE.sub(
        lambda m: b if re.fullmatch(r"[A-Za-z]", b := math_body(m).strip()) else m[0], md
    )


def split(md: str) -> tuple[str, str, str]:
    """-> (prose, math, code); each part normalized for comparison."""
    md = unicodedata.normalize("NFC", md)
    code = "\n".join(norm_code(b) for b in CODE_RE.findall(md))
    md = unwrap_letters(FIGURE_RE.sub(" ", CODE_RE.sub(" ", md)))
    math = " ".join(math_body(m) for m in MATH_RE.finditer(md))
    return norm_prose(MATH_RE.sub(" ", md)), norm_math(math), code


def norm_inline(md: str) -> str:
    """Like split(), but each part stays where it is (math as $...$, whatever its delimiters), so a
    piece of a page can be compared with the span of another text it reads (pilot/calibrate.py)."""
    out = []
    for i, seg in enumerate(CODE_RE.split(unicodedata.normalize("NFC", md))):
        if i % 2:  # CODE_RE's one group: the code inside a fence
            out.append(norm_code(seg))
            continue
        seg, pos = unwrap_letters(FIGURE_RE.sub(" ", seg)), 0
        for m in MATH_RE.finditer(seg):
            out += [norm_prose(seg[pos : m.start()]), f"${norm_math(math_body(m))}$"]
            pos = m.end()
        out.append(norm_prose(seg[pos:]))
    return " ".join(p for p in out if p)


def cer(pred: str, truth: str) -> float | None:
    if not truth:
        return None if not pred else 1.0
    return min(1.0, Levenshtein.distance(pred, truth) / len(truth))


def word_recall(pred: str, truth: str, umlaut_only: bool = False) -> float | None:
    """Share of truth words (2+ letters; with umlaut_only, only words containing ä/ö/ü/ß) that
    appear verbatim in the prediction. Order and formatting don't matter, so readers without
    Markdown/LaTeX (Apple Vision) are comparable here."""
    pred, truth = unicodedata.normalize("NFC", pred), unicodedata.normalize("NFC", truth)
    words = [w for w in re.findall(r"\w\w+", truth) if not umlaut_only or GERMAN_RE.search(w)]
    if not words:
        return None
    pred_words = set(re.findall(r"\w+", pred))
    return sum(w in pred_words for w in words) / len(words)


def blocks(md: str) -> list[str]:
    """The page's blocks (paragraphs, formulas, tables, code: separated by blank lines; a fenced
    code block stays whole), each normalized like the split scores, empty ones dropped."""
    out, cur, fence = [], [], False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        if not fence and not line.strip():
            out.append("\n".join(cur))
            cur = []
        else:
            cur.append(line)
    out.append("\n".join(cur))
    normalized = (" ".join(part for part in split(b) if part) for b in out)
    return [b for b in normalized if b]


def distances(truth: list[str], pred: list[str]) -> np.ndarray:
    return cdist(truth, pred, scorer=Levenshtein.distance, dtype=np.int64)


def match(d: np.ndarray, lt: np.ndarray, lp: np.ndarray) -> tuple[int, list[tuple[int, int]]]:
    """Pairs of truth and output blocks with the least total edits, given their distances d and
    lengths lt, lp; an unmatched block costs its length (missed or made up).
    -> (total edits, [(truth index, pred index), ...])."""
    total = int(lt.sum() + lp.sum())
    if not d.size:
        return total, []
    # pairing t with p saves len(t) + len(p) - dist(t, p) edits over leaving both unmatched
    gain = lt[:, None] + lp[None, :] - d
    rows, cols = linear_sum_assignment(gain, maximize=True)
    return total - int(gain[rows, cols].sum()), list(zip(rows.tolist(), cols.tolist(), strict=True))


MAX_MERGE_CELLS = 20_000  # truth blocks × output blocks above which merges aren't searched


def lens(xs: list[str]) -> np.ndarray:
    return np.array([len(x) for x in xs], dtype=np.int64)


def merged(xs: list[str], i: int) -> list[str]:
    return [*xs[:i], xs[i] + " " + xs[i + 1], *xs[i + 2 :]]


Merge = tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]


def merge_pred(truth: list[str], pred: list[str], d: np.ndarray, i: int) -> Merge:
    """Output blocks i and i+1 as one: -> (truth, pred, distances, truth lengths, pred lengths)."""
    p = merged(pred, i)
    nd = np.hstack([d[:, :i], distances(truth, [p[i]]), d[:, i + 2 :]])
    return truth, p, nd, lens(truth), lens(p)


def merge_truth(truth: list[str], pred: list[str], d: np.ndarray, i: int) -> Merge:
    """Truth blocks i and i+1 as one."""
    t = merged(truth, i)
    nd = np.vstack([d[:i], distances([t[i]], pred), d[i + 2 :]])
    return t, pred, nd, lens(t), lens(pred)


def block_scores(pred_md: str, truth_md: str) -> tuple[float | None, float | None]:
    """-> (cer_blocks, order).

    cer_blocks: CER with blocks matched in any order, so reading order costs nothing and wrong
    characters still count fully. A reader that writes two blocks as one (or one as two) isn't
    charged twice: adjacent blocks on either side are merged while that lowers the edits. Block
    boundaries that don't line up at all (a paragraph split partway, its rest joined to the next)
    are better compared in reading order, so the result is never worse than that.
    order: share of matched block pairs in the truth's relative order (1 = same order, 0 = reversed);
    pairs whose texts differ by half or more don't count, as they hardly match. None below 2 pairs."""
    truth, pred = blocks(truth_md), blocks(pred_md)
    length = sum(map(len, truth))
    if not length:
        return (None if not pred else 1.0), None
    d = distances(truth, pred)
    best, pairs = match(d, lens(truth), lens(pred))
    # Greedy rounds: each applies every non-overlapping merge (on one side) that saves edits, or else
    # the single best one, until none does. Huge block counts (a loop writing hundreds of short
    # blocks) skip the search: merging can't make such output good, and it would take minutes.
    while len(truth) * len(pred) <= MAX_MERGE_CELLS:
        found = [
            (match(*merge_pred(truth, pred, d, i)[2:]), "pred", i) for i in range(len(pred) - 1)
        ]
        found += [
            (match(*merge_truth(truth, pred, d, i)[2:]), "truth", i) for i in range(len(truth) - 1)
        ]
        improving = sorted((c, side, i) for (c, _), side, i in found if c < best)
        if not improving:
            break
        side, chosen, taken = improving[0][1], [], set()
        for _, s_, i in improving:
            if s_ == side and not {i, i + 1} & taken:
                chosen.append(i)
                taken |= {i, i + 1}
        merge = merge_pred if side == "pred" else merge_truth
        for attempt in (chosen, chosen[:1]):
            t, p, nd = truth, pred, d
            for i in sorted(attempt, reverse=True):  # from the end, so indices stay valid
                t, p, nd, _, _ = merge(t, p, nd, i)
            cost, new_pairs = match(nd, lens(t), lens(p))
            if cost < best:
                best, pairs, truth, pred, d = cost, new_pairs, t, p, nd
                break
    good = sorted(
        (ti, pi) for ti, pi in pairs if d[ti, pi] < max(len(truth[ti]), len(pred[pi])) / 2
    )
    order = None
    if len(good) >= 2:
        pos = [pi for _, pi in good]
        n = len(pos)
        concordant = sum(pos[i] < pos[j] for i in range(n) for j in range(i + 1, n))
        order = concordant / (n * (n - 1) / 2)
    in_order = Levenshtein.distance(" ".join(pred), " ".join(truth))
    return min(1.0, best / length, in_order / length), order


def score(pred_md: str, truth_md: str) -> dict[str, float | None]:
    truth_md = unmark(truth_md)
    (pp, pm, pc), (tp, tm, tc) = split(pred_md), split(truth_md)
    cer_blocks, order = block_scores(pred_md, truth_md)
    return {
        "cer_all": cer(norm_all(pred_md), norm_all(truth_md)),
        "cer_blocks": cer_blocks,
        "order": order,
        "cer_text": cer(pp, tp),
        "cer_math": cer(pm, tm),
        "cer_code": cer(pc, tc),
        "words": word_recall(pred_md, tp),
        "umlaut_words": word_recall(pred_md, tp, umlaut_only=True),
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# A loop: one piece repeated at least LOOP_MIN_COPIES times, LOOP_MIN_CHARS or more in all
LOOP_MIN_COPIES, LOOP_MIN_CHARS, LOOP_MAX_PERIOD = 5, 100, 2000


def cut_loops(text: str) -> str:
    """Each repetition loop collapsed to one copy of the repeated piece, wherever it is (a layout
    run loops per block, mid-page). The pipeline would cut loops the same way, so the score shows
    what the reader got right besides the loop, instead of 100% for the whole page."""
    a = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    while True:
        best = None  # (run length, period, start, end)
        for p in range(1, min(LOOP_MAX_PERIOD, len(a) // LOOP_MIN_COPIES) + 1):
            eq = np.concatenate(([0], (a[p:] == a[:-p]).astype(np.int8), [0]))
            d = np.diff(eq)
            starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            if not len(starts):
                continue
            k = int(np.argmax(ends - starts))
            n = int(ends[k] - starts[k])  # chars equal to the one p before: copies - 1 periods
            if n >= max(LOOP_MIN_CHARS, (LOOP_MIN_COPIES - 1) * p) and (not best or n > best[0]):
                best = (n, p, int(starts[k]), int(ends[k]))
        if not best:
            return a.tobytes().decode("utf-32-le")
        _, p, start, end = best
        a = np.concatenate((a[: start + p], a[end + p :]))


def part_lengths(md: str) -> dict[str, int]:
    """Length of what each CER column compares on a page, normalized as score() compares it."""
    prose, math, code = split(md)
    n_all = len(norm_all(md))
    return {
        "cer_all": n_all,
        "cer_all_others": n_all,
        "cer_blocks": sum(map(len, blocks(md))),
        "cer_text": len(prose),
        "cer_math": len(math),
        "cer_code": len(code),
    }


def weights(pred_md: str, truth_md: str) -> dict[str, int]:
    """What each CER column of a page weighs in the means: the truth's length of that part, so a
    cover page with 30 characters doesn't count as much as a dense one with 4000. A page without
    the part (no math, say) still counts if the reader wrote one anyway (prose as LaTeX, a made-up
    code fence): cer() scores it 100%, weighted by the invented part's length but at most the
    page's truth length, so an invention can't outweigh the page. If neither has the part, the
    page doesn't count there. A blank page (empty truth) weighs 0 everywhere: nothing to cap by."""
    truth, pred = part_lengths(unmark(truth_md)), part_lengths(pred_md)
    return {col: n or min(pred[col], truth["cer_all"]) for col, n in truth.items()}


def weighted(rows: list[dict], col: str) -> float | None:
    """Mean of a column over pages; CER columns weighted by the page's weights()."""
    if col not in WEIGHTED:
        return mean(r.get(col) for r in rows)
    pairs = [
        (r[col], r["_weight"][col]) for r in rows if r.get(col) is not None and r["_weight"][col]
    ]
    total = sum(w for _, w in pairs)
    return sum(x * w for x, w in pairs) / total if total else None


def interval(rows: list[dict], col: str, n: int = 2000) -> tuple[float, float] | None:
    """95% bootstrap interval of the weighted mean: pages drawn with replacement. With few pages
    it is wide; models whose intervals overlap a lot aren't told apart by this pilot."""
    if len(rows) < 2:
        return None
    rng = np.random.default_rng(0)  # fixed: the same table on every run
    means = [
        weighted([rows[i] for i in rng.integers(len(rows), size=len(rows))], col) for _ in range(n)
    ]
    xs = np.array([m for m in means if m is not None])
    return (float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))) if len(xs) else None


def fmt(x, pct=True):
    if x is None:
        return "—"
    return f"{100 * x:.1f}%" if pct else f"{x:.1f}"


# self_conf: the model's own confidence (VLMs: mean token probability, Apple Vision: mean line confidence)
# loops: share of pages that hit the token cap (scored with the loop cut, see cut_loops)
COLS = [
    "cer_all",
    "cer_all_others",
    "cer_blocks",
    "order",
    "cer_text",
    "cer_math",
    "cer_code",
    "words",
    "umlaut_words",
    "seconds",
    "peak_memory_gb",
    "self_conf",
    "loops",
]
WEIGHTED = {"cer_all", "cer_all_others", "cer_blocks", "cer_text", "cer_math", "cer_code"}


def others(cer_all: float | None, run: str, source: str | None) -> float | None:
    """cer_all if the page's truth wasn't drafted from this run's model family, else None."""
    return None if source and family(source) == family(run) else cer_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pages", default="*", help="only pages matching this glob, e.g. 'p*'")
    ap.add_argument(
        "--set",
        choices=["all", *PAGE_SETS],
        default="all",
        help="only dev pages (tuning, few-shot), the holdout (measuring) or the synthetic ones",
    )
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    truths = {p.stem: p.read_text() for p in sorted((PILOT / "truth").glob("*.md"))}
    if not truths:
        raise SystemExit("no ground truth in pilot/truth/")
    sources = read_sources()
    print("| model | pages | " + " | ".join(COLS) + " |")
    print("|" + "---|" * (len(COLS) + 2))
    for run in sorted(p for p in (PILOT / "runs").glob("*") if p.is_dir()):
        rows = []
        for pred in sorted(run.glob("*.md")):
            page = pred.stem
            master = page.split("@")[0]
            truth = truths.get(master)  # dpi/color variants share their master's truth
            if truth is None or not fnmatch.fnmatch(page, args.pages):
                continue
            if args.set != "all" and page_set(master) != args.set:
                continue
            meta_file = run / f"{page}.json"
            meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
            text = pred.read_text()
            loop = bool(meta.get("hit_max_tokens"))
            scored = cut_loops(text) if loop else text
            row = score(scored, truth) | meta
            row["loops"] = float(loop)
            row["_weight"] = weights(scored, truth)
            row["self_conf"] = row.get("mean_token_prob", row.get("mean_line_conf"))
            row["cer_all_others"] = others(row["cer_all"], run.name, sources.get(master))
            rows.append(row)
            if args.verbose:
                print(
                    f"| {run.name}/{page} | 1 | "
                    + " | ".join(
                        fmt(row.get(c), pct=c not in ("seconds", "peak_memory_gb")) for c in COLS
                    )
                    + " |"
                )
        if rows:
            cells = [
                fmt(weighted(rows, c), pct=c not in ("seconds", "peak_memory_gb")) for c in COLS
            ]
            if ci := interval(rows, "cer_all"):
                cells[0] += f" ({100 * ci[0]:.0f}–{100 * ci[1]:.0f})"
            n = sum(r["cer_all_others"] is not None for r in rows)
            i = COLS.index("cer_all_others")
            cells[i] += f" ({n})"
            print(f"| **{run.name}** | {len(rows)} | " + " | ".join(cells) + " |")


def selftest() -> None:
    truth = "# Folgen\nEine Folge heißt **konvergent**, wenn $|a_n - a| < \\epsilon$ gilt.\n"
    assert score(truth, truth) == {
        "cer_all": 0.0,
        "cer_blocks": 0.0,
        "order": None,
        "cer_text": 0.0,
        "cer_math": 0.0,
        "cer_code": None,
        "words": 1.0,
        "umlaut_words": 1.0,
    }
    # spacing-only LaTeX differences don't count; a lost umlaut does
    s = score(
        "# Folgen\nEine Folge heisst konvergent, wenn $\\left| a_n - a \\right| < \\epsilon$ gilt.",
        truth,
    )
    assert s["cer_math"] == 0.0 and s["umlaut_words"] == 0.0 and 0 < (s["cer_text"] or 0) < 0.05, s
    # cer_math: (a, b, equal?) -- spellings that render the same count as equal
    math_cases = [
        (r"\varepsilon \geq 0, \leq", r"\epsilon\ge 0,\le", True),
        (r"2^{\#\mbox{a}}", r"2^{\# \text{a}}", True),
        (r"\geqslant", r"\ge slant", False),  # no partial-command rewrites
        (r"\{x \mid x>0\}", r"\{x | x > 0\}", True),
        # delimiter sizes
        (r"\left( a \right) \big( b \big) \Bigl[ c \Bigr]", r"(a)(b)[c]", True),
        (r"\bigg\{ x \biggm| y \Bigg\}", r"\{x|y\}", True),
        (r"\bigcup_n", r"\bigcup_{n}", True),
        (r"\lvert x \rvert + \lVert v \rVert", r"\vert x\vert + \Vert v\Vert", True),
        (r"\left\| v \right\|", r"\Vert v \Vert", True),
        (r"x \middle| y", r"x | y", True),  # \middle sizes the bar
        (r"\lnot a \land b \lor c", r"\neg a \wedge b \vee c", True),
        (
            r"A \implies B \iff C \impliedby D",
            r"A \Rightarrow B \Leftrightarrow C \Leftarrow D",
            True,
        ),
        (r"A \Longrightarrow B", r"A \Rightarrow B", True),
        (r"1, \cdots, n", r"1, \ldots, n", False),  # dots at another height
        (r"1, \dots, n", r"1, \ldots, n", True),
        (r"1,\dotsc,n \mathellipsis", r"1, ..., n …", True),
        (r"a_1 + \dotsb + a_n", r"a_1 + ⋯ + a_n", True),
        (r"a_1 \dotsm a_n", r"a_1 \cdots a_n", True),
        (r"\vdots \ddots", r"\ldots \ldots", False),  # vertical and diagonal stay
        # braces around one token
        (r"\bigcup_{n} A_{ n }", r"\bigcup_n A_n", True),
        (r"\frac{1}{2} \mathbb{R}^{\infty}", r"\frac12 \mathbb R^\infty", True),
        (r"x_{i}^{2}", r"x_i^2", True),
        (r"x_{10}", r"x_10", False),  # two tokens: the braces matter
        (r"\{a\}", r"\{a\}", True),
        (r"1{,}5", r"1,5", False),  # {,} changes spacing
        # sub/superscript order
        (r"x^2_i", r"x_i^2", True),
        (r"\sum^{n}_{i=1} a", r"\sum_{i=1}^{n} a", True),
        (r"e^{x_{i}^{2}}_{k}", r"e_k^{x_i^2}", True),
        (r"e^{x^2_i}_k", r"e_k^{x_i^2}", True),  # nested in a swapped group
        (r"x^{\{a\}}_{b}", r"x_b^{\{a\}}", True),  # escaped braces inside a group
        (r"x^\alpha_\beta", r"x_\beta^\alpha", True),
        (r"x^2 y_i", r"x_i y^2", False),  # different bases: no swap
    ]
    # sizing commands go, commands that merely start with left/big/mid stay whole
    kept = r"\bigcup\bigoplus\leftarrow\rightarrowtail\midpoint"
    assert norm_math(kept) == kept, norm_math(kept)
    # alignment is layout: aligned lines equal separate formulas; matrix cells keep & and \\\\
    aligned = r"\begin{aligned} a &= b \\ &\Rightarrow c \end{aligned}"
    assert norm_math(aligned) == norm_math(r"a = b \Rightarrow c"), norm_math(aligned)
    assert norm_math(r"a \& b") != norm_math("a b")
    matrix = r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"
    assert norm_math(matrix) != norm_math(r"\begin{pmatrix} 12 34 \end{pmatrix}")
    assert "&" in norm_math(rf"\begin{{aligned}} x &= {matrix} \end{{aligned}}")
    for a, b, equal in math_cases:
        assert (norm_math(a) == norm_math(b)) == equal, (a, b, norm_math(a), norm_math(b))
    # NFD-encoded umlauts (macOS file names, some OCR output) compare equal to NFC
    assert word_recall(unicodedata.normalize("NFD", "Häufungspunkt"), "Häufungspunkt") == 1.0
    # format-free: plain-text math and line breaks still find the prose words
    assert (
        score("Ist f : [a, b] → R\nstetig", "Ist $f: [a,b] \\to \\mathbb{R}$ stetig")["words"]
        == 1.0
    )
    assert score("```py\nx = 1\n```", "```python\nx = 1\n```")["cer_code"] == 0.0
    # code indentation counts by level: 2 vs 4 spaces is equal, a lost level is not
    two = "```\nif a:\n  if b:\n    f()\n\ng()\n```"
    assert score(two, "```\nif a:\n    if b:\n        f()\ng()  \n```")["cer_code"] == 0.0
    assert score(two, "```\nif a:\n\tif b:\n\t\tf()\ng()\n```")["cer_code"] == 0.0
    assert (score("```\nif a:\nf()\n```", "```\nif a:\n  f()\n```")["cer_code"] or 0) > 0
    # a table's separator row is formatting: spacing and alignment colons don't count
    table = "| a | b |\n|---|---|\n| 1 | 2 |"
    assert score("| a | b |\n| :--- | ---: |\n| 1 | 2 |", table)["cer_text"] == 0.0
    assert score("Text - mit Strich", "Text - mit Strich")["cer_text"] == 0.0
    # horizontal rules are layout; dashes inside a line stay text
    for rule in ("---", "***", "_ _ _", "  ----------"):
        assert split(f"a\n\n{rule}\n\nb")[0] == "a b", rule
        assert score(f"a\n\n{rule}\n\nb", "a\n\nb")["cer_all"] == 0.0, rule
    assert split("a -- b ---")[0] == "a -- b ---"
    assert split("- a\n- b")[0] == "- a - b"  # list items aren't rules
    # a loop collapses to one copy, at the end or mid-page; short repetitions stay
    assert cut_loops("Satz 1\n" + "\\(T_3\\)\n" * 300 + "\\(T") == "Satz 1\n\\(T_3\\)"
    assert cut_loops("a " + "x = 1 \\quad " * 40 + "\n\nEnde") == "a x = 1 \\quad\n\nEnde"
    assert (
        cut_loops("| a | a | a | a | a |\n---\nab ab ab") == "| a | a | a | a | a |\n---\nab ab ab"
    )
    # CER means are weighted by truth length; other columns by page
    rows = [
        {"cer_all": 1.0, "words": 1.0, "_weight": {"cer_all": 30}},
        {"cer_all": 0.1, "words": 0.0, "_weight": {"cer_all": 270}},
    ]
    assert abs((weighted(rows, "cer_all") or 0) - 0.19) < 1e-9 and weighted(rows, "words") == 0.5
    lo, hi = interval(rows, "cer_all") or (0, 0)
    assert 0.1 <= lo <= 0.19 <= hi <= 1.0

    def row(pred: str, truth: str) -> dict:
        return score(pred, truth) | {"_weight": weights(pred, truth)}

    # math invented on a math-free page counts at 100%, weighted by its length
    plain, invented = "Jede Folge ist beschränkt.", "$Jede Folge ist beschränkt.$"
    assert row(invented, plain)["cer_math"] == 1.0
    assert weights(invented, plain)["cer_math"] == len("JedeFolgeistbeschränkt.")
    math_page = "Es gilt $a+b$."
    assert weighted([row(math_page, math_page), row(invented, plain)], "cer_math") == 23 / 26
    # neither has math: the page doesn't count there
    assert weights(plain, plain)["cer_math"] == 0 and row(plain, plain)["cer_math"] is None
    assert weighted([row(plain, plain)], "cer_math") is None
    # an invention weighs at most the page's truth length, here 4 characters
    fence = "kurz\n\n```\n" + "\n".join(f"x{i} = {i}" for i in range(50)) + "\n```"
    assert weights(fence, "kurz")["cer_code"] == 4 and row(fence, "kurz")["cer_code"] == 1.0
    # same rule for cer_blocks (a figure-only truth has no blocks); a blank page counts nowhere
    assert weights("Erfunden", "[FIGURE: Skizze]")["cer_blocks"] == len("Erfunden")
    assert not any(weights("Erfundener Text", "").values())
    # a stray $ doesn't swap prose and math beyond its paragraph
    assert split("Preis 5$ pro Stück\n\nDann $x^2$ gilt") == (
        "Preis 5$ pro Stück Dann gilt",
        "x^2",
        "",
    )
    # a single letter in math is prose; anything more stays math
    assert split("$R$ wird zerlegt in \\(a\\) und $R_1$") == ("R wird zerlegt in a und", "R_1", "")
    assert score("$X$ ist super key von $R$", "X ist super key von R")["cer_text"] == 0.0
    assert norm_inline("für alle $a$ in $R_1$") == "für alle a in $R_1$"
    # quote styles are equal, double and single apart
    assert score('"gutes" Design', "„gutes“ Design")["cer_text"] == 0.0
    assert score("‚gut‘ und »gut«", "'gut' und \"gut\"")["cer_text"] == 0.0
    assert score("'gut'", '"gut"')["cer_text"] != 0.0
    assert split("$$\na\n+ b\n$$")[1] == "a+b"  # display math over lines, no blank one
    # words and umlaut_words both search the whole output, German words in \text{} included
    s = score("$\\text{für alle } n$", "für alle $n$")
    assert s["words"] == s["umlaut_words"] == 1.0, s
    # a loop far longer than the truth scores 100%, not thousands
    assert score("ab " * 1000, "ab")["cer_all"] == 1.0
    # numbering: circled, "1.", "1)" and "(1)" are equal; a different number is not
    circled = "① Laplace\n② Poisson, aus ② folgt"
    assert score(circled, "1. Laplace\n2) Poisson, aus (2) folgt")["cer_text"] == 0.0
    assert score("(1) Laplace", "1. Laplace")["cer_text"] == 0.0
    assert (score("③ Laplace", "1. Laplace")["cer_text"] or 0) > 0
    assert (score("- Laplace", "1. Laplace")["cer_text"] or 0) > 0  # a lost number still counts
    # blocks: order costs nothing in cer_blocks, only in order; merges and splits aren't charged twice
    a = "Eine Folge heißt konvergent, wenn sie einen Grenzwert hat."
    b = "Jede konvergente Folge ist beschränkt."
    c = "$$\\lim_{n \\to \\infty} a_n = a$$"
    page = f"{a}\n\n{b}\n\n{c}"
    assert block_scores(page, page) == (0.0, 1.0)
    assert block_scores(f"{c}\n\n{b}\n\n{a}", page) == (0.0, 0.0)  # reversed
    assert (score(f"{c}\n\n{b}\n\n{a}", page)["cer_all"] or 0) > 0.5  # plain CER pays for it
    assert block_scores(f"{a} {b}\n\n{c}", page)[0] == 0.0  # two blocks written as one
    assert block_scores(f"{a}\n\nJede konvergente\n\nFolge ist beschränkt.\n\n{c}", page)[0] == 0.0
    wrong = block_scores(f"{b}\n\n{a.replace('Folge', 'Folqe')}\n\n{c}", page)
    assert (
        0 < (wrong[0] or 0) < 0.02 and wrong[1] is not None and wrong[1] < 1
    )  # a wrong char counts
    assert (block_scores(f"{a}\n\n{c}", page)[0] or 0) > 0.3  # a missing block counts in full
    assert (block_scores(f"{page}\n\nErfundener Absatz.", page)[0] or 0) > 0  # so does an extra one
    loop = "\n\n".join(
        ["- Wiederholung"] * 200
    )  # far too many blocks: no merge search, still scored
    assert block_scores(f"{page}\n\n{loop}", page)[0] == 1.0
    assert blocks("```\nx = 1\n\ny = 2\n```\n\nText") == [
        "x = 1\ny = 2",
        "Text",
    ]  # code stays whole
    # figure placeholders, with or without a description, are not prose
    assert score("Text\n\n[FIGURE]", "Text\n\n[FIGURE: DFA mit q_0]")["cer_text"] == 0.0
    # math in a figure description counts nowhere but cer_all, also where parts stay in place
    assert split("Es gilt $a^2$.\n\n[FIGURE: Graph, $x$-Achse]")[:2] == ("Es gilt .", "a^2")
    assert norm_inline("[FIGURE: Graph, $x$-Achse] Ende") == "Ende"
    # pages drafted from the same family don't count for cer_all_others
    assert others(0.1, "qwen3-vl-8b", "qwen3-vl-8b") is None
    assert others(0.1, "paddleocr-vl+layout", "paddleocr-vl@0.5") is None
    assert others(0.1, "qwen3-vl-8b", "glm-ocr") == 0.1
    assert others(0.1, "qwen3-vl-8b", None) == 0.1
    # table separator rows of any width are the same for cer_all
    padded = "| a        | b |\n|----------|---|\n| 1        | 2 |"
    assert score("| a | b |\n|---|---|\n| 1 | 2 |", padded)["cer_all"] == 0.0
    # guess markers: the guess is scored like plain text, math inside included; [?] stays
    assert unmark("[?Ereignisse] und [?$[a,b]$], [?] bleibt, [?offen") == (
        "Ereignisse und $[a,b]$, [?] bleibt, [?offen"
    )
    assert unmark(r"[?$\{x\]$]") == r"$\{x\]$"
    guessed = "| hypergeom. | [?$m \\cdot \\frac{r}{n}$] |"
    assert score("| hypergeom. | $m \\cdot \\frac{r}{n}$ |", guessed) == score(
        "| hypergeom. | $m \\cdot \\frac{r}{n}$ |", guessed.replace("[?", "").replace("$]", "$")
    )
    assert (score("Ereignisse", "[?]")["cer_all"] or 0) > 0
    print("selftest ok")


if __name__ == "__main__":
    main()
