"""Compare model transcriptions against hand-made ground truth.

    just eval                 # summary table, one row per model
    just eval -v              # plus one row per page
    just eval --pages 'p*'    # only pages matching the glob, e.g. without the synthetic 000*
    uv run python -m pilot.eval --selftest

Ground truth: pilot/truth/<page>.md, also used for variants <page>@300-gray etc. (Markdown, math as $...$ / $$...$$, code fenced).
Model output: pilot/runs/<model>/<page>.md (+ .json from run.py).
Lower CER is better; 0 = perfect, 100% = as bad as it gets (capped: a repetition loop on a page with
little text would otherwise score thousands of percent and swamp the mean of all pages).

A truth page drafted from a reader's output keeps some of that reader's choices (line breaks, what
sits inside $...$, small slips missed while correcting), so that reader scores too well on it.
cer_all_others is cer_all on only the pages whose truth was drafted from another model family
(pilot/truth/SOURCES.txt; pages without an entry count as others'), with the page count in
parentheses. If a reader wins there as well, its lead is not an artifact of the drafts.
"""

import argparse
import fnmatch
import json
import re
import unicodedata
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from pilot.truth import family, read_sources

PILOT = Path(__file__).parent

MATH_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\[(.+?)\\\]|\\\((.+?)\\\)", re.DOTALL)
CODE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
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


# LaTeX that changes spacing/sizing but not meaning
MATH_NOISE_RE = re.compile(r"\\(left|right|displaystyle|textstyle|[,;:! ]|quad|qquad)|\s+")


# Spellings that map to one canonical form; applied longest-first.
# \ge/\geq, \le/\leq, \ne/\neq, \to/\rightarrow, \lbrace/\{ are true aliases (LaTeX's fontmath.ltx:
# \let\ge=\geq), so they cannot change meaning. \varepsilon/\epsilon, \varphi/\phi and \dfrac/\tfrac are
# glyph/size variants of the same symbol: ignored when *scoring*; the pipeline keeps the author's variant.
# \mbox/\hbox/\textrm put upright text in a formula just like \text (TexTeller writes \mbox).
MATH_SYNONYMS = {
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


def norm_math(m: str) -> str:
    for k in sorted(MATH_SYNONYMS, key=len, reverse=True):
        m = re.sub(re.escape(k) + r"(?![a-zA-Z])", lambda _, v=MATH_SYNONYMS[k]: v, m)
    return MATH_NOISE_RE.sub("", m)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def split(md: str) -> tuple[str, str, str]:
    """-> (prose, math, code); each part normalized for comparison."""
    md = unicodedata.normalize("NFC", md)
    code = " ".join(CODE_RE.findall(md))
    md = CODE_RE.sub(" ", md)
    math = " ".join(next(g for g in m.groups() if g is not None) for m in MATH_RE.finditer(md))
    prose = norm_numbering(MATH_RE.sub(" ", md))
    prose = re.sub(r"\[FIGURE(?::[^\]]*)?\]", " ", prose)  # figure stubs aren't text
    prose = re.sub(r"[#*_>|`]", "", prose)  # markdown syntax; delete, don't leave a space
    return norm(prose), norm_math(math), norm(code)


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


def score(pred_md: str, truth_md: str) -> dict[str, float | None]:
    (pp, pm, pc), (tp, tm, tc) = split(pred_md), split(truth_md)
    return {
        "cer_all": cer(norm(pred_md), norm(truth_md)),
        "cer_text": cer(pp, tp),
        "cer_math": cer(pm, tm),
        "cer_code": cer(pc, tc),
        "words": word_recall(pred_md, tp),
        "umlaut_words": word_recall(pp, tp, umlaut_only=True),
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, pct=True):
    if x is None:
        return "—"
    return f"{100 * x:.1f}%" if pct else f"{x:.1f}"


# self_conf: the model's own confidence (VLMs: mean token probability, Apple Vision: mean line confidence)
COLS = [
    "cer_all",
    "cer_all_others",
    "cer_text",
    "cer_math",
    "cer_code",
    "words",
    "umlaut_words",
    "seconds",
    "peak_memory_gb",
    "self_conf",
]


def others(cer_all: float | None, run: str, source: str | None) -> float | None:
    """cer_all if the page's truth wasn't drafted from this run's model family, else None."""
    return None if source and family(source) == family(run) else cer_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pages", default="*", help="only pages matching this glob, e.g. 'p*'")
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
            meta = run / f"{page}.json"
            row = score(pred.read_text(), truth) | (
                json.loads(meta.read_text()) if meta.exists() else {}
            )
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
                fmt(mean(r.get(c) for r in rows), pct=c not in ("seconds", "peak_memory_gb"))
                for c in COLS
            ]
            n = sum(r["cer_all_others"] is not None for r in rows)
            i = COLS.index("cer_all_others")
            cells[i] += f" ({n})"
            print(f"| **{run.name}** | {len(rows)} | " + " | ".join(cells) + " |")


def selftest() -> None:
    truth = "# Folgen\nEine Folge heißt **konvergent**, wenn $|a_n - a| < \\epsilon$ gilt.\n"
    assert score(truth, truth) == {
        "cer_all": 0.0,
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
    assert norm_math(r"\varepsilon \geq 0, \leq") == norm_math(r"\epsilon\ge 0,\le")
    assert norm_math(r"2^{\#\mbox{a}}") == norm_math(r"2^{\# \text{a}}")
    assert norm_math(r"\geqslant") != norm_math(r"\ge slant")  # no partial-command rewrites
    # NFD-encoded umlauts (macOS file names, some OCR output) compare equal to NFC
    assert word_recall(unicodedata.normalize("NFD", "Häufungspunkt"), "Häufungspunkt") == 1.0
    # format-free: plain-text math and line breaks still find the prose words
    assert (
        score("Ist f : [a, b] → R\nstetig", "Ist $f: [a,b] \\to \\mathbb{R}$ stetig")["words"]
        == 1.0
    )
    assert score("```py\nx = 1\n```", "```python\nx = 1\n```")["cer_code"] == 0.0
    # a loop far longer than the truth scores 100%, not thousands
    assert score("ab " * 1000, "ab")["cer_all"] == 1.0
    # numbering: circled, "1.", "1)" and "(1)" are equal; a different number is not
    circled = "① Laplace\n② Poisson, aus ② folgt"
    assert score(circled, "1. Laplace\n2) Poisson, aus (2) folgt")["cer_text"] == 0.0
    assert score("(1) Laplace", "1. Laplace")["cer_text"] == 0.0
    assert (score("③ Laplace", "1. Laplace")["cer_text"] or 0) > 0
    assert (score("- Laplace", "1. Laplace")["cer_text"] or 0) > 0  # a lost number still counts
    # figure placeholders, with or without a description, are not prose
    assert score("Text\n\n[FIGURE]", "Text\n\n[FIGURE: DFA mit q_0]")["cer_text"] == 0.0
    # pages drafted from the same family don't count for cer_all_others
    assert others(0.1, "qwen3-vl-8b", "qwen3-vl-8b") is None
    assert others(0.1, "paddleocr-vl+layout", "paddleocr-vl@0.5") is None
    assert others(0.1, "qwen3-vl-8b", "glm-ocr") == 0.1
    assert others(0.1, "qwen3-vl-8b", None) == 0.1
    print("selftest ok")


if __name__ == "__main__":
    main()
