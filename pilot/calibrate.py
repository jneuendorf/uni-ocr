"""Calibrate the accept thresholds: which layout blocks could skip review.

    just calibrate paddleocr-vl+layout                           # token probability only (T1)
    just calibrate paddleocr-vl+layout --with glm-ocr+layout     # plus agreement (T2)
    just calibrate RUN --target 0.02 --signal p05 --tolerance 0
    uv run python -m pilot.calibrate --selftest

Each block of a layout run (the "blocks" in pilot/runs/<run>/<page>.json) claims the span of its
page's ground truth it reads best (fewest edits, after the eval's normalization), and no two blocks
claim the same text. Blocks that read some unclaimed span within --tolerance claim first, longest
first: a long match is unambiguous, a short one could fit anywhere, and a reading with errors must
not take the text of one that reads it right. The others follow, longest first.
Truth text no block claimed was read by nobody: a reading that stops early or skips its first
line matches what it kept exactly and leaves the rest over. Its letters and digits count as omitted
by each block whose span it touches, if it lies in a truth block (blank-line separated) that block
reads part of, or anywhere when the block reads across truth blocks. A truth block nobody read
anything of is a layout miss, not a reader's omission, and charges no block (see omitted()).
A block counts as wrong if it hit the token limit (a loop) or its edits plus omitted characters
exceed --tolerance (a share of its length; default 0: any). The table of all blocks, with why each
wrong one is wrong, goes to pilot/cache/blocks-<run>.csv. A block is accepted if its token
probability (--signal) is at least T1 and, with --with, its similarity to the second reader's
reading of the same crop is at least T2.

Thresholds only count where the data vouches for them: among the blocks they accept, the one-sided
95% upper bound of the false-accept rate (Clopper-Pearson) must stay at or below --target. With
few blocks that bound is high, so the thresholds come out strict or accept nothing, and they
loosen as blocks pile up (from about 150 correct blocks of a kind for 2%). Of the allowed
thresholds, the pair that accepts the most blocks wins.

Dev pages (scans named dev*.pdf, pilot.truth.page_set) choose the thresholds and the holdout
measures them. A kind with too few dev blocks to vouch for the target on its own is fit on all
pages instead, and its rates are cross-validated: each page is scored with thresholds fit on the
other pages only, so the reported rates are never measured on the pages that chose them.
Synthetic test pages never count. Background: docs/adaptation.md, section 1.
"""

import argparse
import csv
import heapq
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.stats import beta

from pilot.eval import cut_loops, norm_inline, unmark
from pilot.run import CACHE, PILOT, to_markdown
from pilot.truth import page_of, page_set

RUNS = PILOT / "runs"
TRUTH = PILOT / "truth"
SIGNALS = {"p05": "p05_token_prob", "mean": "mean_token_prob", "min": "min_token_prob"}
SKIPPED_KINDS = {"figure", "page_number"}  # nothing read: always reviewed (figures) or dropped
CONFIDENCE = 0.95
# T2 candidates: similarity to the second reader, 0.50 to 1.00 (identical) in steps of 0.02
AGREEMENT_GRID = [round(0.5 + 0.02 * i, 2) for i in range(26)]
# claimed truth text: above any code point, so it matches no character of a later reading
TAKEN = np.uint32(0xFFFFFFFF)
# eval's figure stub; dropped before norm_inline, which splits math out first and so keeps a stub
# with math in its description
FIGURE_RE = re.compile(r"\[FIGURE(?::[^\]]*)?\]")


@dataclass
class Block:
    page: str
    kind: str
    name: str  # crop file name, e.g. b03-formula.png: the same crop in every run of one layout
    signal: float
    agreement: float  # 1.0 without --with
    cer: float  # (edits + omitted letters and digits) / reading length
    why: str  # why it counts as wrong, e.g. "edits+omission"; "" if it's right

    @property
    def wrong(self) -> bool:
        return bool(self.why)


def codes(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32)


def edit_row(query: np.ndarray, text: np.ndarray, free_start: bool = True) -> np.ndarray:
    """Fewest edits that turn query into text[k:j], for every end j; k is free (any start) or 0."""
    idx = np.arange(len(text) + 1, dtype=np.int64)
    prev = np.zeros_like(idx) if free_start else idx.copy()
    for i, ch in enumerate(query, 1):
        cur = np.empty_like(prev)
        cur[0] = i
        cur[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (text != ch))
        # insertions along the row: cur[j] = min over k <= j of cur[k] + (j - k)
        prev = np.minimum.accumulate(cur - idx) + idx
    return prev


def best_span(query: str, text: np.ndarray) -> tuple[int, int, int]:
    """-> (edits, start, end) of the span of text that query reads with the fewest edits
    (semi-global alignment: the span may start and end anywhere, at no cost). Ties go to the last
    place and the widest span: an end that may as well be misread isn't left unread."""
    q = codes(query)
    row = edit_row(q, text)
    edits = int(row.min())
    end = int(np.flatnonzero(row == edits)[-1])
    back = edit_row(q[::-1], text[:end][::-1], free_start=False)  # the same alignment, backwards
    return edits, end - int(np.flatnonzero(back == edits)[-1]), end


def truth_text(md: str) -> tuple[str, np.ndarray]:
    """The page's truth normalized like the blocks, and per character the index of its truth
    block (separated by blank lines, a fenced code block stays whole, as in eval's cer_blocks).
    Figure descriptions are dropped: no block reads them (figures are skipped)."""
    parts, cur, fence = [], [], False
    for line in FIGURE_RE.sub(" ", md).splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        if fence or line.strip():
            cur.append(line)
        else:
            parts.append("\n".join(cur))
            cur = []
    parts = [p for p in map(norm_inline, parts + ["\n".join(cur)]) if p]
    text = " ".join(parts)
    return text, np.repeat(np.arange(len(parts)), [len(p) + 1 for p in parts])[: len(text)]


def omitted(truth: str, part: np.ndarray, spans: list[tuple[int, int, int]]) -> list[int]:
    """Per span: the letters and digits no span covers that touch it, in the same truth block or,
    if the span reaches across truth blocks, in any. Text between two spans counts for both, as
    either may have dropped it. Only letters and digits count: where the truth and a reader put a
    period after a formula, a list dash or a math delimiter is convention, not reading.
    A truth block nothing covers is most likely outside every layout box: the pipeline's
    uncovered-ink check sends it to review as an orphan block (docs/review.md), so it charges no
    neighbour, which would count right readings wrong for the detector's miss. Limit: a block whose
    crop held two truth blocks but that read only one looks the same."""
    content = np.array([c.isalnum() for c in truth], dtype=bool)
    covered = np.zeros(len(truth), dtype=np.int8)
    for _, s, e in spans:
        covered[s:e] = 1
    edges = np.diff(np.concatenate(([1], covered, [1])))
    gaps = zip(np.flatnonzero(edges == -1), np.flatnonzero(edges == 1), strict=True)  # unread
    across = [len(np.unique(part[s:e][content[s:e]])) > 1 for _, s, e in spans]
    out = [0] * len(spans)
    for i, j in gaps:
        for k, (_, s, e) in enumerate(spans):
            if s < e and (e == i or s == j):
                near = part[i - 1] if e == i else part[j]
                out[k] += int((content[i:j] & ((part[i:j] == near) | across[k])).sum())
    return out


def match_page(readings: list[str], truth_md: str, tolerance: float) -> list[tuple[int, int]]:
    """-> (edits, omitted letters and digits) per reading of one page's blocks: each claims the
    unclaimed span it reads best, in the order the module docstring gives."""
    truth, part = truth_text(truth_md)
    text = codes(truth).copy()
    spans = [(0, 0, 0)] * len(readings)
    queue = [(False, -len(r), i) for i, r in enumerate(readings)]  # (late, longest first, block)
    heapq.heapify(queue)
    while queue:
        late, size, i = heapq.heappop(queue)
        edits, start, end = best_span(readings[i], text)
        if not late and edits > tolerance * -size:
            heapq.heappush(queue, (True, size, i))  # reads no unclaimed span: after those that do
            continue
        spans[i] = (edits, start, end)
        text[start:end] = TAKEN
    omits = omitted(truth, part, spans)
    return [(edits, n) for (edits, _, _), n in zip(spans, omits, strict=True)]


def why_wrong(edits: int, omits: int, size: int, loop: bool, tolerance: float) -> str:
    """Why a block of `size` characters counts as wrong, "" if it doesn't: loop (it hit the token
    limit), edits, omission."""
    if not loop and edits + omits <= tolerance * size:
        return ""
    return "+".join(why for why, n in [("loop", loop), ("edits", edits), ("omission", omits)] if n)


def upper_bound(wrong: int, n: int, confidence: float = CONFIDENCE) -> float:
    """One-sided upper confidence bound of the error rate, given `wrong` errors in n blocks."""
    if n == 0 or wrong >= n:
        return 1.0
    return float(beta.ppf(confidence, wrong + 1, n - wrong))


def min_blocks(target: float, confidence: float = CONFIDENCE) -> int:
    """Fewest blocks, all correct, whose upper bound reaches the target (149 for 2%)."""
    return math.ceil(math.log(1 - confidence) / math.log(1 - target))


@dataclass
class Fit:
    t1: float
    t2: float
    accepted: int
    wrong: int
    bound: float


def accepted(blocks: list[Block], t1: float, t2: float) -> tuple[int, int]:
    """-> (accepted blocks, wrong among them)."""
    acc = [b for b in blocks if b.signal >= t1 and b.agreement >= t2]
    return len(acc), sum(b.wrong for b in acc)


def fit(blocks: list[Block], target: float, use_agreement: bool) -> Fit | None:
    """The thresholds that accept the most blocks while the upper bound of the false-accept rate
    stays within target; ties go to the stricter pair. None if no pair qualifies."""
    if not blocks:
        return None
    s = np.array([b.signal for b in blocks])
    a = np.array([b.agreement for b in blocks])
    w = np.array([b.wrong for b in blocks])
    t2s = AGREEMENT_GRID if use_agreement else [0.0]
    best: Fit | None = None
    for t2 in t2s:
        for t1 in np.unique(s):
            acc = (s >= t1) & (a >= t2)
            n, k = int(acc.sum()), int(w[acc].sum())
            bound = upper_bound(k, n)
            if bound > target:
                continue
            cand = Fit(float(t1), float(t2), n, k, bound)
            if best is None or (n, t1, t2) > (best.accepted, best.t1, best.t2):
                best = cand
    return best


@dataclass
class Result:
    kind: str
    dev: int
    holdout: int
    mode: str  # how the rates were measured
    thresholds: Fit | None  # to use from now on; None: review every block of this kind
    measured: int  # blocks the rates below are measured on
    accepted: int
    wrong: int


def calibrate_kind(kind: str, blocks: list[Block], target: float, use_agreement: bool) -> Result:
    dev = [b for b in blocks if page_set(b.page) == "dev"]
    hold = [b for b in blocks if page_set(b.page) == "holdout"]
    if len(dev) >= min_blocks(target):
        f = fit(dev, target, use_agreement)
        n, k = accepted(hold, f.t1, f.t2) if f else (0, 0)
        return Result(kind, len(dev), len(hold), "dev → holdout", f, len(hold), n, k)
    pool = dev + hold
    pages = sorted({b.page for b in pool})
    n = k = 0
    for page in pages:  # leave one page out: its blocks are scored by the other pages' fit
        f = fit([b for b in pool if b.page != page], target, use_agreement)
        if f:
            dn, dk = accepted([b for b in pool if b.page == page], f.t1, f.t2)
            n, k = n + dn, k + dk
    mode = f"cross-validated, {len(pages)} pages"
    return Result(
        kind, len(dev), len(hold), mode, fit(pool, target, use_agreement), len(pool), n, k
    )


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def block_md(b: dict) -> str:
    return norm_inline(to_markdown(b["kind"], b.get("text", "")))


def read_blocks(run: str, other: str | None, signal: str, tolerance: float) -> list[Block]:
    truths = {p.stem: unmark(p.read_text()) for p in TRUTH.glob("*.md")}
    out = []
    for meta_file in sorted((RUNS / run).glob("*.json")):
        page = page_of(meta_file.stem)
        if meta_file.stem != page or page not in truths or page_set(page) == "synthetic":
            continue  # dpi/color variants would count a page twice
        meta = load_json(meta_file)
        if "blocks" not in meta:
            raise SystemExit(f"{run} is no layout run (no blocks in {meta_file.name})")
        theirs = {}
        if other:
            other_meta = load_json(RUNS / other / meta_file.name)
            if other_meta and other_meta.get("layout_conf") != meta.get("layout_conf"):
                raise SystemExit(f"{run} and {other} used different layout confidences")
            theirs = {Path(b["crop"]).name: block_md(b) for b in other_meta.get("blocks", [])}
        kept, readings = [], []
        for b in meta["blocks"]:
            if b["kind"] in SKIPPED_KINDS:
                continue
            mine = block_md(b)
            if b.get("hit_max_tokens"):
                mine = norm_inline(to_markdown(b["kind"], cut_loops(b.get("text", ""))))
            if mine:
                kept.append(b)
                readings.append(mine)
        matches = match_page(readings, truths[page], tolerance)
        for b, mine, (edits, omits) in zip(kept, readings, matches, strict=True):
            name = Path(b["crop"]).name
            agreement = 1.0
            if other:
                agreement = Levenshtein.normalized_similarity(mine, theirs.get(name, ""))
            loop = bool(b.get("hit_max_tokens"))
            out.append(
                Block(
                    page=page,
                    kind=b["kind"],
                    name=name,
                    signal=float(b.get(SIGNALS[signal], 0.0)),
                    agreement=agreement,
                    cer=(edits + omits) / len(mine),
                    why=why_wrong(edits, omits, len(mine), loop, tolerance),
                )
            )
    return out


def write_csv(path: Path, blocks: list[Block]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        cols = ["page", "set", "kind", "block", "signal", "agreement", "cer", "wrong", "why"]
        out.writerow(cols)
        for b in blocks:
            out.writerow(
                [b.page, page_set(b.page), b.kind, b.name]
                + [f"{b.signal:.4f}", f"{b.agreement:.4f}", f"{b.cer:.4f}", int(b.wrong), b.why]
            )


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def report(results: list[Result], target: float, use_agreement: bool) -> None:
    need = min_blocks(target)
    print(f"Target: false accepts ≤ {pct(target)} at {CONFIDENCE:.0%} confidence ", end="")
    print(f"(needs ≥ {need} correct blocks of a kind before any is accepted).\n")
    cols = ["kind", "dev", "holdout", "rates from", "T1"]
    cols += ["T2"] if use_agreement else []
    cols += ["accepted", "false accepts", "upper bound", "review rate"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in results:
        f = r.thresholds
        t = [f"{f.t1:.3f}" if f else "review all"] + ([f"{f.t2:.3f}" if f else "—"] * use_agreement)
        fa = pct(r.wrong / r.accepted) if r.accepted else "—"
        bound = pct(upper_bound(r.wrong, r.accepted)) if r.accepted else "—"
        review = pct(1 - r.accepted / r.measured) if r.measured else "—"
        cells = [r.kind, str(r.dev), str(r.holdout), f"{r.mode} ({r.measured} blocks)", *t]
        cells += [str(r.accepted), fa, bound, review]
        print("| " + " | ".join(cells) + " |")
    print(
        "\naccepted, false accepts, review rate: on the holdout, or cross-validated where a kind "
        "has too few dev blocks.\nT1/T2 are fit on dev pages, or on all pages if cross-validated: "
        "provisional until the spot checks confirm them (docs/review.md)."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="a layout run, e.g. paddleocr-vl+layout")
    ap.add_argument("--with", dest="other", help="second reader (a layout run, same confidence)")
    ap.add_argument("--signal", choices=SIGNALS, default="p05", help="token probability per block")
    ap.add_argument("--target", type=float, default=0.02, help="highest false-accept rate")
    ap.add_argument("--tolerance", type=float, default=0.0, help="share of a block that may differ")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.run:
        ap.error("which run? e.g. just calibrate paddleocr-vl+layout")
    blocks = read_blocks(args.run, args.other, args.signal, args.tolerance)
    if not blocks:
        raise SystemExit(f"no blocks of {args.run} on pages with ground truth")
    table = CACHE / f"blocks-{args.run}{'+' + args.other if args.other else ''}.csv"
    write_csv(table, blocks)
    kinds = sorted({b.kind for b in blocks})
    use_agreement = bool(args.other)
    results = [
        calibrate_kind(k, [b for b in blocks if b.kind == k], args.target, use_agreement)
        for k in kinds
    ]
    report(results, args.target, use_agreement)
    print(f"Blocks: {table.relative_to(PILOT.parent)}")


def selftest() -> None:
    assert best_span("Folge", codes("Eine Folge heißt")) == (0, 5, 10)
    assert best_span("Folgen", codes("Eine Folge heißt"))[0] == 1
    assert best_span("Folgx", codes("Eine Folge heißt")) == (1, 5, 10)  # not (1, 5, 9)
    assert best_span("Reihe", codes("")) == (5, 0, 0)
    text, part = truth_text("Satz 1\n\n[FIGURE: Skizze, $x$-Achse]\n\n```\na\n\nb\n```\nc")
    assert text == "Satz 1 a\nb c" and part.tolist() == [0] * 7 + [1] * 5, (text, part)

    # a reading that stops early or skips its first line leaves text next to it that no block
    # read: wrong, though it reads a span of the truth exactly (edits, omitted letters)
    line1, line2 = "Jede konvergente Folge ist beschränkt.", "Die Umkehrung gilt nicht."
    para = f"{line1}\n{line2}"
    assert match_page([line1[:22]], para, 0) == [(0, 34)]
    assert match_page([line2], "Andere Zeile.\n\n" + para, 0) == [(0, 33)]
    # two blocks that together read the paragraph: both right, in whichever order
    assert match_page([line2, line1], para, 0) == [(0, 0), (0, 0)]
    # a truth block no block read anything of is a layout miss: its neighbours stay right ...
    page = f"Folgen\n\nEin Absatz, den keine Box enthält.\n\n{para}"
    assert match_page(["Folgen", f"{line1} {line2}"], page, 0) == [(0, 0), (0, 0)]
    # ... unless a neighbour reads across truth blocks: it may have dropped a whole one at its end
    assert match_page(["Folgen Ein Absatz, den keine Box enthält."], page, 0) == [(0, 54)]
    # a short block can't claim text a longer one reads, but does find its own place
    sentence = "Nach Satz 1 gilt das."
    assert match_page([sentence, "Satz 1"], sentence, 0)[1][0] > 0
    assert match_page([sentence, "Satz 1"], f"Satz 1\n\n{sentence}", 0) == [(0, 0), (0, 0)]
    # a reading with errors claims after the exact ones, so it can't take their text
    readings = ["Radius eins.", "Der Kries hat Radius eins."]
    exact, misread = match_page(readings, "Der Kreis hat Radius eins.", 0)
    assert exact == (0, 0) and misread[0] > 0, (exact, misread)
    assert why_wrong(0, 0, 10, False, 0) == "" and why_wrong(0, 0, 10, True, 0) == "loop"
    assert why_wrong(2, 3, 10, False, 0) == "edits+omission"
    assert why_wrong(0, 1, 20, False, 0.1) == ""  # within --tolerance

    assert min_blocks(0.02) == 149 and upper_bound(0, 149) <= 0.02 < upper_bound(0, 148)
    assert upper_bound(0, 0) == 1.0 and upper_bound(1, 10) > 0.1

    def blk(page: str, signal: float, wrong: bool, agreement: float = 1.0) -> Block:
        why = "edits" if wrong else ""
        return Block(page, "text", "b01-text.png", signal, agreement, float(wrong), why)

    # 200 correct confident blocks and 20 wrong unsure ones: T1 separates them
    good = [blk(f"dev-p{i % 10:03d}", 0.9, False) for i in range(200)]
    bad = [blk(f"dev-p{i % 10:03d}", 0.3, True) for i in range(20)]
    f = fit(good + bad, 0.02, use_agreement=False)
    assert f and f.t1 == 0.9 and (f.accepted, f.wrong) == (200, 0), f
    # too few blocks to vouch for 2%: nothing is accepted
    assert fit(good[:100], 0.02, use_agreement=False) is None
    # agreement as the second signal: equally confident, but the wrong blocks disagree
    mixed = [blk("dev-p001", 0.9, False, 1.0)] * 200 + [blk("dev-p001", 0.9, True, 0.4)] * 20
    f = fit(mixed, 0.02, use_agreement=True)
    assert f and f.t2 == 1.0 and f.wrong == 0, f
    # dev pages fit, the holdout measures; with too few dev blocks: cross-validated over pages
    hold = [blk(f"p-test-p{i % 5:03d}", 0.9, False) for i in range(50)]
    r = calibrate_kind("text", good + bad + hold, 0.02, use_agreement=False)
    assert r.mode == "dev → holdout" and (r.measured, r.accepted, r.wrong) == (50, 50, 0), r
    r = calibrate_kind("text", hold, 0.02, use_agreement=False)
    assert r.mode.startswith("cross-validated") and r.thresholds is None and r.accepted == 0, r
    print("selftest ok")


if __name__ == "__main__":
    main()
