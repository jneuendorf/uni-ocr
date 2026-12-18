"""Model-specific output fixes, kept apart so a reader can be swapped without touching the pipeline.

Each fix belongs to the models whose fingerprint matches its pattern. The fingerprint is the
Hugging Face repo, plus `@<bits>bit` for a model converted locally (pilot.run.Model.convert_bits):

    mlx-community/Qwen3-VL-8B-Instruct-8bit
    ATH-MaaS/OvisOCR3@8bit

Patterns are fnmatch globs, so a fix can target every build of a model (`mlx-community/Qwen3-VL-*`)
or one quantization only. Generic conversions (OTSL/HTML tables per layout block, DocLang) stay in
pilot.run and pilot.doclang: they depend on the output format, not on the model.

Stored outputs of older runs can be brought up to date (fixes are idempotent):

    uv run python -m pilot.quirks --apply      # rewrites pilot/runs/*/<page>.md in place
    uv run python -m pilot.quirks --selftest
"""

import argparse
import fnmatch
import json
import re
from collections.abc import Callable
from pathlib import Path

PILOT = Path(__file__).parent

# Qwen3-VL sometimes wraps the whole page in a ```markdown fence: no code block, just packaging
PAGE_FENCE_RE = re.compile(r"\A\s*```(?:markdown|md)[ \t]*\n(.*?)(?:\n```[ \t]*)?\s*\Z", re.DOTALL)
# OvisOCR3 references figures as image crops of its own page coordinates
IMG_TAG = re.compile(r'<img src="images/bbox_[\d_]+\.jpg"\s*/?>')
# TexTeller writes text boxes KaTeX doesn't know; \text is the same upright text
TEXT_BOX_RE = re.compile(r"\\[mh]box(?![a-zA-Z])")


def unwrap_page(text: str) -> str:
    """The page without an outer ```markdown fence (also when a loop cut off the closing one)."""
    m = PAGE_FENCE_RE.match(text)
    return m.group(1) if m else text


def figure_tags(text: str) -> str:
    return IMG_TAG.sub("[FIGURE]", text)


def html_tables(text: str) -> str:
    from pilot.run import html_tables_to_markdown  # pilot.run imports this module

    return html_tables_to_markdown(text)


def text_boxes(text: str) -> str:
    r"""\mbox/\hbox -> \text, the dialect the pipeline stores."""
    return TEXT_BOX_RE.sub(r"\\text", text).strip()


Fix = Callable[[str], str]
QUIRKS: list[tuple[str, list[Fix]]] = [
    ("mlx-community/Qwen3-VL-*", [unwrap_page]),
    ("ATH-MaaS/OvisOCR3*", [figure_tags, html_tables]),
    ("OleehyO/TexTeller", [text_boxes]),
]


def fingerprint(repo: str, convert_bits: int = 0) -> str:
    return f"{repo}@{convert_bits}bit" if convert_bits else repo


def fixes_for(fp: str) -> list[Fix]:
    return [fix for pattern, fixes in QUIRKS if fnmatch.fnmatchcase(fp, pattern) for fix in fixes]


def fix_output(fp: str, text: str) -> str:
    """A model's raw output with its known quirks fixed."""
    for fix in fixes_for(fp):
        text = fix(text)
    return text


def apply_to_runs() -> None:
    """Re-apply the fixes to every stored page output, from the model recorded in its .json."""
    changed = 0
    for meta_file in sorted((PILOT / "runs").glob("*/*.json")):
        md = meta_file.with_suffix(".md")
        meta = json.loads(meta_file.read_text())
        if not md.exists() or "repo" not in meta:  # Apple Vision has no repo and no quirks
            continue
        fp = fingerprint(meta["repo"], meta.get("converted_bits", 0))
        text = md.read_text()
        fixed = fix_output(fp, text.rstrip("\n")) + "\n"
        if fixed != text:
            md.write_text(fixed)
            changed += 1
            print(f"{md.relative_to(PILOT)}: fixed ({fp})")
    print(f"{changed} output(s) changed")


def selftest() -> None:
    fenced = "```markdown\n# T\n\n```\nx = 1\n```\n```\n"
    assert unwrap_page(fenced) == "# T\n\n```\nx = 1\n```", unwrap_page(fenced)
    assert unwrap_page("```markdown\n# T\nloop loop") == "# T\nloop loop"  # cut off: no closing
    assert unwrap_page("```\nx = 1\n```") == "```\nx = 1\n```"  # a real code block stays
    assert text_boxes(r" 2^{\# \mbox{Tm}\cdot\hbox {x}} ") == r"2^{\# \text{Tm}\cdot\text {x}}"
    assert text_boxes(r"\mboxed") == r"\mboxed"  # only the whole command
    # fingerprints: every Qwen3-VL build, OvisOCR3 at any conversion, nothing for others
    qwen = fingerprint("mlx-community/Qwen3-VL-8B-Instruct-8bit")
    assert fix_output(qwen, "```markdown\n# T\n```") == "# T"
    ovis = fingerprint("ATH-MaaS/OvisOCR3", 8)
    assert ovis == "ATH-MaaS/OvisOCR3@8bit"
    assert fix_output(ovis, 'a <img src="images/bbox_1_2_3_4.jpg" /> b') == "a [FIGURE] b"
    assert (
        fix_output("mlx-community/GLM-OCR-4bit", "```markdown\n# T\n```") == "```markdown\n# T\n```"
    )
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="fix the stored outputs in pilot/runs")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.apply:
        apply_to_runs()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
