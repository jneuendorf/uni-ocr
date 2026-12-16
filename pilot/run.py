"""Run one OCR model over all pilot scans.

    uv run python -m pilot.run MODEL [--pages GLOB] [--force] [--layout [--layout-conf C]]   # or: just run MODEL
    uv run python -m pilot.run --selftest   # OTSL and HTML table conversion, --pages matching

Inputs (pilot/scans/): images, and PDFs. Everything is first turned upright by its text
direction (Apple Vision, pipeline/pages.py) into pilot/cache/. A PDF page becomes pilot/cache/<pdf>-p001.png:
its embedded images at their own resolution, each turned upright, stacked in reading order.
Images in pilot/masters/ (400 dpi, color) become dpi/color variants
pilot/cache/<name>@300-gray.png etc. for the scan-settings experiment. Cached files are
reused until their source changes.

Writes pilot/runs/<MODEL>/<page>.md (transcription) and <page>.json (time, tokens,
peak memory, token-probability stats). Pages that already have output are skipped.
"""

import argparse
import fnmatch
import json
import math
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, NamedTuple

from pilot.doclang import doclang_to_markdown
from pilot.quirks import fingerprint, fix_output
from pipeline.pages import (
    BLANK_MAX_INK,
    VisionFailed,
    fresh,
    ink_pixels,
    pdf_pages,
    upright_image,
    vision_lines,
)

PILOT = Path(__file__).parent

PROMPT_GENERIC = (
    "Transcribe this page of handwritten German lecture notes (math / computer science) "
    "into Markdown. Keep the original German spelling exactly; do not translate, correct "
    "or summarize. Write math as LaTeX: inline $...$, display $$...$$. Write code in "
    "fenced code blocks, preserving indentation. For drawings, write [FIGURE: short "
    "description]. Output only the transcription."
)


class Model(NamedTuple):
    repo: str  # Hugging Face repo
    # Pinned commit: a repo can change under its name, and runs must stay comparable.
    # Bump it on purpose (and re-run) when a newer upload should be tested.
    revision: str
    license: str  # of the weights, as stated on the model card
    prompt: str  # specialist models expect their own task prompt
    # > 0: no trusted MLX build exists, so the original weights are converted to MLX at this many
    # bits on first use, into pilot/models/<key>-<bits>bit (see model_path); 16: not quantized (bf16)
    convert_bits: int = 0
    # True: the model writes DocLang (whole page, its own layout), kept as <page>.doclang and
    # converted to Markdown by pilot/doclang.py
    doclang: bool = False


# OvisOCR3's own task prompts (prompts/*.txt in its repo at the pinned revision, Apache-2.0)
OVIS_MARKDOWN = (
    "Extract all readable content from the image in natural human reading order and output the "
    "result as a single Markdown document. For charts or images, represent them using an HTML "
    'image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, '
    "right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. "
    "Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. "
    "Preserve the original text without translation or paraphrasing."
)
OVIS_PLAIN = """Read all the text in the image. Directly output the content.

Rules:
1. Preserve the original text exactly without translation, paraphrasing, correction, or completion.
2. Follow the natural human reading order.
3. Output plain text only. Use spaces and line breaks only to preserve text separation and reading order.
4. Do not output Markdown, HTML, JSON, bounding boxes, category labels, explanations, or code fences."""
OVIS_FORMULA = """Recognize and transcribe every mathematical expression in the image as LaTeX. Directly output the formula content.

Rules:
1. Preserve every visible symbol, operator, delimiter, superscript, subscript, accent, matrix row, alignment, and line break without translation, paraphrasing, correction, completion, or omission.
2. Wrap each standalone or display expression as `$$ ... $$`.
3. If multiple standalone expressions are visible, output one `$$ ... $$` block per expression in natural reading order, separated by a single line break.
4. Use one decoded backslash for a LaTeX command and two decoded backslashes for a LaTeX row break. JSON serialization may escape these backslashes on disk, but the decoded target must retain valid LaTeX semantics.
5. Output formula content only. Do not output prose, explanations, translations, Markdown code fences, HTML, document-level table markup, or JSON."""


# key -> model. The licenses of the code around them: docs/tools.md.
MODELS = {
    "paddleocr-vl": Model(
        "mlx-community/PaddleOCR-VL-1.8-4bit",
        "295df1ae23f3cc1a4a92b87b0faca592713a2620",
        "Apache-2.0",
        "OCR:",
    ),
    "glm-ocr": Model(
        "mlx-community/GLM-OCR-4bit",
        "97f587506984cc92fa69b2694b4128e53db6b081",
        "MIT",
        "Text Recognition:",
    ),
    "qwen3-vl-4b": Model(
        "mlx-community/Qwen3-VL-4B-Instruct-4bit",
        "2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b",
        "Apache-2.0",
        PROMPT_GENERIC,
    ),
    "qwen3-vl-8b": Model(
        "mlx-community/Qwen3-VL-8B-Instruct-4bit",
        "defcdea7cc7a4b0858fea563cbbce171d328e457",
        "Apache-2.0",
        PROMPT_GENERIC,
    ),
    # only community MLX builds of unknown origin exist, so it's converted from the original
    "ovisocr3": Model(
        "ATH-MaaS/OvisOCR3",
        "5836ee09721235682afe7229595b688e7ba750bb",
        "Apache-2.0",
        OVIS_MARKDOWN,
        convert_bits=4,
    ),
    # 8-bit builds of the sub-1B models: at 4-bit small models lose more than large ones, and they
    # are compared with Qwen3-VL at 4-bit and Granite-Docling at bf16
    "paddleocr-vl-8bit": Model(
        "mlx-community/PaddleOCR-VL-1.8-8bit",
        "4c7db27f2445ca044fd9fca33096ad1e1733e166",
        "Apache-2.0",
        "OCR:",
    ),
    "glm-ocr-8bit": Model(
        "mlx-community/GLM-OCR-8bit",
        "350a346bea43468bcd202abb833f7d32e9a17237",
        "MIT",
        "Text Recognition:",
    ),
    "ovisocr3-8bit": Model(
        "ATH-MaaS/OvisOCR3",
        "5836ee09721235682afe7229595b688e7ba750bb",
        "Apache-2.0",
        OVIS_MARKDOWN,
        convert_bits=8,
    ),
    # full precision (bf16), what the small models were trained in: does 8-bit still lose anything?
    "paddleocr-vl-bf16": Model(
        "mlx-community/PaddleOCR-VL-1.8-bf16",
        "219fa00947a7e8b1af42acf87fe7ad0ab0c29198",
        "Apache-2.0",
        "OCR:",
    ),
    "glm-ocr-bf16": Model(
        "mlx-community/GLM-OCR-bf16",
        "24f15402e83baa0a80eeeaecf5480e172abc6f2e",
        "MIT",
        "Text Recognition:",
    ),
    "ovisocr3-bf16": Model(
        "ATH-MaaS/OvisOCR3",
        "5836ee09721235682afe7229595b688e7ba750bb",
        "Apache-2.0",
        OVIS_MARKDOWN,
        convert_bits=16,
    ),
    # the best reader at 8-bit (~12 GB peak); bf16 (17.5 GB of weights) doesn't fit 24 GB
    "qwen3-vl-8b-8bit": Model(
        "mlx-community/Qwen3-VL-8B-Instruct-8bit",
        "a0093b9b5fda6f76ddd4a462c6830ae7c4fe47ec",
        "Apache-2.0",
        PROMPT_GENERIC,
    ),
    # official MLX build (bf16); reads whole pages only, layout included
    "granite-docling": Model(
        "ibm-granite/granite-docling-v2-500m-mlx",
        "b0962ae8a2958cd3a77047935711409c9c8ebddd",
        "Apache-2.0",
        "<doclang>",
        doclang=True,
    ),
}
VISION = "apple-vision"  # macOS text recognizer (reader C for text), not an MLX model

# --layout: PP-DocLayoutV3 finds the blocks, each block is read with the task prompt for its kind.
# mlx-vlm converts this raw checkpoint while loading, so no conversion step is needed.
LAYOUT_REPO = "PaddlePaddle/PP-DocLayoutV3_safetensors"
LAYOUT_REVISION = "e4f489dc536556fc1be02b973ba06756e0d4a2ac"  # Apache-2.0
# Minimum detection score. mlx-vlm's default 0.5 drops most handwritten blocks (they score 0.3-0.5,
# printed ones higher): on handwritten pilot pages 0.5 found 0-3 blocks, 0.3 found nearly every line.
LAYOUT_CONF = 0.3
# Token cap per layout block. On the pilot pages normal blocks needed at most ~400 tokens; a block
# that hits the cap is a repetition loop (the model repeats one line until stopped), so it's cut
# early and flagged `hit_max_tokens` in the page's .json for review.
BLOCK_MAX_TOKENS = 1000
LABEL_KIND = {  # PP-DocLayoutV3 label -> kind; everything else is "text"
    "formula": "formula",
    "table": "table",
    "chart": "chart",
    "image": "figure",
    "algorithm": "code",
    "doc_title": "title",
    "paragraph_title": "title",
    "number": "page_number",  # left out, like in the truth
}
LAYOUT_CACHE = 2  # bump when page_blocks keeps or drops other boxes, so cached layouts are redone
PRECISION_RE = re.compile(r"-(?:\d+bit|bf16)$")  # "glm-ocr-bf16" uses glm-ocr's task prompts
TASK_PROMPTS = {  # the specialists' own task prompts per kind; other models use their MODELS prompt
    "paddleocr-vl": {
        "text": "OCR:",
        "title": "OCR:",
        "code": "OCR:",
        "formula": "Formula Recognition:",
        "table": "Table Recognition:",
        "chart": "Chart Recognition:",
    },
    "glm-ocr": {
        "text": "Text Recognition:",
        "title": "Text Recognition:",
        "code": "Text Recognition:",
        "formula": "Formula Recognition:",
        "table": "Table Recognition:",
        "chart": "Text Recognition:",
    },
    "ovisocr3": {
        "text": OVIS_PLAIN,
        "title": OVIS_PLAIN,
        "code": OVIS_PLAIN,
        "formula": OVIS_FORMULA,
        "table": OVIS_MARKDOWN,
        "chart": OVIS_MARKDOWN,
    },
}

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
CACHE = PILOT / "cache"
VARIANT_DPI = (400, 300, 200)


def read_apple_vision(scan: Path) -> tuple[str, dict[str, Any]]:
    """Plain text lines, top to bottom (input is already upright). No Markdown, no LaTeX:
    Vision can't read math, so cer_math is meaningless for it; cer_text and umlaut_words count."""
    from PIL import Image

    lines = sorted(vision_lines(Image.open(scan)), key=lambda o: (-o.topLeft().y, o.topLeft().x))
    conf = [o.topCandidates_(1)[0].confidence() for o in lines]
    text = "\n".join(o.topCandidates_(1)[0].string() for o in lines)
    return text, {
        "lines": len(lines),
        "mean_line_conf": sum(conf) / len(conf) if conf else None,
        "min_line_conf": min(conf, default=None),
    }


def variants(master: Path) -> list[Path]:
    """Lower-dpi and gray versions of a 400 dpi color master, for the scan-settings experiment."""
    from PIL import Image

    outs = []
    for dpi in VARIANT_DPI:
        for mode, tag in (("RGB", "color"), ("L", "gray")):
            out = CACHE / f"{master.stem}@{dpi}-{tag}.png"
            outs.append(out)
            if fresh(out, master):
                continue
            im = Image.open(master)
            src_dpi = round(im.info.get("dpi", (400,))[0])
            im = im.convert(mode)
            if dpi != src_dpi:  # area-averaging approximates a scanner sampling at lower dpi
                im = im.resize(
                    (round(im.width * dpi / src_dpi), round(im.height * dpi / src_dpi)),
                    Image.Resampling.BOX,
                )
            out.parent.mkdir(exist_ok=True)
            im.save(out, dpi=(dpi, dpi))
    return outs


def selected(src: Path, page: Path, pattern: str) -> bool:
    """--pages matches a page name (p-test-p001), as in eval and truth, or a scan file (p-test.pdf)."""
    return fnmatch.fnmatch(page.stem, pattern) or fnmatch.fnmatch(src.name, pattern)


def inputs(pattern: str) -> list[Path]:
    """Upright pages of all scans and master variants that match `pattern` (see selected())."""
    pages: list[tuple[Path, Path]] = []
    for p in sorted((PILOT / "scans").glob("*")):
        if p.suffix.lower() == ".pdf":
            pages += [(p, q) for q in pdf_pages(p, CACHE)]
        elif p.suffix.lower() in IMAGE_EXT:
            pages.append((p, upright_image(p, CACHE)))
    for p in sorted((PILOT / "masters").glob("*")):
        if p.suffix.lower() in IMAGE_EXT:
            pages += [(p, q) for q in variants(upright_image(p, CACHE))]
    return [q for p, q in pages if selected(p, q, pattern)]


def converted_dir(key: str) -> Path:
    m = MODELS[key]
    return PILOT / "models" / f"{key}-{m.revision[:12]}-{m.convert_bits}bit"


def model_path(key: str) -> tuple[str, str | None]:
    """Where mlx-vlm loads model `key` from, and the revision to ask for (None: local folder).

    A model with `convert_bits` is converted from its pinned original on first use; the folder
    name carries the revision, so bumping it converts again instead of reusing old weights.
    """
    m = MODELS[key]
    if not m.convert_bits:
        return m.repo, m.revision
    out = converted_dir(key)
    if not (out / "config.json").exists():
        from mlx_vlm.convert import convert

        print(f"converting {m.repo} to MLX ({m.convert_bits}-bit) into {out.relative_to(PILOT)}")
        if m.convert_bits >= 16:
            convert(m.repo, str(out), dtype="bfloat16", revision=m.revision)
        else:
            convert(m.repo, str(out), quantize=True, q_bits=m.convert_bits, revision=m.revision)
    return str(out), None


def layout_model():
    from pathlib import Path as _P

    from huggingface_hub import snapshot_download
    from mlx_vlm.utils import load_model

    model: Any = load_model(_P(snapshot_download(LAYOUT_REPO, revision=LAYOUT_REVISION)))
    model.eval()
    return model


def contained(inner: list[float], outer: list[float]) -> float:
    """Share of `inner`'s area inside `outer` (boxes [y0, x0, y1, x1])."""
    h = min(inner[2], outer[2]) - max(inner[0], outer[0])
    w = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return max(h, 0) * max(w, 0) / area if area > 0 else 0.0


def page_blocks(scan: Path, model, conf: float) -> list[dict[str, Any]]:
    """Layout blocks of a page in reading order, cached as cache/<page>.layout.json, plus a box
    overlay cache/<page>.layout.png for a visual check and one crop per block in cache/<page>/.
    Boxes lying mostly (>= 80%) inside a bigger box are dropped: the detector reports inline
    formulas as separate boxes inside their paragraph, and they must not be read twice. Boxes
    inside an image are kept: an image isn't read, and on handwriting the detector draws them
    around text too.
    Another `conf` than the default gets its own files (<page>@<conf>.layout.json, crops in
    cache/<page>@<conf>/), so runs at different thresholds don't overwrite each other's crops.
    The cache is redone when the scan changed."""
    from PIL import Image, ImageDraw

    stem = scan.stem + ("" if conf == LAYOUT_CONF else f"@{conf:g}")
    cache = CACHE / f"{stem}.layout.json"
    if fresh(cache, scan):
        cached = json.loads(cache.read_text())
        if isinstance(cached, dict) and (cached.get("conf"), cached.get("v")) == (
            conf,
            LAYOUT_CACHE,
        ):
            return cached["blocks"]
    im = Image.open(scan).convert("RGB")
    found = sorted(model.detect(im, conf=conf), key=lambda b: -area(b["bbox"]))
    blocks = [
        b
        for i, b in enumerate(found)
        if not any(
            contained(b["bbox"], a["bbox"]) >= 0.8 and a["label"] != "image" for a in found[:i]
        )
    ]
    blocks.sort(key=lambda b: b["reading_order"])
    crops = CACHE / stem
    crops.mkdir(parents=True, exist_ok=True)
    for old in crops.glob("*.png"):
        old.unlink()
    pad = 0.01  # 1% of the page around each box, so strokes at the edge aren't cut
    overlay = im.copy()
    draw = ImageDraw.Draw(overlay)
    for n, b in enumerate(blocks, 1):
        y0, x0, y1, x1 = (v / 1000 for v in b["bbox"])
        box = (
            round(max(x0 - pad, 0) * im.width),
            round(max(y0 - pad, 0) * im.height),
            round(min(x1 + pad, 1) * im.width),
            round(min(y1 + pad, 1) * im.height),
        )
        b["kind"] = LABEL_KIND.get(b["label"], "text")
        b["crop"] = str(crops / f"b{n:02}-{b['kind']}.png")
        im.crop(box).save(b["crop"])
        draw.rectangle(box, outline="red", width=3)
        draw.text((box[0] + 4, box[1] + 2), f"{n} {b['label']} {b['score']:.2f}", fill="red")
    overlay.save(CACHE / f"{stem}.layout.png")
    cache.write_text(
        json.dumps({"conf": conf, "v": LAYOUT_CACHE, "blocks": blocks}, indent=2) + "\n"
    )
    print(f"{scan.name}: {len(blocks)} blocks ({len(found) - len(blocks)} nested dropped)")
    return blocks


def area(b: list[float]) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


OTSL_CELL = re.compile(r"<(fcel|ecel|lcel|ucel|xcel)>")


def otsl_to_markdown(otsl: str) -> str:
    """A table in OTSL (PaddleOCR-VL's `Table Recognition:` output) as a Markdown table.
    Rows end with <nl>; each cell starts with a tag: fcel = filled, ecel = empty, and lcel/ucel/xcel
    = merged with the cell left / above / both. Markdown can't merge cells, so merged ones stay empty.
    The first row becomes the header."""
    rows = []
    for line in otsl.split("<nl>"):
        parts = OTSL_CELL.split(line)  # [before, tag, content, tag, content, ...]
        cells = [
            (content.strip() if tag == "fcel" else "").replace("|", "\\|")
            for tag, content in zip(parts[1::2], parts[2::2], strict=True)
        ]
        if cells:
            rows.append(cells)
    return markdown_table(rows) if rows else otsl.strip()


def markdown_table(rows: list[list[str]]) -> str:
    """Rows of cell texts as a Markdown table; the first row is the header, short rows are padded."""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(r) + " |" for r in rows]
    lines.insert(1, "|" + " --- |" * width)
    return "\n".join(lines)


HTML_TABLE = re.compile(r"<table\b.*?</table>", re.DOTALL | re.IGNORECASE)


class _HTMLTable(HTMLParser):
    """Collects the cells of one HTML table. Spanned cells repeat as empty cells, like OTSL's."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.below: dict[int, int] = {}  # column -> rows still covered by a rowspan from above
        self.cell: list[str] | None = None
        self.colspan = 1

    def _skip_covered(self) -> None:
        row = self.rows[-1]
        while self.below.get(len(row), 0) > 0:
            self.below[len(row)] -= 1
            row.append("")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            self._skip_covered()
            self.cell = []
            self.colspan = int(a.get("colspan") or 1)
            rowspan = int(a.get("rowspan") or 1)
            for c in range(len(self.rows[-1]), len(self.rows[-1]) + self.colspan):
                if rowspan > 1:
                    self.below[c] = rowspan - 1
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self.cell is not None:
            text = " ".join("".join(self.cell).split()).replace("|", "\\|")
            self.rows[-1] += [text] + [""] * (self.colspan - 1)
            self.cell = None
        elif tag == "tr" and self.rows:
            self._skip_covered()

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell.append(data)


def html_tables_to_markdown(text: str) -> str:
    """Each HTML table in `text` (GLM-OCR's `Table Recognition:` output) as a Markdown table."""

    def convert(m: re.Match[str]) -> str:
        p = _HTMLTable()
        p.feed(m.group(0))
        rows = [r for r in p.rows if r]
        return markdown_table(rows) if rows else m.group(0)

    return HTML_TABLE.sub(convert, text)


def to_markdown(kind: str, text: str) -> str:
    """One block's reading as Markdown, so pages assemble like the whole-page outputs."""
    text = text.strip()
    if kind == "figure":
        return "[FIGURE]"
    if kind == "page_number":
        return ""
    if kind == "table" and OTSL_CELL.search(text):
        return otsl_to_markdown(text)
    if kind == "table" and HTML_TABLE.search(text):
        return html_tables_to_markdown(text)
    if kind == "title":
        return "# " + text.lstrip("# ")
    if kind == "code":
        return text if text.startswith("```") else f"```\n{text}\n```"
    if kind == "formula":
        body = text
        for a, b in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
            if body.startswith(a) and body.endswith(b) and len(body) >= len(a) + len(b):
                body = body[len(a) : len(body) - len(b)].strip()
                break
        return f"$$\n{body}\n$$"
    return text


def token_prob_stats(logprobs: list[float]) -> dict[str, float]:
    if not logprobs:
        return {}
    probs = sorted(math.exp(lp) for lp in logprobs)
    return {
        "mean_token_prob": sum(probs) / len(probs),
        "min_token_prob": probs[0],
        "p05_token_prob": probs[int(0.05 * (len(probs) - 1))],
    }


def chosen_logprob(token, logprobs) -> float | None:
    if logprobs is None:
        return None
    try:  # full-vocabulary vector: pick the sampled token
        return float(logprobs[token].item()) if logprobs.size > 1 else float(logprobs.item())
    except AttributeError, TypeError, IndexError:
        return None


def selftest() -> None:
    otsl = "<fcel>a<fcel>b|c<nl><fcel>$x$<ecel><nl><fcel>long<lcel><nl><ucel><fcel>z<nl>"
    want = """\
| a | b\\|c |
| --- | --- |
| $x$ |  |
| long |  |
|  | z |"""
    assert otsl_to_markdown(otsl) == want, otsl_to_markdown(otsl)
    assert to_markdown("page_number", "12") == ""
    pdf, page = Path("p-test.pdf"), Path("cache/p-test-p001.png")
    assert all(selected(pdf, page, g) for g in ("*", "p-test*", "p-test.pdf", "p-test-p001"))
    assert not selected(pdf, page, "p-test-p002")
    html = (
        '<table class="t"><thead><tr><th>a</th><th colspan="2">b|c</th></tr></thead>'
        '<tbody><tr><td rowspan="2">x &amp; y</td><td>1</td><td>2<br>3</td></tr>'
        "<tr><td>4</td><td>5</td></tr></tbody></table>"
    )
    want = """\
| a | b\\|c |  |
| --- | --- | --- |
| x & y | 1 | 2 3 |
|  | 4 | 5 |"""
    assert to_markdown("table", "Text\n" + html) == "Text\n" + want, to_markdown("table", html)
    assert to_markdown("table", "| a |\n|---|") == "| a |\n|---|"  # Markdown passes through
    assert to_markdown("text", "<fcel>x") == "<fcel>x"  # only tables are converted
    print("selftest ok")


def main() -> None:
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=[*MODELS, VISION])
    ap.add_argument(
        "--pages",
        default="*",
        help="glob over page names (p-test-p001) or scan files (p-test.pdf), e.g. '00*'",
    )
    ap.add_argument("--force", action="store_true", help="re-run pages that have output")
    ap.add_argument(
        "--read-blank",
        action="store_true",
        help=f"also read pages with at most {BLANK_MAX_INK} ink pixels (otherwise: empty output)",
    )
    ap.add_argument("--max-tokens", type=int, default=6000, help="cap per page (whole-page mode)")
    ap.add_argument(
        "--block-max-tokens",
        type=int,
        default=BLOCK_MAX_TOKENS,
        help=f"--layout: cap per block (default {BLOCK_MAX_TOKENS}); a block hitting it is flagged",
    )
    ap.add_argument(
        "--layout",
        action="store_true",
        help="detect blocks first and read each with its task prompt (output: runs/<model>+layout)",
    )
    ap.add_argument(
        "--layout-conf",
        type=float,
        default=LAYOUT_CONF,
        help=f"--layout: minimum detection score (default {LAYOUT_CONF}); "
        "another value writes to runs/<model>+layout@<conf>",
    )
    args = ap.parse_args()
    if args.layout and args.model == VISION:
        ap.error("--layout needs an MLX model")
    if args.layout and args.model in MODELS and MODELS[args.model].doclang:
        ap.error(f"{args.model} finds the layout itself; run it without --layout")
    if args.layout_conf != LAYOUT_CONF and not args.layout:
        ap.error("--layout-conf needs --layout")

    try:
        scans = inputs(args.pages)
    except VisionFailed as e:  # cached inputs and finished pages are kept, so a rerun resumes
        sys.exit(f"{e}. Rerun to continue; if it repeats, restart the Mac (Neural Engine service).")
    mode = ""
    if args.layout:
        mode = "+layout" + ("" if args.layout_conf == LAYOUT_CONF else f"@{args.layout_conf:g}")
    out_dir = PILOT / "runs" / (args.model + mode)
    out_dir.mkdir(parents=True, exist_ok=True)

    def done(scan: Path) -> bool:
        if not (out_dir / f"{scan.stem}.md").exists():
            return False
        if not args.read_blank:
            return True
        meta = out_dir / f"{scan.stem}.json"  # a page skipped as blank is read now
        return not (meta.exists() and json.loads(meta.read_text()).get("blank"))

    todo = [p for p in scans if args.force or not done(p)]
    if not todo:
        print(f"nothing to do ({len(scans)} scans, all done for {args.model})")
        return
    if not args.read_blank:
        from PIL import Image

        unread = []
        for scan in todo:
            ink = ink_pixels(Image.open(scan))
            if ink > BLANK_MAX_INK:
                unread.append(scan)
                continue
            meta = {"model": args.model, "seconds": 0, "blank": True, "ink_pixels": ink}
            (out_dir / f"{scan.stem}.md").write_text("")
            (out_dir / f"{scan.stem}.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"{scan.name}: blank ({ink} ink pixels), not read")
        todo = unread
        if not todo:
            return

    if args.model == VISION:
        for scan in todo:
            t0 = time.perf_counter()
            try:
                out, meta = read_apple_vision(scan)
            except VisionFailed as e:
                sys.exit(f"{e} on {scan.name}. Rerun to continue (finished pages are skipped).")
            meta = {"model": args.model, "seconds": round(time.perf_counter() - t0, 2), **meta}
            (out_dir / f"{scan.stem}.md").write_text(out + "\n")
            (out_dir / f"{scan.stem}.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"{scan.name}: {meta['seconds']}s, {meta['lines']} lines")
        return

    import mlx.core as mx
    from mlx_vlm.generate import stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load

    spec = MODELS[args.model]
    repo, revision, prompt = spec.repo, spec.revision, spec.prompt
    path, path_revision = model_path(args.model)
    loaded, processor = load(path, revision=path_revision)
    # mlx-vlm's annotations don't match its own return types and know nothing of model-specific
    # methods (Granite-Docling's predict_fine_route), so treat these as Any
    model: Any = loaded
    proc: Any = processor
    templates: dict[str, Any] = {}

    def generate(task: str, image: str, max_tokens: int) -> tuple[str, list[float], Any]:
        if task not in templates:
            templates[task] = apply_chat_template(processor, model.config, task, num_images=1)
        kwargs: dict[str, Any] = {}
        if spec.doclang:  # Granite-Docling's density router: more vision tokens for dense pages
            from PIL import Image

            tiles = proc.image_processor(Image.open(image), return_tensors="np")
            kwargs["fine_route"] = model.predict_fine_route(
                mx.array(tiles["pixel_values"]), mx.array(tiles["pixel_attention_mask"])
            ).item()
        text, lps, last = [], [], None
        for r in stream_generate(
            model,
            proc,
            templates[task],
            image=image,
            max_tokens=max_tokens,
            temperature=0.0,
            **kwargs,
        ):
            text.append(r.text)
            lp = chosen_logprob(r.token, r.logprobs)
            if lp is not None:
                lps.append(lp)
            last = r
        return "".join(text).strip(), lps, last

    layout = layout_model() if args.layout else None
    for scan in todo:
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        if layout is None:
            out, lps, last = generate(prompt, str(scan), args.max_tokens)
            prompt_tokens = last.prompt_tokens if last else 0
            gen_tokens = last.generation_tokens if last else 0
            hit_max = gen_tokens >= args.max_tokens
            extra: dict[str, Any] = {"prompt": prompt}
            if spec.doclang:
                (out_dir / f"{scan.stem}.doclang").write_text(out + "\n")
                out, valid = doclang_to_markdown(out)
                if not valid:
                    extra["doclang_invalid"] = True
        else:
            parts, lps, blocks = [], [], []
            prompt_tokens = gen_tokens = 0
            hit_max = False
            for b in page_blocks(scan, layout, args.layout_conf):
                kind = b["kind"]
                if kind in ("figure", "page_number"):
                    parts.append(to_markdown(kind, ""))
                    blocks.append({**b, "text": "", "seconds": 0})
                    continue
                task = TASK_PROMPTS.get(PRECISION_RE.sub("", args.model), {}).get(kind, prompt)
                tb = time.perf_counter()
                text, block_lps, last = generate(task, b["crop"], args.block_max_tokens)
                parts.append(to_markdown(kind, text))
                lps += block_lps
                n = last.generation_tokens if last else 0
                prompt_tokens += last.prompt_tokens if last else 0
                gen_tokens += n
                block_hit = n >= args.block_max_tokens
                hit_max |= block_hit
                blocks.append(
                    {
                        **b,
                        "text": text,  # raw reading, before to_markdown
                        "task": task,
                        "seconds": round(time.perf_counter() - tb, 2),
                        "generated_tokens": n,
                        "hit_max_tokens": block_hit,
                        **token_prob_stats(block_lps),
                    }
                )
            out = "\n\n".join(p for p in parts if p)
            extra = {
                "layout": LAYOUT_REPO,
                "layout_revision": LAYOUT_REVISION,
                "layout_conf": args.layout_conf,
                "blocks": blocks,
            }
        out = fix_output(fingerprint(spec.repo, spec.convert_bits), out)  # pilot/quirks.py
        secs = time.perf_counter() - t0
        meta = {
            "model": args.model,
            "repo": repo,
            "revision": revision,
            **({"converted_bits": spec.convert_bits} if spec.convert_bits else {}),
            "seconds": round(secs, 2),
            "prompt_tokens": prompt_tokens,
            "generated_tokens": gen_tokens,
            "hit_max_tokens": hit_max,
            "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
            **token_prob_stats(lps),
            **extra,
        }
        (out_dir / f"{scan.stem}.md").write_text(out + "\n")
        (out_dir / f"{scan.stem}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(
            f"{scan.name}: {secs:.1f}s, {gen_tokens} tok, {meta['peak_memory_gb']} GB, "
            f"mean p={meta.get('mean_token_prob', float('nan')):.3f}"
        )


if __name__ == "__main__":
    main()
