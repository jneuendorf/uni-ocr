"""Run one OCR model over all pilot scans.

    uv run pilot/run.py MODEL [--pages GLOB] [--force]

Inputs (pilot/scans/): images, and PDFs. Everything is first turned upright by its text
direction (Apple Vision) into pilot/cache/. A PDF page becomes pilot/cache/<pdf>-p001.png:
its embedded images at their own resolution, each turned upright, stacked in reading order.
Images in pilot/masters/ (400 dpi, color) become dpi/color variants
pilot/cache/<name>@300-gray.png etc. for the scan-settings experiment. Cached files are
reused until their source changes.

Writes pilot/runs/<MODEL>/<page>.md (transcription) and <page>.json (time, tokens,
peak memory, token-probability stats). Pages that already have output are skipped.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

PILOT = Path(__file__).parent

PROMPT_GENERIC = (
    "Transcribe this page of handwritten German lecture notes (math / computer science) "
    "into Markdown. Keep the original German spelling exactly; do not translate, correct "
    "or summarize. Write math as LaTeX: inline $...$, display $$...$$. Write code in "
    "fenced code blocks, preserving indentation. For drawings, write [FIGURE: short "
    "description]. Output only the transcription."
)

# key -> (Hugging Face repo, prompt). Specialist models expect their own task prompt.
# ponytail: whole-page prompts only; the specialists' real mode (layout model + per-block
# crops, e.g. pp_doclayout_v3 in mlx-vlm) is the next pilot step once scans exist.
# Granite-Docling emits DocTags, not Markdown: run it via the `docling` CLI and drop its
# Markdown into pilot/runs/granite-docling/ instead.
MODELS = {
    "paddleocr-vl": ("mlx-community/PaddleOCR-VL-1.8-4bit", "OCR:"),
    "glm-ocr": ("mlx-community/GLM-OCR-4bit", "Text Recognition:"),
    "qwen3-vl-4b": ("mlx-community/Qwen3-VL-4B-Instruct-4bit", PROMPT_GENERIC),
    "qwen3-vl-8b": ("mlx-community/Qwen3-VL-8B-Instruct-4bit", PROMPT_GENERIC),
}
VISION = "apple-vision"  # macOS text recognizer (reader C for text), not an MLX model

# --layout: PP-DocLayoutV3 finds the blocks, each block is read with the task prompt for its kind.
# mlx-vlm converts this raw checkpoint while loading, so no conversion step is needed.
LAYOUT_REPO = "PaddlePaddle/PP-DocLayoutV3_safetensors"
LABEL_KIND = {  # PP-DocLayoutV3 label -> kind; everything else is "text"
    "formula": "formula",
    "table": "table",
    "chart": "chart",
    "image": "figure",
    "algorithm": "code",
    "doc_title": "title",
    "paragraph_title": "title",
}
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
}

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
CACHE = PILOT / "cache"
VARIANT_DPI = (400, 300, 200)


def fresh(out: Path, src: Path) -> bool:
    return out.exists() and out.stat().st_mtime >= src.stat().st_mtime


def image_dpi(img) -> float:
    """Pixels per inch of a placed PDF image. pdfium's own metadata is wrong for rotated
    images, so measure the transform: its (a, b) / (c, d) columns are the drawn width / height
    vectors in points."""
    w, h = img.get_px_size()
    a, b, c, d, _, _ = img.get_matrix().get()
    return max(w / math.hypot(a, b), h / math.hypot(c, d)) * 72


VISION_TIMEOUT_S = 60  # a page takes ~0.15 s; the first request per machine can take ~45 s


class VisionFailed(RuntimeError):
    """Apple Vision returned an error. Seen on the development Mac (2026-12-10): a Neural Engine runtime error
    (e5rtError 13) on every request, after long GPU model runs; memory was not low."""


class VisionStuck(VisionFailed):
    """Apple Vision didn't answer in time. Seen once: it waited forever on a Neural Engine reply."""


def vision_lines(im, timeout: float = VISION_TIMEOUT_S) -> list[Any]:
    """Apple Vision text lines (accurate mode, German first) as observations.

    The request runs on a daemon thread so a Neural Engine hang can't block the run: after
    `timeout` seconds the request is cancelled and VisionStuck raised. A stuck thread is left
    behind (it can't be killed) but doesn't keep the process from exiting. A Vision error raises
    VisionFailed: returning no lines would silently mean "no text" (upright, empty transcription)."""
    import importlib
    import io
    import threading

    import objc

    # pyobjc generates these modules at runtime, so type checkers can't see their members: use Any
    vision: Any = importlib.import_module("Vision")
    foundation: Any = importlib.import_module("Foundation")

    buf = io.BytesIO()
    im.convert("RGB").save(buf, "PNG")
    req = vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLanguages_(["de-DE", "en-US"])
    handler = vision.VNImageRequestHandler.alloc().initWithData_options_(
        foundation.NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue())), None
    )
    done = threading.Event()
    error: list[Any] = []

    def perform() -> None:
        with objc.autorelease_pool():
            ok, err = handler.performRequests_error_([req], None)
            if not ok:
                error.append(str(err))
        done.set()

    threading.Thread(target=perform, daemon=True).start()
    if not done.wait(timeout):
        req.cancel()
        raise VisionStuck(f"Apple Vision gave no answer within {timeout:.0f} s")
    if error:
        raise VisionFailed(f"Apple Vision failed: {error[0]}")
    return list(req.results() or [])


def upright_turns(im) -> int:
    """Counter-clockwise quarter turns the content is rotated by (0-3), from the text direction
    Apple Vision reports. Its accurate mode reads text in any orientation and gives each line's
    corners, so the top-left -> top-right vector is the baseline direction. Votes are weighted
    by line length; no text at all (pure figure) -> 0."""
    votes = [0] * 4
    for o in vision_lines(im):
        tl, tr = o.topLeft(), o.topRight()  # normalized, y up
        votes[round(math.degrees(math.atan2(tr.y - tl.y, tr.x - tl.x)) / 90) % 4] += len(
            o.topCandidates_(1)[0].string()
        )
    return votes.index(max(votes))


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


def upright(im):
    turns = upright_turns(im)
    return (im.rotate(-90 * turns, expand=True) if turns else im), turns


def stack(pieces):
    """Pieces top to bottom on a white page, in reading order."""
    from PIL import Image

    gap = 60
    page = Image.new(
        "RGB",
        (max(p.width for p in pieces), sum(p.height for p in pieces) + gap * (len(pieces) - 1)),
        "white",
    )
    y = 0
    for p in pieces:
        page.paste(p.convert("RGB"), (0, y))
        y += p.height + gap
    return page


def pdf_pages(pdf: Path) -> list[Path]:
    """One upright image per PDF page. Each embedded image is taken out at its own resolution
    (no resampling), turned upright by its content and, if a page holds several, stacked in
    reading order. Pages without images (vector PDFs) are rendered at 300 dpi."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    doc = pdfium.PdfDocument(pdf)
    outs = [CACHE / f"{pdf.stem}-p{i + 1:03}.png" for i in range(len(doc))]
    for page, out in zip(doc, outs, strict=True):
        if fresh(out, pdf):
            continue
        imgs = [
            o
            for o in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE])
            if isinstance(o, pdfium.PdfImage)
        ]
        # reading order: top edge first (PDF y points up), then left edge
        imgs.sort(key=lambda o: (-round(o.get_bounds()[3] / 20), o.get_bounds()[0]))
        # ponytail: anything drawn outside the images (vector text, stamps) is dropped when a
        # page has images; scanned PDFs have none. Render + crop if that ever matters.
        scale: Any = 300 / 72  # pypdfium2 annotates scale as int, but takes floats
        pieces = [(upright(i.get_bitmap().to_pil()), image_dpi(i)) for i in imgs] or [
            (upright(page.render(scale=scale).to_pil()), 300)
        ]
        dpi = round(max(d for _, d in pieces))
        out.parent.mkdir(exist_ok=True)
        stack([im for (im, _), _ in pieces]).save(out, dpi=(dpi, dpi))
        print(
            f"{out.name}: {len(imgs)} image(s), {dpi} dpi, quarter turns "
            f"{[t for (_, t), _ in pieces]}"
        )
    return outs


def upright_image(src: Path) -> Path:
    """Upright copy of a scan in the cache (a hard link if it already is upright)."""
    from PIL import Image

    out = CACHE / f"{src.stem}.png"
    if not fresh(out, src):
        out.parent.mkdir(exist_ok=True)
        out.unlink(missing_ok=True)
        im = Image.open(src)
        fixed, turns = upright(im)
        if turns == 0 and src.suffix.lower() == ".png":
            out.hardlink_to(src)
        else:
            fixed.save(out, dpi=im.info.get("dpi", (300, 300)))
            print(f"{out.name}: quarter turns {turns}")
    return out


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


def inputs(pattern: str) -> list[Path]:
    pages = []
    for p in sorted((PILOT / "scans").glob(pattern)):
        if p.suffix.lower() == ".pdf":
            pages += pdf_pages(p)
        elif p.suffix.lower() in IMAGE_EXT:
            pages.append(upright_image(p))
    for p in sorted((PILOT / "masters").glob(pattern)):
        if p.suffix.lower() in IMAGE_EXT:
            pages += variants(upright_image(p))
    return pages


def layout_model():
    from pathlib import Path as _P

    from huggingface_hub import snapshot_download
    from mlx_vlm.utils import load_model

    model: Any = load_model(_P(snapshot_download(LAYOUT_REPO)))
    model.eval()
    return model


def contained(inner: list[float], outer: list[float]) -> float:
    """Share of `inner`'s area inside `outer` (boxes [y0, x0, y1, x1])."""
    h = min(inner[2], outer[2]) - max(inner[0], outer[0])
    w = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return max(h, 0) * max(w, 0) / area if area > 0 else 0.0


def page_blocks(scan: Path, model) -> list[dict[str, Any]]:
    """Layout blocks of a page in reading order, cached as cache/<page>.layout.json, plus a box
    overlay cache/<page>.layout.png for a visual check and one crop per block in cache/<page>/.
    Boxes lying mostly (>= 80%) inside a bigger box are dropped: the detector reports inline
    formulas as separate boxes inside their paragraph, and they must not be read twice."""
    from PIL import Image, ImageDraw

    cache = CACHE / f"{scan.stem}.layout.json"
    if fresh(cache, scan):
        return json.loads(cache.read_text())
    im = Image.open(scan).convert("RGB")
    found = sorted(model.detect(im), key=lambda b: -area(b["bbox"]))
    blocks = [
        b
        for i, b in enumerate(found)
        if not any(contained(b["bbox"], a["bbox"]) >= 0.8 for a in found[:i])
    ]
    blocks.sort(key=lambda b: b["reading_order"])
    crops = CACHE / scan.stem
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
    overlay.save(CACHE / f"{scan.stem}.layout.png")
    cache.write_text(json.dumps(blocks, indent=2) + "\n")
    print(f"{scan.name}: {len(blocks)} blocks ({len(found) - len(blocks)} nested dropped)")
    return blocks


def area(b: list[float]) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def to_markdown(kind: str, text: str) -> str:
    """One block's reading as Markdown, so pages assemble like the whole-page outputs."""
    text = text.strip()
    if kind == "figure":
        return "[FIGURE]"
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
    except (AttributeError, TypeError, IndexError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", choices=[*MODELS, VISION])
    ap.add_argument("--selftest", action="store_true", help="check orientation detection")
    ap.add_argument(
        "--pages", default="*", help="glob over pilot/scans and pilot/masters, e.g. '00*'"
    )
    ap.add_argument("--force", action="store_true", help="re-run pages that have output")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument(
        "--layout",
        action="store_true",
        help="detect blocks first and read each with its task prompt (output: runs/<model>+layout)",
    )
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.model:
        ap.error("model is required")
    if args.layout and args.model == VISION:
        ap.error("--layout needs an MLX model")

    try:
        scans = inputs(args.pages)
    except VisionFailed as e:  # cached inputs and finished pages are kept, so a rerun resumes
        sys.exit(f"{e}. Rerun to continue; if it repeats, restart the Mac (Neural Engine service).")
    out_dir = PILOT / "runs" / (args.model + ("+layout" if args.layout else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in scans if args.force or not (out_dir / f"{p.stem}.md").exists()]
    if not todo:
        print(f"nothing to do ({len(scans)} scans, all done for {args.model})")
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

    repo, prompt = MODELS[args.model]
    model, processor = load(repo)
    # mlx-vlm's annotations don't match its own return types, so treat these as Any
    proc: Any = processor
    templates: dict[str, Any] = {}

    def generate(task: str, image: str) -> tuple[str, list[float], Any]:
        if task not in templates:
            templates[task] = apply_chat_template(processor, model.config, task, num_images=1)
        text, lps, last = [], [], None
        for r in stream_generate(
            model, proc, templates[task], image=image, max_tokens=args.max_tokens, temperature=0.0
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
            out, lps, last = generate(prompt, str(scan))
            prompt_tokens = last.prompt_tokens if last else 0
            gen_tokens = last.generation_tokens if last else 0
            hit_max = gen_tokens >= args.max_tokens
            extra = {"prompt": prompt}
        else:
            parts, lps, blocks = [], [], []
            prompt_tokens = gen_tokens = 0
            hit_max = False
            for b in page_blocks(scan, layout):
                kind = b["kind"]
                if kind == "figure":
                    parts.append(to_markdown(kind, ""))
                    blocks.append({**b, "seconds": 0})
                    continue
                task = TASK_PROMPTS.get(args.model, {}).get(kind, prompt)
                tb = time.perf_counter()
                text, block_lps, last = generate(task, b["crop"])
                parts.append(to_markdown(kind, text))
                lps += block_lps
                n = last.generation_tokens if last else 0
                prompt_tokens += last.prompt_tokens if last else 0
                gen_tokens += n
                hit_max |= n >= args.max_tokens
                blocks.append(
                    {
                        **b,
                        "task": task,
                        "seconds": round(time.perf_counter() - tb, 2),
                        **token_prob_stats(block_lps),
                    }
                )
            out = "\n\n".join(parts)
            extra = {"layout": LAYOUT_REPO, "blocks": blocks}
        secs = time.perf_counter() - t0
        meta = {
            "model": args.model,
            "repo": repo,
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


def selftest() -> None:
    from PIL import Image

    im = Image.open(PILOT / "scans" / "0000-synthetic.png")
    for turns in range(4):
        assert upright_turns(im.rotate(90 * turns, expand=True)) == turns, turns
    print("selftest ok")


if __name__ == "__main__":
    main()
