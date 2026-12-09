"""Run one OCR model over all pilot scans.

    uv run pilot/run.py MODEL [--pages GLOB] [--force]

Inputs (pilot/scans/): images, and PDFs. Each PDF page is rendered as seen in a viewer (all
images on it, rotation applied) at the resolution of its sharpest image, to
pilot/cache/<pdf>-p001.png. Images in pilot/masters/ (400 dpi, color) become dpi/color
variants pilot/cache/<name>@300-gray.png etc. for the scan-settings experiment. Cached files
are reused until their source changes.

Writes pilot/runs/<MODEL>/<page>.md (transcription) and <page>.json (time, tokens,
peak memory, token-probability stats). Pages that already have output are skipped.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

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


def pdf_pages(pdf: Path) -> list[Path]:
    """Render every page as a viewer shows it. A page may hold several (rotated) images, so
    extracting the raw images would get placement and orientation wrong."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    doc = pdfium.PdfDocument(pdf)
    outs = [CACHE / f"{pdf.stem}-p{i + 1:03}.png" for i in range(len(doc))]
    for page, out in zip(doc, outs):
        if fresh(out, pdf):
            continue
        imgs = list(page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]))
        dpi = max((image_dpi(i) for i in imgs), default=300)
        # ponytail: renders at the sharpest image's dpi; a page mixing 600 and 200 dpi scans
        # upsamples the 200 one, harmless but bigger files
        out.parent.mkdir(exist_ok=True)
        page.render(scale=round(dpi) / 72).to_pil().save(out, dpi=(round(dpi),) * 2)
        print(f"rendered {out.name} at {round(dpi)} dpi ({len(imgs)} image(s))")
    return outs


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
                im = im.resize((round(im.width * dpi / src_dpi), round(im.height * dpi / src_dpi)),
                               Image.Resampling.BOX)
            out.parent.mkdir(exist_ok=True)
            im.save(out, dpi=(dpi, dpi))
    return outs


def inputs(pattern: str) -> list[Path]:
    pages = []
    for p in sorted((PILOT / "scans").glob(pattern)):
        if p.suffix.lower() == ".pdf":
            pages += pdf_pages(p)
        elif p.suffix.lower() in IMAGE_EXT:
            pages.append(p)
    for p in sorted((PILOT / "masters").glob(pattern)):
        if p.suffix.lower() in IMAGE_EXT:
            pages += variants(p)
    return pages


def token_prob_stats(logprobs: list[float]) -> dict:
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
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--pages", default="*", help="glob over pilot/scans and pilot/masters, e.g. '00*'")
    ap.add_argument("--force", action="store_true", help="re-run pages that have output")
    ap.add_argument("--max-tokens", type=int, default=6000)
    args = ap.parse_args()

    scans = inputs(args.pages)
    out_dir = PILOT / "runs" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in scans if args.force or not (out_dir / f"{p.stem}.md").exists()]
    if not todo:
        sys.exit(f"nothing to do ({len(scans)} scans, all done for {args.model})")

    import mlx.core as mx
    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    repo, prompt = MODELS[args.model]
    model, processor = load(repo)
    chat_prompt = apply_chat_template(processor, model.config, prompt, num_images=1)

    for scan in todo:
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        text, lps, last = [], [], None
        for r in stream_generate(model, processor, chat_prompt, image=str(scan),
                                 max_tokens=args.max_tokens, temperature=0.0):
            text.append(r.text)
            lp = chosen_logprob(r.token, r.logprobs)
            if lp is not None:
                lps.append(lp)
            last = r
        secs = time.perf_counter() - t0
        out = "".join(text).strip()
        meta = {
            "model": args.model, "repo": repo, "prompt": prompt, "seconds": round(secs, 2),
            "prompt_tokens": last.prompt_tokens if last else 0,
            "generated_tokens": last.generation_tokens if last else 0,
            "hit_max_tokens": bool(last and last.generation_tokens >= args.max_tokens),
            "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
            **token_prob_stats(lps),
        }
        (out_dir / f"{scan.stem}.md").write_text(out + "\n")
        (out_dir / f"{scan.stem}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{scan.name}: {secs:.1f}s, {meta['generated_tokens']} tok, "
              f"{meta['peak_memory_gb']} GB, mean p={meta.get('mean_token_prob', float('nan')):.3f}")


if __name__ == "__main__":
    main()
