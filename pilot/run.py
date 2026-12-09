"""Run one OCR model over all pilot scans.

    uv run pilot/run.py MODEL [--pages GLOB] [--force]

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
    ap.add_argument("--pages", default="*", help="glob over pilot/scans, e.g. '00*'")
    ap.add_argument("--force", action="store_true", help="re-run pages that have output")
    ap.add_argument("--max-tokens", type=int, default=6000)
    args = ap.parse_args()

    scans = sorted(p for p in (PILOT / "scans").glob(args.pages) if p.suffix.lower() in IMAGE_EXT)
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
