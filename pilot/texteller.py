r"""Second opinion for formulas: re-read the formula blocks of a layout run with TexTeller.

    uv run --group texteller python -m pilot.texteller RUN [--force]   # or: just texteller RUN
    e.g. RUN = paddleocr-vl+layout
    uv run python -m pilot.texteller --selftest

TexTeller (image -> LaTeX, Apache-2.0) is the planned reader C for formulas (docs/adaptation.md).
It takes every block of runs/RUN/<page>.json, replaces the formula blocks' text with TexTeller's
reading and writes runs/RUN+texteller/<page>.md, so `just eval` compares `cer_math` of both directly.
Each formula block in the new .json keeps the layout model's reading as `base_text`.

It runs with PyTorch (the `texteller` dependency group): onnxruntime has no wheels for this Python
yet, and mlx-vlm doesn't support its architecture (ViT encoder + TrOCR decoder).

TexTeller writes text inside formulas as \mbox{...}, which KaTeX (the review preview) rejects; it's
rewritten to \text{...}, which means the same and every later tool understands.
"""

import argparse
import importlib
import json
import math
import re
import sys
import time
from collections import Counter
from typing import Any

import numpy as np
from PIL import Image

from pilot.run import PILOT, to_markdown, token_prob_stats

REPO = "OleehyO/TexTeller"
REVISION = "7b96df06b9d81cdb129c3bef68b7250bc3e2b0ea"  # pinned like pilot.run.MODELS
# preprocessing from TexTeller's own code (texteller/constants.py, utils/image.py)
SIZE = 448
MEAN, STD = 0.9545467, 0.15394445
MAX_TOKENS = 1024
# text boxes KaTeX doesn't know; \text is the same upright text
TEXT_BOX_RE = re.compile(r"\\[mh]box(?![a-zA-Z])")


def clean_latex(text: str) -> str:
    r"""TexTeller's LaTeX in the dialect the pipeline stores: \mbox/\hbox -> \text."""
    return TEXT_BOX_RE.sub(r"\\text", text).strip()


def preprocess(im: Image.Image) -> np.ndarray:
    """Crop to the ink, grayscale, fit into SIZE x SIZE (top left), normalize: shape (1, 1, S, S)."""
    rgb = np.asarray(im.convert("RGB")).astype(np.int16)
    corners = [tuple(rgb[y, x]) for y in (0, -1) for x in (0, -1)]
    bg = np.array(Counter(corners).most_common(1)[0][0], dtype=np.int16)
    diff = np.abs(rgb - bg) @ np.array([0.299, 0.587, 0.114])
    ys, xs = np.nonzero(diff > 15)
    if len(ys):
        rgb = rgb[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    gray = Image.fromarray(rgb.astype(np.uint8)).convert("L")
    w, h = gray.size
    scale = (SIZE - 1) / min(w, h)  # shorter side SIZE-1, unless the longer side exceeds SIZE
    if max(w, h) * scale > SIZE:
        scale = SIZE / max(w, h)
    gray = gray.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC
    )
    a = (np.asarray(gray, dtype=np.float32) / 255 - MEAN) / STD
    out = np.zeros((SIZE, SIZE), dtype=np.float32)  # padding = 0 after normalizing, like TexTeller
    out[: a.shape[0], : a.shape[1]] = a
    return out[None, None]


class TexTeller:
    def __init__(self) -> None:
        # torch is only in the texteller group: a plain import would fail `just check` without it
        torch: Any = importlib.import_module("torch")
        from transformers import AutoTokenizer, VisionEncoderDecoderModel

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        model: Any = VisionEncoderDecoderModel.from_pretrained(
            REPO, revision=REVISION, use_safetensors=True
        )
        self.model = model.to(self.device).eval()
        self.tok: Any = AutoTokenizer.from_pretrained(REPO, revision=REVISION)

    def read(self, im: Image.Image) -> tuple[str, list[float]]:
        """LaTeX of the formula image, and the log-probability of each generated token."""
        torch, tok = self.torch, self.tok
        pixels = torch.from_numpy(preprocess(im)).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                pixels,
                max_new_tokens=MAX_TOKENS,
                num_beams=1,
                do_sample=False,
                bos_token_id=tok.bos_token_id,
                decoder_start_token_id=tok.bos_token_id,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        scores = self.model.compute_transition_scores(
            out.sequences, out.scores, normalize_logits=True
        )
        lps = [float(s) for s in scores[0] if math.isfinite(float(s))]
        text = tok.decode(out.sequences[0], skip_special_tokens=True)
        return clean_latex(text), lps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="a layout run in pilot/runs, e.g. paddleocr-vl+layout")
    ap.add_argument("--force", action="store_true", help="re-run pages that have output")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.run:
        ap.error("RUN is required")
    src = PILOT / "runs" / args.run
    out_dir = PILOT / "runs" / f"{args.run}+texteller"
    pages = sorted(src.glob("*.json"))
    if not pages:
        sys.exit(f"no pages in {src}")
    out_dir.mkdir(parents=True, exist_ok=True)
    reader: TexTeller | None = None
    for page in pages:
        meta = json.loads(page.read_text())
        if meta.get("blank"):
            (out_dir / f"{page.stem}.md").write_text("")
            (out_dir / page.name).write_text(json.dumps(meta, indent=2) + "\n")
            continue
        if "blocks" not in meta:
            sys.exit(f"{page.name}: not a layout run (no blocks); use a run made with --layout")
        if not args.force and (out_dir / f"{page.stem}.md").exists():
            continue
        if any("text" not in b for b in meta["blocks"] if b["kind"] != "figure"):
            sys.exit(f"{page.name}: blocks have no text; re-run `just run ... --layout --force`")
        reader = reader or TexTeller()
        t0 = time.perf_counter()
        parts, blocks = [], []
        for b in meta["blocks"]:
            if b["kind"] != "formula":
                parts.append(to_markdown(b["kind"], b.get("text", "")))
                blocks.append(b)
                continue
            tb = time.perf_counter()
            text, lps = reader.read(Image.open(b["crop"]))
            parts.append(to_markdown("formula", text))
            blocks.append(
                {
                    **b,
                    "base_text": b["text"],
                    "text": text,
                    "reader": f"{REPO}@{REVISION[:12]}",
                    "seconds": round(time.perf_counter() - tb, 2),
                    **token_prob_stats(lps),
                }
            )
        n = sum(b["kind"] == "formula" for b in blocks)
        secs = round(time.perf_counter() - t0, 2)
        new = {**meta, "formula_reader": REPO, "formula_revision": REVISION, "blocks": blocks}
        new["texteller_seconds"] = secs
        (out_dir / f"{page.stem}.md").write_text("\n\n".join(parts) + "\n")
        (out_dir / page.name).write_text(json.dumps(new, indent=2) + "\n")
        print(f"{page.stem}: {n} formula block(s), {secs}s")


def selftest() -> None:
    assert clean_latex(r" 2^{\# \mbox{Tm}\cdot\hbox {x}} ") == r"2^{\# \text{Tm}\cdot\text {x}}"
    assert clean_latex(r"\mboxed") == r"\mboxed"  # only the whole command
    print("selftest ok")


if __name__ == "__main__":
    main()
