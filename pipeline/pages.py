"""Pages out of scans: Apple Vision text lines, upright detection, PDF image extraction, blank pages.

    uv run python -m pipeline.pages --selftest      # orientation and blank-page detection

Used by the pilot (pilot/run.py) and `just doctor`; the pipeline's preparation step builds on it.
Output images go into a cache folder the caller chooses and are reused until the source changes.
"""

import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
VISION_TIMEOUT_S = 60  # a page takes ~0.15 s; the first request per machine can take ~45 s
# Blank pages: readers invent text on them (Qwen3-VL wrote a whole chapter), so they aren't read.
INK_WIDTH = 1000  # pages are measured at this width, so counts don't depend on the dpi
INK_DELTA = (
    60  # ink = this much darker than the local paper; grid lines and show-through are fainter
)
BLANK_MAX_INK = 300  # pilot: a blank grid page had 83 ink pixels, a sketch with a caption 2000


def fresh(out: Path, src: Path) -> bool:
    return out.exists() and out.stat().st_mtime >= src.stat().st_mtime


def image_dpi(img) -> float:
    """Pixels per inch of a placed PDF image. pdfium's own metadata is wrong for rotated
    images, so measure the transform: its (a, b) / (c, d) columns are the drawn width / height
    vectors in points."""
    w, h = img.get_px_size()
    a, b, c, d, _, _ = img.get_matrix().get()
    return max(w / math.hypot(a, b), h / math.hypot(c, d)) * 72


class VisionFailed(RuntimeError):
    """Apple Vision returned an error. Seen on the development Mac (2026-12-10): a Neural Engine runtime error
    (e5rtError 13) on every request, after long GPU model runs; memory was not low."""


class VisionStuck(VisionFailed):
    """Apple Vision didn't answer in time. Seen once: it waited forever on a Neural Engine reply."""


def vision_lines(im, timeout: float = VISION_TIMEOUT_S) -> list[Any]:
    """Apple Vision text lines (accurate mode, German first) as observations. A Vision error is
    retried once: the Neural Engine sometimes fails a request (e5rtError) and serves the next one."""
    try:
        return _vision_lines(im, timeout)
    except VisionStuck:
        raise  # a hang isn't retried: it would cost another full timeout
    except VisionFailed:
        return _vision_lines(im, timeout)


def _vision_lines(im, timeout: float) -> list[Any]:
    """One Apple Vision request.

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


def pdf_pages(pdf: Path, cache: Path) -> list[Path]:
    """One upright image per PDF page, as cache/<pdf>-p001.png. Each embedded image is taken out
    at its own resolution (no resampling), turned upright by its content and, if a page holds
    several, stacked in reading order. Pages without images (vector PDFs) are rendered at 300 dpi."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    doc = pdfium.PdfDocument(pdf)
    outs = [cache / f"{pdf.stem}-p{i + 1:03}.png" for i in range(len(doc))]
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
        out.parent.mkdir(parents=True, exist_ok=True)
        stack([im for (im, _), _ in pieces]).save(out, dpi=(dpi, dpi))
        print(
            f"{out.name}: {len(imgs)} image(s), {dpi} dpi, quarter turns "
            f"{[t for (_, t), _ in pieces]}"
        )
    return outs


def upright_image(src: Path, cache: Path) -> Path:
    """Upright copy of a scan as cache/<name>.png (a hard link if it already is upright)."""
    from PIL import Image

    out = cache / f"{src.stem}.png"
    if not fresh(out, src):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.unlink(missing_ok=True)
        im = Image.open(src)
        fixed, turns = upright(im)
        if turns == 0 and src.suffix.lower() == ".png":
            out.hardlink_to(src)
        else:
            fixed.save(out, dpi=im.info.get("dpi", (300, 300)))
            print(f"{out.name}: quarter turns {turns}")
    return out


def ink_pixels(im) -> int:
    """Dark pixels on a page scaled to INK_WIDTH, without the outer 5 % (scanner edges, punch holes)
    and without rows or columns that are ink across 30 % of the page (printed ruling, dark grids).
    Dark means INK_DELTA below the paper around it, so shading and faint show-through don't count."""
    import numpy as np
    from PIL import Image, ImageFilter

    g = im.convert("L")
    g = g.resize((INK_WIDTH, round(g.height * INK_WIDTH / g.width)), Image.Resampling.BOX)
    paper = np.asarray(g.filter(ImageFilter.MedianFilter(31)), dtype=np.int16)
    ink = paper - np.asarray(g, dtype=np.int16) > INK_DELTA
    h, w = ink.shape
    ink = ink[h // 20 : h - h // 20, w // 20 : w - w // 20]
    ink[ink.mean(axis=1) > 0.3, :] = False
    ink[:, ink.mean(axis=0) > 0.3] = False
    return int(ink.sum())


def is_blank(im) -> bool:
    return ink_pixels(im) <= BLANK_MAX_INK


def selftest() -> None:
    from PIL import Image, ImageDraw

    im = Image.open(ROOT / "pilot" / "scans" / "0000-synthetic.png")
    for turns in range(4):
        assert upright_turns(im.rotate(90 * turns, expand=True)) == turns, turns
    assert not is_blank(im)
    grid = Image.new("L", (2480, 3508), 250)  # A4 at 300 dpi: faint grid, dark ruling, punch holes
    d = ImageDraw.Draw(grid)
    for x in range(0, 2480, 59):
        d.line([(x, 0), (x, 3508)], fill=200, width=3)
    for y in range(0, 3508, 59):
        d.line([(0, y), (2480, y)], fill=200, width=3)
    d.line([(300, 0), (300, 3508)], fill=40, width=4)
    for y in (500, 1400, 2100, 3000):
        d.ellipse([(2380, y), (2460, y + 80)], fill=0)
    assert is_blank(grid), ink_pixels(grid)
    d.text((600, 1700), "Satz 1: f(x) = x²", fill=20, font_size=80)  # one handwritten line
    assert not is_blank(grid), ink_pixels(grid)
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] != ["--selftest"]:
        sys.exit(__doc__)
    selftest()
