"""Check that all systems are green before a run: hardware, packages, GPU, Apple Vision, models, disk,
and every course's course.toml.

    uv run python -m pilot.doctor                      # or: just doctor
    uv run python -m pilot.doctor MODEL [--layout ...]  # what `just run MODEL ...` checks first

Exits 1 if anything is FAIL. WARN means a run works but something will bite later (e.g. the Mac
may sleep during a multi-day run). Given the run's model, a missing download that doesn't fit on
the disk is a FAIL, so the run stops before it starts downloading; other missing models are only
listed (they're downloaded by the run that needs them).
"""

import importlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from pilot import run
from pipeline import course

# Download sizes from Hugging Face, 2026-12-09.
# ponytail: hardcoded so the check works offline; refresh when MODELS changes
MODEL_GB = {
    "mlx-community/PaddleOCR-VL-1.8-4bit": 0.72,
    "mlx-community/GLM-OCR-4bit": 1.25,
    "mlx-community/PaddleOCR-VL-1.8-8bit": 1.1,
    "mlx-community/GLM-OCR-8bit": 1.59,
    "mlx-community/PaddleOCR-VL-1.8-bf16": 1.81,
    "mlx-community/GLM-OCR-bf16": 2.21,
    "mlx-community/Qwen3-VL-8B-Instruct-8bit": 9.86,
    "mlx-community/Qwen3-VL-4B-Instruct-4bit": 3.11,
    "mlx-community/Qwen3-VL-8B-Instruct-4bit": 5.78,
    "ATH-MaaS/OvisOCR3": 1.71,  # original weights, converted to MLX on first use
    "ibm-granite/granite-docling-v2-500m-mlx": 1.09,
    run.LAYOUT_REPO: 0.13,
}
MIN_RAM_GB = 16
MIN_FREE_GB = 2  # outputs, cache, model scratch

failed = False


def report(status: str, what: str, detail: str = "") -> None:
    global failed
    failed |= status == "FAIL"
    print(f"{status:4}  {what}" + (f": {detail}" if detail else ""))


GPU_CODE = """
import mlx.core as mx
x = mx.ones((256, 256))
mx.eval(x @ x)
print(mx.default_device())
"""
VISION_CODE = """
from PIL import Image
from pipeline.pages import ROOT, vision_lines
page = Image.open(ROOT / "pilot" / "scans" / "0000-synthetic.png")
print(" ".join(o.topCandidates_(1)[0].string() for o in vision_lines(page)))
"""


def probe(what: str, code: str, timeout: int, hint: str = "", retries: int = 0) -> str | None:
    """Run code in a fresh Python; its stdout, or None after reporting FAIL. A failure is retried
    `retries` times, each shown as a WARN, so a one-off flake stays visible but doesn't block."""
    print(f"...   {what}" + (f" ({hint})" if hint else ""), flush=True)
    error = ""
    for attempt in range(retries + 1):
        try:
            r = subprocess.run(
                [sys.executable, "-c", code],
                cwd=run.PILOT.parent,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            error = f"no answer after {timeout} s"
        else:
            if not r.returncode:
                return r.stdout.strip()
            error = (r.stderr.strip().splitlines() or ["exit " + str(r.returncode)])[-1]
        if attempt < retries:
            report("WARN", what, f"failed, retrying: {error}")
    report("FAIL", what, error)
    return None


def hub_cache(for_run: bool) -> None:
    """The Hugging Face cache (HF_HUB_CACHE, e.g. on an external drive via .env) must exist before
    a run downloads into it. A drive that isn't mounted is a FAIL, never a new folder on the internal
    disk; a missing folder is created only when the user confirms."""
    from huggingface_hub.constants import HF_HUB_CACHE

    hub = Path(HF_HUB_CACHE)
    where = "HF_HUB_CACHE" if os.environ.get("HF_HUB_CACHE") else "default location"
    if hub.is_dir():
        report("ok", "model cache", f"{hub} ({where})")
        return
    if hub.parts[:2] == ("/", "Volumes") and len(hub.parts) > 2:
        drive = Path(*hub.parts[:3])
        if not drive.is_dir():
            report("FAIL", "model cache", f"{drive} isn't mounted (connect it, or change .env)")
            return
    if not for_run:
        report("WARN", "model cache", f"{hub} doesn't exist yet; the first run asks to create it")
        return
    if sys.stdin.isatty():
        try:
            answer = input(
                f"Model cache {hub} doesn't exist. Create it and download models there? [y/N] "
            )
        except EOFError:  # Ctrl-D or closed input: no
            answer = ""
        if answer.strip().lower() in ("y", "yes"):
            hub.mkdir(parents=True)
            report("ok", "model cache", f"{hub} created ({where})")
            return
    report(
        "FAIL", "model cache", f"{hub} doesn't exist; create it, or run interactively to confirm"
    )


def sysctl(key: str) -> str:
    return subprocess.run(
        ["sysctl", "-n", key], capture_output=True, text=True, check=False
    ).stdout.strip()


def main() -> None:
    # the run this check is for (`just run MODEL ...` passes its arguments); none = check only
    model = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in run.MODELS else None
    needed = (
        {run.MODELS[model].repo} | ({run.LAYOUT_REPO} if "--layout" in sys.argv else set())
        if model
        else set()
    )

    # hardware
    chip = sysctl("machdep.cpu.brand_string")
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        report("ok", "Apple Silicon", f"{chip}, macOS {platform.mac_ver()[0]}")
    else:
        report("FAIL", "Apple Silicon Mac required", f"{platform.system()} {platform.machine()}")
    ram = int(sysctl("hw.memsize") or 0) / 2**30
    report("ok" if ram >= MIN_RAM_GB else "FAIL", "RAM", f"{ram:.0f} GB (need {MIN_RAM_GB})")

    # packages
    for mod in (
        "mlx.core",
        "mlx_vlm",
        "PIL",
        "pypdfium2",
        "rapidfuzz",
        "Vision",
        "huggingface_hub",
    ):
        try:
            importlib.import_module(mod)
            report("ok", f"import {mod}")
        except ImportError as e:
            report("FAIL", f"import {mod}", f"{e} (run `uv sync`)")

    # GPU and Apple Vision run in child processes with a timeout: a stuck Metal/Vision call must
    # never hang the check, and the two don't share a process (as in the real runs).
    out = probe("MLX on GPU", GPU_CODE, timeout=60)
    if out is not None:
        report("ok", "MLX on GPU", out)
    out = probe(
        "Apple Vision reads the synthetic page",
        VISION_CODE,
        timeout=180,
        hint="the very first Vision request compiles its model, up to ~1 min",
        retries=1,  # Vision sometimes fails once (Neural Engine error) and works on the next call
    )
    if out is not None:
        ok = "Folgen und Reihen" in out
        report("ok" if ok else "FAIL", "Apple Vision reads the synthetic page", out[:40] + "…")

    # models and disk
    hub_cache(for_run=model is not None)
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.errors import CacheNotFound

    try:
        cached = {(r.repo_id, v.commit_hash) for r in scan_cache_dir().repos for v in r.revisions}
    except CacheNotFound:  # nothing downloaded yet on this machine
        cached = set()
    download_gb = 0.0  # what this run still has to download
    repos = {key: (m.repo, m.revision) for key, m in run.MODELS.items()} | {
        "layout (--layout)": (run.LAYOUT_REPO, run.LAYOUT_REVISION)
    }
    for key, (repo, revision) in repos.items():
        size = MODEL_GB.get(repo, 0)
        converted = key in run.MODELS and run.MODELS[key].convert_bits
        if converted and (run.converted_dir(key) / "config.json").exists():
            report("ok", f"model {key}", "converted")
        elif (repo, revision) in cached:
            report("ok", f"model {key}", "downloaded")
        elif repo in needed:
            download_gb += size
            report("ok", f"model {key}", f"downloads now ({size} GB)")
        else:
            report("info", f"model {key}", f"not downloaded ({size} GB, fetched by its first run)")
    # downloads go to the Hugging Face cache (HF_HUB_CACHE, e.g. from .env), outputs to pilot/
    from huggingface_hub.constants import HF_HUB_CACHE

    hub = Path(HF_HUB_CACHE)
    while not hub.exists():  # not created before the first download
        hub = hub.parent
    disks = {"free disk": (run.PILOT, 0.0)}
    if hub.stat().st_dev == run.PILOT.stat().st_dev:
        disks["free disk"] = (run.PILOT, download_gb)
    else:
        disks["free disk (model cache)"] = (hub, download_gb)
    for what, (where, download) in disks.items():
        free = shutil.disk_usage(where).free / 1e9
        if free < download + MIN_FREE_GB:
            need = f"{download:.1f} GB download + " if download else ""
            report(
                "FAIL",
                what,
                f"{free:.1f} GB, this run needs {need}{MIN_FREE_GB} GB room. "
                "Free space, or `just clean-models` to drop models you've ruled out",
            )
        else:
            report("ok", what, f"{free:.1f} GB")

    # inputs and tools
    n = len([p for p in (run.PILOT / "scans").iterdir() if not p.name.startswith(".")])
    report("ok" if n else "FAIL", "pilot/scans", f"{n} file(s)")
    report("ok" if shutil.which("typst") else "WARN", "typst", "needed for `just synthetic` only")

    # courses: a course runs only with a valid course.toml and every document categorized
    for c in course.all_courses():
        if c.errors:
            report("FAIL", f"course {c.name}", "course.toml: " + "; ".join(c.errors))
        elif "new" in c.states().values():
            report("WARN", f"course {c.name}", f"{c.summary()}: run `just prepare {c.name}`")
        else:
            report("ok", f"course {c.name}", c.summary())

    # multi-day runs: the Mac must not sleep
    sleep = subprocess.run(["pmset", "-g"], capture_output=True, text=True, check=False).stdout
    line = next((s.strip() for s in sleep.splitlines() if s.strip().startswith("sleep")), "")
    report(
        "ok" if line.split()[1:2] == ["0"] else "WARN",
        "system sleep off for long runs",
        line or "unknown",
    )

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
