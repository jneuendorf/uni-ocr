"""Pick which of this project's models to delete from the Hugging Face cache.

    uv run python -m pilot.clean_models [--dry-run]     # or: just clean-models

Only lists models this project uses, never the rest of the cache. "required" models are the
ones the pilot's default path needs (layout model + the best-guess reader); deleting them is
allowed, they are just downloaded again on the next run. Escape or Ctrl+C cancels any prompt.
"""

import argparse
import os
import select
import sys
import termios
import tty

from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import CacheNotFound

from pilot import run

# ponytail: the pilot hasn't picked its readers yet; update when the pilot decides
REQUIRED = {run.LAYOUT_REPO, run.MODELS["paddleocr-vl"][0]}


def ask(prompt: str) -> str | None:
    """A line of input; None if cancelled with Escape or Ctrl+C.

    input() only returns on Enter, so in a terminal keys are read one by one. Arrow keys also
    start with the Escape byte: if more bytes follow within 50 ms it's such a sequence and ignored.
    """
    if not sys.stdin.isatty():  # piped input (tests, scripts)
        try:
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            return None
        return None if "\x1b" in line else line
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    print(prompt, end="", flush=True)
    buf = ""
    try:
        tty.setcbreak(fd)  # no echo, no line buffering; Ctrl+C still raises KeyboardInterrupt
        while True:
            ch = os.read(fd, 1).decode(errors="ignore")
            if ch in ("\r", "\n"):
                print()
                return buf
            if ch == "\x1b":
                if select.select([fd], [], [], 0.05)[0]:
                    os.read(fd, 16)  # rest of an arrow/function key sequence
                    continue
                print()
                return None
            if ch in ("\x7f", "\b"):
                if buf:
                    buf = buf[:-1]
                    print("\b \b", end="", flush=True)
            elif ch.isprintable():
                buf += ch
                print(ch, end="", flush=True)
    except KeyboardInterrupt:
        print()
        return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dry-run", action="store_true", help="show what would be freed, delete nothing"
    )
    args = ap.parse_args()

    ours = {repo: key for key, (repo, _) in run.MODELS.items()} | {run.LAYOUT_REPO: "layout"}
    try:
        cache = scan_cache_dir()
    except CacheNotFound:  # nothing downloaded yet on this machine
        print("No models of this project are downloaded.")
        return
    found = sorted(
        (r for r in cache.repos if r.repo_id in ours),
        key=lambda r: (r.repo_id not in REQUIRED, r.repo_id),
    )
    if not found:
        print("No models of this project are downloaded.")
        return
    for n, r in enumerate(found, 1):
        role = "required" if r.repo_id in REQUIRED else "optional"
        print(f"  {n}) [{role}] {ours[r.repo_id]:<14} {r.size_on_disk_str:>8}  {r.repo_id}")
    answer = ask("Delete which? Numbers (e.g. 2 3), 'optional', 'all'; Enter or Esc cancels: ")
    if answer is None:
        print("Cancelled. Nothing deleted.")
        return
    answer = answer.strip().lower()
    if answer == "optional":
        picked = [r for r in found if r.repo_id not in REQUIRED]
    elif answer == "all":
        picked = found
    else:
        nums = answer.replace(",", " ").split()
        if not all(x.isdigit() and 1 <= int(x) <= len(found) for x in nums):
            raise SystemExit(f"Not a valid choice: {answer!r}. Nothing deleted.")
        picked = [found[int(x) - 1] for x in nums]
    if not picked:
        print("Nothing deleted.")
        return
    if any(r.repo_id in REQUIRED for r in picked):
        sure = ask(
            "This includes required models (re-downloaded on the next run). Continue? [y/N] "
        )
        if sure is None or sure.strip().lower() != "y":
            print("Nothing deleted.")
            return
    plan = cache.delete_revisions(*(rev.commit_hash for r in picked for rev in r.revisions))
    names = ", ".join(ours[r.repo_id] for r in picked)
    if args.dry_run:
        print(f"Would delete {names}, freeing {plan.expected_freed_size_str} (dry run).")
        return
    plan.execute()
    print(f"Deleted {names}, freed {plan.expected_freed_size_str}.")


if __name__ == "__main__":
    main()
