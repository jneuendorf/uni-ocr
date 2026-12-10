"""Courses: check course.toml, list documents with their category and state, add new documents.

    uv run python -m pipeline.course prepare <course>   # or: just prepare <course>
    uv run python -m pipeline.course check <course>     # only check, change nothing
    uv run python -m pipeline.course --selftest

A course is a folder `courses/<name>/` with a `course.toml` (see docs/review.md, "Documents").
Folders starting with `_` (like the sample `courses/_throwaway`) are skipped by the pipeline;
`check` and `prepare` still work on them when named explicitly.

    masters = "/Volumes/Archiv/2014ws-analysis-1"   # where the scans are; relative = to course.toml
    default_category = "notes"                       # optional, for `prepare`; default "notes"

    [documents]
    "2014-10-17-vorlesung.pdf" = "notes"
    "uebungsblatt-03.pdf"      = "pdf"
"""

import json
import os
import sys
import tomllib
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "course.schema.json"  # for editors (Taplo), see docs/review.md
COURSES = ROOT / "courses"
CATEGORIES = ("notes", "pdf")
# ponytail: only the keys used so far; add model overrides etc. when the pipeline reads them
KEYS = {"title", "semester", "language", "lecturer", "masters", "default_category", "documents"}
SCAN_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def nfc(name: str) -> str:
    """macOS may store file names decomposed (ü = u + ¨) while an editor types them composed."""
    return unicodedata.normalize("NFC", name)


@dataclass
class Course:
    dir: Path
    errors: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    masters: Path | None = None
    on_disk: list[str] = field(default_factory=list)  # documents in masters, relative, NFC

    @property
    def name(self) -> str:
        return self.dir.name

    @property
    def categories(self) -> dict[str, str]:
        docs = self.data.get("documents", {})
        return {nfc(k): v for k, v in docs.items()} if isinstance(docs, dict) else {}

    def states(self) -> dict[str, str]:
        """Each document's state. Only new/ready so far; processing/review/done/waiting for you are
        computed from pages and blocks once the stage store exists."""
        cats = self.categories
        return {doc: "ready" if doc in cats else "new" for doc in self.on_disk}

    def summary(self) -> str:
        counts = Counter(self.states().values())
        return " · ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "no documents"


def load(course_dir: Path) -> Course:
    """Read and check course.toml. Problems end up in `course.errors`, never as exceptions."""
    c = Course(course_dir)
    toml = course_dir / "course.toml"
    try:
        c.data = tomllib.loads(toml.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        c.errors.append(f"{toml}: {e}")
        return c

    for key in sorted(c.data.keys() - KEYS):
        c.errors.append(f"unknown key {key!r} (allowed: {', '.join(sorted(KEYS))})")
    default = c.data.get("default_category", "notes")
    if default not in CATEGORIES:
        c.errors.append(f"default_category {default!r} (allowed: {', '.join(CATEGORIES)})")
    if not isinstance(c.data.get("documents", {}), dict):
        c.errors.append("[documents] must be a table of file = category")
    for doc, cat in c.categories.items():
        if cat not in CATEGORIES:
            c.errors.append(f"{doc}: category {cat!r} (allowed: {', '.join(CATEGORIES)})")

    masters = c.data.get("masters")
    if not isinstance(masters, str) or not masters:
        c.errors.append("masters: missing (the folder with this course's scans)")
        return c
    c.masters = (course_dir / Path(masters).expanduser()).resolve()
    if not c.masters.is_dir():
        c.errors.append(f"masters: {c.masters} not reachable (drive not mounted?)")
        return c
    c.on_disk = sorted(
        nfc(p.relative_to(c.masters).as_posix())
        for p in c.masters.rglob("*")
        if p.suffix.lower() in SCAN_SUFFIXES and not p.name.startswith(".") and p.is_file()
    )
    for doc in sorted(c.categories.keys() - set(c.on_disk)):
        c.errors.append(f"{doc}: listed in [documents] but not in masters (renamed or moved?)")
    return c


def all_courses() -> list[Course]:
    if not COURSES.is_dir():
        return []
    return [
        load(d)
        for d in sorted(COURSES.iterdir())
        if (d / "course.toml").is_file() and not d.name.startswith("_")
    ]


def prepare(course_dir: Path) -> Course:
    """Add documents found in masters but missing in [documents], with the default category.

    Edits course.toml as text, so your comments and order stay: new lines go at the end of the
    [documents] table (which is created if missing). Also adds the `#:schema` first line for
    editor checks if it's missing."""
    c = load(course_dir)
    if c.errors:
        return c
    toml = course_dir / "course.toml"
    lines = toml.read_text(encoding="utf-8").splitlines()
    old = list(lines)
    if not (lines and lines[0].startswith("#:schema")):
        lines.insert(0, f"#:schema {Path(os.path.relpath(SCHEMA, course_dir)).as_posix()}")
    new = [doc for doc, state in c.states().items() if state == "new"]
    default = c.data.get("default_category", "notes")
    # TOML basic strings accept JSON string escapes; keep umlauts readable
    entries = [f"{json.dumps(doc, ensure_ascii=False)} = {json.dumps(default)}" for doc in new]
    start = next((i for i, s in enumerate(lines) if s.strip() == "[documents]"), None)
    if not entries:
        pass  # only the schema line, if anything
    elif start is None:
        lines += ["", "[documents]", *entries]
    else:
        end = next(
            (i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")),
            len(lines),
        )
        while end > start + 1 and not lines[end - 1].strip():  # before blank lines between tables
            end -= 1
        lines[end:end] = entries
    if lines == old:
        return c
    toml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load(course_dir)


def course_dir(arg: str) -> Path:
    p = Path(arg)
    return p if (p / "course.toml").is_file() else COURSES / arg


def selftest() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        masters = root / "scans"
        (masters / "ws").mkdir(parents=True)
        for name in ("vorlesung-01.pdf", "übung-01.pdf", "ws/blatt.png", ".DS_Store", "x.txt"):
            (masters / name).write_bytes(b"")
        course = root / "course"
        course.mkdir()
        toml = course / "course.toml"

        def errors(text: str) -> list[str]:
            toml.write_text(text, encoding="utf-8")
            return load(course).errors

        ok = 'masters = "../scans"\n\n[documents]\n"vorlesung-01.pdf" = "notes"\n'
        assert errors(ok) == [], errors(ok)
        assert load(course).states() == {
            "vorlesung-01.pdf": "ready",
            "ws/blatt.png": "new",
            "übung-01.pdf": "new",  # decomposed on disk, composed here
        }
        assert "category 'pfd'" in errors(ok.replace('"notes"', '"pfd"'))[0]
        assert "unknown key 'default_categroy'" in errors('default_categroy = "pdf"\n' + ok)[0]
        # the same typo below [documents] is read as a document name, and caught as such
        assert (
            "default_categroy: listed in [documents] but not in masters"
            in errors(ok + 'default_categroy = "pdf"\n')[0]
        )
        assert "not in masters" in errors(ok + '"weg.pdf" = "pdf"\n')[0]
        assert "not reachable" in errors(ok.replace("../scans", "../fehlt"))[0]
        assert "masters: missing" in errors('[documents]\n"a.pdf" = "pdf"\n')[0]
        assert "course.toml" in errors("masters = \n")[0]  # TOML syntax error, with the file named

        # prepare keeps comments, appends inside [documents] before the next table
        toml.write_text(
            '# Analysis I\nmasters = "../scans"\ndefault_category = "pdf"\n\n'
            '[documents]\n"vorlesung-01.pdf" = "notes"  # mine\n\n[other]\n',
            encoding="utf-8",
        )
        assert load(course).errors == [
            "unknown key 'other' (allowed: " + ", ".join(sorted(KEYS)) + ")"
        ]
        toml.write_text(toml.read_text().replace("\n[other]\n", ""), encoding="utf-8")
        c = prepare(course)
        assert c.errors == [] and set(c.states().values()) == {"ready"}, (c.errors, c.states())
        text = toml.read_text(encoding="utf-8")
        assert text.startswith(f"#:schema {os.path.relpath(SCHEMA, course)}\n# Analysis I\n"), text
        assert '"vorlesung-01.pdf" = "notes"  # mine' in text
        assert c.categories["übung-01.pdf"] == "pdf" and c.categories["ws/blatt.png"] == "pdf"
        prepare(course)
        assert toml.read_text(encoding="utf-8") == text  # nothing new: file unchanged

        # no [documents] table yet: it's created
        toml.write_text('masters = "../scans"\n', encoding="utf-8")
        assert prepare(course).summary() == "3 ready"

    # the editor schema allows exactly what load() allows
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert set(schema["properties"]) == KEYS, set(schema["properties"]) ^ KEYS
    assert tuple(schema["definitions"]["category"]["enum"]) == CATEGORIES
    print("selftest ok")


def main() -> None:
    args = sys.argv[1:]
    if args == ["--selftest"]:
        return selftest()
    if len(args) != 2 or args[0] not in ("prepare", "check"):
        sys.exit(__doc__)
    if args[0] == "check":
        c = load(course_dir(args[1]))
        if c.errors:
            sys.exit(f"{c.name}: course.toml has problems:\n  " + "\n  ".join(c.errors))
        return print(f"{c.name}: course.toml ok ({c.summary()})")
    c = prepare(course_dir(args[1]))
    if c.errors:
        sys.exit(
            f"{c.name}: course.toml has problems, nothing changed:\n  " + "\n  ".join(c.errors)
        )
    print(f"{c.name}: {c.summary()}. Check the categories in {c.dir / 'course.toml'}.")


if __name__ == "__main__":
    main()
