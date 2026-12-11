"""DocLang (Granite-Docling v2's output) to Markdown, with IBM's docling-core.

docling-core is in its own dependency group (`doclang`, pulls in pandas and pydantic), so it's only
installed for `just run granite-docling`; the justfile adds the group for that model.
"""

import importlib
import re
from typing import Any

# docling-core writes pictures as this comment; the pilot's convention is [FIGURE]
IMAGE_COMMENT = re.compile(r"<!-- image -->")


def doclang_to_markdown(doclang: str) -> tuple[str, bool]:
    """Markdown of a DocLang page, and whether the DocLang was valid.

    The model sometimes writes broken markup (in the pilot: a page whose tags didn't match).
    Then the tags are stripped roughly instead (formulas kept as $...$), so the run goes on and the
    text still gets scored; the page's .json marks it.
    """
    try:  # imported at call time: `just check` and the other models run without the group
        module: Any = importlib.import_module("docling_core.transforms.deserializer.doclang")
    except ModuleNotFoundError as e:
        raise SystemExit(
            "DocLang needs docling-core: `just run granite-docling` installs it "
            "(or `uv run --group doclang ...`)"
        ) from e
    try:
        document = module.DocLangDocDeserializer().deserialize_str(doclang)
    except ValueError:
        return strip_tags(doclang), False
    return IMAGE_COMMENT.sub("[FIGURE]", document.export_to_markdown()).strip(), True


def strip_tags(doclang: str) -> str:
    text = re.sub(r"<location[^>]*/>|<!\[CDATA\[|\]\]>", "", doclang)
    text = re.sub(r"<formula>(.*?)</formula>", r"$\1$", text, flags=re.DOTALL)
    text = re.sub(r"<picture\b.*?</picture>", "\n\n[FIGURE]\n\n", text, flags=re.DOTALL)
    text = re.sub(r"<(text|heading|list_item|caption|code|table)\b[^>]*>", "\n\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def selftest() -> None:
    page = (
        '<doclang><heading level="2"><location value="41"/>Folgen</heading><text>'
        "Sei <formula><![CDATA[\\varepsilon>0]]></formula> gegeben</text><text>kaputt</doclang>"
    )
    assert strip_tags(page) == "Folgen\n\nSei $\\varepsilon>0$ gegeben\n\nkaputt", strip_tags(page)
    print("selftest ok")


if __name__ == "__main__":
    selftest()
