from collections.abc import Iterable, Iterator
from typing import Any


def iter_text_content(blocks: Iterable[Any]) -> Iterator[str]:
    """Yield text from content dictionaries and typed SDK response blocks."""
    for block in blocks:
        if isinstance(block, dict):
            text = block.get("text") if block.get("type", "text") == "text" else None
        elif getattr(block, "type", None) == "text":
            text = getattr(block, "text", None)
        else:
            continue
        if isinstance(text, str):
            yield text
