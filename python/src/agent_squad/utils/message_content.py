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


_PASSTHROUGH_KEYS = ("cache_control", "citations")


def _passthrough(block: Any) -> dict[str, Any]:
    """Copy the optional SDK fields a replayed text block may carry.

    A typed SDK block is not a dictionary, but the Anthropic API accepts the same
    block in the TypedDict form. Keep whatever the SDK set so an accepted turn is
    replayed as the same block instead of a stripped copy.
    """
    extra = {}
    for name in _PASSTHROUGH_KEYS:
        if isinstance(block, dict):
            if name in block:
                extra[name] = block[name]
            continue
        value = getattr(block, name, None)
        if value is not None:
            extra[name] = value
    return extra


def to_text_content(blocks: Iterable[Any]) -> list[dict[str, Any]]:
    """Merge assistant content into text blocks that keep their order and metadata.

    Text dictionaries and typed SDK text blocks become ``{"type": "text", "text": ...}``
    dictionaries; every other block (images, tool use, thinking, a dictionary with a
    non-text ``type``) is left out of the merged history because shared conversations
    are also read as text.
    """
    content = []
    for block in blocks:
        if isinstance(block, dict):
            if block.get("type", "text") != "text" or not isinstance(block.get("text"), str):
                continue
            text = block["text"]
        elif getattr(block, "type", None) == "text" and isinstance(getattr(block, "text", None), str):
            text = block.text
        else:
            continue
        content.append({"type": "text", "text": text, **_passthrough(block)})
    return content
