from collections.abc import Iterable, Iterator
from typing import Any


def _block_type(block: Any) -> str | None:
    if isinstance(block, dict):
        return block.get("type", "text" if "text" in block else None)
    return getattr(block, "type", None)


def _text(block: Any) -> str | None:
    if _block_type(block) != "text":
        return None
    value = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
    return value if isinstance(value, str) else None


def iter_text_content(blocks: Iterable[Any]) -> Iterator[str]:
    """Yield visible text from content dictionaries and typed SDK blocks."""
    for block in blocks:
        if text := _text(block):
            yield text


def merged_assistant_content(blocks: Iterable[Any], agent_id: str) -> list[Any]:
    """Prefix the first visible text without modifying the agent's stored reply."""
    content = []
    prefixed = False
    for block in blocks:
        if _block_type(block) in ("thinking", "redacted_thinking"):
            continue
        text = _text(block)
        if text is not None and not isinstance(block, dict):
            # Keep optional text metadata when converting Anthropic SDK blocks.
            typed = block
            block = {"type": "text", "text": text}
            for key in ("cache_control", "citations"):
                value = getattr(typed, key, None)
                if value is not None:
                    block[key] = value
        if text and not prefixed:
            block = {**block, "text": f"[{agent_id}] {text}"}
            prefixed = True
        content.append(block)
    return content
