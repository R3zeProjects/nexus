"""Sentence-aware bounded text chunking."""
from __future__ import annotations
import re

def chunk_text(text: str, max_chars: int = 600, overlap: int = 100) -> list[str]:
    """Split large texts/documents into overlapping chunks without breaking sentences when possible."""
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("max_chars must be positive and 0 <= overlap < max_chars")
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = re.split(r"(?<=[.!?\n])\s+", text)
    chunks: list[str] = []
    cur = ""
    for s in sentences:
        if not s:
            continue
        if len(cur) + len(s) + 1 <= max_chars:
            cur = f"{cur} {s}".strip() if cur else s
        else:
            if cur:
                chunks.append(cur)
                tail = cur[-overlap:] if overlap > 0 and len(cur) > overlap else ""
                cur = f"{tail} {s}".strip() if tail else s
                # Long sentences following a nonempty chunk must also be bounded.
                if len(cur) > max_chars:
                    step = max_chars - overlap
                    for i in range(0, len(cur), step):
                        part = cur[i : i + max_chars].strip()
                        if part:
                            chunks.append(part)
                    cur = ""
            else:
                # Single sentence longer than max_chars: hard slice with overlap
                step = max(1, max_chars - overlap)
                for i in range(0, len(s), step):
                    part = s[i : i + max_chars].strip()
                    if part:
                        chunks.append(part)
                cur = ""
    if cur:
        chunks.append(cur)
    return chunks
