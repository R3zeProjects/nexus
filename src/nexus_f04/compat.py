"""Independent string-only compatibility projection. It is not a source-offset map."""
from __future__ import annotations

from io import StringIO
import re

from .bounds import Budget, DEFAULT, Limits


_SEPARATOR = re.compile(r"(?<=[.!?\n])\s+")


def _sentences(text: str):
    """Leave the previous line ending in place, as expected by the legacy projection."""
    cursor = 0
    for hit in _SEPARATOR.finditer(text):
        if cursor < hit.start():
            yield text[cursor:hit.start()]
        cursor = hit.end()
    if cursor < len(text):
        yield text[cursor:]


class _Projection:
    __slots__ = ("budget", "width", "overlap", "result")

    def __init__(self, budget: Budget, width: int, overlap: int):
        self.budget = budget
        self.width = width
        self.overlap = overlap
        self.result: list[str] = []

    def add(self, text: str):
        self.budget.reserve(1, len(text))
        self.budget.include(text)
        self.result.append(text)

    def hard(self, text: str):
        """Reserve *all* old windows, including short tails and empty-after-strip slices."""
        size = len(text)
        step = self.width-self.overlap
        count = (size+step-1)//step
        full = max(0, 1+(size-self.width)//step)
        tails = count-full
        work = full*self.width + tails*(size-full*step) - step*tails*(tails-1)//2
        self.budget.reserve(count, work)
        for start in range(0, size, step):
            piece = text[start:start+self.width].strip()
            if piece:
                self.budget.include(piece)
                self.result.append(piece)

    def fold(self, text: str):
        # StringIO avoids copying the full growing prefix per sentence.
        pending = StringIO()
        for sentence in _sentences(text):
            length = pending.tell()
            if length+len(sentence) < self.width:
                if length:
                    pending.write(" ")
                    pending.write(sentence.rstrip())
                else:
                    pending.write(sentence)
            elif length == 0:
                self.hard(sentence)
            else:
                previous = pending.getvalue()
                self.add(previous)
                pending = StringIO()
                if 0 < self.overlap < length:
                    sentence = (previous[-self.overlap:]+" "+sentence).strip()
                if len(sentence) <= self.width:
                    pending.write(sentence)
                else:
                    self.hard(sentence)
        if pending.tell():
            self.add(pending.getvalue())


def split_compat(text: str, max_chars: int = 600, overlap: int = 100, *,
                 limits: Limits = DEFAULT) -> list[str]:
    """Legacy string shape with an optional, stricter per-call resource profile."""
    out = _Projection(Budget(text, max_chars, overlap, limits), max_chars, overlap)
    trimmed = text.strip()
    if len(trimmed) > max_chars:
        out.fold(trimmed)
    elif trimmed:
        out.add(trimmed)
    return out.result


def chunk_text(text: str, max_chars: int = 600, overlap: int = 100) -> list[str]:
    """Stable Nexus API. For original positions and literal slices use split_source."""
    return split_compat(text, max_chars, overlap)
