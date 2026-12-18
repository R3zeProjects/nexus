"""Exact forward-only split on Python code-point offsets, not bytes or graphemes."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from .bounds import Budget, DEFAULT, Limits


@dataclass(frozen=True, slots=True)
class Fragment:
    """A literal slice of the supplied text. Never a document identity or access right."""

    ordinal: int
    start: int
    end: int
    overlap: int
    text: str = field(repr=False)


_END = re.compile(r"\r\n|[\r\n]|[.!?…。！？](?=\s)")


def _coordinates(text: str, width: int, overlap: int):
    size = len(text)
    start = 0
    breaks = _END.finditer(text)
    boundary = next(breaks, None) if width < size else None
    while start+width < size:
        hard = start+width
        last = 0
        # The next start must be strictly greater than this one. Breaks passed
        # once are never reconsidered, even if overlap == width-1.
        while boundary is not None and boundary.end() <= hard:
            last = boundary.end()
            boundary = next(breaks, None)
        stop = last if last > start+overlap else hard
        yield start, stop
        start = stop-overlap
    yield start, size


def split_source(text: str, max_chars: int = 600, overlap: int = 100, *,
                 limits: Limits = DEFAULT) -> tuple[Fragment, ...]:
    """Preserve every source character, whitespace included. Publish only a complete tuple."""
    budget = Budget(text, max_chars, overlap, limits)
    if not text:
        return ()
    stride = max_chars-overlap
    remaining = max(0, len(text)-max_chars)
    extra = (remaining+stride-1)//stride
    budget.check_work(1+extra, len(text)+extra*overlap)
    parts = []
    for ordinal, (start, end) in enumerate(_coordinates(text, max_chars, overlap)):
        budget.reserve(1, end-start)
        value = text[start:end]
        budget.include(value)
        parts.append(Fragment(ordinal, start, end, overlap if ordinal else 0, value))
    return tuple(parts)
