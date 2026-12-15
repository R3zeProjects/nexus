"""Checked identities and result projections. An excerpt is never a grant or fact."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ._document_types import _number
from .bounds import DEFAULT
from .documents import Reference

MAX_INT = 2**63 - 1
MAX_SLOTS = 256
MAX_WIDTH = 4096
MAX_CHARS = MAX_SLOTS * MAX_WIDTH
MAX_BYTES = 4 * MAX_CHARS


def weight(name: str, value: float) -> float:
    if type(value) not in (int, float):
        raise TypeError(name + " must be a number")
    if not -1_000_000 <= value <= 1_000_000:
        raise ValueError("invalid " + name)
    # SQLite does not distinguish signed zeros in a REAL column.
    return float(value) if value else 0.0


@dataclass(frozen=True, slots=True, repr=False)
class Window:
    """One exact original span in Python code points. Existence is checked by the view."""

    reference: Reference
    start: int
    end: int

    def __post_init__(self):
        if type(self.reference) is not Reference:
            raise TypeError("document reference required")
        _number("start", self.start, 0, DEFAULT.max_input_chars - 1)
        _number("end", self.end, self.start + 1, min(self.start + MAX_WIDTH, DEFAULT.max_input_chars))


@dataclass(frozen=True, slots=True, repr=False)
class Candidate:
    """External ranking order and score are preserved, not reinterpreted as authority."""

    window: Window
    score: float = 0.0

    def __post_init__(self):
        if type(self.window) is not Window:
            raise TypeError("window required")
        object.__setattr__(self, "score", weight("score", self.score))


@dataclass(frozen=True, slots=True, repr=False)
class Entry:
    """Metadata for one resident window. record_id is local to this hot store."""

    window: Window
    record_id: int
    priority: float
    hits: int
    created_rev: int
    last_hit_rev: int

    def __post_init__(self):
        if type(self.window) is not Window:
            raise TypeError("window required")
        _number("record_id", self.record_id, 1, MAX_INT)
        _number("hits", self.hits, 1, MAX_INT)
        _number("created_rev", self.created_rev, 0, MAX_INT)
        _number("last_hit_rev", self.last_hit_rev, self.created_rev, MAX_INT)
        object.__setattr__(self, "priority", weight("priority", self.priority))

    @property
    def source(self) -> str:
        return self.window.reference.source

    @property
    def doc_id(self) -> str:
        return self.window.reference.key.doc_id

    def touched(self, rev: int, priority: float | None = None) -> Entry:
        return replace(
            self,
            hits=self.hits + 1,
            last_hit_rev=max(self.last_hit_rev, rev),
            priority=self.priority if priority is None else max(priority, self.priority),
        )

    def utility(self) -> tuple[float, int, int]:
        return self.priority + 0.3 * math.log1p(self.hits), self.last_hit_rev, self.record_id


@dataclass(frozen=True, slots=True, repr=False)
class Hit(Entry):
    """A delivered quote and the metadata after this call's optional touch."""

    position: int
    score: float
    excerpt: str


@dataclass(frozen=True, slots=True, repr=False)
class Coverage:
    """Raw coverage, not an assessment of answer quality or sufficiency."""

    outcomes: tuple[str, ...]
    hits: tuple[Hit, ...]
    used_chars: int
    used_bytes: int
    requested_chars: int
    covered_chars: int


def extent(items: tuple[Candidate, ...] | tuple[Hit, ...]) -> int:
    """Length of a union, never merging spans across references."""
    groups: dict[Reference, list[tuple[int, int]]] = {}
    for item in items:
        w = item.window
        groups.setdefault(w.reference, []).append((w.start, w.end))
    total = 0
    for spans in groups.values():
        end = 0
        for lo, hi in sorted(spans):
            if hi > end:
                total += hi - max(lo, end)
                end = hi
    return total
