"""Opt-in F05.S03 lexical evidence. No model, persistent cache or fact writes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BM25Hit:
    """A sentence and its half-open Unicode offsets in the original source."""

    source: str
    start: int
    end: int
    text: str
    score: float = 0.0
