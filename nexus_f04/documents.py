"""Opt-in F04 S02 API. Pure exact sources; this module does not grant permission to read."""
from __future__ import annotations

from dataclasses import dataclass, field

from .bounds import DEFAULT, Limits
from .source import split_source
from ._document_types import (
    Citation, DigestCollision, Key, Material, Reference, ReferenceMismatch,
    RestoreMismatch, Seal, VersionConflict,
)
from ._identity import Snapshot, legacy_hash, restore

__all__ = [
    "Key","Material","Reference","Citation","Seal","Snapshot","Page","legacy_hash","restore",
    "VersionConflict","DigestCollision","ReferenceMismatch","RestoreMismatch",
]


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Page:
    """An S01 map for one exact original. The same words can occupy multiple positions."""

    reference: Reference
    citations: tuple[Citation,...]
    _text: str = field(repr=False)

    def __init__(self, snapshot: Snapshot, reference: Reference, max_chars: int = 600,
                 overlap: int = 100, *, limits: Limits = DEFAULT):
        if type(snapshot) is not Snapshot:
            raise TypeError("snapshot must be a Snapshot")
        text = snapshot.read(reference)
        fragments = split_source(text,max_chars,overlap,limits=limits)
        citations = tuple(Citation(reference,f.ordinal,f.start,f.end,f.overlap)
                          for f in fragments)
        object.__setattr__(self,"reference",reference)
        object.__setattr__(self,"citations",citations)
        object.__setattr__(self,"_text",text)

    def quote(self, citation: Citation) -> str:
        """Do not search, reinterpret, clip out-of-range values or fall back to another source."""
        if type(citation) is not Citation:
            raise TypeError("citation must be a Citation")
        if (citation.ordinal >= len(self.citations) or
                citation != self.citations[citation.ordinal]):
            raise ReferenceMismatch("citation does not match this page")
        return self._text[citation.start:citation.end]
