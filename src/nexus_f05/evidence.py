"""F05.S03 host boundary; only this adapter needs Nexus host DTOs and errors."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from .bm25 import BM25Hit, BM25Index
from .lexical import LexicalAnalyzer
from .rank import CapacityError

if TYPE_CHECKING:
    from nexus_simple.retrieval.evidence import Evidence


class BM25Evidence:
    """Pass to ComponentFactories(evidence=BM25Evidence) for one fresh index per host."""

    def __init__(
        self,
        *,
        backend: str = "auto",
        order: str = "stable",
        scorer: str = "auto",
        max_bytes: int = 32 * 1024 * 1024,
        max_sentences: int = 100_000,
    ) -> None:
        from nexus_simple.lexical_data import LEXICAL_RULES

        self.index = BM25Index(
            LexicalAnalyzer(LEXICAL_RULES, backend=backend),
            max_bytes=max_bytes,
            max_sentences=max_sentences,
            order=order,
            scorer=scorer,
        )

    @property
    def used(self) -> int:
        """Original UTF-8 bytes charged to this index."""
        return self.index.used

    @property
    def docs(self) -> tuple[BM25Hit, ...]:
        """Live sentence snapshot for the host's forget_entity."""
        return self.index.docs

    def add(self, source: str, text: str) -> int:
        """Translate only quota errors to the host's documented capacity error."""
        try:
            return self.index.add(source, text)
        except CapacityError as exc:
            from nexus_simple import CapacityError as HostLimit

            raise HostLimit(str(exc)) from exc

    def search(self, text: str, top_k: int = 3) -> list[Evidence]:
        """Return the host's concrete Evidence values, not generated answers."""
        from nexus_simple.retrieval.evidence import Evidence

        return [
            Evidence(row.source, row.start, row.end, row.text, row.score)
            for row in self.index.search(text, top_k)
        ]

    def delete_sources(self, sources: Iterable[str]) -> int:
        """Hide all sentences belonging to these sources."""
        return self.index.delete_sources(sources)

    def compact(self) -> int:
        """Return the number of purged sentences."""
        return self.index.compact()
