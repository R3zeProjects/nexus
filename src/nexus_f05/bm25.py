"""Opt-in F05.S03 lexical evidence. No model, persistent cache or fact writes."""

from __future__ import annotations

import math
from array import array
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from heapq import nsmallest
from importlib.util import find_spec
from threading import Lock

from .lexical import LexicalAnalyzer, LexicalLimit, LexicalProfile, _text, sentence_ranges
from .rank import CapacityError, _integer


@dataclass(frozen=True, slots=True)
class BM25Hit:
    """A sentence and its half-open Unicode offsets in the original source."""

    source: str
    start: int
    end: int
    text: str
    score: float = 0.0


class BM25Index:
    """One bounded, in-memory S02 generation; supply authorised documents only."""

    def __init__(
        self,
        analyzer: LexicalAnalyzer,
        *,
        max_bytes: int = 32 * 1024 * 1024,
        max_sentences: int = 100_000,
        order: str = "stable",
        scorer: str = "auto",
    ) -> None:
        if type(analyzer) is not LexicalAnalyzer:
            raise TypeError("expected an S02 lexical analyzer")
        if type(order) is not str or order not in ("stable", "compat"):
            raise ValueError("choose stable or compat query order")
        if type(scorer) is not str or scorer not in ("auto", "python", "numpy"):
            raise ValueError("choose auto, python or numpy scoring")
        if scorer == "numpy" and find_spec("numpy") is None:
            raise ImportError("the explicitly requested NumPy package is unavailable")
        self._scorer = scorer
        self._norm = None
        self._order = order
        self._analyzer = analyzer
        self._max_bytes = _integer(max_bytes)
        self._max_sentences = _integer(max_sentences)
        self._lock = Lock()
        self._sources: dict[str, tuple[range, int]] = {}
        self._docs: list[BM25Hit] = []
        self._deleted: set[str] = set()
        self._used = self._total = 0
        # Keep room for expansion during Unicode normalisation.
        narrow = max(max_bytes * 32, max_sentences) < 2**32 and array("I").itemsize == 4
        self._width = "I" if narrow else "Q"
        self._lengths = array(self._width)
        self._postings: dict[str, array] = {}

    @property
    def profile(self) -> LexicalProfile:
        """Profile shared by indexing and querying for this generation."""
        return self._analyzer.profile

    @property
    def used(self) -> int:
        """Charged original UTF-8 bytes, not a resident memory estimate."""
        with self._lock:
            return self._used

    @property
    def docs(self) -> tuple[BM25Hit, ...]:
        """Immutable snapshot in insertion order, for the host's forget operation."""
        with self._lock:
            return tuple(hit for hit in self._docs if hit.source not in self._deleted)

    def add(self, source: str, text: str) -> int:
        """Index all sentences atomically, retaining exact source offsets."""
        _text(source)
        _text(text)
        with self._lock:
            if not source or source in self._sources:
                raise ValueError("a unique, nonempty source is required")
            remaining = self._max_bytes - self._used
            if len(source) + len(text) > remaining:
                raise CapacityError("evidence budget")
            charge = len(source.encode()) + len(text.encode())
            if charge > remaining:
                raise CapacityError("UTF-8 evidence budget")
            base = len(self._docs)
            try:
                spans = sentence_ranges(text, available_sentences=self._max_sentences - base)
            except LexicalLimit as exc:
                raise CapacityError("evidence sentence budget") from exc

            # Stream one sentence at a time instead of retaining a second unpacked index.
            checkpoints: dict[str, int] = {}
            total = self._total
            used = self._used + charge
            try:
                for i, (start, end) in enumerate(spans, base):
                    body = text[start:end]
                    words = self._analyzer.tokens(body)
                    self._docs.append(BM25Hit(source, start, end, body))
                    self._lengths.append(len(words))
                    total += len(words)
                    for term, tf in Counter(words).items():
                        rows = self._postings.get(term)
                        if rows is None:
                            checkpoints[term] = 0
                            rows = self._postings[term] = array(self._width)
                        else:
                            checkpoints.setdefault(term, len(rows))
                        rows.extend((i, tf))
                self._sources[source] = range(base, len(self._docs)), charge
            except BaseException:
                del self._docs[base:]
                del self._lengths[base:]
                for term, length in checkpoints.items():
                    if length:
                        del self._postings[term][length:]
                    else:
                        self._postings.pop(term, None)
                raise
            self._total, self._used = total, used
            self._norm = None
            return len(spans)

    def search(self, text: str, top_k: int = 3) -> list[BM25Hit]:
        """Return at most 100 matches by score, then insertion order for exact ties."""
        _text(text)
        if _integer(top_k) > 100:
            raise ValueError("top_k must be in 1..100")
        with self._lock:
            n = len(self._docs)
            if not n:
                return []
            terms = set(self._analyzer.tokens(text))
            # The legacy set order reproduces binary64 sums for the same hash seed.
            keys = sorted(terms) if self._order == "stable" else terms
            rows = [self._postings[t] for t in keys if t in self._postings]
            if not rows:
                return []
            avg = max(1.0, self._total / n)
            dense = self._scorer == "numpy" or (
                self._scorer == "auto"
                and n <= 1_000_000
                and sum(map(len, rows)) >= max(4096, n // 4)
                and find_spec("numpy") is not None
            )
            score = self._score_numpy if dense else self._score
            best = score(rows, n, avg, top_k)
            return [replace(self._docs[i], score=score) for i, score in best]

    def _score(self, rows, n, avg, top_k):
        scores: dict[int, float] = {}
        for posting in rows:
            df = len(posting) // 2
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            pairs = iter(posting)
            for i, tf in zip(pairs, pairs):
                if self._deleted and self._docs[i].source in self._deleted:
                    continue
                norm = 1.2 * (0.25 + 0.75 * self._lengths[i] / avg)
                scores[i] = scores.get(i, 0.0) + idf * tf * 2.2 / (tf + norm)
        return nsmallest(top_k, scores.items(), key=lambda pair: (-pair[1], pair[0]))

    def delete_sources(self, sources: Iterable[str]) -> int:
        """Hide whole sources. Keep their IDs, budget and corpus statistics until compact()."""
        if isinstance(sources, (str, bytes, bytearray)):
            raise TypeError("expected an iterable of source IDs")
        selected = set()
        for source in sources:
            _text(source)
            if not source:
                raise ValueError("empty source ID")
            selected.add(source)
        with self._lock:
            selected.intersection_update(self._sources)
            selected.difference_update(self._deleted)
            self._deleted = self._deleted | selected
            return len(selected)

    def compact(self) -> int:
        """Purge hidden sentences without retokenising; preserve survivors' original charges."""
        with self._lock:
            if not self._deleted:
                return 0
            docs = []
            lengths = array(self._width)
            sources = {}
            used = 0
            remap: list[int | None] = [None] * len(self._docs)
            for source, (ids, charge) in self._sources.items():
                if source in self._deleted:
                    continue
                start = len(docs)
                for i in ids:
                    remap[i] = len(docs)
                    docs.append(self._docs[i])
                    lengths.append(self._lengths[i])
                sources[source] = range(start, len(docs)), charge
                used += charge
            postings = {}
            for term, rows in self._postings.items():
                kept = array(self._width)
                pairs = iter(rows)
                for i, tf in zip(pairs, pairs):
                    if (new_id := remap[i]) is not None:
                        kept.extend((new_id, tf))
                if kept:
                    postings[term] = kept
            # Publish only after every replacement has been built successfully.
            purged = len(self._docs) - len(docs)
            self._total = sum(lengths)
            self._docs, self._lengths, self._postings = docs, lengths, postings
            self._sources, self._used = sources, used
            self._norm = None
            self._deleted.clear()
            return purged

    def _score_numpy(self, rows, n, avg, top_k):
        import numpy as np

        if self._norm is None:
            lengths = np.asarray(self._lengths, dtype=np.float64)
            self._norm = 1.2 * (0.25 + 0.75 * lengths / avg)
        scores = np.zeros(n, dtype=np.float64)
        dtype = np.uint32 if self._width == "I" else np.uint64
        for posting in rows:
            df = len(posting) // 2
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            pairs = np.frombuffer(posting, dtype=dtype).reshape(-1, 2)
            tf = pairs[:, 1]
            # One pair per matching sentence, always appended in sentence order.
            if df == n:
                scores += idf * tf * 2.2 / (tf + self._norm)
            else:
                ids = pairs[:, 0]
                scores[ids] += idf * tf * 2.2 / (tf + self._norm[ids])
        for source in self._deleted:
            ids = self._sources[source][0]
            scores[ids.start : ids.stop] = 0.0
        # A partial sort alone may pick arbitrary rows from the cut-off tie.
        cutoff = np.partition(scores, -top_k)[-top_k] if n > top_k else 0.0
        best = np.flatnonzero(scores > cutoff)
        if cutoff > 0.0:
            tied = np.flatnonzero(scores == cutoff)[: top_k - len(best)]
            best = np.concatenate((best, tied))
        ranked = best[np.lexsort((best, -scores[best]))]
        return ((int(i), float(scores[i])) for i in ranked)
