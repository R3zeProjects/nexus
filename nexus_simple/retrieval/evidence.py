"""Bounded document evidence index, lexical BM25 with source offsets.

Returns source sentences, never generated answers. Separate from trusted fact writes.
"""
from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from heapq import nsmallest
import math
import re
from typing import Iterable

from nexus_simple.lexical_data import LEXICAL_RULES
from nexus_simple.memory_core.language import terms
from nexus_simple.memory_core.store import CapacityError

try:
    import numpy as _np
except ImportError:
    _np = None

STOP = set(LEXICAL_RULES["stop_words"])
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def tokens(text: str) -> list[str]:
    """Tokenize, stem, and filter stop words and single-character tokens."""
    return [t for t in terms(text) if t not in STOP and len(t) > 1]


@dataclass(frozen=True, slots=True)
class Evidence:
    source: str
    start: int
    end: int
    text: str
    score: float = 0.0


class EvidenceIndex:
    """Bounded lexical BM25 index with O(1) tombstone deletion and compaction."""

    def __init__(self, *, max_bytes: int = 32 * 1024 * 1024, max_sentences: int = 100000) -> None:
        if max_bytes < 1 or max_sentences < 1:
            raise ValueError("limits")
        self.max_bytes = max_bytes
        self.max_sentences = max_sentences
        self.used = 0
        self.docs: list[Evidence] = []
        self._lens: list[int] = []
        self._total_len = 0
        self._posting_type = "I" if max(max_bytes, max_sentences) < 2**32 and array("I").itemsize == 4 else "Q"
        self._postings: defaultdict[str, array] = defaultdict(partial(array, self._posting_type))
        self._sources: set[str] = set()
        self._np_lens = None
        self._source_doc_ids: defaultdict[str, list[int]] = defaultdict(list)
        self._deleted_doc_ids: set[int] = set()

    def _index_sentence(self, ev: Evidence) -> None:
        counts = Counter(tokens(ev.text))
        idx = len(self.docs)
        self.docs.append(ev)
        self._source_doc_ids[ev.source].append(idx)
        length = sum(counts.values())
        self._lens.append(length)
        self._total_len += length
        for term, tf in counts.items():
            self._postings[term].extend((idx, tf))

    def add(self, source: str, text: str) -> int:
        """Split text into sentences and index them atomically under capacity limits."""
        if not isinstance(source, str) or not source or not isinstance(text, str):
            raise ValueError("source/text")
        if source in self._sources:
            raise ValueError("duplicate source; use new revision id")
        # Offsets are Unicode codepoint offsets, not bytes.
        spans: list[tuple[int, int]] = []
        start = 0
        for m in _SENTENCE_SPLIT_RE.finditer(text):
            if text[start : m.start()].strip():
                spans.append((start, m.start()))
            start = m.end()
        if text[start:].strip():
            spans.append((start, len(text)))

        size = len(text.encode("utf-8")) + len(source.encode("utf-8"))
        if self.used + size > self.max_bytes or len(self.docs) + len(spans) > self.max_sentences:
            raise CapacityError("evidence budget")

        base = len(self.docs)
        old_total = self._total_len
        try:
            for a, b in spans:
                self._index_sentence(Evidence(source, a, b, text[a:b]))
        except Exception:
            del self.docs[base:]
            del self._lens[base:]
            self._total_len = old_total
            self._source_doc_ids.pop(source, None)
            for term in list(self._postings):
                rows = self._postings[term]
                if len(rows) % 2:
                    rows.pop()
                while rows and rows[-2] >= base:
                    del rows[-2:]
                if not rows:
                    del self._postings[term]
            raise

        self._np_lens = None
        self.used += size
        self._sources.add(source)
        return len(spans)

    def delete_sources(self, sources: Iterable[str]) -> int:
        """Tombstone evidence entries by source id without rebuilding postings."""
        removed = 0
        for src in sources:
            ids = self._source_doc_ids.get(src)
            if not ids:
                continue
            newly_deleted = False
            for idx in ids:
                if idx not in self._deleted_doc_ids:
                    self._deleted_doc_ids.add(idx)
                    newly_deleted = True
            if newly_deleted:
                removed += 1
        return removed

    def compact(self) -> int:
        """Rebuild postings and compact docs list to reclaim memory from tombstoned entries."""
        if not self._deleted_doc_ids:
            return 0
        purged = len(self._deleted_doc_ids)
        kept = [ev for idx, ev in enumerate(self.docs) if idx not in self._deleted_doc_ids]
        self.docs = []
        self._lens = []
        self._total_len = 0
        self._postings.clear()
        self._source_doc_ids.clear()
        self._deleted_doc_ids.clear()
        self._np_lens = None
        self._sources = set()
        self.used = 0
        for ev in kept:
            self._index_sentence(ev)
            if ev.source not in self._sources:
                self._sources.add(ev.source)
                self.used += len(ev.source.encode("utf-8"))
            self.used += len(ev.text.encode("utf-8"))
        return purged

    def _score_numpy(self, postings: list[array], total_docs: int, avg: float, top_k: int):
        if self._np_lens is None:
            self._np_lens = _np.asarray(self._lens, dtype=_np.float64)
        scores = _np.zeros(total_docs, dtype=_np.float64)
        p_dtype = _np.uint32 if self._posting_type == "I" else _np.uint64
        for rows in postings:
            df = len(rows) // 2
            idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            pairs = _np.frombuffer(rows, dtype=p_dtype).reshape(-1, 2)
            ids = pairs[:, 0].astype(_np.intp, copy=False)
            tf = pairs[:, 1].astype(_np.float64)
            # Preserve operation order and float64 arithmetic of the reference.
            scores[ids] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * self._np_lens[ids] / avg))
        if self._deleted_doc_ids:
            scores[list(self._deleted_doc_ids)] = 0.0
        hits = _np.flatnonzero(scores > 0)
        if len(hits) > top_k:
            vals = scores[hits]
            cut = _np.partition(vals, -top_k)[-top_k]
            high = hits[vals > cut]
            tied = hits[vals == cut][: top_k - len(high)]
            hits = _np.concatenate((high, tied))
        ranked = hits[_np.lexsort((hits, -scores[hits]))]
        return ((int(i), float(scores[i])) for i in ranked)

    def _score_python(self, postings: list[array], total_docs: int, avg: float, top_k: int):
        scores: defaultdict[int, float] = defaultdict(float)
        lens = self._lens
        deleted = self._deleted_doc_ids
        inv_avg = 0.75 / avg
        if deleted:
            for rows in postings:
                df = len(rows) // 2
                idf_22 = math.log(1 + (total_docs - df + 0.5) / (df + 0.5)) * 2.2
                it = iter(rows)
                for i, tf in zip(it, it):
                    if i not in deleted:
                        scores[i] += idf_22 * tf / (tf + 1.2 * (0.25 + inv_avg * lens[i]))
        else:
            for rows in postings:
                df = len(rows) // 2
                idf_22 = math.log(1 + (total_docs - df + 0.5) / (df + 0.5)) * 2.2
                it = iter(rows)
                for i, tf in zip(it, it):
                    scores[i] += idf_22 * tf / (tf + 1.2 * (0.25 + inv_avg * lens[i]))
        return nsmallest(top_k, scores.items(), key=lambda z: (-z[1], z[0]))

    def search(self, question: str, top_k: int = 3) -> list[Evidence]:
        """Search indexed sentences using BM25."""
        if not 1 <= top_k <= 100:
            raise ValueError("top_k")
        total_docs = len(self.docs)
        if not total_docs:
            return []
        avg = max(1.0, self._total_len / total_docs)
        postings = [self._postings[t] for t in set(tokens(question)) if t in self._postings]
        use_numpy = (
            _np is not None
            and total_docs <= 1_000_000
            and sum(len(r) for r in postings) >= max(4096, total_docs // 4)
        )
        if use_numpy:
            best = self._score_numpy(postings, total_docs, avg, top_k)
        else:
            best = self._score_python(postings, total_docs, avg, top_k)
        return [
            Evidence(ev.source, ev.start, ev.end, ev.text, score)
            for i, score in best
            for ev in (self.docs[i],)
        ]
