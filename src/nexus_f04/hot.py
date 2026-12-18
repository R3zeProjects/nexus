"""Opt-in F04 S05: bounded hot quotes over a separate, unchanged ColdArchive."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from ._archive_io import access
from ._archive_types import ArchiveMismatch, permission
from ._document_types import _number
from ._hot_index import Index
from ._hot_reader import Reader
from ._hot_types import (
    MAX_BYTES,
    MAX_CHARS,
    MAX_INT,
    MAX_SLOTS,
    MAX_WIDTH,
    Candidate,
    Coverage,
    Entry,
    Hit,
    Window,
    extent,
    weight,
)
from .archive import ColdArchive
from .bounds import DEFAULT
from .documents import Reference, ReferenceMismatch

__all__ = ["Candidate", "Coverage", "Entry", "Hit", "HotView", "Window"]

Check = Callable[[Reference], bool]


def _check_inputs(archive):
    if type(archive) is not ColdArchive:
        raise TypeError("ColdArchive required")


class HotView:
    """Use create/open and close or a with block. Do not share a handle across fork."""

    def __init__(self, index: Index, archive: ColdArchive):
        if type(index) is not Index:
            raise TypeError("use HotView.create or HotView.open")
        _check_inputs(archive)
        if (index.binding.store_id, index.binding.namespace) != (archive.store_id, archive.namespace):
            raise ArchiveMismatch("hot file belongs to a different archive or scope")
        self._index = index
        self._reader = Reader(archive._handle)
        self._lock = threading.RLock()
        self._active = self._closed = False

    @classmethod
    def create(
        cls, path: str | Path, archive: ColdArchive, *, capacity: int = 32, timeout_ms: int = 5000
    ) -> HotView:
        _check_inputs(archive)
        _number("capacity", capacity, 1, MAX_SLOTS)
        with access(archive._handle):
            index = Index.connect(path, archive, capacity, timeout_ms)
        return cls(index, archive)

    @classmethod
    def open(cls, path: str | Path, archive: ColdArchive, *, timeout_ms: int = 5000) -> HotView:
        _check_inputs(archive)
        with access(archive._handle):
            index = Index.connect(path, archive, None, timeout_ms)
        return cls(index, archive)

    @property
    def capacity(self) -> int:
        return self._index.binding.capacity

    def close(self) -> None:
        with self._lock:
            if self._active:
                raise RuntimeError("recursive hot view operation")
            self._reader.close()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("closed hot view")
        return self

    def __exit__(self, *_):
        self.close()

    @contextmanager
    def _session(self, references, check: Check | None):
        with self._lock:
            if self._closed or self._active:
                raise RuntimeError("closed or busy hot view")
            self._active = True
            try:
                if check is None:
                    raise PermissionError("a current admission decision is required")
                if not callable(check):
                    raise TypeError("check must be callable")
                unique = tuple(dict.fromkeys(references))

                def recheck():
                    for ref in unique:
                        permission(check(ref))

                recheck()
                with self._reader.snapshot():
                    yield recheck
            except BaseException:
                self._reader.close()
                raise
            finally:
                self._active = False

    def window(
        self, reference: Reference, anchor: int, *, max_chars: int = 900, check: Check | None = None
    ) -> Window:
        """Anchor is an original code-point offset, never an index into a folded string."""
        if type(reference) is not Reference:
            raise TypeError("document reference required")
        _number("anchor", anchor, 0, DEFAULT.max_input_chars - 1)
        _number("max_chars", max_chars, 1, MAX_WIDTH)
        with (
            self._session((reference,), check) as recheck,
            self._index.operation(write=False, recheck=recheck),
        ):
            length = self._reader.current_length(reference)
            if length is None:
                raise ReferenceMismatch("reference is absent or inactive")
            _number("anchor", anchor, 0, length - 1)
            lo = max(0, min(anchor - max_chars // 3, length - max_chars))
            window = Window(reference, lo, min(length, lo + max_chars))
        return window

    def promote(
        self,
        window: Window,
        *,
        priority: float = 2.0,
        rev: int = 0,
        check: Check | None = None,
        retain: bool = False,
    ) -> Entry | None:
        """A losing newcomer returns None and never overfills the resident set."""
        permission(retain)
        if type(window) is not Window:
            raise TypeError("window required")
        score = weight("priority", priority)
        _number("rev", rev, 0, MAX_INT)
        with self._session((window.reference,), check) as recheck:
            self._reader.verify(window)
            with self._index.operation(write=True, recheck=recheck) as slots:
                slots.entries = {w: e for w, e in slots.entries.items() if self._reader.current(w)}
                result = slots.admit(window, score, rev, self.capacity)
                self._reader.restrict(slots.entries)
                if result is not None:
                    self._reader.quote(window)
        return result

    def select(
        self,
        candidates: tuple[Candidate, ...],
        *,
        max_chars: int = 750,
        max_bytes: int = MAX_BYTES,
        rev: int = 0,
        touch: bool = True,
        check: Check | None = None,
    ) -> Coverage:
        """Return full, authorized hot quotes in caller order. Never auto-escalate on miss."""
        if type(candidates) is not tuple:
            raise TypeError("tuple of candidates required")
        _number("candidate count", len(candidates), 0, MAX_SLOTS)
        if any(type(c) is not Candidate for c in candidates):
            raise TypeError("invalid candidate")
        _number("max_chars", max_chars, 0, MAX_CHARS)
        _number("max_bytes", max_bytes, 0, MAX_BYTES)
        _number("rev", rev, 0, MAX_INT)
        if type(touch) is not bool:
            raise TypeError("touch must be bool")
        with self._session((c.window.reference for c in candidates), check) as recheck:
            for window in dict.fromkeys(c.window for c in candidates):
                self._reader.verify(window)
            with self._index.operation(write=touch, recheck=recheck) as slots:
                self._reader.restrict(slots.entries)
                result = self._select(slots.entries, candidates, max_chars, max_bytes, rev if touch else None)
        return result

    def _select(self, entries, candidates, max_chars, max_bytes, rev):
        used = octets = 0
        seen = set()
        outcomes, hits = [], []
        for position, candidate in enumerate(candidates):
            w = candidate.window
            entry = entries.get(w)
            if entry is None:
                outcomes.append("miss")
                continue
            if used + w.end - w.start > max_chars:
                outcomes.append("budget")
                continue
            text = self._reader.quote(w)
            cost = len(text.encode("utf-8"))
            if octets + cost > max_bytes:
                outcomes.append("budget")
                continue
            if rev is not None and w not in seen:
                entry = entries[w] = entry.touched(rev)
                seen.add(w)
            hits.append(
                Hit(
                    w,
                    entry.record_id,
                    entry.priority,
                    entry.hits,
                    entry.created_rev,
                    entry.last_hit_rev,
                    position,
                    candidate.score,
                    text,
                )
            )
            used += len(text)
            octets += cost
            outcomes.append("hit")
        result = tuple(hits)
        return Coverage(tuple(outcomes), result, used, octets, extent(candidates), extent(result))
