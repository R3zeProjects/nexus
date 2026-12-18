"""Bind hot windows to a live, read-only S04 snapshot. Caller serializes access."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager

from . import _archive_records
from ._archive_io import _metadata, live_file
from ._archive_types import ArchiveMismatch, require
from ._hot_types import Window
from .bounds import DEFAULT
from .documents import Reference, ReferenceMismatch


class Reader:
    """PRAGMA data_version is compared only on one retained, serialized connection."""

    def __init__(self, handle):
        self.handle = handle
        self.connection = None
        self.identity = None
        self.version = None
        self.warm: dict[Window, str] = {}

    def close(self):
        self.warm.clear()
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        self.identity = self.version = None

    @contextmanager
    def snapshot(self):
        """Keep the original locked for reading through the hot metadata commit."""
        h = self.handle
        info = live_file(h.path)
        identity = (info.st_dev, info.st_ino)
        if self.connection is None:
            self.connection = sqlite3.connect(
                h.path.as_uri() + "?mode=ro",
                uri=True,
                isolation_level=None,
                timeout=h.timeout_ms / 1000,
                check_same_thread=False,
            )
            self.identity = identity
            self.connection.execute("PRAGMA trusted_schema=OFF")
            self.connection.execute("PRAGMA query_only=ON")
        elif identity != self.identity:
            raise ArchiveMismatch("archive file replaced")
        db = self.connection
        db.execute("BEGIN")
        try:
            require(db.execute("PRAGMA journal_mode").fetchone() == ("delete",))
            if _metadata(db) != (h.store_id, h.limits):
                raise ArchiveMismatch("archive generation changed")
            (stamp,) = db.execute("PRAGMA data_version").fetchone()
            if stamp != self.version:
                self.warm.clear()
                self.version = stamp
            yield self
        finally:
            db.rollback()

    def current_length(self, ref: Reference) -> int | None:
        """Only the greatest explicit version per owner and document may be active."""
        k = ref.key
        if k.namespace != self.handle.namespace:
            return None
        row = self.connection.execute(
            "SELECT v.version,v.source,v.digest,b.points FROM f04_versions v "
            "LEFT JOIN f04_bodies b ON b.ns=v.ns AND b.digest=v.digest "
            "WHERE v.ns=? AND v.owner=? AND v.doc_id=? ORDER BY v.version DESC LIMIT 1",
            (k.namespace, k.owner, k.doc_id),
        ).fetchone()
        if row is None or row[:3] != (k.version, ref.source, ref.sha256):
            return None
        require(type(row[3]) is int and 0 <= row[3] <= DEFAULT.max_input_chars)
        return row[3]

    def current(self, w: Window) -> bool:
        length = self.current_length(w.reference)
        return length is not None and w.end <= length

    def verify(self, w: Window):
        if not self.current(w):
            raise ReferenceMismatch("window is absent, inactive or out of range")

    def read(self, ref: Reference) -> str:
        return _archive_records.read(self.connection, self.handle, ref)

    def quote(self, w: Window) -> str:
        """Call only after verify, for a resident or newly accepted window."""
        if w not in self.warm:
            text = self.read(w.reference)
            require(w.end <= len(text))
            self.warm[w] = text[w.start : w.end]
        return self.warm[w]

    def restrict(self, entries):
        self.warm = {w: text for w, text in self.warm.items() if w in entries}
