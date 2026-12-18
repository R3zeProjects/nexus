"""A separate bounded SQLite file. No user text or writes to the original archive."""

from __future__ import annotations

import os
import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ._archive_io import _transaction, live_file, local_path
from ._archive_types import ArchiveFormatError, ArchiveMismatch, check_store, guard, require
from ._document_types import _label, _number
from ._hot_types import MAX_INT, MAX_SLOTS, Entry, Window
from .documents import Key, Reference

_APP = int.from_bytes(b"NH04", "big")
_VERSION = 1
_DDL = {
    "hot_info": (
        "CREATE TABLE hot_info (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
        "hot_id TEXT NOT NULL, store_id TEXT NOT NULL, ns TEXT NOT NULL, "
        "capacity INTEGER NOT NULL, serial INTEGER NOT NULL, guard TEXT NOT NULL)"
    ),
    "hot_entries": (
        "CREATE TABLE hot_entries (record_id INTEGER PRIMARY KEY, "
        "owner TEXT NOT NULL, doc_id TEXT NOT NULL, version INTEGER NOT NULL, "
        "source TEXT NOT NULL, digest TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL, "
        "priority REAL NOT NULL, hits INTEGER NOT NULL, created_rev INTEGER NOT NULL, "
        "last_hit_rev INTEGER NOT NULL)"
    ),
}
_INSERT = "INSERT INTO hot_entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"


@dataclass(frozen=True, slots=True, repr=False)
class Binding:
    hot_id: str
    store_id: str
    namespace: str
    capacity: int

    def digest(self, serial: int, rows: list) -> str:
        return guard("f04-hot-v1", self.hot_id, self.store_id, self.namespace, self.capacity, serial, rows)


@dataclass(slots=True, repr=False)
class Slots:
    serial: int
    entries: dict[Window, Entry]

    def admit(self, window: Window, priority: float, rev: int, capacity: int) -> Entry | None:
        old = self.entries.get(window)
        if old is not None:
            entry = old.touched(rev, priority)
        else:
            entry = Entry(window, self.serial + 1, priority, 1, rev, rev)
            if len(self.entries) == capacity:
                victim = min(self.entries.values(), key=Entry.utility)
                if entry.utility() < victim.utility():
                    return None
                del self.entries[victim.window]
            self.serial = entry.record_id
        self.entries[window] = entry
        return entry


def _row(e: Entry) -> tuple:
    w = e.window
    ref = w.reference
    return (
        e.record_id,
        ref.key.owner,
        ref.key.doc_id,
        ref.key.version,
        ref.source,
        ref.sha256,
        w.start,
        w.end,
        e.priority,
        e.hits,
        e.created_rev,
        e.last_hit_rev,
    )


def _read(db) -> tuple[Binding, Slots]:
    require(db.execute("PRAGMA application_id").fetchone() == (_APP,))
    require(db.execute("PRAGMA user_version").fetchone() == (_VERSION,))
    schema = db.execute(
        "SELECT name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
    ).fetchall()
    require(len(schema) == len(_DDL) and dict(schema) == _DDL)
    head = db.execute("SELECT * FROM hot_info LIMIT 2").fetchall()
    require(len(head) == 1 and head[0][0] == 1)
    _, hot_id, store_id, ns, capacity, serial, checksum = head[0]
    entries = {}
    try:
        check_store(hot_id)
        check_store(store_id)
        _label("namespace", ns, 1024)
        _number("capacity", capacity, 1, MAX_SLOTS)
        _number("serial", serial, 0, MAX_INT)
        binding = Binding(hot_id, store_id, ns, capacity)
        rows = db.execute("SELECT * FROM hot_entries ORDER BY record_id LIMIT ?", (capacity + 1,)).fetchall()
        require(len(rows) <= capacity)
        for rid, owner, doc, ver, source, digest, lo, hi, priority, hits, created, last in rows:
            window = Window(Reference(Key(ns, owner, doc, ver), source, digest), lo, hi)
            entry = Entry(window, rid, priority, hits, created, last)
            require(rid <= serial and window not in entries and type(priority) is float)
            entries[window] = entry
        require(binding.digest(serial, rows) == checksum)
    except (ValueError, TypeError):
        raise ArchiveFormatError("inconsistent hot state") from None
    return binding, Slots(serial, entries)


def _publish(db, binding: Binding, before: Slots, after: Slots) -> None:
    db.executemany(
        "DELETE FROM hot_entries WHERE record_id=?",
        ((e.record_id,) for w, e in before.entries.items() if w not in after.entries),
    )
    rows = []
    for window, entry in after.entries.items():
        row = _row(entry)
        rows.append(row)
        old = before.entries.get(window)
        if old is None:
            db.execute(_INSERT, row)
        elif old != entry:
            db.execute(
                "UPDATE hot_entries SET priority=?,hits=?,last_hit_rev=? WHERE record_id=?",
                (entry.priority, entry.hits, entry.last_hit_rev, entry.record_id),
            )
    # Existing rows were read by increasing record_id; new IDs are strictly increasing.
    db.execute(
        "UPDATE hot_info SET serial=?,guard=? WHERE singleton=1",
        (after.serial, binding.digest(after.serial, rows)),
    )
    require(_read(db) == (binding, after))


@dataclass(frozen=True, slots=True, repr=False)
class Index:
    path: Path
    timeout_ms: int
    binding: Binding

    @classmethod
    def connect(cls, value, archive, capacity: int | None, timeout_ms: int) -> Index:
        _number("timeout_ms", timeout_ms, 0, 60_000)
        path = local_path(value)
        create = capacity is not None
        if create:
            _number("capacity", capacity, 1, MAX_SLOTS)
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
        else:
            live_file(path)
        with _transaction(path, timeout_ms, create) as db:
            if create:
                db.execute(f"PRAGMA application_id={_APP}")
                db.execute(f"PRAGMA user_version={_VERSION}")
                for ddl in _DDL.values():
                    db.execute(ddl)
                hot_id = secrets.token_hex(16)
                new = Binding(hot_id, archive.store_id, archive.namespace, capacity)
                db.execute(
                    "INSERT INTO hot_info VALUES (1,?,?,?,?,0,?)",
                    (hot_id, new.store_id, new.namespace, capacity, new.digest(0, [])),
                )
            binding, _ = _read(db)
            if binding.store_id != archive.store_id or binding.namespace != archive.namespace:
                raise ArchiveMismatch("hot file belongs to a different archive or scope")
        return cls(path, timeout_ms, binding)

    @contextmanager
    def operation(self, *, write: bool, recheck):
        live_file(self.path)
        with _transaction(self.path, self.timeout_ms, write) as db:
            binding, before = _read(db)
            if binding != self.binding:
                raise ArchiveMismatch("hot generation changed")
            after = Slots(before.serial, before.entries.copy())
            yield after
            if after != before:
                require(write)
                _publish(db, binding, before, after)
            recheck()
