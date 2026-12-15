"""One private S06 SQLite sidecar per archive generation, namespace and owner."""

from __future__ import annotations

import os
import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ._archive_io import _transaction, live_file, local_path
from ._archive_types import ArchiveFormatError, ArchiveMismatch, check_store, guard, require
from ._document_types import _label, _number, _sha
from ._hot_types import MAX_INT, MAX_SLOTS, weight
from ._intent_values import Origin, Request
from .documents import Key, Reference

_APP = int.from_bytes(b"NI04", "big")
_VERSION = 1
_DDL = {
    "intent_info": (
        "CREATE TABLE intent_info (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
        "registry_id TEXT NOT NULL, store_id TEXT NOT NULL, ns TEXT NOT NULL, owner TEXT NOT NULL, "
        "capacity INTEGER NOT NULL, serial INTEGER NOT NULL, last_turn INTEGER NOT NULL, guard TEXT NOT NULL)"
    ),
    "intent_entries": (
        "CREATE TABLE intent_entries (id INTEGER PRIMARY KEY, label_hash TEXT UNIQUE NOT NULL, "
        "doc_id TEXT NOT NULL, version INTEGER NOT NULL, source TEXT NOT NULL, digest TEXT NOT NULL, "
        "turn_id INTEGER NOT NULL, automatic INTEGER NOT NULL, priority REAL NOT NULL)"
    ),
}


@dataclass(frozen=True, slots=True, repr=False)
class Binding:
    registry_id: str
    store_id: str
    namespace: str
    owner: str
    capacity: int

    def digest(self, serial, last_turn, rows):
        return guard(
            "f04-intents-v1",
            self.registry_id,
            self.store_id,
            self.namespace,
            self.owner,
            self.capacity,
            serial,
            last_turn,
            rows,
        )

    def request(self, action, origin=None, intent_id=None, automatic=None, priority=None):
        return Request(
            self.registry_id,
            self.store_id,
            self.namespace,
            self.owner,
            action,
            origin,
            intent_id,
            automatic,
            priority,
        )


@dataclass(frozen=True, slots=True, repr=False)
class Rule:
    intent_id: int
    label_hash: str
    origin: Origin
    automatic: bool
    priority: float

    def row(self):
        ref = self.origin.reference
        return (
            self.intent_id,
            self.label_hash,
            ref.key.doc_id,
            ref.key.version,
            ref.source,
            ref.sha256,
            self.origin.turn_id,
            int(self.automatic),
            self.priority,
        )


@dataclass(slots=True, repr=False)
class State:
    serial: int
    last_turn: int
    rules: dict[int, Rule]


def _read(db) -> tuple[Binding, State]:
    require(db.execute("PRAGMA application_id").fetchone() == (_APP,))
    require(db.execute("PRAGMA user_version").fetchone() == (_VERSION,))
    schema = db.execute(
        "SELECT name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
    ).fetchall()
    require(len(schema) == len(_DDL) and dict(schema) == _DDL)
    header = db.execute("SELECT * FROM intent_info LIMIT 2").fetchall()
    require(len(header) == 1 and header[0][0] == 1)
    _, registry, store, ns, owner, capacity, serial, last, checksum = header[0]
    rules = {}
    try:
        check_store(registry)
        check_store(store)
        _label("namespace", ns, 1024)
        _label("owner", owner, 1024)
        _number("capacity", capacity, 1, MAX_SLOTS)
        _number("serial", serial, 0, MAX_INT)
        _number("last_turn", last, 0, MAX_INT)
        binding = Binding(registry, store, ns, owner, capacity)
        rows = db.execute("SELECT * FROM intent_entries ORDER BY id LIMIT ?", (capacity + 1,)).fetchall()
        require(len(rows) <= capacity)
        for rid, label, doc, version, source, digest, turn, auto, priority in rows:
            _number("intent_id", rid, 1, serial)
            _sha(label)
            _number("automatic", auto, 0, 1)
            _number("turn_id", turn, auto, last)
            require(type(priority) is float and (not auto or priority == 1.5))
            origin = Origin(Reference(Key(ns, owner, doc, version), source, digest), turn, "user")
            rules[rid] = Rule(rid, label, origin, bool(auto), weight("priority", priority))
        require(checksum == binding.digest(serial, last, rows))
    except (ValueError, TypeError):
        raise ArchiveFormatError("inconsistent intent state") from None
    return binding, State(serial, last, rules)


def _publish(db, binding, before, state):
    for rid, rule in before.rules.items():
        if rule != state.rules.get(rid):
            db.execute("DELETE FROM intent_entries WHERE id=?", (rid,))
    rows = []
    for rid, rule in state.rules.items():
        row = rule.row()
        rows.append(row)
        if rule != before.rules.get(rid):
            db.execute("INSERT INTO intent_entries VALUES (?,?,?,?,?,?,?,?,?)", row)
    # Rows were loaded by ID. Updates retain dictionary order and new IDs only append.
    checksum = binding.digest(state.serial, state.last_turn, rows)
    db.execute(
        "UPDATE intent_info SET serial=?,last_turn=?,guard=? WHERE singleton=1",
        (state.serial, state.last_turn, checksum),
    )
    require(_read(db) == (binding, state))


@dataclass(frozen=True, slots=True, repr=False)
class Registry:
    path: Path
    timeout_ms: int
    binding: Binding

    @classmethod
    def connect(cls, value, archive, owner, capacity, timeout_ms):
        _label("owner", owner, 1024)
        _number("timeout_ms", timeout_ms, 0, 60000)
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
                new = Binding(secrets.token_hex(16), archive.store_id, archive.namespace, owner, capacity)
                db.execute(
                    "INSERT INTO intent_info VALUES (1,?,?,?,?,?,0,0,?)",
                    (new.registry_id, new.store_id, new.namespace, owner, capacity, new.digest(0, 0, [])),
                )
            binding, _ = _read(db)
            if (binding.store_id, binding.namespace, binding.owner) != (
                archive.store_id,
                archive.namespace,
                owner,
            ):
                raise ArchiveMismatch("intent file belongs to a different archive or scope")
        return cls(path, timeout_ms, binding)

    @contextmanager
    def operation(self, *, write: bool, recheck):
        live_file(self.path)
        with _transaction(self.path, self.timeout_ms, write) as db:
            binding, before = _read(db)
            if binding != self.binding:
                raise ArchiveMismatch("intent registry generation changed")
            state = State(before.serial, before.last_turn, before.rules.copy())
            yield state
            if state != before:
                require(write)
                _publish(db, binding, before, state)
            recheck()
