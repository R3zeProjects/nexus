"""Bounded S07 sidecar. A single atomic snapshot contains links and focus, not turn text."""

from __future__ import annotations

import json
import os
import secrets
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from ._archive_io import _transaction, live_file, local_path
from ._archive_types import ArchiveFormatError, ArchiveMismatch, check_store, guard, require
from ._dialogue_values import DRIVERS, MAX_TOPIC, MAX_TURNS, ROLES, Entity, Request, Row, label
from ._document_types import _label, _number, _sha
from ._hot_types import MAX_INT
from .bounds import _check
from .documents import Key, Reference
from .intents import Origin

_APP = int.from_bytes(b"ND04", "big")
_VERSION = 1
_MAX_STATE = 3 * 1024 * 1024
_DDL = (
    "CREATE TABLE dialogue_info (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
    "stream_id TEXT NOT NULL, store_id TEXT NOT NULL, ns TEXT NOT NULL, owner TEXT NOT NULL, "
    "max_turns INTEGER NOT NULL, payload BLOB NOT NULL, guard TEXT NOT NULL)"
)


def packed(origin):
    ref = origin.reference
    return [ref.key.doc_id, ref.key.version, ref.source, ref.sha256, origin.turn_id, origin.role]


@dataclass(frozen=True, slots=True, repr=False)
class Binding:
    stream_id: str
    store_id: str
    namespace: str
    owner: str
    max_turns: int

    def digest(self, payload):
        return guard(
            "f04-dialogue-v1",
            self.stream_id,
            self.store_id,
            self.namespace,
            self.owner,
            self.max_turns,
            payload.decode("utf-8"),
        )

    def origin(self, parts):
        require(type(parts) is list)
        doc, version, source, digest, turn, role = parts
        ref = Reference(Key(self.namespace, self.owner, doc, version), source, digest)
        return Origin(ref, turn, role)

    def request(self, action, **kw):
        return Request(self.stream_id, self.store_id, self.namespace, self.owner, action, **kw)


@dataclass(slots=True, repr=False)
class State:
    serial: int = 0
    sequence: int = 0
    fingerprint: str = ""
    rows: tuple[Row, ...] = ()
    focus: tuple[Entity, ...] = ()

    def encode(self):
        rows = [[r.row_id, r.sequence, packed(r.origin)] for r in self.rows]
        focus = [[e.text, packed(e.origin), e.explicit] for e in self.focus]
        raw = json.dumps(
            [self.serial, self.sequence, self.fingerprint, rows, focus],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        _check("dialogue_state", _MAX_STATE, len(raw))
        return raw

    @classmethod
    def decode(cls, binding, payload):
        raw = json.loads(payload.decode("utf-8"))
        require(type(raw) is list)
        serial, sequence, fingerprint, rows, focus = raw
        _number("sequence", sequence, 0, MAX_INT)
        _number("serial", serial, 0, sequence)
        if sequence:
            _sha(fingerprint)
        else:
            require(fingerprint == "" and not rows and not focus)
        require(type(rows) is list and len(rows) <= 2 * binding.max_turns)
        require(type(focus) is list and len(focus) <= MAX_TOPIC)
        history = []
        last_id = last_sequence = 0
        for row_id, seq, parts in rows:
            _number("row_id", row_id, last_id + 1, serial)
            _number("row sequence", seq, last_sequence + 1, sequence)
            origin = binding.origin(parts)
            require(origin.role in ROLES)
            history.append(Row(row_id, seq, origin))
            last_id, last_sequence = row_id, seq
        entities = {}
        for name, parts, explicit in focus:
            label(name)
            origin = binding.origin(parts)
            require(origin.role in DRIVERS and type(explicit) is bool)
            require(name.casefold() not in entities)
            entities[name.casefold()] = Entity(name, origin, explicit)
        result = cls(serial, sequence, fingerprint, tuple(history), tuple(entities.values()))
        require(result.encode() == payload)
        return result


def _read(db):
    require(db.execute("PRAGMA application_id").fetchone() == (_APP,))
    require(db.execute("PRAGMA user_version").fetchone() == (_VERSION,))
    schema = db.execute(
        "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
    ).fetchall()
    require(schema == [(_DDL,)])
    rows = db.execute(
        "SELECT singleton,stream_id,store_id,ns,owner,max_turns,"
        "CASE WHEN typeof(payload)='blob' AND length(payload)<=? THEN payload END,guard "
        "FROM dialogue_info LIMIT 2",
        (_MAX_STATE,),
    ).fetchall()
    require(len(rows) == 1 and rows[0][0] == 1)
    _, stream_id, store_id, ns, owner, max_turns, payload, checksum = rows[0]
    try:
        check_store(stream_id)
        check_store(store_id)
        _label("namespace", ns, 1024)
        _label("owner", owner, 1024)
        _number("max_turns", max_turns, 1, MAX_TURNS)
        binding = Binding(stream_id, store_id, ns, owner, max_turns)
        require(type(payload) is bytes and checksum == binding.digest(payload))
        return binding, State.decode(binding, payload)
    except (ValueError, TypeError, RecursionError):
        raise ArchiveFormatError("inconsistent dialogue data") from None


@dataclass(frozen=True, slots=True, repr=False)
class Index:
    path: Path
    timeout_ms: int
    binding: Binding

    @classmethod
    def connect(cls, value, archive, owner, max_turns, timeout_ms):
        _label("owner", owner, 1024)
        _number("timeout_ms", timeout_ms, 0, 60000)
        path = local_path(value)
        create = max_turns is not None
        if create:
            _number("max_turns", max_turns, 1, MAX_TURNS)
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
        else:
            live_file(path)
        with _transaction(path, timeout_ms, create) as db:
            if create:
                db.execute(f"PRAGMA application_id={_APP}")
                db.execute(f"PRAGMA user_version={_VERSION}")
                db.execute(_DDL)
                new = Binding(secrets.token_hex(16), archive.store_id, archive.namespace, owner, max_turns)
                raw = State().encode()
                db.execute(
                    "INSERT INTO dialogue_info VALUES (1,?,?,?,?,?,?,?)",
                    (new.stream_id, new.store_id, new.namespace, new.owner, max_turns, raw, new.digest(raw)),
                )
            binding, _ = _read(db)
            if (binding.store_id, binding.namespace, binding.owner) != (
                archive.store_id,
                archive.namespace,
                owner,
            ):
                raise ArchiveMismatch("dialogue belongs to another archive or owner")
        return cls(path, timeout_ms, binding)

    @contextmanager
    def operation(self, *, write: bool, recheck):
        live_file(self.path)
        with _transaction(self.path, self.timeout_ms, write) as db:
            binding, before = _read(db)
            if binding != self.binding:
                raise ArchiveMismatch("dialogue generation changed")
            state = replace(before)
            yield state
            if state != before:
                require(write)
                payload = state.encode()
                db.execute(
                    "UPDATE dialogue_info SET payload=?,guard=? WHERE singleton=1",
                    (payload, binding.digest(payload)),
                )
                require(_read(db) == (binding, state))
            recheck()
