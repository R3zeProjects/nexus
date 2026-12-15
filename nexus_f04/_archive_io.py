"""Closed v1 schema, dedicated SQLite transactions and generation checks."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import astuple, dataclass
import os
from pathlib import Path
import secrets
import sqlite3
import stat

from ._archive_types import ArchiveFormatError, ArchiveLimits, ArchiveMismatch, check_store, guard, require
from ._document_types import _label, _number

APP = int.from_bytes(b"NF04", "big")
VERSION = 1

_TABLES = {
    "f04_info": (
        "singleton INTEGER PRIMARY KEY CHECK(singleton=1), store_id TEXT NOT NULL, "
        "max_batches INTEGER NOT NULL, max_positions INTEGER NOT NULL, max_versions INTEGER NOT NULL, "
        "max_bodies INTEGER NOT NULL, max_body_bytes INTEGER NOT NULL, guard TEXT NOT NULL"
    ),
    "f04_scopes": (
        "ns TEXT PRIMARY KEY NOT NULL, revision INTEGER NOT NULL, guard TEXT NOT NULL"
    ),
    "f04_bodies": (
        "ns TEXT NOT NULL, digest TEXT NOT NULL, body BLOB NOT NULL, "
        "octets INTEGER NOT NULL, points INTEGER NOT NULL, hint TEXT NOT NULL, "
        "PRIMARY KEY(ns,digest), FOREIGN KEY(ns) REFERENCES f04_scopes(ns)"
    ),
    "f04_versions": (
        "ns TEXT NOT NULL, owner TEXT NOT NULL, doc_id TEXT NOT NULL, version INTEGER NOT NULL, "
        "source TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(ns,owner,doc_id,version), "
        "FOREIGN KEY(ns,digest) REFERENCES f04_bodies(ns,digest)"
    ),
    "f04_batches": (
        "ns TEXT NOT NULL, batch_id TEXT NOT NULL, revision INTEGER NOT NULL, seal TEXT NOT NULL, "
        "items INTEGER NOT NULL, guard TEXT NOT NULL, PRIMARY KEY(ns,batch_id), UNIQUE(ns,revision), "
        "FOREIGN KEY(ns) REFERENCES f04_scopes(ns)"
    ),
    "f04_positions": (
        "ns TEXT NOT NULL, batch_id TEXT NOT NULL, ordinal INTEGER NOT NULL, owner TEXT NOT NULL, "
        "doc_id TEXT NOT NULL, version INTEGER NOT NULL, PRIMARY KEY(ns,batch_id,ordinal), "
        "FOREIGN KEY(ns,batch_id) REFERENCES f04_batches(ns,batch_id), "
        "FOREIGN KEY(ns,owner,doc_id,version) REFERENCES f04_versions(ns,owner,doc_id,version)"
    ),
}
DDL = {name: f"CREATE TABLE {name} ({spec})" for name, spec in _TABLES.items()}


@dataclass(frozen=True, slots=True, repr=False)
class Handle:
    path: Path
    namespace: str
    timeout_ms: int
    store_id: str
    limits: ArchiveLimits


def local_path(value: str | Path) -> Path:
    if type(value) is not str and not isinstance(value, Path):
        raise TypeError("local path required")
    name = str(value)
    if not name or name == ":memory:" or name.lower().startswith("file:") or "\0" in name:
        raise ValueError("ordinary file required")
    path = Path(value).absolute()
    if path.is_symlink():
        raise ArchiveFormatError("refusing a linked archive")
    return path


def live_file(path: Path) -> os.stat_result:
    """Stat only. Opening and closing a live SQLite file outside SQLite can drop POSIX locks."""
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_size >= 100)
    return info


def header(path: Path) -> tuple[int, int]:
    """Only for the stationary offline v0.7.4 copy, never a live database."""
    live_file(path)
    with path.open("rb") as stream:
        data = stream.read(100)
    require(len(data) == 100 and data[:16] == b"SQLite format 3\0")
    return int.from_bytes(data[68:72], "big"), int.from_bytes(data[60:64], "big")


def _metadata(db) -> tuple[str, ArchiveLimits]:
    require(db.execute("PRAGMA application_id").fetchone() == (APP,))
    require(db.execute("PRAGMA user_version").fetchone() == (VERSION,))
    schema = db.execute("SELECT name,sql FROM sqlite_master WHERE sql IS NOT NULL "
                        "AND name NOT GLOB 'sqlite_*'").fetchall()
    require(len(schema) == len(DDL) and dict(schema) == DDL)
    rows = db.execute("SELECT * FROM f04_info LIMIT 2").fetchall()
    require(len(rows) == 1 and rows[0][0] == 1)
    _, store, *values, checksum = rows[0]
    try:
        check_store(store)
        limits = ArchiveLimits(*values)
    except (ValueError, TypeError):
        raise ArchiveFormatError("invalid archive configuration") from None
    require(checksum == guard("f04-info-v1", store, *values))
    return store, limits


@contextmanager
def _transaction(path: Path, timeout: int, write: bool):
    conn = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=timeout / 1000,
                           isolation_level=None)
    with closing(conn):
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            conn.execute("PRAGMA synchronous=FULL")
            require(conn.execute("PRAGMA foreign_keys").fetchone() == (1,))
            require(conn.execute("PRAGMA synchronous").fetchone() == (2,))
            require(conn.execute("PRAGMA journal_mode").fetchone() == ("delete",))
        except sqlite3.DatabaseError as exc:
            # sqlite_errorname was added in Python 3.11. Never reclassify BUSY, FULL or IOERR.
            name = getattr(exc, "sqlite_errorname", "")
            if name in {"SQLITE_NOTADB", "SQLITE_CORRUPT"} or str(exc) in {
                "file is not a database", "database disk image is malformed",
            }:
                raise ArchiveFormatError("invalid SQLite archive") from None
            raise
        if not write:
            conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield conn
            conn.commit()
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise


def initialize(value, namespace, timeout_ms, limits: ArchiveLimits | None) -> Handle:
    """Never use SQLite's implicit create on open or reuse an existing empty file."""
    _label("namespace", namespace, 1024)
    _number("timeout_ms", timeout_ms, 0, 60_000)
    path = local_path(value)
    create = limits is not None
    if create:
        if type(limits) is not ArchiveLimits:
            raise TypeError("limits must be ArchiveLimits")
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    else:
        live_file(path)  # _metadata verifies application_id and user_version in the transaction
    with _transaction(path, timeout_ms, create) as db:
        if create:
            db.execute(f"PRAGMA application_id={APP}")
            db.execute(f"PRAGMA user_version={VERSION}")
            for ddl in DDL.values():
                db.execute(ddl)
            store = secrets.token_hex(16)
            values = astuple(limits)
            checksum = guard("f04-info-v1", store, *values)
            db.execute("INSERT INTO f04_info VALUES (1,?,?,?,?,?,?,?)", (store, *values, checksum))
        store, stored_limits = _metadata(db)
    return Handle(path, namespace, timeout_ms, store, stored_limits)


@contextmanager
def access(handle: Handle, *, write=False):
    live_file(handle.path)
    with _transaction(handle.path, handle.timeout_ms, write) as db:
        store, limits = _metadata(db)
        if store != handle.store_id or limits != handle.limits:
            raise ArchiveMismatch("archive generation changed")
        yield db
