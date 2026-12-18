"""Read a stationary closed v0.7.4 copy. Never upgrade or manufacture missing identities."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

from ._archive_io import header, local_path
from ._archive_types import DEFAULT_LIMITS, ArchiveFormatError, ArchiveLimits, permission, require
from ._document_types import _label
from .bounds import DEFAULT, _check
from .documents import legacy_hash


@dataclass(frozen=True, slots=True, repr=False)
class LegacyLabel:
    record_id: int
    namespace: str
    source: str
    doc_id: str
    created_rev: int


@dataclass(frozen=True, slots=True, repr=False)
class LegacyRow:
    label: LegacyLabel
    text: str
    content_hash: str
    entities: tuple[str, ...]
    tokens: tuple[str, ...]

    @property
    def unknown_fields(self) -> tuple[str, ...]:
        return ("owner", "version", "trusted", "positions", "original", "turn_id", "retention")


_COLUMNS = (
    ("id", "INTEGER"), ("namespace", "TEXT"), ("content_hash", "TEXT"), ("source", "TEXT"),
    ("doc_id", "TEXT"), ("text", "TEXT"), ("entities_json", "TEXT"), ("tokens_json", "TEXT"),
    ("created_rev", "INTEGER"),
)


def _list(data) -> tuple[str, ...]:
    require(type(data) is str)
    try:
        items = json.loads(data)
        require(type(items) is list and all(type(value) is str for value in items))
        for value in items:
            value.encode("utf-8")
    except (ValueError, RecursionError):
        raise ArchiveFormatError("invalid legacy list") from None
    return tuple(items)


def _decode(row, ns: str) -> LegacyRow:
    rid, scope, digest, source, doc, text, entities, tokens, revision = row
    require(type(rid) is int and rid > 0 and scope == ns)
    require(type(revision) is int and all(type(s) is str for s in (source, doc, text, digest)))
    require(bool(text) and text == text.strip() and legacy_hash(text) == digest)
    return LegacyRow(LegacyLabel(rid, ns, source, doc, revision), text, digest, _list(entities), _list(tokens))


def _validate(db, ns: str, limits: ArchiveLimits):
    kind = db.execute("SELECT type,sql FROM sqlite_master WHERE name='cold_records'").fetchone()
    require(kind is not None and kind[0] == "table" and kind[1].startswith("CREATE TABLE "))
    columns = db.execute("PRAGMA table_info(cold_records)").fetchall()
    require(tuple((r[1], r[2]) for r in columns) == _COLUMNS and columns[0][5] == 1)
    require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)])
    count, size, largest, metadata = db.execute(
        "SELECT COUNT(*),coalesce(sum(length(CAST(text AS BLOB))),0),"
        "coalesce(max(length(CAST(text AS BLOB))),0),"
        "coalesce(max(length(CAST(entities_json AS BLOB))+length(CAST(tokens_json AS BLOB))"
        "+length(CAST(source AS BLOB))+length(CAST(doc_id AS BLOB))),0) "
        "FROM cold_records WHERE namespace=?", (ns,),
    ).fetchone()
    _check("max_positions", limits.max_positions, count)
    _check("max_bodies", limits.max_bodies, count)
    _check("max_body_bytes", limits.max_body_bytes, size)
    _check("max_input_bytes", DEFAULT.max_input_bytes, largest)
    _check("max_legacy_row_metadata", DEFAULT.max_input_bytes, metadata)


def read_legacy(path: str | Path, namespace: str, *, allowed: bool = False,
                limits: ArchiveLimits = DEFAULT_LIMITS) -> tuple[LegacyRow, ...]:
    """The caller supplies an offline copy, never a live database or an untrusted file."""
    permission(allowed)
    _label("namespace", namespace, 1024)
    if type(limits) is not ArchiveLimits:
        raise TypeError("limits must be ArchiveLimits")
    file = local_path(path)
    require(header(file) == (0, 0))
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(str(file) + suffix)
        require(not sidecar.exists() and not sidecar.is_symlink())
    conn = sqlite3.connect(file.as_uri() + "?mode=ro&immutable=1", uri=True, isolation_level=None)
    with closing(conn):
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        _validate(conn, namespace, limits)
        rows = conn.execute(
            "SELECT id,namespace,content_hash,source,doc_id,text,entities_json,tokens_json,created_rev "
            "FROM cold_records WHERE namespace=? ORDER BY id", (namespace,),
        )
        return tuple(_decode(row, namespace) for row in rows)
