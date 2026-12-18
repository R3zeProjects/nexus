"""One ordered ledger. Bodies, document versions and input occurrences stay distinct."""
from __future__ import annotations

import hashlib

from ._archive_io import Handle
from ._archive_types import (
    ArchiveCounts, ArchiveFormatError, ArchiveMismatch, ArchiveReceipt, BatchConflict, guard, require,
)
from ._document_types import FORMAT
from .bounds import DEFAULT
from .documents import (
    DigestCollision, Key, Material, Reference, ReferenceMismatch, Seal, Snapshot, VersionConflict,
    legacy_hash,
)


def _head(db, handle: Handle) -> int:
    scope = handle.namespace
    marker = db.execute("SELECT revision,guard FROM f04_scopes WHERE ns=?", (scope,)).fetchone()
    count, lo, hi = db.execute(
        "SELECT COUNT(*),MIN(revision),MAX(revision) FROM f04_batches WHERE ns=?", (scope,)
    ).fetchone()
    if marker is None:
        require(count == 0)
        return 0
    revision, checksum = marker
    require(type(revision) is int and revision == hi == count and lo == 1)
    require(checksum == guard("f04-head-v1", handle.store_id, scope, revision))
    return revision


def counts(db, handle: Handle) -> ArchiveCounts:
    ns = handle.namespace
    batches = _head(db, handle)
    positions = db.execute("SELECT COUNT(*) FROM f04_positions WHERE ns=?", (ns,)).fetchone()[0]
    versions = db.execute("SELECT COUNT(*) FROM f04_versions WHERE ns=?", (ns,)).fetchone()[0]
    bodies, size = db.execute(
        "SELECT COUNT(*),coalesce(sum(length(body)),0) FROM f04_bodies WHERE ns=?", (ns,)
    ).fetchone()
    result = ArchiveCounts(batches, positions, versions, bodies, size)
    result.check(handle.limits)
    return result


def _entry(db, handle: Handle, name: str):
    row = db.execute(
        "SELECT revision,seal,items,guard FROM f04_batches WHERE ns=? AND batch_id=?",
        (handle.namespace, name),
    ).fetchone()
    if row is None:
        return None
    revision, digest, items, checksum = row
    require(type(items) is int and 0 <= items <= 4096)
    try:
        receipt = ArchiveReceipt(handle.store_id, handle.namespace, name, revision, Seal(FORMAT, digest))
    except (ValueError, TypeError):
        raise ArchiveFormatError("invalid batch header") from None
    require(checksum == receipt.header(items))
    return receipt, items


def lookup(db, handle: Handle, name: str) -> ArchiveReceipt | None:
    _head(db, handle)
    value = _entry(db, handle, name)
    return value[0] if value else None


# A body is never projected as text by SQLite: embedded NUL must round-trip exactly.
_BOUNDED = (
    "CASE WHEN typeof(b.body)='blob' AND length(b.body)<=33554432 THEN b.body END, "
    "b.octets,b.points,b.hint"
)
_READ = (
    "SELECT p.ordinal,p.owner,p.doc_id,p.version,v.source,v.digest," + _BOUNDED +
    " FROM f04_positions p "
    "LEFT JOIN f04_versions v ON v.ns=p.ns AND v.owner=p.owner AND v.doc_id=p.doc_id "
    "AND v.version=p.version LEFT JOIN f04_bodies b ON b.ns=v.ns AND b.digest=v.digest "
    "WHERE p.ns=? AND p.batch_id=? ORDER BY p.ordinal"
)


def _decode(digest, encoded) -> str:
    payload, octets, points, hint = encoded
    require(type(payload) is bytes and type(octets) is int and type(points) is int)
    require(len(payload) == octets and 0 <= points <= DEFAULT.max_input_chars)
    require(hashlib.sha256(payload).hexdigest() == digest)
    try:
        text = payload.decode("utf-8")
    except UnicodeError:
        raise ArchiveFormatError("invalid encoded body") from None
    require(len(text) == points and legacy_hash(text) == hint)
    return text


def _restore(db, receipt: ArchiveReceipt, count: int) -> Snapshot:
    items = []
    chars = size = 0
    key = (receipt.namespace, receipt.batch_id)
    for row in db.execute(_READ, key):
        ordinal, owner, doc, version, source, digest, *encoded = row
        require(type(ordinal) is int and ordinal == len(items) < count)
        text = _decode(digest, encoded)
        chars += len(text)
        size += len(encoded[0])
        require(chars <= DEFAULT.max_input_chars and size <= DEFAULT.max_input_bytes)
        try:
            items.append(Material(Key(receipt.namespace, owner, doc, version), source, text))
        except (ValueError, TypeError):
            raise ArchiveFormatError("invalid stored version") from None
    require(len(items) == count)
    try:
        snapshot = Snapshot(tuple(items))
    except (ValueError, TypeError):
        raise ArchiveFormatError("invalid stored batch") from None
    require(snapshot.seal == receipt.seal)
    return snapshot


def load(db, handle: Handle, receipt: ArchiveReceipt) -> Snapshot:
    if handle.store_id != receipt.store_id or handle.namespace != receipt.namespace:
        raise ArchiveMismatch("wrong archive or namespace")
    _head(db, handle)
    actual = _entry(db, handle, receipt.batch_id)
    if actual is None or actual[0] != receipt:
        raise ArchiveMismatch("unknown or different receipt")
    return _restore(db, receipt, actual[1])


def read(db, handle: Handle, ref: Reference) -> str:
    k = ref.key
    if k.namespace != handle.namespace:
        raise ReferenceMismatch("reference not present")
    found = db.execute(
        "SELECT batch_id FROM f04_positions WHERE ns=? AND owner=? AND doc_id=? AND version=? LIMIT 1",
        (k.namespace, k.owner, k.doc_id, k.version),
    ).fetchone()
    if found is None:
        raise ReferenceMismatch("reference not present")
    receipt = lookup(db, handle, found[0])
    require(receipt is not None)
    return load(db, handle, receipt).read(ref)


def _retain(db, ref: Reference, text: str) -> None:
    k = ref.key
    key = (k.namespace, k.owner, k.doc_id, k.version)
    present = db.execute(
        "SELECT source,digest FROM f04_versions WHERE ns=? AND owner=? AND doc_id=? AND version=?", key
    ).fetchone()
    if present is not None and present != (ref.source, ref.sha256):
        raise VersionConflict("document version changed")
    body = db.execute(
        "SELECT " + _BOUNDED + " FROM f04_bodies b WHERE ns=? AND digest=?", (k.namespace, ref.sha256)
    ).fetchone()
    if body is None:
        require(present is None)
        stored = text.encode("utf-8")
        db.execute(
            "INSERT INTO f04_bodies VALUES (?,?,?,?,?,?)",
            (k.namespace, ref.sha256, stored, len(stored), len(text), legacy_hash(text)),
        )
    elif _decode(ref.sha256, body) != text:
        if present is not None:
            raise VersionConflict("document version changed")
        raise DigestCollision("different originals have the same digest")
    if present is None:
        db.execute("INSERT INTO f04_versions VALUES (?,?,?,?,?,?)", (*key, ref.source, ref.sha256))


def _position_rows(receipt: ArchiveReceipt, snapshot: Snapshot):
    for ordinal, index in enumerate(snapshot.positions):
        key = snapshot.references[index].key
        yield (receipt.namespace, receipt.batch_id, ordinal, key.owner, key.doc_id, key.version)


def append(db, handle: Handle, name: str, snapshot: Snapshot) -> ArchiveReceipt:
    """The caller owns BEGIN IMMEDIATE. Return to the external caller only after commit."""
    current = counts(db, handle)
    prior = _entry(db, handle, name)
    if prior is not None:
        original = _restore(db, *prior)
        if original != snapshot:
            raise BatchConflict("batch ID already identifies another input")
        return prior[0]

    ns = handle.namespace
    revision = current.batches + 1
    total = len(snapshot.positions)
    ArchiveCounts(revision, current.positions + total, current.versions, current.bodies,
                  current.body_bytes).check(handle.limits)
    receipt = ArchiveReceipt(handle.store_id, ns, name, revision, snapshot.seal)
    marker = guard("f04-head-v1", handle.store_id, ns, revision)
    if current.batches:
        db.execute("UPDATE f04_scopes SET revision=?,guard=? WHERE ns=?", (revision, marker, ns))
    else:
        db.execute("INSERT INTO f04_scopes VALUES (?,?,?)", (ns, revision, marker))

    db.execute("INSERT INTO f04_batches VALUES (?,?,?,?,?,?)",
               (ns, name, revision, receipt.seal.digest, total, receipt.header(total)))
    for ref in snapshot.references:
        _retain(db, ref, snapshot.read(ref))
    db.executemany("INSERT INTO f04_positions VALUES (?,?,?,?,?,?)", _position_rows(receipt, snapshot))
    counts(db, handle)
    require(load(db, handle, receipt) == snapshot)
    return receipt


def audit(db, handle: Handle) -> ArchiveCounts:
    require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)])
    require(db.execute("PRAGMA foreign_key_check").fetchone() is None)
    stats = counts(db, handle)
    ns = handle.namespace
    expected = 0
    for (name,) in db.execute("SELECT batch_id FROM f04_batches WHERE ns=? ORDER BY revision", (ns,)):
        current = _entry(db, handle, name)
        require(current is not None)
        expected += current[1]
        _restore(db, *current)
    require(expected == stats.positions)
    missing = db.execute(
        "SELECT 1 FROM f04_versions v WHERE v.ns=? AND NOT EXISTS ("
        "SELECT 1 FROM f04_positions p WHERE p.ns=v.ns AND p.owner=v.owner AND "
        "p.doc_id=v.doc_id AND p.version=v.version) LIMIT 1", (ns,),
    ).fetchone()
    require(missing is None)
    stranded = db.execute(
        "SELECT 1 FROM f04_bodies b WHERE b.ns=? AND NOT EXISTS ("
        "SELECT 1 FROM f04_versions v WHERE v.ns=b.ns AND v.digest=b.digest) LIMIT 1", (ns,),
    ).fetchone()
    require(stranded is None)
    return stats
