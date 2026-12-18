"""Resolve approved dialogue sources in one S04 snapshot, verifying each batch once."""

from __future__ import annotations

from contextlib import closing

from . import _archive_records
from ._archive_types import require
from ._dialogue_values import MAX_ORIGINAL
from .bounds import _check
from .documents import ReferenceMismatch


def origins(state):
    return tuple(dict.fromkeys(item.origin for item in (*state.rows, *state.focus)))


def current(reader, origin, *, stored):
    ref = origin.reference
    length = reader.current_length(ref)
    if length is None:
        if not stored:
            raise ReferenceMismatch("missing or superseded dialogue origin")
        k = ref.key
        row = reader.connection.execute(
            "SELECT MAX(version) FROM f04_versions WHERE ns=? AND owner=? AND doc_id=?",
            (k.namespace, k.owner, k.doc_id),
        ).fetchone()
        require(type(row[0]) is int and row[0] > k.version)
        return False
    _check("original", MAX_ORIGINAL, length)
    return True


def resolve(reader, sources):
    """No cached material across calls. Filter the verified archive to exact requested references."""
    refs = tuple(dict.fromkeys(o.reference for o in sources))
    if not refs:
        return {}
    if len(refs) == 1:
        return {refs[0]: reader.read(refs[0])}
    pending = {(ref.key.doc_id, ref.key.version): ref for ref in refs}
    require(len(pending) == len(refs))
    scope = refs[0].key
    docs = [r.key.doc_id for r in refs]
    db = reader.connection
    slots = ",".join("?" for _ in docs)
    rows = db.execute(
        "SELECT doc_id, version, batch_id FROM f04_positions "
        "WHERE ns=? AND owner=? AND doc_id IN (" + slots + ") ORDER BY batch_id,ordinal",
        (scope.namespace, scope.owner, *docs),
    )
    batches = {}
    with closing(rows):
        for doc, version, batch in rows:
            ref = pending.pop((doc, version), None)
            if ref is not None:
                batches.setdefault(batch, []).append(ref)
                if not pending:
                    break
    require(not pending)
    texts = {}
    for batch, members in batches.items():
        receipt = _archive_records.lookup(db, reader.handle, batch)
        require(receipt is not None)
        snapshot = _archive_records.load(db, reader.handle, receipt)
        for ref in members:
            texts[ref] = snapshot.read(ref)
        del snapshot
    return texts
