"""One private metadata-only SQLite catalogue per prepared generation."""

from __future__ import annotations

import os
import re
import secrets
from contextlib import contextmanager
from dataclasses import astuple

from . import _prepared_bytes as frames
from ._archive_io import _transaction, live_file, local_path
from ._archive_types import ArchiveFormatError, guard
from ._document_types import _number
from ._prepared_types import Handle, PreparedError, PreparedLimits, PreparedReceipt, binding, require
from .bounds import _check

_APP = int.from_bytes(b"NP04", "big")
_VERSION = 1
_NAME = "catalog.sqlite"
_DDL = {
    "binding": "CREATE TABLE binding (id INTEGER PRIMARY KEY CHECK(id=1), "
    "store_id TEXT NOT NULL, scope_id TEXT NOT NULL, max_plans INTEGER NOT NULL, "
    "max_materials INTEGER NOT NULL, max_parts INTEGER NOT NULL, "
    "max_bytes INTEGER NOT NULL, seal TEXT NOT NULL)",
    "prepared": "CREATE TABLE prepared (operation_key TEXT NOT NULL UNIQUE, "
    "revision INTEGER PRIMARY KEY, plan_digest TEXT NOT NULL, payload_digest TEXT NOT NULL, "
    "materials INTEGER NOT NULL, parts INTEGER NOT NULL, octets INTEGER NOT NULL)",
}


def _seal(handle, rows):
    return guard(
        "p2-catalogue-v1",
        handle.store_id,
        handle.scope_id,
        astuple(handle.limits),
        [astuple(r)[2:] for r in rows],
    )


def _create(db, handle):
    db.execute(f"PRAGMA application_id={_APP}")
    db.execute(f"PRAGMA user_version={_VERSION}")
    for sql in _DDL.values():
        db.execute(sql)
    db.execute(
        "INSERT INTO binding VALUES (1,?,?,?,?,?,?,?)",
        (handle.store_id, handle.scope_id, *astuple(handle.limits), _seal(handle, ())),
    )


def _read(db, path, scope, expected, timeout):
    require(db.execute("PRAGMA application_id").fetchone() == (_APP,))
    require(db.execute("PRAGMA user_version").fetchone() == (_VERSION,))
    schema = db.execute(
        "SELECT name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*' LIMIT 3"
    ).fetchall()
    require(len(schema) == len(_DDL) and dict(schema) == _DDL)
    info = db.execute("SELECT * FROM binding LIMIT 2").fetchall()
    require(len(info) == 1 and info[0][0] == 1)
    _, store, scope_id, *values, seal = info[0]
    require(store == expected and scope_id == binding(expected, scope), "different prepared generation")
    try:
        limits = PreparedLimits(*values)
        handle = Handle(path, scope, store, limits, timeout)
        data = db.execute(
            "SELECT * FROM prepared ORDER BY revision LIMIT ?", (limits.max_plans + 1,)
        ).fetchall()
        receipts = tuple(PreparedReceipt(store, scope_id, *row) for row in data)
        limits.verify(receipts)
    except (ValueError, TypeError):
        raise PreparedError("invalid prepared metadata") from None
    require(all(r.revision == i for i, r in enumerate(receipts, 1)) and _seal(handle, receipts) == seal)
    return handle, receipts


def _path(path):
    try:
        directory = local_path(path)
        frames.private(directory.lstat(), directory=True)
        catalog = directory / _NAME
        frames.private(live_file(catalog))
        return catalog
    except (ArchiveFormatError, FileNotFoundError):
        raise PreparedError("unavailable prepared catalogue") from None


def initialize(path, scope, expected, limits, timeout):
    _number("timeout_ms", timeout, 0, 60000)
    scope_id = binding(expected, scope)
    if limits is not None and type(limits) is not PreparedLimits:
        raise TypeError("fixed prepared limits required")
    root = local_path(path)
    if limits is None:
        with _transaction(_path(root), timeout, False) as db:
            handle, _ = _read(db, root, scope, expected, timeout)
        return handle
    root.mkdir(mode=0o700)
    frames.private(root.lstat(), directory=True)
    file = root / _NAME
    os.close(os.open(file, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    handle = Handle(root, scope, expected, limits, timeout)
    require(scope_id == handle.scope_id)
    with _transaction(file, timeout, True) as db:
        _create(db, handle)
        require(_read(db, root, scope, expected, timeout) == (handle, ()))
    frames.sync_dir(root)
    frames.sync_dir(root.parent)
    return handle


def create(path, scope, limits, timeout):
    if type(limits) is not PreparedLimits:
        raise TypeError("fixed prepared limits required")
    return initialize(path, scope, secrets.token_hex(16), limits, timeout)


@contextmanager
def _access(handle, *, write=False):
    with _transaction(_path(handle.path), handle.timeout_ms, write) as db:
        actual, receipts = _read(db, handle.path, handle.scope, handle.store_id, handle.timeout_ms)
        require(actual == handle, "prepared binding changed")
        yield db, receipts


def _find(receipts, key):
    return next((r for r in receipts if r.operation_key == key), None)


def _outstanding(root, receipts):
    """Inspect only names in this dedicated directory. Never delete or follow an orphan."""
    expected = {r.filename for r in receipts}
    pending = None
    with os.scandir(root) as entries:
        for entry in entries:
            name = entry.name
            if name in (_NAME, _NAME + "-journal"):
                continue
            if name in expected:
                expected.remove(name)
                continue
            require(
                pending is None and re.fullmatch(r"[a-f0-9]{64}-[a-f0-9]{64}\.frame", name),
                "unexpected prepared file",
            )
            pending = name
    require(not expected, "prepared inventory incomplete")
    return pending


def prepare(handle, plan):
    key = handle.key(plan.operation_id)
    payload = frames.pack(plan)
    with _access(handle, write=True) as (db, receipts):
        previous = _find(receipts, key)
        pending = _outstanding(handle.path, receipts)
        if previous is not None:
            require(
                previous.plan_digest == plan.digest and frames.get(handle.path, previous) == payload,
                "operation already has another plan",
            )
            receipt = previous
        else:
            # Account for the new plan before even creating a payload file.
            _check("max_plans", handle.limits.max_plans, len(receipts) + 1)
            receipt = PreparedReceipt(
                handle.store_id,
                handle.scope_id,
                key,
                len(receipts) + 1,
                plan.digest,
                frames.digest(payload),
                len(plan.snapshot.positions),
                len(plan.parts),
                len(payload),
            )
            following = (*receipts, receipt)
            handle.limits.verify(following)
            require(
                pending is None or pending == receipt.filename, "exact retry required for pending material"
            )
        require(frames.unpack(handle.scope, plan.operation_id, receipt, payload) == plan, "noncanonical plan")
        if previous is None:
            db.execute("INSERT INTO prepared VALUES (?,?,?,?,?,?,?)", astuple(receipt)[2:])
            db.execute("UPDATE binding SET seal=? WHERE id=1", (_seal(handle, following),))
            require(
                _read(db, handle.path, handle.scope, handle.store_id, handle.timeout_ms)
                == (handle, following)
            )
            frames.put(handle.path, receipt, payload)
    return receipt


def read(handle, op, expected=None):
    key = handle.key(op)
    with _access(handle) as (_, receipts):
        receipt = _find(receipts, key)
        require(expected is None or receipt == expected, "unknown or stale prepared receipt")
        if receipt is None:
            pending = _outstanding(handle.path, receipts)
            require(pending is None or not pending.startswith(key + "-"), "unconfirmed prepared file")
            return None, None
        raw = frames.get(handle.path, receipt)
        return receipt, frames.unpack(handle.scope, op, receipt, raw)
