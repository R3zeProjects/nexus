"""Canonical private bodies, separate from the SQLite catalogue and its journals."""

from __future__ import annotations

import hashlib
import os
import stat
from contextlib import contextmanager

from ._prepared_types import MAX_PACKET, PreparedError, require
from .bounds import DEFAULT, _check
from .documents import Key, Material
from .transfer import restore_transfer

_MAGIC = b"F04PREP\x01"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def uint(x):
    return x.to_bytes(8, "big")


def _field(buf, text):
    raw = text.encode("utf-8")
    buf.extend(uint(len(raw)))
    buf.extend(raw)


def pack(plan):
    snap = plan.snapshot
    buf = bytearray(_MAGIC + uint(len(snap.positions)))
    for slot in snap.positions:
        ref = snap.references[slot]
        _field(buf, ref.key.doc_id)
        buf.extend(uint(ref.key.version))
        _field(buf, ref.source)
        _field(buf, snap.read(ref))
        _check("prepared_packet", MAX_PACKET, len(buf))
    _check("prepared_packet", MAX_PACKET, len(buf) + len(plan.manifest))
    buf.extend(plan.manifest)
    return bytes(buf)


class _Reader:
    def __init__(self, data):
        require(data.startswith(_MAGIC))
        self.view = memoryview(data)[len(_MAGIC) :]

    def take(self, n):
        require(n <= len(self.view))
        result = self.view[:n]
        self.view = self.view[n:]
        return result

    def uint(self):
        return int.from_bytes(self.take(8), "big")

    def text(self, limit):
        n = self.uint()
        require(n <= limit)
        return bytes(self.take(n)).decode("utf-8")


def unpack(scope, op, receipt, data):
    """Recover the fixed P1 profile; the separately checked receipt supplies its digest."""
    try:
        require(len(data) == receipt.octets and digest(data) == receipt.payload_digest)
        rd = _Reader(data)
        require(rd.uint() == receipt.materials)
        materials = []
        for _ in range(receipt.materials):
            key = Key(scope.namespace, scope.owner, rd.text(1024), rd.uint())
            materials.append(Material(key, rd.text(4096), rd.text(DEFAULT.max_input_bytes)))
        plan = restore_transfer(tuple(materials), bytes(rd.view), expected_digest=receipt.plan_digest)
        require(plan.scope == scope and plan.operation_id == op and len(plan.parts) == receipt.parts)
        return plan
    except (ValueError, TypeError, OverflowError, RecursionError):
        pass
    raise PreparedError("invalid prepared package")


def sync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def private(info, *, directory=False):
    mode = info.st_mode
    require(
        stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode) and info.st_nlink == 1,
        "private local object required",
    )
    if os.name == "posix":
        require(not mode & 0o077 and info.st_uid == os.geteuid(), "private owner permissions required")


@contextmanager
def _stream(path, *, writable=False):
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        prior = path.lstat()
    except FileNotFoundError:
        require(writable, "missing prepared material")
        flags |= os.O_CREAT | os.O_EXCL
        prior = None
    if prior is not None:
        private(prior)
    fd = os.open(path, flags | (os.O_RDWR if writable else os.O_RDONLY), 0o600)
    with os.fdopen(fd, "r+b" if writable else "rb") as stream:
        actual = os.fstat(fd)
        private(actual)
        require(prior is None or os.path.samestat(prior, actual), "prepared file replaced")
        yield stream, actual.st_size


def get(path, receipt):
    with _stream(path / receipt.filename) as (stream, size):
        require(size == receipt.octets, "wrong prepared size")
        data = stream.read(size + 1)
    require(len(data) == size and digest(data) == receipt.payload_digest, "wrong prepared digest")
    return data


def append(stream, tail):
    if stream.write(tail) != len(tail):
        raise OSError("incomplete prepared write")


def put(path, receipt, payload):
    """A possible interrupted prefix may only be extended in place by the same plan."""
    with _stream(path / receipt.filename, writable=True) as (stream, size):
        require(size <= len(payload) and stream.read(size + 1) == payload[:size], "changed pending material")
        if size < len(payload):
            stream.seek(size)
            append(stream, memoryview(payload)[size:])
        stream.flush()
        os.fsync(stream.fileno())
    sync_dir(path)
    require(get(path, receipt) == payload, "prepared verification failed")
