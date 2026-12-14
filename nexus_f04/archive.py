"""Opt-in F04 S04. One explicit archive namespace per handle, no F03 or search dependencies."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import _archive_records as records
from ._archive_io import Handle, access, initialize
from ._archive_legacy import LegacyLabel, LegacyRow, read_legacy
from ._archive_types import (
    DEFAULT_LIMITS, ArchiveCounts, ArchiveFormatError, ArchiveLimits, ArchiveMismatch, ArchiveReceipt,
    BatchConflict, permission,
)
from ._document_types import _label
from .documents import Reference, Snapshot

__all__ = [
    "ArchiveCounts", "ArchiveFormatError", "ArchiveLimits", "ArchiveMismatch", "ArchiveReceipt",
    "BatchConflict", "ColdArchive", "LegacyLabel", "LegacyRow", "read_legacy",
]


@dataclass(frozen=True, slots=True, repr=False)
class ColdArchive:
    """Use create for a new file, open for an existing file. No connection is held between calls."""

    _handle: Handle

    def __post_init__(self):
        if type(self._handle) is not Handle:
            raise TypeError("use ColdArchive.create or ColdArchive.open")

    @classmethod
    def create(cls, path: str | Path, namespace: str, *, limits: ArchiveLimits = DEFAULT_LIMITS,
               timeout_ms: int = 5000) -> ColdArchive:
        if type(limits) is not ArchiveLimits:
            raise TypeError("limits must be ArchiveLimits")
        return cls(initialize(path, namespace, timeout_ms, limits))

    @classmethod
    def open(cls, path: str | Path, namespace: str, *, timeout_ms: int = 5000) -> ColdArchive:
        return cls(initialize(path, namespace, timeout_ms, None))

    @property
    def namespace(self) -> str:
        return self._handle.namespace

    @property
    def store_id(self) -> str:
        return self._handle.store_id

    @property
    def limits(self) -> ArchiveLimits:
        return self._handle.limits

    def write(self, batch_id: str, snapshot: Snapshot, *, retain: bool = False) -> ArchiveReceipt:
        permission(retain)
        _label("batch_id", batch_id, 256)
        if type(snapshot) is not Snapshot:
            raise TypeError("write requires a Snapshot")
        if any(ref.key.namespace != self.namespace for ref in snapshot.references):
            raise ArchiveMismatch("mixed or different namespace")
        with access(self._handle, write=True) as db:
            receipt = records.append(db, self._handle, batch_id, snapshot)
        return receipt

    def lookup(self, batch_id: str, *, allowed: bool = False) -> ArchiveReceipt | None:
        permission(allowed)
        _label("batch_id", batch_id, 256)
        with access(self._handle) as db:
            return records.lookup(db, self._handle, batch_id)

    def load(self, receipt: ArchiveReceipt, *, allowed: bool = False) -> Snapshot:
        permission(allowed)
        if type(receipt) is not ArchiveReceipt:
            raise TypeError("load requires an ArchiveReceipt")
        with access(self._handle) as db:
            return records.load(db, self._handle, receipt)

    def read(self, reference: Reference, *, allowed: bool = False) -> str:
        permission(allowed)
        if type(reference) is not Reference:
            raise TypeError("read requires a document Reference")
        with access(self._handle) as db:
            return records.read(db, self._handle, reference)

    def audit(self, *, allowed: bool = False) -> ArchiveCounts:
        permission(allowed)
        with access(self._handle) as db:
            return records.audit(db, self._handle)
