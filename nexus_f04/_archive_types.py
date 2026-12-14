"""Checked archive values. Scope and retention decisions are explicit inputs."""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import re

from ._document_types import _label, _number
from .bounds import _check
from .documents import Seal


class ArchiveFormatError(ValueError):
    """The file format, contents, or internal links do not agree."""


class ArchiveMismatch(ValueError):
    """Wrong generation, namespace or receipt."""


class BatchConflict(ValueError):
    """An existing archival batch ID was reused for a different ordered input."""


def permission(value: bool) -> None:
    if type(value) is not bool:
        raise TypeError("explicit permission must be bool")
    if not value:
        raise PermissionError("no permission for this archive operation")


def require(ok: bool) -> None:
    if not ok:
        raise ArchiveFormatError("inconsistent archive data")


def guard(domain: str, *parts) -> str:
    """Integrity check over a fixed positional JSON array of bounded scalars, not a MAC."""
    values = json.dumps([domain, *parts], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(values.encode("utf-8")).hexdigest()


def check_store(store_id: str) -> None:
    if type(store_id) is not str:
        raise TypeError("store ID must be a string")
    if not re.fullmatch("[0-9a-f]{32}", store_id):
        raise ValueError("invalid store ID")


@dataclass(frozen=True, slots=True)
class ArchiveLimits:
    """Fixed at file creation; charged independently for each namespace."""

    max_batches: int = 16_384
    max_positions: int = 262_144
    max_versions: int = 100_000
    max_bodies: int = 100_000
    max_body_bytes: int = 536_870_912

    def __post_init__(self):
        for attribute in fields(self):
            _number(attribute.name, getattr(self, attribute.name), 0, attribute.default)


DEFAULT_LIMITS = ArchiveLimits()


@dataclass(frozen=True, slots=True)
class ArchiveCounts:
    batches: int
    positions: int
    versions: int
    bodies: int
    body_bytes: int

    def check(self, limits: ArchiveLimits) -> None:
        for attribute in fields(self):
            resource = "max_" + attribute.name
            _check(resource, getattr(limits, resource), getattr(self, attribute.name))


@dataclass(frozen=True, slots=True, repr=False)
class ArchiveReceipt:
    """Receipt for the archive only. This is not a decision, a grant or an F03 ID."""

    store_id: str
    namespace: str
    batch_id: str
    revision: int
    seal: Seal

    def __post_init__(self):
        check_store(self.store_id)
        _label("namespace", self.namespace, 1024)
        _label("batch_id", self.batch_id, 256)
        _number("revision", self.revision, 1, DEFAULT_LIMITS.max_batches)
        if type(self.seal) is not Seal:
            raise TypeError("seal must be a document Seal")

    def header(self, items: int) -> str:
        return guard("f04-batch-v1", self.store_id, self.namespace, self.batch_id,
                     self.revision, self.seal.format, self.seal.digest, items)
