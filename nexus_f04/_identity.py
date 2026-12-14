"""In-memory material identity. No I/O, global catalogue, current-version guess or search."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

from .bounds import DEFAULT, QuotaError
from ._document_types import (
    FORMAT, DigestCollision, Key, Material, Reference, ReferenceMismatch, RestoreMismatch,
    Seal, VersionConflict, _text,
)


_MAX_ITEMS = 4096


def legacy_hash(text: str) -> str:
    """v0.7.4 content hint only. Never use to identify a document or its exact text."""
    _text(text)
    return hashlib.blake2b(text.strip().encode("utf-8"),digest_size=16).hexdigest()


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _uint(number: int) -> bytes:
    return number.to_bytes(8,"big")


def _frame(hasher, payload: bytes) -> None:
    hasher.update(_uint(len(payload)))
    hasher.update(payload)


def _feed(hasher, item: Material, payload: bytes) -> None:
    key = item.key
    for name in (key.namespace,key.owner,key.doc_id):
        _frame(hasher,name.encode("utf-8"))
    hasher.update(_uint(key.version))
    _frame(hasher,item.source.encode("utf-8"))
    _frame(hasher,payload)


def _check_items(items: tuple[Material,...], prior: int = 0) -> None:
    if type(items) is not tuple:
        raise TypeError("items must be a tuple")
    if len(items)+prior > _MAX_ITEMS:
        raise QuotaError("max_items",_MAX_ITEMS,len(items)+prior)


def _payloads(items: tuple[Material,...]):
    chars = size = 0
    for item in items:
        if type(item) is not Material:
            raise TypeError("each entry must be Material")
        chars += len(item.text)
        if chars > DEFAULT.max_input_chars:
            raise QuotaError("max_input_chars",DEFAULT.max_input_chars,chars)
        payload = item.text.encode("utf-8")
        size += len(payload)
        if size > DEFAULT.max_input_bytes:
            raise QuotaError("max_input_bytes",DEFAULT.max_input_bytes,size)
        yield item,payload


class _Catalogue:
    """Private, one-shot builder. Versions and exact bodies have different identity."""

    __slots__ = ("by_key","by_digest","refs","cells","bodies")

    def __init__(self):
        self.by_key: dict[Key,int] = {}
        self.by_digest: dict[tuple[str,str],int] = {}
        self.refs: list[Reference] = []
        self.cells: list[int] = []
        self.bodies: list[str] = []

    def _body(self, item: Material, digest: str) -> int:
        address = (item.key.namespace,digest)
        cell = self.by_digest.get(address)
        if cell is not None:
            if self.bodies[cell] != item.text:
                raise DigestCollision("different originals have the same digest")
            return cell
        cell = len(self.bodies)
        self.by_digest[address] = cell
        self.bodies.append(item.text)
        return cell

    def bind(self, item: Material, payload: bytes) -> int:
        slot = self.by_key.get(item.key)
        if slot is not None:
            if (self.refs[slot].source != item.source or
                    self.bodies[self.cells[slot]] != item.text):
                raise VersionConflict("document version changed")
            return slot

        digest = _digest(payload)
        cell = self._body(item,digest)
        slot = len(self.refs)
        self.by_key[item.key] = slot
        self.refs.append(Reference(item.key,item.source,digest))
        self.cells.append(cell)
        return slot


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Snapshot:
    """An immutable value. Keep the prior value for rollback; no shared writer exists."""

    references: tuple[Reference,...]
    positions: tuple[int,...]
    body_for: tuple[int,...]
    _bodies: tuple[str,...] = field(repr=False)
    seal: Seal

    def __init__(self, items: tuple[Material,...]):
        _check_items(items)
        digest = hashlib.sha256(FORMAT.encode("ascii")+b"\0"+_uint(len(items)))
        catalogue = _Catalogue()
        positions = []
        for item,payload in _payloads(items):
            positions.append(catalogue.bind(item,payload))
            _feed(digest,item,payload)

        object.__setattr__(self,"references",tuple(catalogue.refs))
        object.__setattr__(self,"positions",tuple(positions))
        object.__setattr__(self,"body_for",tuple(catalogue.cells))
        object.__setattr__(self,"_bodies",tuple(catalogue.bodies))
        object.__setattr__(self,"seal",Seal(FORMAT,digest.hexdigest()))

    @property
    def body_count(self) -> int:
        return len(self._bodies)

    def read(self, reference: Reference) -> str:
        """Resolve only a complete reference present in this already supplied value."""
        if type(reference) is not Reference:
            raise TypeError("reference must be a Reference")
        for slot,known in enumerate(self.references):
            if known == reference:
                return self._bodies[self.body_for[slot]]
        raise ReferenceMismatch("material reference unavailable")

    def extend(self, more: tuple[Material,...]) -> Snapshot:
        """Rebuild from the ordered inputs. No predecessor or partially built value is changed."""
        _check_items(more,len(self.positions))
        originals = tuple(Material(ref.key,ref.source,self._bodies[self.body_for[i]])
                          for i,ref in enumerate(self.references))
        return Snapshot(tuple(originals[i] for i in self.positions)+more)


def restore(items: tuple[Material,...], expected: Seal) -> Snapshot:
    """Replay complete originals and check caller-held evidence. No reading from disk."""
    if type(expected) is not Seal:
        raise TypeError("expected must be a Seal")
    snapshot = Snapshot(items)
    if snapshot.seal != expected:
        raise RestoreMismatch("material replay did not match the expected seal")
    return snapshot
