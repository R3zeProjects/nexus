"""Immutable, in-memory S08-P1 values. Local links are correlations, not permissions."""

from __future__ import annotations

from dataclasses import dataclass

from ._document_types import _label
from .batch import Link
from .documents import Reference

MAX_BYTES = 32 * 1024**2
FORMAT = "f04-transfer-v1"
_DECISIONS = frozenset({"written", "proposal", "reject", "conflict", "read", "miss", "ambiguous"})


@dataclass(frozen=True, slots=True, repr=False)
class Scope:
    """Generation and policy are opaque owner-issued labels, never grants by themselves."""

    namespace: str
    owner: str
    generation: str
    policy: str

    def __post_init__(self):
        _label("namespace", self.namespace, 1024)
        _label("owner", self.owner, 1024)
        _label("generation", self.generation, 128)
        _label("policy", self.policy, 128)


@dataclass(frozen=True, slots=True, repr=False)
class Part:
    """One position of an original input, even if dispatch is suppressed."""

    key: Link
    input_index: int
    ordinal: int
    reference: Reference
    start: int
    end: int
    overlap: int
    prefix: int
    payload_sha256: str


@dataclass(frozen=True, slots=True, repr=False)
class Omission:
    """Receipt ID for a separately approved suppression, not an instruction to deduplicate."""

    key: Link
    proof_id: str

    def __post_init__(self):
        if type(self.key) is not Link:
            raise TypeError("part link required")
        _label("proof_id", self.proof_id, 128)


@dataclass(frozen=True, slots=True, repr=False)
class Task:
    link: Link
    position: int
    payload: str


@dataclass(frozen=True, slots=True, repr=False)
class Outcome:
    """Supply the observed destination payload, not a reconstruction from the expected task."""

    link: Link
    payload: str
    status: str
    receipt_id: str

    def __post_init__(self):
        if type(self.link) is not Link or type(self.payload) is not str or type(self.status) is not str:
            raise TypeError("invalid outcome")
        if self.status not in _DECISIONS:
            raise ValueError("not a supported final status")
        _label("receipt_id", self.receipt_id, 128)


@dataclass(frozen=True, slots=True, repr=False)
class Excerpt:
    """Exact code-point coordinates in a specific occurrence of an original."""

    reference: Reference
    input_index: int
    ordinal: int
    start: int
    end: int
    text: str
