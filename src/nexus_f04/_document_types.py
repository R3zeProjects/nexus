"""Checked immutable values. Identifiers are labels, not paths or permissions."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from .bounds import Budget, DEFAULT


FORMAT = "f04-doc-v1"
_HEX = re.compile("[0-9a-f]{64}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_SURROGATE = re.compile(r"[\ud800-\udfff]")


class VersionConflict(ValueError):
    """One already supplied document version would acquire another source or body."""


class DigestCollision(ValueError):
    """Different bodies share a proposed in-scope digest. Neither is substituted."""


class ReferenceMismatch(LookupError):
    """The supplied version or coordinates do not identify the requested material."""


class RestoreMismatch(ValueError):
    """Replay of the full material list does not match the caller's independent seal."""


def _label(name: str, value: str, limit: int) -> None:
    if type(value) is not str:
        raise TypeError(name+" must be a string")
    if _SURROGATE.search(value):
        raise UnicodeError(name+" contains a surrogate code point")
    if (not value or len(value)>limit or value[0].isspace() or value[-1].isspace()
            or _CONTROL.search(value) or len(value.encode("utf-8"))>limit):
        raise ValueError("invalid "+name)


def _number(name: str, value: int, low: int, high: int) -> None:
    if type(value) is not int:
        raise TypeError(name+" must be an integer")
    if not low <= value <= high:
        raise ValueError("invalid "+name)


def _sha(value: str) -> None:
    if type(value) is not str:
        raise TypeError("digest must be a string")
    if not _HEX.fullmatch(value):
        raise ValueError("invalid digest")


def _text(value: str) -> None:
    # Validate exactly the agreed S01 input limits. No split or window is reserved.
    Budget(value,1,0,DEFAULT)


@dataclass(frozen=True, slots=True, repr=False)
class Key:
    """Version numbers are explicit, not computed from content or order."""

    namespace: str
    owner: str
    doc_id: str
    version: int

    def __post_init__(self):
        _label("namespace",self.namespace,1024)
        _label("owner",self.owner,1024)
        _label("doc_id",self.doc_id,1024)
        _number("version",self.version,1,2**63-1)


def _origin(key: Key, source: str) -> None:
    if type(key) is not Key:
        raise TypeError("key must be a Key")
    _label("source",source,4096)


@dataclass(frozen=True, slots=True, repr=False)
class Material:
    """An original, already supplied for this computation. No authority inferred."""

    key: Key
    source: str
    text: str

    def __post_init__(self):
        _origin(self.key,self.source)
        _text(self.text)


@dataclass(frozen=True, slots=True, repr=False)
class Reference:
    """A complete material identity, not merely a content address."""

    key: Key
    source: str
    sha256: str

    def __post_init__(self):
        _origin(self.key,self.source)
        _sha(self.sha256)


@dataclass(frozen=True, slots=True)
class Seal:
    """A check against a separate expectation, not a signature or archive."""

    format: str
    digest: str = field(repr=False)

    def __post_init__(self):
        if type(self.format) is not str:
            raise TypeError("format must be a string")
        if self.format != FORMAT:
            raise ValueError("unsupported material format")
        _sha(self.digest)


@dataclass(frozen=True, slots=True)
class Citation:
    """A source-v1 range. Being well formed is not the same as belonging to a page."""

    reference: Reference = field(repr=False)
    ordinal: int
    start: int
    end: int
    overlap: int

    def __post_init__(self):
        if type(self.reference) is not Reference:
            raise TypeError("reference must be a Reference")
        _number("ordinal",self.ordinal,0,DEFAULT.max_windows-1)
        _number("start",self.start,0,DEFAULT.max_input_chars-1)
        _number("end",self.end,self.start+1,DEFAULT.max_input_chars)
        _number("overlap",self.overlap,0,self.end-self.start-1)
        if ((self.ordinal==0) != (self.start==0)) or (self.ordinal==0 and self.overlap):
            raise ValueError("inconsistent first position")
