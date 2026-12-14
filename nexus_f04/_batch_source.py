"""One cut per raw input. Never infer source coordinates from a string projection."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Callable, TYPE_CHECKING

from .bounds import Budget, DEFAULT, Limits, _check, _size, _SURROGATE
from .compat import split_compat
from .documents import Citation, Reference, Snapshot
from .source import split_source

if TYPE_CHECKING:
    from ._batch_projection import Dispatch


class ChunkerError(ValueError):
    """The selected external chunker failed or returned an inadmissible projection."""


@dataclass(frozen=True, slots=True)
class Profile:
    max_chars: int = 600
    overlap: int = 100
    source: bool = False
    chunker: Callable[..., list[str]] | None = field(default=None, repr=False)
    limits: Limits = DEFAULT

    def __post_init__(self):
        Budget("", self.max_chars, self.overlap, self.limits)
        if type(self.source) is not bool:
            raise TypeError("source must be bool")
        if self.chunker is not None:
            if not callable(self.chunker):
                raise TypeError("chunker must be callable")
            if self.source:
                raise ValueError("string-only chunkers do not provide source positions")


STANDARD = Profile()


@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    overlap: int


@dataclass(frozen=True, slots=True, repr=False)
class _Part:
    input_index: int
    ordinal: int
    text: str
    span: _Span | None
    reference: Reference | None

    @property
    def citation(self) -> Citation | None:
        if self.span is None or self.reference is None:
            return None
        span = self.span
        return Citation(self.reference, self.ordinal, span.start, span.end, span.overlap)

    @property
    def tag(self) -> str:
        if self.reference is None:
            return ""
        return f"[{self.reference.key.doc_id}#{self.ordinal + 1}] "

    @property
    def payload(self) -> str:
        return self.tag + self.text


def _inputs(form, value, reference):
    if type(form) is not str:
        raise TypeError("form must be str")
    if form == "document":
        if type(value) is not Snapshot:
            raise TypeError("document needs a Snapshot")
        return (value.read(reference),)
    if reference is not None:
        raise ValueError("only a document takes a reference")
    if form == "one":
        return (value,)
    if form != "many":
        raise ValueError("unknown input form")
    if type(value) is not list:
        raise TypeError("batch needs list[str]")
    _check("max_items", 4096, len(value))
    return tuple(value)


def _preflight(rows: tuple[str, ...], profile: Profile) -> None:
    """Reject the entire raw input before sending any part to a user callback."""
    chars = size = 0
    limits = profile.limits
    for raw in rows:
        Budget(raw, profile.max_chars, profile.overlap, limits)
        chars += len(raw)
        size += _size(raw)
        _check("max_input_chars", limits.max_input_chars, chars)
        _check("max_input_bytes", limits.max_input_bytes, size)


def _external(raw: str, profile: Profile) -> tuple[str, ...]:
    callback = profile.chunker
    if callback is None:
        raise TypeError("missing chunker")
    try:
        parts = callback(raw, max_chars=profile.max_chars, overlap=profile.overlap)
    except MemoryError:
        raise
    except Exception:
        # Keep the error out of the callback's exception context and diagnostic text.
        parts = None
    if type(parts) is not list or bool(parts) != bool(raw.strip()):
        raise ChunkerError("invalid chunker result")
    _check("max_windows", profile.limits.max_windows, len(parts))
    result = tuple(parts)
    for part in result:
        if (type(part) is not str or not part or len(part) > profile.max_chars
                or _SURROGATE.search(part)):
            raise ChunkerError("invalid chunk")
    return result


def _cuts(raw: str, profile: Profile):
    if profile.chunker is not None:
        for part in _external(raw, profile):
            yield part, None
    elif profile.source:
        if raw.strip():
            for piece in split_source(raw, profile.max_chars, profile.overlap, limits=profile.limits):
                yield piece.text, _Span(piece.start, piece.end, piece.overlap)
    else:
        for part in split_compat(raw, profile.max_chars, profile.overlap, limits=profile.limits):
            yield part, None


def _number(value: int) -> bytes:
    return value.to_bytes(8, "big")


def _string(digest, text: str) -> None:
    payload = text.encode("utf-8")
    digest.update(_number(len(payload)))
    digest.update(payload)


def _start(form: str, profile: Profile, reference: Reference | None, count: int):
    digest = hashlib.sha256(b"f04-plan-v1\0")
    _string(digest, form)
    _string(digest, "source" if profile.source else
            "custom" if profile.chunker is not None else "compat")
    caps = profile.limits
    for value in (profile.max_chars, profile.overlap, caps.max_input_chars, caps.max_input_bytes,
                  caps.max_windows, caps.max_window_chars, caps.max_output_bytes):
        digest.update(_number(value))
    if reference is not None:
        k = reference.key
        for label in (k.namespace, k.owner, k.doc_id, reference.source, reference.sha256):
            _string(digest, label)
        digest.update(_number(k.version))
    digest.update(_number(count))
    return digest


def _add_row(digest, raw, parts, first):
    _string(digest, raw)
    digest.update(_number(len(parts) - first))
    for index in range(first, len(parts)):
        item = parts[index]
        _string(digest, item.text)
        if item.span is None:
            digest.update(b"\0")
        else:
            digest.update(b"\1")
            for number in (item.span.start, item.span.end, item.span.overlap):
                digest.update(_number(number))


def _build(form, rows, profile, reference):
    limits = profile.limits
    digest = _start(form, profile, reference, len(rows))
    parts = []
    ranges = []
    chars = returned = 0
    for index, raw in enumerate(rows):
        first = len(parts)
        for ordinal, (text, span) in enumerate(_cuts(raw, profile)):
            _check("max_windows", limits.max_windows, len(parts) + 1)
            item = _Part(index, ordinal, text, span, reference)
            chars += len(text)
            _check("max_window_chars", limits.max_window_chars, chars)
            returned += _size(item.tag) + _size(text)
            _check("max_output_bytes", limits.max_output_bytes, returned)
            parts.append(item)
        _add_row(digest, raw, parts, first)
        ranges.append((first, len(parts)))
    return tuple(ranges), tuple(parts), digest.hexdigest()


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Plan:
    """Keep empty input ranges, repeated occurrences and exact document identity distinct."""

    form: str
    ranges: tuple[tuple[int, int], ...]
    parts: tuple[_Part, ...]
    reference: Reference | None
    fingerprint: str

    def __init__(self, form, value, profile: Profile = STANDARD, reference: Reference | None = None):
        if type(profile) is not Profile:
            raise TypeError("profile must be Profile")
        rows = _inputs(form, value, reference)
        _preflight(rows, profile)
        ranges, parts, fingerprint = _build(form, rows, profile, reference)
        object.__setattr__(self, "form", form)
        object.__setattr__(self, "ranges", ranges)
        object.__setattr__(self, "parts", parts)
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "fingerprint", fingerprint)

    def dispatch(self, run_id: str, skipped: tuple[bool, ...] | None = None) -> Dispatch:
        """Map already supplied suppression decisions. No transport or policy is invoked."""
        from ._batch_projection import Dispatch
        return Dispatch(self, run_id, skipped)
