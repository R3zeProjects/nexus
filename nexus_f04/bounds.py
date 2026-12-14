"""Resource contract shared by the two pure splitters. No global mutable state."""
from __future__ import annotations

from dataclasses import dataclass
import re

_MAXIMUM = (
    ("max_input_chars", 16 * 1024**2),
    ("max_input_bytes", 32 * 1024**2),
    ("max_windows", 100_000),
    ("max_window_chars", 32 * 1024**2),
    ("max_output_bytes", 64 * 1024**2),
)
_SURROGATE = re.compile(r"[\ud800-\udfff]")


@dataclass(frozen=True, slots=True)
class Limits:
    """Per-call caps. A caller may reduce, but not silently enlarge, the profile."""

    max_input_chars: int = _MAXIMUM[0][1]
    max_input_bytes: int = _MAXIMUM[1][1]
    max_windows: int = _MAXIMUM[2][1]
    max_window_chars: int = _MAXIMUM[3][1]
    max_output_bytes: int = _MAXIMUM[4][1]

    def __post_init__(self):
        for name, ceiling in _MAXIMUM:
            number = getattr(self, name)
            if type(number) is not int:
                raise TypeError(name+" must be an integer")
            if not 0 <= number <= ceiling:
                raise ValueError(name+" outside supported profile")


DEFAULT = Limits()


class QuotaError(ValueError):
    """The measured or mathematically necessary amount exceeds the named cap."""

    def __init__(self, resource: str, maximum: int, observed: int):
        self.resource = resource
        self.maximum = maximum
        self.observed = observed
        super().__init__(f"{resource} limit {maximum}; need at least {observed}")


def _check(resource: str, maximum: int, measured: int):
    if measured > maximum:
        raise QuotaError(resource, maximum, measured)


def _size(text: str) -> int:
    if text.isascii():
        return len(text)
    if len(text) <= 16_384:
        return len(text.encode("utf-8"))
    return sum(len(text[i:i+16_384].encode("utf-8")) for i in range(0, len(text), 16_384))


class Budget:
    """Reserve work before slicing, then account for the actual UTF-8 output."""

    __slots__ = ("limits", "count", "work", "returned")

    def __init__(self, text: str, width: int, overlap: int, limits: Limits):
        if type(text) is not str:
            raise TypeError("text must be str")
        if type(width) is not int or type(overlap) is not int:
            raise TypeError("max_chars and overlap must be integers")
        if type(limits) is not Limits:
            raise TypeError("limits must be Limits")
        if not 1 <= width < 2**63 or not 0 <= overlap < width:
            raise ValueError("max_chars must be positive and 0 <= overlap < max_chars")
        _check("max_input_chars", limits.max_input_chars, len(text))
        if not text.isascii() and _SURROGATE.search(text):
            raise UnicodeError("input contains a surrogate code point")
        _check("max_input_bytes", limits.max_input_bytes, _size(text))
        self.limits = limits
        self.count = self.work = self.returned = 0

    def check_work(self, count: int, chars: int):
        _check("max_windows", self.limits.max_windows, self.count+count)
        _check("max_window_chars", self.limits.max_window_chars, self.work+chars)

    def reserve(self, count: int, chars: int):
        self.check_work(count, chars)
        self.count += count
        self.work += chars

    def include(self, text: str):
        amount = self.returned + _size(text)
        _check("max_output_bytes", self.limits.max_output_bytes, amount)
        self.returned = amount
