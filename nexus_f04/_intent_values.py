"""Checked origin, authority boundary and replaceable ranking of active rules."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from ._document_types import _number, _text
from ._hot_types import MAX_INT
from .bounds import _check
from .documents import Reference

MAX_RULE = 4096
MAX_AUTO = 600
MAX_QUERY = 16384
HEADER = "[USER INTENT BUFFER (standing wishes & constraints)]"
_CUE = re.compile(
    r"\b(i want|i need|always|never|must|prefer|make sure|remember to|"
    r"хочу|нужно|всегда|никогда|обязательно|запомни|сделай так)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W_]+")


@dataclass(frozen=True, slots=True, repr=False)
class Origin:
    """An assertion requiring external verification, never evidence by itself."""

    reference: Reference
    turn_id: int
    role: str

    def __post_init__(self):
        if type(self.reference) is not Reference:
            raise TypeError("whole document reference required")
        _number("turn_id", self.turn_id, 0, MAX_INT)
        if type(self.role) is not str:
            raise TypeError("role must be str")
        if self.role not in ("user", "assistant", "tool", "system", "document"):
            raise ValueError("invalid origin role")


@dataclass(frozen=True, slots=True, repr=False)
class Request:
    """A decision is needed for this operation, scope and exact source, if present."""

    registry_id: str
    store_id: str
    namespace: str
    owner: str
    action: str
    origin: Origin | None
    intent_id: int | None
    automatic: bool | None
    priority: float | None


@dataclass(frozen=True, slots=True, repr=False)
class IntentEntry:
    """Authorized projection of one current rule; ID is local to one registry."""

    intent_id: int
    text: str
    priority: float
    origin: Origin
    automatic: bool

    @property
    def turn_id(self) -> int:
        return self.origin.turn_id


Check = Callable[[Request], bool]
Rank = Callable[[str, tuple[IntentEntry, ...]], tuple[int, ...]]


def looks_like_user_intent(text: str) -> bool:
    """A bilingual lexical cue. This function grants no rights and has no side effects."""
    if type(text) is not str:
        raise TypeError("text must be str")
    if len(text) > MAX_AUTO:
        return False
    _text(text)
    return bool(_CUE.search(text))


def _words(text):
    return {word.casefold() for word in _WORD.findall(text) if len(word) > 1}


def lexical_order(query: str, entries: tuple[IntentEntry, ...]) -> tuple[int, ...]:
    """The 0.7.4 priority + 1.5 * query overlap policy, without the 200-row cutoff."""
    terms = _words(query)
    count = max(1, len(terms))

    def score(entry):
        overlap = len(terms & _words(entry.text)) / count if terms else 0.0
        return entry.priority + 1.5 * overlap, entry.intent_id

    return tuple(e.intent_id for e in sorted(entries, key=score, reverse=True))


def check_query(query, max_chars, rank):
    _number("max_chars", max_chars, 0, MAX_INT)
    if type(query) is not str:
        raise TypeError("query must be str")
    _check("query", MAX_QUERY, len(query))
    _text(query)
    if not callable(rank):
        raise TypeError("rank must be callable")


def choose(entries, query, max_chars, rank, *, render=False):
    """The caller supplies ordering only; never take returned text, scores or costs."""
    by_id = {e.intent_id: e for e in entries}
    order = rank(query, tuple(entries))
    if type(order) is not tuple or any(type(i) is not int for i in order):
        raise TypeError("rank must return a tuple of integer IDs")
    if len(order) != len(entries) or set(order) != by_id.keys():
        raise ValueError("rank must return a permutation of the exact IDs")

    available = max_chars - len(HEADER) if render else max_chars
    selected = []
    for intent_id in order:
        e = by_id[intent_id]
        cost = len(e.text) + (3 if render else 4)
        if cost <= available:
            selected.append(e)
            available -= cost
    selected.sort(key=lambda e: e.intent_id)
    return selected, len(entries) - len(selected)
