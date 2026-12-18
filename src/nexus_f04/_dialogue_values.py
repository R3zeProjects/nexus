"""Public and internal conversation values. A dialogue is not a trusted fact ledger."""

from __future__ import annotations

from dataclasses import dataclass

from ._document_types import _label, _text
from .bounds import _check
from .intents import Origin

MAX_TURNS = 64
MAX_ORIGINAL = 65536
MAX_TOPIC = 8
MAX_NAME = 256
MAX_QUERY = 16384
WINDOW = 1200
ROLES = ("user", "assistant", "system", "tool")
DRIVERS = ("user", "assistant", "document")


class SequenceConflict(ValueError):
    """Out-of-order delivery or reuse of the current sequence for another input."""


def bounded(value, name, maximum):
    if type(value) is not str:
        raise TypeError(name + " must be str")
    _check(name, maximum, len(value))
    _text(value)


def label(name):
    bounded(name, "entity", MAX_NAME)
    _label("entity", name, MAX_NAME * 4)


def hints(values):
    if type(values) is not tuple:
        raise TypeError("explicit entity labels must be a tuple")
    _check("explicit labels", MAX_TOPIC, len(values))
    for name in values:
        label(name)


@dataclass(frozen=True, slots=True, repr=False)
class Request:
    """A current decision is required for the action, its scope and its inputs."""

    stream_id: str
    store_id: str
    namespace: str
    owner: str
    action: str
    origin: Origin | None = None
    sequence: int | None = None
    extra_entities: tuple[str, ...] = ()
    target: str | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Entity:
    text: str
    origin: Origin
    explicit: bool


@dataclass(frozen=True, slots=True, repr=False)
class DialogueTurn:
    row_id: int
    sequence: int
    origin: Origin
    text: str
    start: int
    end: int
    original_chars: int
    clipped: bool

    @property
    def role(self) -> str:
        return self.origin.role

    @property
    def source_turn_id(self) -> int | None:
        return self.origin.turn_id or None

    @property
    def source(self) -> str:
        return self.origin.reference.source


@dataclass(frozen=True, slots=True, repr=False)
class Row:
    row_id: int
    sequence: int
    origin: Origin

    def project(self, raw):
        clean = raw.strip()
        start = len(raw) - len(raw.lstrip())
        text = clean[:WINDOW]
        return DialogueTurn(
            self.row_id,
            self.sequence,
            self.origin,
            text,
            start,
            start + len(text),
            len(raw),
            len(clean) > WINDOW,
        )


@dataclass(frozen=True, slots=True, repr=False)
class DialogueSnapshot:
    stream_id: str
    recent_turns: tuple[DialogueTurn, ...]
    focus: tuple[Entity, ...]

    @property
    def active_entities(self) -> tuple[str, ...]:
        return tuple(e.text for e in self.focus)

    @property
    def active_topic(self) -> str:
        return self.focus[0].text if self.focus else ""
