"""Correlate synthetic or caller-provided results. No retry, commit or authority here."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

from ._batch_source import Plan, _number, _string
from ._document_types import _label, _number as checked_number, _sha
from .bounds import DEFAULT


_SKIPPED = "dedup_skipped"


class MappingError(ValueError):
    """The supplied mapping or returned result set is not complete and one-to-one."""


@dataclass(frozen=True, slots=True)
class Link:
    """A local correlation key. Not a signed receipt or persistent operation identifier."""

    fingerprint: str = field(repr=False)
    ordinal: int

    def __post_init__(self):
        _sha(self.fingerprint)
        checked_number("ordinal", self.ordinal, 0, DEFAULT.max_windows - 1)


@dataclass(frozen=True, slots=True)
class Reply:
    link: Link
    status: str = field(repr=False)

    def __post_init__(self):
        if type(self.link) is not Link:
            raise TypeError("a result requires a Link")
        _label("status", self.status, 256)
        if self.status == _SKIPPED:
            raise ValueError("suppression is set only by the input mask")


@dataclass(frozen=True, slots=True)
class _Task:
    link: Link
    payload: str = field(repr=False)


def _mask(skipped, length: int) -> tuple[bool, ...]:
    if skipped is None:
        return (False,) * length
    if type(skipped) is not tuple:
        raise TypeError("skipped must be a tuple")
    if len(skipped) != length:
        raise MappingError("wrong number of suppression flags")
    if any(type(x) is not bool for x in skipped):
        raise TypeError("suppression flags must be bool")
    return skipped


def _bind(plan: Plan, run_id: str, mask: tuple[bool, ...]) -> str:
    digest = hashlib.sha256(b"f04-dispatch-v1\0")
    _string(digest, plan.fingerprint)
    _string(digest, run_id)
    digest.update(_number(len(mask)))
    digest.update(bytes(mask))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Dispatch:
    """One bounded sequence of tasks. A skipped position is never assigned a task."""

    plan: Plan
    slots: tuple[int | None, ...]
    tasks: tuple[_Task, ...]
    fingerprint: str

    def __init__(self, plan: Plan, run_id: str, skipped: tuple[bool, ...] | None = None):
        if type(plan) is not Plan:
            raise TypeError("dispatch requires a Plan")
        _label("run_id", run_id, 128)
        mask = _mask(skipped, len(plan.parts))
        fingerprint = _bind(plan, run_id, mask)
        tasks = []
        slots = []
        for part, skip in zip(plan.parts, mask, strict=True):
            if skip:
                slots.append(None)
            else:
                slots.append(len(tasks))
                tasks.append(_Task(Link(fingerprint, len(tasks)), part.payload))
        object.__setattr__(self, "plan", plan)
        object.__setattr__(self, "slots", tuple(slots))
        object.__setattr__(self, "tasks", tuple(tasks))
        object.__setattr__(self, "fingerprint", fingerprint)

    def project(self, replies: tuple[Reply, ...]) -> Projection:
        return Projection(self, replies)


def _ordered(dispatch: Dispatch, replies: tuple[Reply, ...]) -> tuple[str, ...]:
    if type(replies) is not tuple:
        raise TypeError("replies must be a tuple")
    if len(replies) != len(dispatch.tasks):
        raise MappingError("wrong number of replies")
    completed = {}
    for packet in replies:
        if type(packet) is not Reply:
            raise TypeError("reply expected")
        index = packet.link.ordinal
        if index >= len(dispatch.tasks) or packet.link != dispatch.tasks[index].link:
            raise MappingError("unrecognized reply")
        if index in completed:
            raise MappingError("duplicate reply")
        completed[index] = packet.status
    # Distinct known keys and the exact cardinality imply a complete result.
    return tuple(_SKIPPED if slot is None else completed[slot] for slot in dispatch.slots)


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Projection:
    """Complete results in original order. Mutable compatibility views are always copies."""

    plan: Plan
    statuses: tuple[str, ...]

    def __init__(self, dispatch: Dispatch, replies: tuple[Reply, ...]):
        if type(dispatch) is not Dispatch:
            raise TypeError("projection requires a Dispatch")
        statuses = _ordered(dispatch, replies)
        object.__setattr__(self, "plan", dispatch.plan)
        object.__setattr__(self, "statuses", statuses)

    def by_input(self, index: int) -> tuple[str, ...]:
        if type(index) is not int:
            raise TypeError("input index must be int")
        if not 0 <= index < len(self.plan.ranges):
            raise IndexError("unknown input")
        first, stop = self.plan.ranges[index]
        return self.statuses[first:stop]

    def public(self) -> str | list[str] | dict[str, int | str]:
        if self.plan.form == "many":
            return list(self.statuses)
        if self.plan.reference is not None:
            return {"doc_id": self.plan.reference.key.doc_id, "chunks": len(self.plan.parts),
                    "statuses": len(self.statuses)}
        if not self.statuses:
            return "empty"
        if len(self.statuses) == 1:
            return self.statuses[0]
        return f"chunked:{len(self.statuses)}:{self.statuses[-1]}"
