"""Opt-in F04 S03: prepare a batch and map results, with no service or storage effects."""
from __future__ import annotations

from ._batch_source import STANDARD, ChunkerError, Plan, Profile
from ._batch_projection import Dispatch, Link, MappingError, Projection, Reply
from .documents import Reference, Snapshot

__all__ = [
    "Profile", "Plan", "Link", "Reply", "Dispatch", "Projection", "ChunkerError",
    "MappingError", "prepare_one", "prepare_many", "prepare_document",
]


def prepare_one(text: str, profile: Profile = STANDARD) -> Plan:
    """Preserve the single-input return shape, including empty and chunked inputs."""
    return Plan("one", text, profile)


def prepare_many(texts: list[str], profile: Profile = STANDARD) -> Plan:
    """Materialize one range per input and one position per prepared part."""
    return Plan("many", texts, profile)


def prepare_document(snapshot: Snapshot, reference: Reference, profile: Profile = STANDARD) -> Plan:
    """Use one verified original; labels decorate downstream payloads only."""
    return Plan("document", snapshot, profile, reference)
