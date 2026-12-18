"""Rank-only S01 primitive. Callers supply one authorised, version-consistent snapshot."""
from collections.abc import Sequence
from dataclasses import dataclass, field


class CapacityError(ValueError):
    """The entire input must fit; truncating either list would change the votes."""


def _integer(value, minimum=1):
    if type(value) is not int:
        raise TypeError("expected an integral count or turn ID")
    if not minimum <= value < (1 << 63):
        raise ValueError("count or turn ID outside the supported range")
    return value


@dataclass(frozen=True, slots=True)
class Limits:
    hits: int = 200_000
    utf8_bytes: int = 64 * 1024 * 1024

    def __post_init__(self):
        _integer(self.hits)
        _integer(self.utf8_bytes)


@dataclass(frozen=True, slots=True)
class Ranked:
    turn_id: int
    score: float
    vector_ranks: tuple[int, ...]
    evidence_ranks: tuple[int, ...]
    first: int


@dataclass(frozen=True, slots=True)
class Selection:
    rows: tuple[Ranked, ...]
    limit: int
    candidates: int
    skipped: tuple[int, ...]

    @property
    def truncated(self):
        return self.candidates > len(self.rows)


@dataclass(slots=True)
class _Ballot:
    first: int
    score: float = 0.
    vector: list[int] = field(default_factory=list)
    evidence: list[int] = field(default_factory=list)


def _length(items):
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes, bytearray, memoryview)):
        raise TypeError("expected a fixed sequence")
    return len(items)


def _freeze(items, size):
    if type(items) is tuple:
        return items
    try:
        frozen = tuple(items[i] for i in range(size))
    except IndexError as exc:
        raise ValueError("sequence shorter than declared") from exc
    if type(items) is not list:
        try:
            items[size]
        except IndexError:
            pass
        else:
            raise ValueError("sequence longer than declared")
    if len(items) != size:
        raise ValueError("sequence changed while taking a snapshot")
    return frozen


def _capture(vector, evidence, limits):
    if type(limits) is not Limits:
        raise TypeError("a Limits value is required")
    n, m = _length(vector), _length(evidence)
    if n+m > limits.hits:
        raise CapacityError("joint hit count exceeds the configured limit")
    return _freeze(vector,n), _freeze(evidence,m)


def merge_ids(vector, evidence, *, limits=Limits()):
    """Fuse 0-based ranks. None represents an unbound lexical slot, not a renumbering."""
    lanes = _capture(vector, evidence, limits)
    n = len(lanes[0])
    ballots = {}
    skipped = []
    for channel, ids in enumerate(lanes):
        for rank, tid in enumerate(ids):
            if channel and tid is None:
                skipped.append(rank)
                continue
            _integer(tid)
            ballot = ballots.get(tid)
            if ballot is None:
                ballot = _Ballot(rank + (n if channel else 0))
                ballots[tid] = ballot
            ballot.score += 1.0 / (rank+60)
            (ballot.evidence if channel else ballot.vector).append(rank)
    capacity = max(4, n)
    by_score = sorted(ballots, key=lambda tid: (-ballots[tid].score, ballots[tid].first))
    rows = []
    for tid in sorted(by_score[:capacity]):
        b = ballots[tid]
        rows.append(Ranked(tid, b.score, tuple(b.vector), tuple(b.evidence), b.first))
    return Selection(tuple(rows), capacity, len(ballots), tuple(skipped))
