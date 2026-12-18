"""S10: isolated in-process answer bounds. No replay database or token generation here."""

from __future__ import annotations

from dataclasses import dataclass, field

PROTOCOL = "titan-session/6"
STATE = {"answer_count", "answer_bytes", "answer_capacity_bytes"}
READY = STATE | {"answer_budget_bytes", "answer_index_bytes", "answer_ttl_ms", "snapshot_codec"}
WORK = {"answer_state", "generator_calls"}


def _int(value, limit, low=0):
    return type(value) is int and low <= value <= limit


@dataclass(frozen=True, slots=True)
class AnswerOptions:
    """Opt in to v6. Bytes include the index; TTL is since creation. No TTL by default."""

    bytes: int
    ttl_ms: int | None = None

    def __post_init__(self):
        if not _int(self.bytes, 1 << 30, 1) or (
            self.ttl_ms is not None and not _int(self.ttl_ms, 86_400_000, 1)
        ):
            raise ValueError("invalid answer settings")

    def arguments(self) -> list[str]:
        extra = [] if self.ttl_ms is None else ["--answer-ttl-ms", str(self.ttl_ms)]
        return ["--answer-bytes", str(self.bytes), *extra]

    def confirmed(self, row: dict, codec: str) -> bool:
        return (
            row["snapshot_codec"] == codec
            and _int(row["answer_index_bytes"], self.bytes, 1)
            and _int(row["answer_budget_bytes"], self.bytes, self.bytes)
            and _int(row["answer_ttl_ms"], self.ttl_ms or 0, self.ttl_ms or 0)
        )


@dataclass(frozen=True, slots=True)
class AnswerPolicy:
    """A changed name flushes all private state, even for a bypass. Not authorization."""

    namespace: str = field(default="", repr=False)
    cache: bool = True

    def __post_init__(self):
        name = self.namespace
        if type(self.cache) is not bool or type(name) is not str or len(name) > 256 or "\0" in name:
            raise ValueError("invalid answer policy")
        try:
            size = len(name.encode("utf-8"))
        except UnicodeError:
            raise ValueError("invalid namespace encoding") from None
        if size > 256:
            raise ValueError("namespace exceeds 256 bytes")


@dataclass(frozen=True, slots=True)
class AnswerState:
    """Physical entry count, occupied bytes and arena capacity; all exclude the index."""

    count: int = 0
    bytes: int = 0
    capacity: int = 0

    @classmethod
    def read(cls, row: dict) -> AnswerState | None:
        count, used, cap = row["answer_count"], row["answer_bytes"], row["answer_capacity_bytes"]
        if (
            _int(count, 128)
            and _int(cap, 1 << 30)
            and _int(used, cap, 8 * count)
            and bool(used) == bool(count)
        ):
            return cls(count, used, cap)
        return None


@dataclass(frozen=True, slots=True)
class Change:
    budget: int
    expiry: bool
    before: AnswerState
    after: AnswerState

    def valid(self, row: dict, output_bytes: int, allow: bool) -> bool:
        """Validate observable work and space bounds, not a second tokenizer or LRU."""
        old, new = self.before, self.after
        label = row["answer_state"]
        hit = label == "hit"
        if not (
            _int(row["generator_calls"], 1)
            and row["generator_calls"] == int(not hit)
            and new.capacity <= self.budget
            and new.capacity == max(old.capacity, new.bytes)
        ):
            return False
        if not allow:
            return label == "bypassed" and new == old
        size = 4 * (row["input_tokens"] + len(row["token_ids"])) + output_bytes
        if label == "stored":
            if (
                not row["token_ids"]
                or not 1 <= new.count <= old.count + 1
                or not size <= new.bytes <= old.bytes + size
            ):
                return False
            removed = old.count + 1 - new.count
            freed = old.bytes + size - new.bytes
            if (
                (removed == 0) != (freed == 0)
                or freed < removed * 8
                or new.bytes < size + 8 * (new.count - 1)
            ):
                return False
            return not removed or self.expiry or old.count == 128 or old.bytes + size > self.budget
        # A lazy expiry may release entries, never grow the arena or replace an entry.
        if new != old and not (
            self.expiry and old.count > new.count and old.bytes - new.bytes >= 8 * (old.count - new.count)
        ):
            return False
        if hit:
            return bool(row["token_ids"]) and new.count > 0 and new.bytes >= size + 8 * (new.count - 1)
        if not row["token_ids"]:
            return label == "empty"
        if size > self.budget:
            return label == "no_space"
        return label == "no_memory" and new.bytes + size > new.capacity
