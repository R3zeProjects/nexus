"""Private v4 checkpoint contract. No worker I/O or K/V handles belong here."""

from __future__ import annotations

from dataclasses import dataclass

PROTOCOL = "titan-session/4"
STATE = {"snapshots", "snapshot_bytes", "latest_snapshot_tokens"}
WORK = {"captured", "skipped"}
READY = STATE | {
    "snapshot_codec",
    "snapshot_index_bytes",
    "snapshot_budget_bytes",
    "stride",
    "slots",
    "checkpoint_decode",
}


def _int(value, limit, low=0):
    return type(value) is int and low <= value <= limit


@dataclass(frozen=True, slots=True)
class CheckpointOptions:
    """A separate raw checkpoint budget in bytes, including its fixed index."""

    bytes: int = 8 << 20
    slots: int = 3
    stride: int = 128
    decode: bool = False

    def __post_init__(self):
        if not (
            _int(self.bytes, 1 << 30, 1)
            and _int(self.slots, 64, 1)
            and _int(self.stride, 262144, 1)
            and type(self.decode) is bool
        ):
            raise ValueError("invalid checkpoint settings")

    def arguments(self) -> list[str]:
        return [
            "--snapshot-bytes",
            str(self.bytes),
            "--slots",
            str(self.slots),
            "--stride",
            str(self.stride),
            "--checkpoint-decode",
            "on" if self.decode else "off",
        ]

    def confirmed(self, row: dict) -> bool:
        return (
            row["snapshot_codec"] == "raw"
            and row["checkpoint_decode"] is self.decode
            and _int(row["snapshot_index_bytes"], self.bytes, 1)
            and all(
                type(row[key]) is int and row[key] == expected
                for key, expected in (
                    ("snapshot_budget_bytes", self.bytes),
                    ("slots", self.slots),
                    ("stride", self.stride),
                )
            )
        )


@dataclass(frozen=True, slots=True)
class CheckpointState:
    """No payload escapes the worker. This is an observation, not a reservation."""

    count: int = 0
    bytes: int = 0
    latest_tokens: int = 0

    @classmethod
    def read(cls, row: dict) -> CheckpointState | None:
        state = cls(row["snapshots"], row["snapshot_bytes"], row["latest_snapshot_tokens"])
        if not (_int(state.count, 64) and _int(state.bytes, 1 << 30) and _int(state.latest_tokens, 4095)):
            return None
        return state

    def fits(self, config: CheckpointOptions, room: int, width: int, limit: int) -> bool:
        if self.count == 0:
            return self == CheckpointState()
        if self.bytes > room or self.count > config.slots or self.latest_tokens > limit:
            return False
        # Distinct strict prefix lengths on the configured grid. Each
        # stored position includes one token ID in addition to its F32 K/V.
        step = config.stride
        length = self.latest_tokens
        cells, extra = divmod(self.bytes, width + 4)
        triangle = step * self.count * (self.count - 1) // 2
        return (
            not extra
            and cells % step == length % step == 0
            and length >= self.count * step
            and length + triangle <= cells <= self.count * length - triangle
        )


@dataclass(frozen=True, slots=True)
class Work:
    options: CheckpointOptions
    room: int
    prior: CheckpointState
    current: CheckpointState

    def valid(self, row: dict, width: int, available: int, force: bool) -> bool:
        hit = row["reused_tokens"]
        path = row["path"]
        stride = self.options.stride
        if path == "checkpoint":
            if not (0 < hit <= self.prior.latest_tokens and hit % stride == 0 and self.prior.count):
                return False
            if self.prior.count == 1 and hit != self.prior.latest_tokens:
                return False
        elif path != ("kv_prefix" if hit else "cold") or (force and hit):
            return False
        end = available if self.options.decode else min(available, row["input_tokens"] - 1)
        attempts = end // stride - hit // stride
        saved, missed = row["captured"], row["skipped"]
        if not (_int(saved, attempts) and _int(missed, attempts) and saved + missed == attempts):
            return False
        if not self.current.fits(self.options, self.room, width, end):
            return False
        if self.current.count > self.prior.count + saved:
            return False
        if not missed and (saved or path == "checkpoint"):
            return self.current.latest_tokens == (end // stride) * stride
        return True
