"""Private v4/v5 checkpoint contracts. No worker I/O or K/V handles belong here."""

from __future__ import annotations

from dataclasses import dataclass

PROTOCOL = "titan-session/4"
DELTA = "titan-session/5"
AUDIT = {
    "verified",
    "verified_bytes",
    "snapshot_full_raw_bytes",
    "snapshot_latest_bytes",
    "snapshot_older_tail_bytes",
    "snapshot_last_logical_increment",
    "scratch_bytes",
    "elapsed_ms",
}
# v5 Linux x86-64: 64 independent rows per page, 8-byte pointer plus u32 ID.
PAGE_BYTES = 64 * (8 + 4)
CUT_BYTES = 16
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
    """An independent private budget including the fixed index. v4 raw by default."""

    bytes: int = 8 << 20
    slots: int = 3
    stride: int = 128
    decode: bool = False
    codec: str = "raw"

    def __post_init__(self):
        if not (
            _int(self.bytes, 1 << 30, 1)
            and _int(self.slots, 64, 1)
            and _int(self.stride, 262144, 1)
            and type(self.decode) is bool
            and type(self.codec) is str
            and self.codec in ("raw", "delta")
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
            row["snapshot_codec"] == self.codec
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
        if config.codec == "delta":
            pages = (length + 63) // 64
            return (
                length >= self.count * step
                and length % step == 0
                and self.bytes == pages * PAGE_BYTES + length * width
            )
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
        compact = self.options.codec == "delta"
        limit = max(end, self.prior.latest_tokens) if compact and not saved else end
        if not self.current.fits(self.options, self.room, width, limit):
            return False
        if self.current.count > self.prior.count + saved:
            return False
        if compact and not saved:
            # A miss or an already-recorded prefix does not truncate a longer
            # archive. A failed optional allocation can clear it altogether.
            return self.current == self.prior or (missed > 0 and self.current == CheckpointState())
        if not missed and (saved or path == "checkpoint"):
            return self.current.latest_tokens == (end // stride) * stride
        return True


def verified(row: dict, state: CheckpointState, stride: int, width: int) -> bool:
    """Check feasible logical cut lengths independently of the physical cap."""
    if not all(_int(row[name], 64 << 30) for name in AUDIT):
        return False
    count = state.count
    total = row["verified_bytes"]
    latest = row["snapshot_latest_bytes"]
    growth = row["snapshot_last_logical_increment"]
    if (
        row["verified"] != count
        or row["snapshot_full_raw_bytes"] != total
        or row["scratch_bytes"]
        or row["snapshot_older_tail_bytes"]
    ):
        return False
    if not count:
        return not (total or latest or growth)
    unit = width + 4
    if not width or width % 16 or latest != state.latest_tokens * unit:
        return False
    if count == 1:
        return latest == total and growth == 0
    grid = unit * stride
    diff = growth - CUT_BYTES
    if diff <= 0 or diff % grid or total % grid:
        return False
    previous = latest - diff
    rest = count - 2
    minimum = grid * rest * (rest + 1) // 2
    # All remaining cuts are distinct and strictly below the penultimate.
    return (
        previous >= (count - 1) * grid and minimum <= total - latest - previous <= rest * previous - minimum
    )
