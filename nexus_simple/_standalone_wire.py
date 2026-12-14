"""Strict, I/O-free titan-session/2 codec. No legacy protocol negotiation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import ClassVar, NoReturn

MAX_LINE = 1 << 20
MAX_ID = (1 << 64) - 1
MAX_TIME = 86_400_000
PROTOCOL = "titan-session/2"
_BASE = frozenset(
    (
        "event",
        "protocol",
        "scope",
        "backend",
        "epoch",
        "completed",
        "peak_payload_bytes",
        "live_payload_bytes",
    )
)
_READY = _BASE | {
    "profile",
    "preflight",
    "history",
    "cross_request_kv",
    "stream",
    "cancellation",
    "deadline",
    "context",
    "vocabulary",
}
_RESULT = _BASE | {
    "id",
    "generation",
    "input_tokens",
    "generated_tokens",
    "kv_bytes",
    "workspace_bound_bytes",
    "finish_reason",
    "token_ids",
    "output",
}


class TitanError(RuntimeError):
    """Local session failure. Does not include a prompt, response or command line."""

    def __init__(self, code: str, request_id: int | None = None):
        super().__init__(code)
        self.code = code
        self.request_id = request_id


class TitanProtocolError(TitanError):
    """There is no trusted next frame. Discard the session."""


class TitanProcessError(TitanError):
    """Failure opening, talking to, or closing the designated worker."""


class TitanRequestError(TitanError):
    """A correlated error instead of a successful result."""


class TitanBusy(TitanError):
    """Concurrent or reentrant request on a single-command channel."""


@dataclass(frozen=True, slots=True)
class Snapshot:
    epoch: int
    completed: int
    peak_payload_bytes: int
    live_payload_bytes: int


@dataclass(frozen=True, slots=True)
class Ready:
    protocol: ClassVar[str] = PROTOCOL
    backend: ClassVar[str] = "cpu"
    profile: str
    context: int
    vocabulary: int
    initial: Snapshot


@dataclass(frozen=True, slots=True)
class Generation:
    output: str = field(repr=False)
    token_ids: tuple[int, ...] = field(repr=False)
    input_tokens: int
    finish_reason: str
    kv_bytes: int
    workspace_bound_bytes: int
    snapshot: Snapshot

    @property
    def generated_tokens(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True, slots=True)
class Command:
    number: int
    op: str
    body: bytes = field(repr=False)
    steps: int = 0
    timeout_ms: int = 0
    stream: bool = False


def bounded(value, maximum: int, minimum: int = 1) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _encode(record: dict) -> bytes:
    return (
        json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    )


def control(number: int, op: str) -> Command:
    if not bounded(number, MAX_ID) or type(op) is not str or op not in ("reset", "status"):
        raise ValueError("invalid control command")
    return Command(number, op, _encode({"id": number, "op": op}))


def generation(number: int, prompt: str, steps: int, timeout_ms: int, stream: bool) -> Command:
    if not bounded(number, MAX_ID) or not bounded(steps, 256) or not bounded(timeout_ms, MAX_TIME):
        raise ValueError("invalid generation limits")
    if type(stream) is not bool:
        raise ValueError("invalid stream flag")
    if type(prompt) is not str or not 1 <= len(prompt) <= 65536 or "\0" in prompt:
        raise ValueError("invalid prompt")
    try:
        if len(prompt.encode("utf-8")) > 65536:
            raise ValueError("prompt too large")
    except UnicodeError:
        raise ValueError("invalid prompt encoding") from None
    body = _encode(
        {
            "id": number,
            "op": "generate",
            "prompt": prompt,
            "max_tokens": steps,
            "timeout_ms": timeout_ms,
            "stream": stream,
        }
    )
    if len(body) > MAX_LINE + 1:
        raise ValueError("request too large")
    return Command(number, "generate", body, steps, timeout_ms, stream)


def _invalid(*_args) -> NoReturn:
    raise TitanProtocolError("invalid_frame")


def _unique(pairs: list[tuple]) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            _invalid()
        out[key] = value
    return out


def _counter(text: str) -> int:
    if len(text) > 20 or text.startswith("-"):
        _invalid()
    return int(text)


def _read(line: bytes) -> dict:
    if type(line) is not bytes or not 1 < len(line) <= MAX_LINE + 1 or not line.endswith(b"\n"):
        _invalid()
    if line.count(b"\n") != 1 or b"\r" in line:
        _invalid()
    try:
        record = json.loads(
            line.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_int=_counter,
            parse_float=_invalid,
            parse_constant=_invalid,
        )
    except (ValueError, RecursionError):
        raise TitanProtocolError("invalid_frame") from None
    if type(record) is not dict or type(record.get("event")) is not str:
        _invalid()
    return record


def _reason(record: dict) -> str:
    code = record.get("reason")
    if type(code) is not str or not re.fullmatch("[a-z][a-z0-9_]{0,63}", code):
        _invalid()
    return code


def _snapshot(r: dict, epoch: int, completed: int, peak: int) -> Snapshot:
    if r["protocol"] != PROTOCOL or r["scope"] != "resident_plain_text" or r["backend"] != "cpu":
        raise TitanProtocolError("incompatible_worker")
    if not (
        bounded(r["epoch"], MAX_ID, 0)
        and bounded(r["completed"], MAX_ID, 0)
        and (r["epoch"], r["completed"]) == (epoch, completed)
        and bounded(r["peak_payload_bytes"], 1 << 20, peak)
        and bounded(r["live_payload_bytes"], 0, 0)
    ):
        raise TitanProtocolError("invalid_snapshot")
    return Snapshot(epoch, completed, r["peak_payload_bytes"], 0)


def read_ready(line: bytes, profile: str) -> Ready:
    r = _read(line)
    if r["event"] == "fatal" and r.keys() == {"event", "reason"}:
        raise TitanProcessError(_reason(r))
    if not (
        r.keys() == _READY
        and r["event"] == "ready"
        and profile in ("direct", "staged")
        and r["profile"] == profile
        and r["preflight"] == "bos_forward"
        and r["history"] is False
        and r["cross_request_kv"] is False
        and r["stream"] is True
        and r["deadline"] is True
        and r["cancellation"] is True
        and bounded(r["context"], 4096, 2)
        and bounded(r["vocabulary"], 262144, 260)
    ):
        raise TitanProtocolError("incompatible_worker")
    return Ready(profile, r["context"], r["vocabulary"], _snapshot(r, 0, 0, 1))


class Exchange:
    """Consumes zero or more provisional deltas followed by exactly one terminal."""

    def __init__(self, ready: Ready, state: Snapshot, command: Command):
        self._ready = ready
        self._state = state
        self._cmd = command
        self._parts: list[bytes] = []
        self._closed = False

    def feed(self, line: bytes) -> bytes | Generation | Snapshot:
        if self._closed:
            raise TitanProtocolError("already_terminal")
        self._closed = True
        row = _read(line)
        if not bounded(row.get("id"), MAX_ID) or row["id"] != self._cmd.number:
            raise TitanProtocolError("unexpected_id")
        event = row["event"]
        if event == "error" and row.keys() == {"event", "id", "reason"}:
            raise TitanRequestError(_reason(row), row["id"])
        if event == "delta":
            part = self._delta(row)
            self._closed = False
            return part
        state = self._state
        if self._cmd.op == "generate" and event == "result" and row.keys() == _RESULT:
            counters = _snapshot(row, state.epoch, state.completed + 1, state.peak_payload_bytes)
            return self._result(row, counters)
        if event == self._cmd.op and event in ("reset", "status") and row.keys() == _BASE | {"id"}:
            reset = event == "reset"
            return _snapshot(
                row, state.epoch + int(reset), 0 if reset else state.completed, state.peak_payload_bytes
            )
        raise TitanProtocolError("unexpected_event")

    def _delta(self, row: dict) -> bytes:
        cells = row.get("bytes")
        if not (
            self._cmd.stream
            and row.keys() == {"event", "id", "bytes"}
            and len(self._parts) < self._cmd.steps
            and type(cells) is list
            and 1 <= len(cells) <= 256
            and all(bounded(v, 255, 0) for v in cells)
        ):
            raise TitanProtocolError("invalid_delta")
        part = bytes(cells)
        self._parts.append(part)
        return part

    def _result(self, row: dict, snapshot: Snapshot) -> Generation:
        ids = row["token_ids"]
        count = row["generated_tokens"]
        n = self._cmd.steps
        if not (
            row["generation"] is True
            and bounded(row["input_tokens"], self._ready.context - n)
            and bounded(count, n, 0)
            and type(ids) is list
            and len(ids) == count
            and all(bounded(token, self._ready.vocabulary - 1, 0) for token in ids)
            and row["finish_reason"] == ("length" if count == n else "stop")
            and type(row["output"]) is str
            and len(row["output"]) <= 256 * count
            and bounded(row["kv_bytes"], 1 << 27)
            and bounded(row["workspace_bound_bytes"], (1 << 27) - row["kv_bytes"])
        ):
            raise TitanProtocolError("invalid_result")
        try:
            raw = row["output"].encode("utf-8")
        except UnicodeError:
            raise TitanProtocolError("invalid_result") from None
        if (
            len(raw) > 256 * count
            or len(self._parts) > count
            or (self._cmd.stream and b"".join(self._parts) != raw)
        ):
            raise TitanProtocolError("output_mismatch")
        return Generation(
            row["output"],
            tuple(ids),
            row["input_tokens"],
            row["finish_reason"],
            row["kv_bytes"],
            row["workspace_bound_bytes"],
            snapshot,
        )
