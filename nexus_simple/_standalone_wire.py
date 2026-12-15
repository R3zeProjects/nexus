"""Strict, I/O-free v2 and opt-in v3–v7 codecs. No protocol negotiation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import ClassVar, NoReturn

from . import _standalone_answers as saved
from . import _standalone_chat as turns
from . import _standalone_checkpoints as raw

MAX_LINE = 1 << 20
MAX_ID = (1 << 64) - 1
MAX_TIME = 86_400_000
PROTOCOL = "titan-session/2"
PREFIX_PROTOCOL = "titan-session/3"
_COUNTS = {"retained_tokens", "retained_kv_bytes"}
_PREFIX_WORK = {"path", "reused_tokens", "prompt_tokens_evaluated", "forwarded_tokens"}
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
    retained_tokens: int = 0
    retained_kv_bytes: int = 0
    checkpoints: raw.CheckpointState | None = None
    answers: saved.AnswerState | None = None


@dataclass(frozen=True, slots=True)
class Ready:
    protocol: ClassVar[str] = PROTOCOL
    backend: ClassVar[str] = "cpu"
    profile: str
    context: int
    vocabulary: int
    initial: Snapshot


@dataclass(frozen=True, slots=True)
class PrefixReady(Ready):
    protocol: ClassVar[str] = PREFIX_PROTOCOL
    session_bytes: int
    prefix_index_bytes: int


@dataclass(frozen=True, slots=True)
class CheckpointReady(PrefixReady):
    protocol: ClassVar[str] = raw.PROTOCOL
    checkpoints: raw.CheckpointOptions
    snapshot_index_bytes: int


@dataclass(frozen=True, slots=True)
class DeltaReady(CheckpointReady):
    protocol: ClassVar[str] = raw.DELTA


@dataclass(frozen=True, slots=True)
class AnswerReady(PrefixReady):
    protocol: ClassVar[str] = saved.PROTOCOL
    answers: saved.AnswerOptions
    answer_index_bytes: int


@dataclass(frozen=True, slots=True)
class RawAnswerReady(CheckpointReady):
    protocol: ClassVar[str] = saved.PROTOCOL
    answers: saved.AnswerOptions
    answer_index_bytes: int


@dataclass(frozen=True, slots=True)
class DeltaAnswerReady(DeltaReady):
    protocol: ClassVar[str] = saved.PROTOCOL
    answers: saved.AnswerOptions
    answer_index_bytes: int


@dataclass(frozen=True, slots=True)
class ChatReady(Ready):
    """Explicit v7. Retention describes the negotiated state only, never a second worker."""

    protocol: ClassVar[str] = turns.PROTOCOL
    chat_status: str
    chat_template: str | None
    retention: Ready = field(repr=False)


@dataclass(frozen=True, slots=True)
class SnapshotAudit:
    """A successful v5 integrity check; verified_bytes counts logical state."""

    snapshot: Snapshot
    verified: int
    verified_bytes: int
    latest_bytes: int
    increment_bytes: int
    scratch_bytes: int
    elapsed_ms: int


@dataclass(frozen=True, slots=True)
class PrefixPolicy:
    """Reset or disable retention. Only a checkpoint owner can force a snapshot lookup."""

    reuse: bool = True
    reset: bool = False
    restore_only: bool = False

    def __post_init__(self):
        if any(type(flag) is not bool for flag in (self.reuse, self.reset, self.restore_only)):
            raise ValueError("prefix flags must be boolean")


@dataclass(frozen=True, slots=True)
class PrefixUsage:
    path: str
    reused_tokens: int
    prompt_tokens_evaluated: int
    forwarded_tokens: int


@dataclass(frozen=True, slots=True)
class CheckpointUsage(PrefixUsage):
    captured: int
    skipped: int


@dataclass(frozen=True, slots=True)
class Generation:
    output: str = field(repr=False)
    token_ids: tuple[int, ...] = field(repr=False)
    input_tokens: int
    finish_reason: str
    kv_bytes: int
    workspace_bound_bytes: int
    snapshot: Snapshot
    prefix: PrefixUsage | None = None
    answer_state: str | None = None

    @property
    def generator_calls(self) -> int:
        return int(self.answer_state != "hit")

    @property
    def generated_tokens(self) -> int:
        return 0 if self.answer_state == "hit" else len(self.token_ids)


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnGeneration(Generation):
    """Checked v7 terminal result; raw inputs are never retained here."""

    input_kind: str


@dataclass(frozen=True, slots=True)
class Command:
    number: int
    op: str
    body: bytes = field(repr=False)
    steps: int = 0
    timeout_ms: int = 0
    stream: bool = False
    prefix: PrefixPolicy | None = None
    answers: saved.AnswerPolicy | None = None
    chat: bool = False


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


def audit(number: int, timeout_ms: int) -> Command:
    if not bounded(number, MAX_ID) or not bounded(timeout_ms, MAX_TIME):
        raise ValueError("invalid audit limits")
    op = "audit_snapshots"
    return Command(
        number, op, _encode({"id": number, "op": op, "timeout_ms": timeout_ms}), timeout_ms=timeout_ms
    )


def generation(
    number: int,
    prompt: str,
    steps: int,
    timeout_ms: int,
    stream: bool,
    prefix: PrefixPolicy | None = None,
    answers: saved.AnswerPolicy | None = None,
    *,
    chat: bool = False,
    system: str | None = None,
) -> Command:
    if not bounded(number, MAX_ID) or not bounded(steps, 256) or not bounded(timeout_ms, MAX_TIME):
        raise ValueError("invalid generation limits")
    if type(stream) is not bool:
        raise ValueError("invalid stream flag")
    if prefix is not None and type(prefix) is not PrefixPolicy:
        raise ValueError("invalid prefix policy")
    if answers is not None and type(answers) is not saved.AnswerPolicy:
        raise ValueError("invalid answer policy")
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
            **turns.fields(chat, system),
            **({"reuse": prefix.reuse, "reset": prefix.reset} if prefix is not None else {}),
            **({"restore_only": True} if prefix is not None and prefix.restore_only else {}),
            **({"namespace": answers.namespace, "cache": answers.cache} if answers is not None else {}),
        }
    )
    if len(body) > MAX_LINE + 1:
        raise ValueError("request too large")
    return Command(number, "generate", body, steps, timeout_ms, stream, prefix, answers, chat)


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


def _read(line: bytes, *, limit: int = MAX_LINE) -> dict:
    if type(line) is not bytes or not 1 < len(line) <= limit + 1 or not line.endswith(b"\n"):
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


def _snapshot(
    r: dict, epoch: int, completed: int, peak: int, protocol: str = PROTOCOL, chat_enabled: bool = False
) -> Snapshot:
    version = turns.PROTOCOL if chat_enabled else protocol
    scope = turns.SCOPE if chat_enabled else "resident_plain_text"
    if r["protocol"] != version or r["scope"] != scope or r["backend"] != "cpu":
        raise TitanProtocolError("incompatible_worker")
    if not (
        bounded(r["epoch"], MAX_ID, 0)
        and bounded(r["completed"], MAX_ID, 0)
        and (r["epoch"], r["completed"]) == (epoch, completed)
        and bounded(r["peak_payload_bytes"], 1 << 20, peak)
        and bounded(r["live_payload_bytes"], 0, 0)
    ):
        raise TitanProtocolError("invalid_snapshot")
    retained = count = 0
    journal = None
    answers = None
    if protocol in (PREFIX_PROTOCOL, raw.PROTOCOL, raw.DELTA, saved.PROTOCOL):
        count = r["retained_tokens"]
        retained = r["retained_kv_bytes"]
        if not bounded(count, 4095, 0) or not bounded(retained, 1 << 30, 0):
            raise TitanProtocolError("invalid_retention")
    if protocol == saved.PROTOCOL:
        answers = saved.AnswerState.read(r)
        if answers is None:
            raise TitanProtocolError("invalid_answer_state")
    if protocol in (raw.PROTOCOL, raw.DELTA) or (protocol == saved.PROTOCOL and "snapshots" in r):
        journal = raw.CheckpointState.read(r)
        if journal is None:
            raise TitanProtocolError("invalid_checkpoint_state")
    return Snapshot(epoch, completed, r["peak_payload_bytes"], 0, count, retained, journal, answers)


def read_ready(
    line: bytes,
    profile: str,
    session_bytes: int | None = None,
    checkpoints: raw.CheckpointOptions | None = None,
    answers: saved.AnswerOptions | None = None,
    *,
    chat_enabled: bool = False,
) -> Ready:
    r = _read(line)
    if r["event"] == "fatal" and r.keys() == {"event", "reason"}:
        raise TitanProcessError(_reason(r))
    if type(chat_enabled) is not bool:
        raise TitanProtocolError("invalid_chat_mode")
    ready = _retention(r, profile, session_bytes, checkpoints, answers, chat_enabled)
    if not chat_enabled:
        return ready
    if not turns.recognized(r):
        raise TitanProtocolError("invalid_chat_profile")
    return ChatReady(
        ready.profile,
        ready.context,
        ready.vocabulary,
        ready.initial,
        r["chat_status"],
        r["chat_template"],
        ready,
    )


def _retention(
    r: dict,
    profile: str,
    session_bytes: int | None,
    checkpoints: raw.CheckpointOptions | None,
    answers: saved.AnswerOptions | None,
    chat_enabled: bool,
) -> Ready:
    active = session_bytes is not None
    keys = _READY | _COUNTS | {"session_bytes", "prefix_index_bytes"} if active else _READY
    if chat_enabled:
        keys = keys | turns.READY
    if checkpoints is not None:
        if type(checkpoints) is not raw.CheckpointOptions or not active:
            raise TitanProtocolError("invalid_checkpoint_settings")
        keys = keys | raw.READY
    if answers is not None:
        if type(answers) is not saved.AnswerOptions or not active:
            raise TitanProtocolError("invalid_answer_settings")
        keys = keys | saved.READY
    if not (
        r.keys() == keys
        and r["event"] == "ready"
        and profile in ("direct", "staged")
        and r["profile"] == profile
        and r["preflight"] == "bos_forward"
        and r["history"] is False
        and r["cross_request_kv"] is active
        and r["stream"] is True
        and r["deadline"] is True
        and r["cancellation"] is True
        and bounded(r["context"], 4096, 2)
        and bounded(r["vocabulary"], 262144, 260)
    ):
        raise TitanProtocolError("incompatible_worker")
    if session_bytes is None:
        return Ready(profile, r["context"], r["vocabulary"], _snapshot(r, 0, 0, 1, chat_enabled=chat_enabled))
    choice = DeltaReady if checkpoints is not None and checkpoints.codec == "delta" else CheckpointReady
    protocol = choice.protocol if checkpoints is not None else PREFIX_PROTOCOL
    initial = _snapshot(r, 0, 0, 1, saved.PROTOCOL if answers is not None else protocol, chat_enabled)
    if not (
        bounded(session_bytes, 1 << 30)
        and bounded(r["session_bytes"], 1 << 30)
        and session_bytes == r["session_bytes"]
        and bounded(r["prefix_index_bytes"], session_bytes - 1)
        and not initial.retained_tokens
        and not initial.retained_kv_bytes
    ):
        raise TitanProtocolError("invalid_prefix_ready")
    if answers is not None:
        codec = checkpoints.codec if checkpoints is not None else "none"
        if not answers.confirmed(r, codec) or initial.answers != saved.AnswerState():
            raise TitanProtocolError("invalid_answer_ready")
        base = (profile, r["context"], r["vocabulary"], initial, session_bytes, r["prefix_index_bytes"])
        if checkpoints is None:
            return AnswerReady(*base, answers, r["answer_index_bytes"])
        if not checkpoints.confirmed(r) or initial.checkpoints != raw.CheckpointState():
            raise TitanProtocolError("invalid_checkpoint_ready")
        kind = DeltaAnswerReady if codec == "delta" else RawAnswerReady
        return kind(*base, checkpoints, r["snapshot_index_bytes"], answers, r["answer_index_bytes"])
    if checkpoints is not None:
        if not checkpoints.confirmed(r) or initial.checkpoints != raw.CheckpointState():
            raise TitanProtocolError("invalid_checkpoint_ready")
        return choice(
            profile,
            r["context"],
            r["vocabulary"],
            initial,
            session_bytes,
            r["prefix_index_bytes"],
            checkpoints,
            r["snapshot_index_bytes"],
        )
    return PrefixReady(
        profile, r["context"], r["vocabulary"], initial, session_bytes, r["prefix_index_bytes"]
    )


class Exchange:
    """Consumes zero or more provisional deltas followed by exactly one terminal."""

    def __init__(self, ready: Ready, state: Snapshot, command: Command):
        self._turn = ready if isinstance(ready, ChatReady) else None
        if command.chat and self._turn is None:
            raise TitanProtocolError("chat_not_enabled")
        self._ready = self._turn.retention if self._turn is not None else ready
        self._state = state
        self._cmd = command
        self._parts: list[bytes] = []
        self._closed = False

    def feed(self, line: bytes) -> bytes | Generation | Snapshot | SnapshotAudit:
        if self._closed:
            raise TitanProtocolError("already_terminal")
        self._closed = True
        row = _read(line)
        if not bounded(row.get("id"), MAX_ID) or row["id"] != self._cmd.number:
            raise TitanProtocolError("unexpected_id")
        event = row["event"]
        if event == "error" and row.keys() == {"event", "id", "reason"}:
            raise TitanRequestError(_reason(row), row["id"])
        if self._cmd.chat and (self._turn is None or self._turn.chat_status != "ready"):
            raise TitanProtocolError("unsupported_chat_output")
        if event == "delta":
            part = self._delta(row)
            self._closed = False
            return part
        state = self._state
        active = isinstance(self._ready, PrefixReady)
        protocol = self._ready.protocol
        fields = _RESULT | _COUNTS | _PREFIX_WORK if active else _RESULT
        archived = isinstance(self._ready, CheckpointReady)
        if archived:
            fields = fields | raw.STATE | raw.WORK
        if protocol == saved.PROTOCOL:
            fields = fields | saved.STATE | saved.WORK
        if self._turn is not None:
            fields = fields | {"input_kind"}
            if event == "result" and row.get("input_kind") != ("chat" if self._cmd.chat else "plain"):
                raise TitanProtocolError("invalid_input_kind")
        if self._cmd.op == "generate" and event == "result" and row.keys() == fields:
            counters = _snapshot(
                row,
                state.epoch,
                state.completed + 1,
                state.peak_payload_bytes,
                protocol,
                self._turn is not None,
            )
            return self._result(row, counters)
        controls = _BASE | {"id"} | (_COUNTS if active else set())
        if archived:
            controls = controls | raw.STATE
        if protocol == saved.PROTOCOL:
            controls = controls | saved.STATE
        if (
            isinstance(self._ready, DeltaReady)
            and event == "audit"
            and self._cmd.op == "audit_snapshots"
            and row.keys() == controls | raw.AUDIT
        ):
            counters = _snapshot(
                row, state.epoch, state.completed, state.peak_payload_bytes, protocol, self._turn is not None
            )
            tape = counters.checkpoints
            width = counters.retained_kv_bytes // counters.retained_tokens if counters.retained_tokens else 0
            if (
                counters != state
                or tape is None
                or not raw.verified(row, tape, self._ready.checkpoints.stride, width)
            ):
                raise TitanProtocolError("invalid_snapshot_audit")
            return SnapshotAudit(
                counters,
                row["verified"],
                row["verified_bytes"],
                row["snapshot_latest_bytes"],
                row["snapshot_last_logical_increment"],
                row["scratch_bytes"],
                row["elapsed_ms"],
            )
        if event == self._cmd.op and event in ("reset", "status") and row.keys() == controls:
            reset = event == "reset"
            counters = _snapshot(
                row,
                state.epoch + int(reset),
                0 if reset else state.completed,
                state.peak_payload_bytes,
                protocol,
                self._turn is not None,
            )
            retained = (0, 0) if reset else (state.retained_tokens, state.retained_kv_bytes)
            if (counters.retained_tokens, counters.retained_kv_bytes) != retained:
                raise TitanProtocolError("unconfirmed_retention")
            if archived and counters.checkpoints != (raw.CheckpointState() if reset else state.checkpoints):
                raise TitanProtocolError("unconfirmed_checkpoint_state")
            if protocol == saved.PROTOCOL and counters.answers != (
                saved.AnswerState() if reset else state.answers
            ):
                raise TitanProtocolError("unconfirmed_answer_state")
            return counters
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
        cache = self._ready.protocol == saved.PROTOCOL
        hit = cache and row["answer_state"] == "hit"
        generated = row["generated_tokens"]
        count = len(ids) if type(ids) is list else -1
        n = self._cmd.steps
        budget = 1 << 27
        if isinstance(self._ready, PrefixReady):
            budget = self._ready.session_bytes - self._ready.prefix_index_bytes
        if not (
            row["generation"] is (not hit)
            and bounded(row["input_tokens"], self._ready.context - n)
            and bounded(count, n, int(hit))
            and bounded(generated, n, 0)
            and generated == (0 if hit else count)
            and all(bounded(token, self._ready.vocabulary - 1, 0) for token in ids)
            and row["finish_reason"] == ("length" if count == n else "stop")
            and type(row["output"]) is str
            and len(row["output"]) <= 256 * count
            and bounded(row["kv_bytes"], 0 if hit else budget, 0 if hit else 1)
            and bounded(row["workspace_bound_bytes"], 0 if hit else budget - row["kv_bytes"], 0 if hit else 1)
        ):
            raise TitanProtocolError("invalid_result")
        try:
            raw = row["output"].encode("utf-8")
        except UnicodeError:
            raise TitanProtocolError("invalid_result") from None
        if (
            len(raw) > 256 * count
            or len(self._parts) > count
            or (hit and self._parts)
            or (self._cmd.stream and not hit and b"".join(self._parts) != raw)
        ):
            raise TitanProtocolError("output_mismatch")
        if cache:
            previous, current = self._state.answers, snapshot.answers
            policy = self._cmd.answers
            if policy is None or previous is None or current is None:
                raise TitanProtocolError("missing_answer_policy")
            reuse = self._cmd.prefix is None or self._cmd.prefix.reuse
            settings = self._ready.answers
            change = saved.Change(
                settings.bytes - self._ready.answer_index_bytes,
                settings.ttl_ms is not None,
                previous,
                current,
            )
            if not change.valid(row, len(raw), policy.cache and reuse):
                raise TitanProtocolError("invalid_answer_work")
        values = (
            row["output"],
            tuple(ids),
            row["input_tokens"],
            row["finish_reason"],
            row["kv_bytes"],
            row["workspace_bound_bytes"],
            snapshot,
            self._work(row, snapshot) if isinstance(self._ready, PrefixReady) else None,
            row.get("answer_state"),
        )
        if self._turn is not None:
            return TurnGeneration(*values, input_kind=row["input_kind"])
        return Generation(*values)

    def _work(self, row: dict, snapshot: Snapshot) -> PrefixUsage:
        if row.get("answer_state") == "hit":
            prior = self._state
            journal = isinstance(self._ready, CheckpointReady)
            numbers = ["reused_tokens", "prompt_tokens_evaluated", "forwarded_tokens"]
            if journal:
                numbers.extend(["captured", "skipped"])
            if not (
                row["path"] == "answer_cache"
                and all(bounded(row[k], 0, 0) for k in numbers)
                and prior.retained_tokens == snapshot.retained_tokens
                and prior.retained_kv_bytes == snapshot.retained_kv_bytes
                and prior.checkpoints == snapshot.checkpoints
                and prior.peak_payload_bytes == snapshot.peak_payload_bytes
            ):
                raise TitanProtocolError("invalid_replay")
            if journal:
                return CheckpointUsage("answer_cache", 0, 0, 0, 0, 0)
            return PrefixUsage("answer_cache", 0, 0, 0)
        policy = self._cmd.prefix or PrefixPolicy()
        inputs = row["input_tokens"]
        width, remainder = divmod(row["kv_bytes"], inputs + self._cmd.steps - 1)
        actual = inputs + row["generated_tokens"] - int(row["finish_reason"] == "length")
        keep = actual if policy.reuse else 0
        previous = self._state.retained_tokens
        source = previous
        if (
            isinstance(self._ready, DeltaReady)
            and row["path"] == "checkpoint"
            and self._state.checkpoints is not None
        ):
            source = self._state.checkpoints.latest_tokens
        bound = min(source, inputs - 1) if policy.reuse and not policy.reset else 0
        reused = row["reused_tokens"]
        if not (
            not remainder
            and width > 0
            and width % 16 == 0
            and previous * width == self._state.retained_kv_bytes
            and bounded(reused, bound, 0)
            and bounded(row["prompt_tokens_evaluated"], inputs)
            and row["prompt_tokens_evaluated"] == inputs - reused
            and bounded(row["forwarded_tokens"], actual)
            and row["forwarded_tokens"] == actual - reused
            and snapshot.retained_tokens == keep
            and snapshot.retained_kv_bytes == keep * width
        ):
            raise TitanProtocolError("invalid_prefix_work")
        if isinstance(self._ready, CheckpointReady):
            prior = self._state.checkpoints if policy.reuse and not policy.reset else raw.CheckpointState()
            if prior is None or snapshot.checkpoints is None:
                raise TitanProtocolError("missing_checkpoint_state")
            config = self._ready.checkpoints
            work = raw.Work(
                config, config.bytes - self._ready.snapshot_index_bytes, prior, snapshot.checkpoints
            )
            if not work.valid(row, width, keep, policy.restore_only):
                raise TitanProtocolError("invalid_checkpoint_work")
            return CheckpointUsage(
                row["path"], reused, inputs - reused, actual - reused, row["captured"], row["skipped"]
            )
        if row["path"] != ("kv_prefix" if reused else "cold") or policy.restore_only:
            raise TitanProtocolError("invalid_prefix_work")
        return PrefixUsage(row["path"], reused, inputs - reused, actual - reused)
