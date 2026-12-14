"""Explicit client for the separately installed Linux CPU nexus-titan worker.

Use a context manager. No PATH search, automatic retries, legacy worker or chat
history. Private KV reuse requires an explicit opt-in to v3–v7. Streamed bytes are
provisional until generate returns.
"""

from __future__ import annotations

import re
import threading
import weakref
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace

from . import _standalone_io as io
from . import _standalone_wire as wire
from ._standalone_answers import AnswerOptions, AnswerPolicy, AnswerState
from ._standalone_checkpoints import CheckpointOptions, CheckpointState
from ._standalone_wire import (
    AnswerReady,
    ChatReady,
    CheckpointReady,
    CheckpointUsage,
    DeltaAnswerReady,
    DeltaReady,
    Generation,
    PrefixPolicy,
    PrefixReady,
    PrefixUsage,
    RawAnswerReady,
    Ready,
    Snapshot,
    SnapshotAudit,
    TitanBusy,
    TitanError,
    TitanProcessError,
    TitanProtocolError,
    TitanRequestError,
    TurnGeneration,
)

__all__ = [
    "AnswerOptions",
    "AnswerPolicy",
    "AnswerReady",
    "AnswerState",
    "ChatReady",
    "CheckpointOptions",
    "CheckpointReady",
    "CheckpointState",
    "CheckpointUsage",
    "DeltaAnswerReady",
    "DeltaReady",
    "Generation",
    "PrefixPolicy",
    "PrefixReady",
    "PrefixUsage",
    "RawAnswerReady",
    "Ready",
    "Snapshot",
    "SnapshotAudit",
    "TitanBusy",
    "TitanError",
    "TitanProcessError",
    "TitanProtocolError",
    "TitanRequestError",
    "TitanSession",
    "TurnGeneration",
]

Sink = Callable[[bytes], None]
_RETIRED = frozenset(
    ("model_source_changed", "model_file_io_error", "model_source_closed", "internal_error", "model_retired")
)


class _Signal:
    """No delayed marker from one command can signal a later ticket."""

    def __init__(self, channel: io.EndpointV1):
        self._channel = channel
        self._lock = threading.Lock()
        self._ticket: object | None = None

    def begin(self) -> None:
        with self._lock:
            self._channel.clear()
            self._ticket = object()

    def end(self) -> None:
        with self._lock:
            self._ticket = None
            self._channel.clear()

    def request(self) -> bool:
        current = self._ticket
        if current is None:
            return False
        with self._lock:
            if self._ticket is not current:
                return False
            self._channel.signal()
            return True


def _open(spec: io.Launch, timeout_ms: int) -> tuple[io.EndpointV1, Ready]:
    deadline = io.after(timeout_ms)
    endpoint = io.start(spec, deadline)
    try:
        if type(endpoint.version) is not int or endpoint.version != 1:
            raise TitanProtocolError("unsupported_driver")
        signature = endpoint.worker_sha256
        if not (
            type(signature) is str
            and re.fullmatch("[0-9a-f]{64}", signature)
            and (spec.sha256 is None or spec.sha256 == signature)
        ):
            raise TitanProcessError("worker_hash_mismatch")
        ready = wire.read_ready(
            endpoint.receive(deadline),
            spec.profile,
            spec.session_bytes,
            spec.checkpoints,
            spec.answers,
            chat_enabled=spec.chat_enabled,
        )
        endpoint.identify()
        endpoint.boundary()
        return endpoint, ready
    except BaseException:
        endpoint.shutdown(False)
        raise


def _abandon(endpoint: io.EndpointV1) -> None:
    # Best effort only; the owner should close explicitly or use with.
    with suppress(TitanError, OSError):
        endpoint.shutdown(False)


class TitanSession:
    """One standalone process, one command at a time. Defaults to v2.

    worker and model are explicit absolute paths. Pass a trusted lowercase
    sha256 to require that exact worker image. The transport timeout is extra
    time for IPC, independent of the cooperative generation deadline.
    The private v3 prefix belongs to one trusted session. Do not share it
    across users. session_bytes covers its index, numerical arrays and KV.
    Supplying checkpoints with prefix_reuse=True selects a separate bounded
    journal: v4 raw or opt-in v5 delta. Passing answers selects v6, optionally
    together with checkpoints. The answer table never leaves the process.
    chat_enabled=True selects v7 with or without explicit retention options.
    Only generate(..., chat=True) applies the one-turn template; no role history.
    """

    def __init__(
        self,
        *,
        worker: io.PathArg,
        model: io.PathArg,
        profile: str = "direct",
        sha256: str | None = None,
        startup_timeout_ms: int = 120000,
        transport_timeout_ms: int = 30000,
        prefix_reuse: bool = False,
        session_bytes: int | None = None,
        checkpoints: CheckpointOptions | None = None,
        answers: AnswerOptions | None = None,
        chat_enabled: bool = False,
    ):
        if type(chat_enabled) is not bool:
            raise ValueError("invalid chat mode")
        if type(prefix_reuse) is not bool or (
            session_bytes is not None and (not prefix_reuse or not wire.bounded(session_bytes, 1 << 30))
        ):
            raise ValueError("invalid prefix mode or budget")
        if prefix_reuse and session_bytes is None:
            session_bytes = 1 << 27
        if checkpoints is not None and (type(checkpoints) is not CheckpointOptions or not prefix_reuse):
            raise ValueError("checkpoints require explicit prefix reuse")
        if answers is not None and (type(answers) is not AnswerOptions or not prefix_reuse):
            raise ValueError("answers require explicit prefix reuse")
        if not wire.bounded(startup_timeout_ms, wire.MAX_TIME) or not wire.bounded(
            transport_timeout_ms, wire.MAX_TIME
        ):
            raise ValueError("invalid transport or startup timeout")
        self._lock = threading.Lock()
        self._transport_ms = transport_timeout_ms
        self._last = 0
        self._namespace = ""
        self._closed = False
        channel, hello = _open(
            io.Launch(worker, model, profile, sha256, session_bytes, checkpoints, answers, chat_enabled),
            startup_timeout_ms,
        )
        try:
            self._channel = channel
            self._hello = hello
            self._ready = hello.retention if isinstance(hello, ChatReady) else hello
            self._state = hello.initial
            self._signal = _Signal(channel)
            self._finalizer = weakref.finalize(self, _abandon, channel)
        except BaseException:
            channel.shutdown(False)
            raise

    @property
    def ready(self) -> Ready:
        return self._hello

    @property
    def worker_sha256(self) -> str:
        return self._channel.worker_sha256

    @property
    def pid(self) -> int | None:
        return None if self._closed else self._channel.pid

    def cancel(self) -> bool:
        """Signal active generation or audit; the result may already be committed."""
        return self._signal.request()

    def _shutdown(self, graceful: bool) -> None:
        if not self._closed:
            self._closed = True
            self._finalizer.detach()
            self._channel.shutdown(graceful)

    def close(self) -> None:
        if not self._lock.acquire(blocking=False):
            raise TitanBusy("busy")
        try:
            self._shutdown(True)
        finally:
            self._lock.release()

    def __enter__(self):
        if self._closed:
            raise TitanProcessError("session_closed")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 32,
        timeout_ms: int = 120000,
        on_bytes: Sink | None = None,
        prefix: PrefixPolicy | None = None,
        answers: AnswerPolicy | None = None,
        chat: bool = False,
        system: str | None = None,
    ) -> Generation:
        """One independent input. Set chat=True only in explicit v7; there is no role transcript."""
        if type(chat) is not bool or (chat and not isinstance(self._hello, ChatReady)):
            raise ValueError("chat requires an explicit v7 session")
        if on_bytes is not None and not callable(on_bytes):
            raise ValueError("on_bytes must be callable")
        if prefix is not None and (
            type(prefix) is not PrefixPolicy or not isinstance(self._ready, PrefixReady)
        ):
            raise ValueError("prefix policy requires an explicit prefix session")
        if prefix is not None and prefix.restore_only and not isinstance(self._ready, CheckpointReady):
            raise ValueError("restore_only requires a checkpoint session")
        if answers is not None and (
            type(answers) is not AnswerPolicy or self._ready.protocol != AnswerReady.protocol
        ):
            raise ValueError("answer policy requires an explicit answer cache")
        if answers is None and self._ready.protocol == AnswerReady.protocol:
            answers = AnswerPolicy()

        def build(n: int) -> wire.Command:
            return wire.generation(
                n,
                prompt,
                max_tokens,
                timeout_ms,
                on_bytes is not None,
                prefix,
                answers,
                chat=chat,
                system=system,
            )

        result = self._run(build, on_bytes)
        if not isinstance(result, Generation):
            raise TitanProtocolError("unexpected_result")
        return result

    def status(self) -> Snapshot:
        return self._control("status")

    def audit_snapshots(self, *, timeout_ms: int = 120000) -> SnapshotAudit:
        """Ask a delta owner to verify its retained cuts without exposing K/V."""
        if self._ready.protocol != DeltaReady.protocol and not isinstance(self._ready, DeltaAnswerReady):
            raise ValueError("snapshot audit requires a delta session")
        result = self._run(lambda n: wire.audit(n, timeout_ms), None)
        if not isinstance(result, SnapshotAudit):
            raise TitanProtocolError("unexpected_result")
        return result

    def reset(self) -> Snapshot:
        return self._control("reset")

    def _control(self, op: str) -> Snapshot:
        result = self._run(lambda n: wire.control(n, op), None)
        if not isinstance(result, Snapshot):
            raise TitanProtocolError("unexpected_result")
        return result

    def _run(
        self, build: Callable[[int], wire.Command], sink: Sink | None
    ) -> Generation | Snapshot | SnapshotAudit:
        if not self._lock.acquire(blocking=False):
            raise TitanBusy("busy")
        try:
            if self._closed:
                raise TitanProcessError("session_closed")
            if self._last >= wire.MAX_ID:
                raise TitanProcessError("request_id_exhausted")
            command = build(self._last + 1)
            self._last = command.number
            return self._transfer(command, sink)
        finally:
            self._lock.release()

    def _empty_retention(self) -> Snapshot:
        return replace(
            self._state,
            retained_tokens=0,
            retained_kv_bytes=0,
            checkpoints=CheckpointState() if isinstance(self._ready, CheckpointReady) else None,
            answers=AnswerState() if self._state.answers is not None else None,
        )

    def _transfer(self, command: wire.Command, sink: Sink | None) -> Generation | Snapshot | SnapshotAudit:
        channel = self._channel
        deadline = io.after(command.timeout_ms + self._transport_ms)
        before = self._state
        if command.answers is not None and (
            command.answers.namespace != self._namespace
            or (command.prefix is not None and command.prefix.reset)
        ):
            before = self._empty_retention()
        reader = wire.Exchange(self._hello, before, command)
        callback_error = None
        rejection = None
        cancellable = command.op in ("generate", "audit_snapshots")
        try:
            channel.boundary()
            if cancellable:
                self._signal.begin()
            try:
                channel.send(command.body, deadline)
                while True:
                    line = channel.receive(deadline)
                    try:
                        event = reader.feed(line)
                    except TitanRequestError as err:
                        if isinstance(self._ready, PrefixReady):
                            self._state = self._empty_retention()
                            self._namespace = ""
                        rejection = err
                        break
                    if isinstance(event, bytes):
                        if sink is not None and callback_error is None:
                            try:
                                sink(event)
                            except Exception as err:  # noqa: BLE001 - drain before re-raising the caller's exception
                                callback_error = err
                                self.cancel()
                        continue
                    self._state = event.snapshot if isinstance(event, (Generation, SnapshotAudit)) else event
                    if command.answers is not None:
                        self._namespace = command.answers.namespace
                    elif command.op == "reset":
                        self._namespace = ""
                    break
            finally:
                if cancellable:
                    self._signal.end()
            if rejection is not None and rejection.code in _RETIRED:
                self._shutdown(False)
            else:
                channel.boundary()
        except BaseException as failure:
            self._shutdown(False)
            if callback_error is not None and isinstance(failure, Exception):
                raise callback_error from failure
            raise
        if callback_error is not None:
            raise callback_error
        if rejection is not None:
            raise rejection
        # No cache deltas exist. Callback errors here are local; the terminal
        # frame and transport boundary have already committed the transaction.
        if (
            sink is not None
            and isinstance(event, Generation)
            and event.answer_state == "hit"
            and event.output
        ):
            sink(event.output.encode("utf-8"))
        return event
