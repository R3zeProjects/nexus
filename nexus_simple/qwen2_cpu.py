"""Explicit one-shot Qwen2 CPU text and chat protocols, separate from TitanSession."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

from . import _standalone_io as io
from . import _standalone_wire as wire

__all__ = ["Qwen2CPU", "Qwen2Generation"]

_MAX_OUTPUT = 1 << 20
# Worst case: one JSON \u0000 per byte plus 256 token IDs and bounded counters.
_MAX_FRAME = 6 * _MAX_OUTPUT + 8192
_HEADER = {
    "event": "result",
    "protocol": "titan-qwen2-text/1",
    "profile": "qwen2-dense-cpu/1",
    "backend": "cpu",
}
_COUNTS = {
    "prefill",
    "decode",
    "kv_rows",
    "history",
    "outputs",
    "kv_bytes",
    "scratch_bytes",
    "work_bytes",
    "window_bytes",
    "peak_payload_bytes",
    "live_payload_bytes",
}


@dataclass(frozen=True, slots=True)
class Qwen2Generation:
    """Immutable CPU result. prefill and decode count positions, not milliseconds."""

    output: str | bytes = field(repr=False)
    token_ids: tuple[int, ...] = field(repr=False)
    finish_reason: str
    worker_sha256: str
    prefill: int
    decode: int
    kv_rows: int
    history: int
    kv_bytes: int
    scratch_bytes: int
    work_bytes: int
    window_bytes: int
    peak_payload_bytes: int


def _rendered(value: object, output: str) -> str | bytes:
    if type(value) is str:
        if output == "bytes":
            if len(value) <= 2 * _MAX_OUTPUT and len(value) % 2 == 0 and re.fullmatch("[0-9a-f]*", value):
                return bytes.fromhex(value)
        else:
            try:
                if len(value.encode("utf-8")) <= _MAX_OUTPUT:
                    return value
            except UnicodeEncodeError:
                pass
    raise wire.TitanProtocolError("invalid_output")


def _generation_options(max_tokens: int, stop: str, output: str) -> None:
    if not wire.bounded(max_tokens, 256):
        raise ValueError("invalid max_tokens")
    if type(stop) is not str or stop not in ("length", "eos"):
        raise ValueError("invalid stop")
    if type(output) is not str or output not in ("bytes", "text"):
        raise ValueError("invalid output")


def _chat_bytes(value: str, *, system: bool = False) -> bytes:
    reason = "invalid system" if system else "invalid prompt"
    if type(value) is not str or (not value and not system) or len(value) > 65536 or "\0" in value:
        raise ValueError(reason)
    try:
        data = value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(reason) from None
    if len(data) > 65536:
        raise ValueError(reason)
    return data


def _result(
    line: bytes,
    code: int,
    signature: str,
    *,
    steps: int,
    stop: str,
    output: str,
    window: int,
    work: int,
    chat: bool = False,
) -> Qwen2Generation:
    row = wire._read(line, limit=_MAX_FRAME)
    if code != 0:
        if code == 2 and row == {"event": "fatal", "reason": "invalid_arguments"}:
            raise wire.TitanProcessError("unsupported_qwen2_chat" if chat else "unsupported_qwen2_text")
        if set(row) == {"event", "reason"} and row["event"] == "error":
            reason = wire._reason(row)
            if code == 6 and reason != "internal_error":
                raise wire.TitanRequestError(reason)
            if code == 5 and reason == "internal_error":
                raise wire.TitanProcessError(reason)
        raise wire.TitanProcessError("worker_exit")

    key = "text" if output == "text" else "bytes_hex"
    expected = _HEADER.keys() | _COUNTS | {"generation", "finish_reason", "ids", key}
    header = dict(_HEADER, protocol="titan-qwen2-chat/1") if chat else _HEADER
    if set(row) != expected or any(row[k] != v for k, v in header.items()) or row["generation"] is not True:
        raise wire.TitanProtocolError("invalid_frame")
    if not all(wire.bounded(row[k], wire.MAX_ID, 0) for k in _COUNTS):
        raise wire.TitanProtocolError("invalid_counters")

    ids, finish, n = row["ids"], row["finish_reason"], row["outputs"]
    if not (
        type(ids) is list
        and 1 <= len(ids) == n <= steps
        and all(wire.bounded(i, 262143, 0) for i in ids)
        and ((finish == "length" and n == steps) or (finish == stop == "eos"))
    ):
        raise wire.TitanProtocolError("invalid_prediction")
    prefill, decode = row["prefill"], row["decode"]
    positions, reserved = prefill + decode, prefill + steps - 1
    if not (prefill and reserved <= 32768 and decode == n - 1):
        raise wire.TitanProtocolError("invalid_positions")
    layers, remainder = divmod(row["kv_rows"], positions)
    if remainder or not 1 <= layers <= 128:
        raise wire.TitanProtocolError("invalid_kv_rows")
    pairs = row["kv_rows"] * (positions - 1) // 2
    history = row["history"]
    if not (pairs <= history <= 256 * pairs) or (pairs and history % pairs):
        raise wire.TitanProtocolError("invalid_history")
    width, tail = divmod(row["kv_bytes"], 8 * layers * reserved)
    if not (
        tail == 0
        and 1 <= width <= 8192
        and row["scratch_bytes"]
        and row["work_bytes"] == row["kv_bytes"] + row["scratch_bytes"] <= work
        and row["window_bytes"] == window
        and 0 < row["peak_payload_bytes"] <= window
        and row["live_payload_bytes"] == 0
    ):
        raise wire.TitanProtocolError("invalid_budget")
    return Qwen2Generation(
        _rendered(row[key], output),
        tuple(ids),
        finish,
        signature,
        prefill,
        decode,
        row["kv_rows"],
        history,
        row["kv_bytes"],
        row["scratch_bytes"],
        row["work_bytes"],
        window,
        row["peak_payload_bytes"],
    )


def _exchange(child: subprocess.Popen, identity: tuple, prompt: bytes, deadline: int) -> tuple[bytes, int]:
    """The worker reads until EOF. Never accept a result if the prompt write was incomplete."""
    try:
        try:
            actual = io._identity(os.stat(f"/proc/{child.pid}/exe"))
        except OSError:
            # An old CLI can reject the command and exit before we inspect its image.
            actual = None
        if actual is not None and actual != identity:
            raise wire.TitanProcessError("worker_identity")
        pipes = io.Pipes(child.stdout.fileno(), child.stdin.fileno())
        sent = False
        if actual is not None:
            try:
                pipes.send(prompt, deadline)
                sent = True
            except wire.TitanProcessError as exc:
                if exc.code != "worker_write":
                    raise
        child.stdin.close()
        line = pipes.receive(deadline, limit=_MAX_FRAME)
        pipes.expect_eof(deadline)
        code = child.wait(timeout=io._left(deadline) / 1000)
        if not sent and code != 2:
            raise wire.TitanProcessError("worker_identity" if actual is None else "worker_write")
        return line, code
    except subprocess.TimeoutExpired:
        raise wire.TitanProcessError("transport_timeout") from None
    finally:
        io.reap(child, False)


def _once(
    spec: Qwen2CPU,
    prompt: bytes,
    steps: int,
    stop: str,
    output: str,
    deadline: int,
    *,
    chat: bool = False,
    system_bytes: int | None = None,
) -> tuple[bytes, int, str]:
    if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise wire.TitanProcessError("unsupported_platform")
    worker = io._regular(spec.worker, "worker_unavailable")
    model = io._regular(spec.model, "model_unavailable")
    if not os.access(worker, os.X_OK):
        raise wire.TitanProcessError("worker_unavailable")
    args = [
        str(worker),
        "--qwen2-chat" if chat else "--qwen2-decode-text",
        str(model),
        "--steps",
        str(steps),
        "--stop",
        stop,
        "--output",
        output,
        "--window-bytes",
        str(spec.window_bytes),
        "--work-bytes",
        str(spec.work_bytes),
        "--weight-bytes",
        str(spec.weight_bytes),
    ]
    if chat and system_bytes is not None:
        args += ["--system-bytes", str(system_bytes)]
    if chat and spec.projection_workers == 2:
        args += ["--projection-workers", "2"]
    try:
        with worker.open("rb") as image, tempfile.TemporaryDirectory(prefix="nexus-qwen2-") as directory:
            fd = image.fileno()
            identity = io._identity(os.fstat(fd))
            signature = io._hash(image, spec.sha256, deadline)
            if io._identity(os.fstat(fd)) != identity:
                raise wire.TitanProcessError("worker_changed")
            io._left(deadline)
            child = subprocess.Popen(
                args,
                executable=f"/proc/self/fd/{fd}",
                pass_fds=(fd,),
                cwd=directory,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                env={"PATH": "", "LC_ALL": "C"},
            )
            line, code = _exchange(child, identity, prompt, deadline)
    except (OSError, subprocess.SubprocessError):
        raise wire.TitanProcessError("worker_launch") from None
    return line, code, signature


@dataclass(frozen=True, slots=True, kw_only=True)
class Qwen2CPU:
    """Explicit Linux x86-64 CPU worker. Every call starts one bounded process.

    Supply absolute worker/model paths and optionally a trusted lowercase worker SHA-256.
    The timeout includes hashing and IPC, not just model execution. No session state,
    worker discovery, automatic retry or fallback.
    """

    worker: io.PathArg = field(repr=False)
    model: io.PathArg = field(repr=False)
    sha256: str | None = None
    timeout_ms: int = 120000
    window_bytes: int = 1 << 20
    work_bytes: int = 128 << 20
    weight_bytes: int = 1 << 40
    projection_workers: int = 1

    def __post_init__(self) -> None:
        if type(self.projection_workers) is not int or self.projection_workers not in (1, 2):
            raise ValueError("projection_workers must be 1 or 2")
        if self.sha256 is not None and (
            type(self.sha256) is not str or not re.fullmatch("[0-9a-f]{64}", self.sha256)
        ):
            raise ValueError("expected lowercase SHA-256")
        for key, maximum in (
            ("timeout_ms", wire.MAX_TIME),
            ("window_bytes", 64 << 20),
            ("work_bytes", 1 << 30),
            ("weight_bytes", 1 << 40),
        ):
            if not wire.bounded(getattr(self, key), maximum):
                raise ValueError(f"invalid {key}")

    def generate(
        self, prompt: str, *, max_tokens: int = 16, stop: str = "eos", output: str = "text"
    ) -> Qwen2Generation:
        """Pass literal UTF-8. Choose stop='length' for exact steps or output='bytes' for raw bytes."""
        if self.projection_workers != 1:
            raise ValueError("projection_workers is only supported by chat")
        deadline = io.after(self.timeout_ms)
        if type(prompt) is not str or not 1 <= len(prompt) <= 65536:
            raise ValueError("invalid prompt")
        try:
            data = prompt.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("invalid prompt") from None
        if len(data) > 65536:
            raise ValueError("invalid prompt")
        _generation_options(max_tokens, stop, output)
        line, code, signature = _once(self, data, max_tokens, stop, output, deadline)
        result = _result(
            line,
            code,
            signature,
            steps=max_tokens,
            stop=stop,
            output=output,
            window=self.window_bytes,
            work=self.work_bytes,
        )
        io._left(deadline)
        return result

    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 16,
        stop: str = "eos",
        output: str = "text",
    ) -> Qwen2Generation:
        """Generate one explicit ChatML turn. Prompt and system are literal; no tools or history.

        The verified model template decides whether omitting system supplies a default.
        EOS admits both im_end and endoftext. Use generate() to keep a literal prefix.
        """
        deadline = io.after(self.timeout_ms)
        user = _chat_bytes(prompt)
        guide = None if system is None else _chat_bytes(system, system=True)
        if guide is not None and len(guide) + len(user) > 65536:
            raise ValueError("invalid prompt")
        _generation_options(max_tokens, stop, output)
        prefix_size = None if guide is None else len(guide)
        data = user if guide is None else guide + user
        line, code, signature = _once(
            self, data, max_tokens, stop, output, deadline, chat=True, system_bytes=prefix_size
        )
        result = _result(
            line,
            code,
            signature,
            steps=max_tokens,
            stop=stop,
            output=output,
            window=self.window_bytes,
            work=self.work_bytes,
            chat=True,
        )
        io._left(deadline)
        return result
