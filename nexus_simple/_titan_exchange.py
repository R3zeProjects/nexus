"""N07c. Один запрос Python к локальному процессу, без скрытых повторов."""

from __future__ import annotations

import codecs
import json
import math
import threading
import time
from typing import Protocol

from . import _titan_policy as policy

MAX_LINE = 1 << 20
MAX_ID = (1 << 64) - 1
_TERMINALS = {"generate": "result", "reset": "reset", "status": "status", "audit_snapshots": "audit"}


class EncoderV1(Protocol):
    version: int

    def encode(self, request: dict) -> bytes: ...


class JSONEncoderV1:
    version = 1

    def encode(self, request: dict) -> bytes:
        return json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _version(codec):
    version = getattr(codec, "version", None)
    if type(version) is not int or version != 1 or not callable(getattr(codec, "encode", None)):
        raise ValueError("unsupported encoder")


def _encode(codec, request, number):
    _version(codec)
    if type(number) is not int or not 1 <= number <= MAX_ID:
        raise ValueError("request id exhausted")
    body = codec.encode({**request, "id": number})
    if type(body) is not bytes or not body or b"\n" in body or b"\r" in body:
        raise ValueError("invalid JSONL frame")
    if len(body) > MAX_LINE:
        raise ValueError("request exceeds the 1 MiB protocol limit")
    return body + b"\n"


def _timeout(seconds, *, audit=False):
    if type(seconds) not in (int, float) or not 0 < seconds <= 2147483 or not math.isfinite(seconds):
        raise ValueError("nonempty prompt and positive limits required")
    millis = seconds * 1000
    return max(1, int(millis) if audit else round(millis))


def _demand(hello, data, error):
    if "prefill_ring" in data and not (
        type(hello.get("flow_protocol")) is int and hello["flow_protocol"] == 2
    ):
        raise error("worker_has_no_flow_override", stage="request")
    if "reasoning_effort" in data and hello.get("qwen4_text_v1") is not True:
        raise error("reasoning_effort_requires_qwen4_chat", stage="generation")


class _Answer:
    """Состояние декодера никогда не переживает текущий запрос."""

    def __init__(self, number, terminal, callback, error):
        self.number = number
        self.terminal = terminal
        self.callback = callback
        self.error = error
        self.decoder = None

    def _emit(self, text):
        if text and self.callback is not None:
            self.callback(text)

    def _part(self, row):
        values = row.get("bytes")
        if (
            self.terminal != "result"
            or self.callback is None
            or type(values) is not list
            or any(type(v) is not int or not 0 <= v <= 255 for v in values)
        ):
            raise self.error("invalid_worker_output")
        if self.decoder is None:
            self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._emit(self.decoder.decode(bytes(values)))

    def _result(self, row):
        text = row.get("output")
        cached = row.get("path") == "answer_cache"
        if not isinstance(text, str) or (cached and self.decoder is not None):
            raise self.error("invalid_worker_output")
        if self.decoder is not None:
            self._emit(self.decoder.decode(b"", final=True))
        if cached:
            self._emit(text)

    def consume(self, row):
        if type(row) is not dict:
            raise self.error("invalid_worker_output")
        if type(row.get("id")) is not int or row["id"] != self.number:
            raise self.error("mismatched_worker_reply")
        event = row.get("event")
        if event == "delta":
            self._part(row)
            return False
        if event == "error":
            if not isinstance(row.get("reason"), str) or not row["reason"]:
                raise self.error("invalid_worker_output")
            # Это принятый отказ на синхронном канале, не исключение callback.
            return True
        if event != self.terminal:
            raise self.error("invalid_worker_output")
        if event == "result":
            self._result(row)
        return True


class ExchangeV1:
    """Потребитель _start/_read/cancel/_shutdown. Объект процесса принадлежит сеансу."""

    _encoder = JSONEncoderV1()
    _exchange_owner = None
    _error_type: type[Exception]

    @classmethod
    def with_encoder(cls, encoder: EncoderV1):
        _version(encoder)

        class BoundSession(cls):
            _encoder = encoder

        return BoundSession

    def _transmit(self, line, answer, timeout_ms):
        self._active.set()
        try:
            begin = time.monotonic()
            deadline = begin + timeout_ms / 1000 + 5
            out = self._process.stdin
            if out.write(line) != len(line):
                raise self._error_type("worker_write_failed")
            out.flush()
            while True:
                row = self._read(deadline)
                if answer.consume(row):
                    break
            elapsed = (time.monotonic() - begin) * 1000
        except BaseException as original:
            # Ни тип ошибки, ни поле stage не доказывают получение терминала:
            # обработчик пользователя тоже может поднять EngineError.
            try:
                try:
                    self.cancel()
                finally:
                    self._shutdown()
            except BaseException as cleanup:
                raise original from cleanup
            raise
        finally:
            self._active.clear()
        if row["event"] == "error":
            raise self._error_type(row["reason"], stage="generation")
        return {**row, "roundtrip_ms": elapsed}

    def _send(self, request, on_token=None):
        current = threading.get_ident()
        if self._exchange_owner == current:
            raise self._error_type("reentrant_request")
        with self._lock:
            self._exchange_owner = current
            try:
                number = self._counter + 1
                line = _encode(type(self)._encoder, request, number)
                answer = _Answer(number, _TERMINALS[request["op"]], on_token, self._error_type)
                self._start()
                _demand(self.ready, request, self._error_type)
                self._cancel.unlink(missing_ok=True)
                self._counter = number
                return self._transmit(line, answer, request.get("timeout_ms", 30000))
            finally:
                self._exchange_owner = None

    def generate(
        self,
        prompt,
        *,
        max_tokens=32,
        chat=False,
        system=None,
        reasoning_effort=None,
        cache=True,
        reuse=True,
        reset=False,
        continue_last=False,
        timeout=None,
        restore_only=False,
        on_token=None,
        namespace=None,
        prefill_ring=None,
    ):
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or type(max_tokens) is not int
            or not (1 <= max_tokens <= 2147483647)
        ):
            raise ValueError("nonempty prompt and positive limits required")
        ns = self.namespace if namespace is None else namespace
        if not isinstance(ns, str) or (system is not None and not isinstance(system, str)):
            raise ValueError("namespace and system must be text")
        if any(type(flag) is not bool for flag in (chat, cache, reuse, reset, continue_last, restore_only)):
            raise ValueError("boolean generation flag required")
        if on_token is not None and not callable(on_token):
            raise ValueError("on_token must be callable")
        data = {
            "op": "generate",
            "namespace": ns,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "cache": cache,
            "reuse": reuse,
            "reset": reset,
            "restore_only": restore_only,
            "timeout_ms": _timeout(self.config.request_timeout if timeout is None else timeout),
            "chat": chat,
            "stream": on_token is not None,
        }
        if continue_last:
            data["continue_last"] = True
        if prefill_ring is not None:
            policy.flow(prefill_ring, self.config.weight_only)
            if self.config.weight_only == "off":
                raise ValueError("per-request flow control requires strict CPU mode")
            data["prefill_ring"] = prefill_ring
        if system is not None:
            data["system"] = system
        if reasoning_effort is not None:
            if (
                not chat
                or type(reasoning_effort) is not str
                or reasoning_effort not in ("off", "low", "high", "xhigh")
            ):
                raise ValueError("reasoning_effort requires Qwen4 chat and high, off, low or xhigh")
            data["reasoning_effort"] = reasoning_effort
        return self._send(data, on_token)

    def audit_snapshots(self):
        if self.config.snapshot_codec != "delta":
            raise ValueError("requires snapshot_codec='delta'")
        return self._send(
            {"op": "audit_snapshots", "timeout_ms": _timeout(self.config.request_timeout, audit=True)}
        )

    def reset(self):
        return self._send({"op": "reset"})

    def status(self):
        return self._send({"op": "status"})
