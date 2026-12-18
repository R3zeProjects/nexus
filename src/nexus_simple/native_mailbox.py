"""N07b. Одна ограниченная очередь входных сообщений на процесс."""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Protocol


class MailboxV1(Protocol):
    version: int
    capacity: int
    queue: queue.Queue

    def drain(self, stream) -> None: ...
    def retire(self) -> None: ...
    def snapshot(self) -> dict[str, int]: ...


def check_capacity(n):
    if type(n) is not int or not 1 <= n <= 4096:
        raise ValueError("stream_queue must be an integer between 1 and 4096")


class _SignalQueue(queue.Queue):
    """Пробуждаем поставщика при чтении, не удерживая внутренний mutex Queue."""

    def __init__(self, capacity, condition):
        super().__init__(maxsize=capacity)
        self._changed = condition

    def get(self, block=True, timeout=None):
        value = super().get(block, timeout)
        with self._changed:
            self._changed.notify()
        return value


class Mailbox:
    """События до отзыва идут через FIFO. После отзыва вход дочитывается без публикации."""

    version = 1

    def __init__(self, capacity: int):
        check_capacity(capacity)
        self.capacity = capacity
        self._changed = threading.Condition(threading.Lock())
        self.queue = _SignalQueue(capacity, self._changed)
        self._retired = False
        self._stats = {"capacity": capacity, "observed_peak": 0, "full_encounters": 0, "blocked_ns": 0}

    def _publish(self, raw):
        with self._changed:
            began = None
            try:
                while not self._retired:
                    try:
                        self.queue.put_nowait(raw)
                    except queue.Full:
                        if began is None:
                            self._stats["full_encounters"] += 1
                            began = time.monotonic_ns()
                        # Пока держим монитор, get уже мог забрать строку, но не
                        # подтвердить это notify. Поэтому сигнал не потеряется.
                        self._changed.wait()
                    else:
                        # Читатель мог уже забрать строку; сам успех put доказывает хотя бы 1.
                        peak = max(1, self.queue.qsize(), self._stats["observed_peak"])
                        self._stats["observed_peak"] = peak
                        return
            finally:
                if began is not None:
                    self._stats["blocked_ns"] += time.monotonic_ns() - began

    def drain(self, stream):
        try:
            for raw in stream:
                self._publish(raw)
        finally:
            self._publish(None)

    def retire(self):
        with self._changed:
            self._retired = True
            self._changed.notify_all()

    def snapshot(self):
        with self._changed:
            return self._stats.copy()


def _v1(value):
    flag = getattr(value, "version", None)
    if type(flag) is not int or flag != 1:
        raise ValueError("unsupported mailbox version")


def _make(factory, capacity) -> MailboxV1:
    check_capacity(capacity)
    _v1(factory)
    box = factory(capacity)
    _v1(box)
    methods = ("snapshot", "retire", "drain")
    if (
        type(getattr(box, "capacity", None)) is not int
        or box.capacity != capacity
        or not all(callable(getattr(box, method, None)) for method in methods)
        or not callable(getattr(getattr(box, "queue", None), "get", None))
        or getattr(box.queue, "maxsize", None) != capacity
    ):
        raise ValueError("invalid mailbox contract")
    return box


def _exit_cause(directory):
    if directory is not None:
        try:
            with (Path(directory.name) / "native.log").open("rb") as source:
                end = source.seek(0, 2)
                source.seek(max(0, end - 16384))
                tail = source.read(16384).lower()
            indicators = (b"out of memory", b"bad_alloc", b"failed to allocate", b"cannot allocate")
            if any(marker in tail for marker in indicators):
                return "allocation_failed"
        except OSError:
            # При потере журнала сохранится первичное событие выхода процесса.
            pass
    return "worker_exited"


def _invalid_constant(_):
    raise ValueError("nonfinite JSON value")


def _parse(event, error):
    try:
        row = json.loads(event, parse_constant=_invalid_constant)
    except (ValueError, TypeError, RecursionError) as exc:
        raise error("invalid_worker_output") from exc
    if not isinstance(row, dict) or not isinstance(row.get("event"), str) or not row["event"]:
        raise error("invalid_worker_output")
    if row["event"] == "fatal":
        reason = row.get("reason")
        if not isinstance(reason, str) or not reason:
            reason = "startup_error"
        raise error(reason, stage="startup")
    return row


class IngressV1:
    """Миксин приёма для совместимого сеанса; владелец обеспечивает жизнь процесса."""

    _mailbox_factory = Mailbox
    _error_type: type[Exception]

    @classmethod
    def with_mailbox(cls, factory):
        _v1(factory)
        if not callable(factory):
            raise ValueError("invalid mailbox factory")  # noqa: TRY004 - versioned provider rejection contract

        class BoundSession(cls):
            _mailbox_factory = factory

        return BoundSession

    def _open_mailbox(self, capacity):
        box = _make(type(self)._mailbox_factory, capacity)
        if box is getattr(self, "_mailbox", None):
            raise ValueError("stale mailbox")
        self._mailbox, self._queue = box, box.queue

    @property
    def stream_stats(self):
        box = self._mailbox
        return None if box is None else box.snapshot()

    def _read(self, deadline):
        error = type(self)._error_type
        try:
            event = self._queue.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty as exc:
            raise error("worker_timeout") from exc
        if event is None:
            code = self._process.poll()
            raise error(_exit_cause(self._dir), exit_code=code)
        return _parse(event, error)
