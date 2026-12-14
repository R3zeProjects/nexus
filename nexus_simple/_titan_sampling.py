"""N07e. Один потребитель ProbeV1. Остановка потока и снимок под разными блокировками."""

from __future__ import annotations

import threading
from copy import deepcopy
from typing import Protocol

from ._titan_observation import Host, Totals, device_frame, seconds

_ERRORS = (AttributeError, OSError, TypeError, ValueError, ArithmeticError, RuntimeError)


class ProbeV1(Protocol):
    version: int

    def attach(self, pid: int): ...
    def clock(self) -> float: ...
    def host(self, process) -> Host: ...
    def device(self) -> dict | None: ...
    def process_device(self, pid: int) -> dict | None: ...


def _validate(probe):
    if (
        type(getattr(probe, "version", None)) is not int
        or probe.version != 1
        or not all(
            callable(getattr(probe, name, None))
            for name in ("attach", "clock", "host", "device", "process_device")
        )
    ):
        raise ValueError("invalid sampling probe")


def _idle(probe):
    records = []
    try:
        for _ in range(3):
            current = device_frame(probe.device())
            if records and any(current[key] != records[0][key] for key in ("name", "total_mib")):
                raise ValueError("device changed")
            records.append(current)
    except _ERRORS as exc:
        raise RuntimeError("single_nvidia_gpu_telemetry_required") from exc
    return records


class Sampler:
    """Для одного запуска; результат завершения можно запросить повторно."""

    @classmethod
    def with_probe(cls, provider: ProbeV1):
        _validate(provider)

        class Bound(cls):
            _provider = provider

        return Bound

    def __init__(self, measure_gpu):
        if type(measure_gpu) is not bool:
            raise ValueError("measure_gpu must be boolean")
        self._probe = type(self)._provider
        _validate(self._probe)
        self.with_gpu = measure_gpu
        self._idle = _idle(self._probe) if measure_gpu else []
        self._total = Totals()
        self.process = self.thread = self.start_time = None
        self.stop_event = threading.Event()
        self._control, self._serial = threading.Lock(), threading.Lock()
        self._attempted, self._result = False, None

    @property
    def idle(self):
        return [dict(row) for row in self._idle]

    @property
    def data(self):
        with self._serial:
            return dict(self._total.data)

    @property
    def maxima(self):
        with self._serial:
            return dict(self._total.maxima)

    @property
    def minima(self):
        with self._serial:
            return dict(self._total.minima)

    @property
    def timings(self):
        with self._serial:
            prev = self._total.last
            return {"t": prev[0], "cpu": prev[1]} if prev else {}

    def _read(self, gpu):
        host_ok = False
        try:
            frame = self._probe.host(self.process)
            self._total.host(frame, self._probe.clock())
            host_ok = True
        except _ERRORS:
            self._total.data["host_errors"] += 1
        if not (gpu and self.with_gpu):
            return
        try:
            self._total.device(self._probe.device(), self._idle[0])
            if host_ok:
                self._total.process(self._probe.process_device(self.process.pid))
        except _ERRORS:
            self._total.data["gpu_errors"] += 1

    def sample(self, with_gpu=False):
        if type(with_gpu) is not bool:
            raise ValueError("with_gpu must be boolean")
        with self._serial:
            if self.process is None or self.stop_event.is_set():
                raise RuntimeError("meter_not_active")
            self._read(with_gpu)

    def _watch(self):
        next_device = 0
        while not self.stop_event.is_set():
            with self._serial:
                if self.stop_event.is_set():
                    break
                try:
                    now = seconds(self._probe.clock())
                except _ERRORS:
                    self._total.data["host_errors"] += 1
                    return
                due = self.with_gpu and now >= next_device
                if due:
                    next_device = now + 0.5
                self._read(due)
            self.stop_event.wait(0.10)

    def start(self, pid):
        if type(pid) is not int or pid <= 0:
            raise ValueError("positive process id required")
        with self._control, self._serial:
            if self._attempted or self.stop_event.is_set():
                raise RuntimeError("meter_already_used")
            self._attempted = True
            process = self._probe.attach(pid)
            if process is None:
                self._total.data["host_errors"] += 1
                return
            if type(getattr(process, "pid", None)) is not int or process.pid != pid:
                raise ValueError("wrong process identity")
            self.start_time = seconds(self._probe.clock())
            self.process = process
            thread = threading.Thread(target=self._watch, name="nexus-meter", daemon=True)
            thread.start()
            self.thread = thread

    def _last(self):
        if self.process is not None:
            try:
                if self.process.is_running():
                    self._read(self.with_gpu)
            except _ERRORS:
                self._total.data["host_errors"] += 1
        if self.start_time is None:
            return 0
        try:
            return seconds(seconds(self._probe.clock()) - self.start_time)
        except _ERRORS:
            self._total.data["host_errors"] += 1
            return 0

    def finish(self):
        with self._control:
            if self._result is None:
                self.stop_event.set()
                if self.thread is not None:
                    self.thread.join()
                with self._serial:
                    self._result = self._total.report(self._idle, self._last())
            return deepcopy(self._result)
