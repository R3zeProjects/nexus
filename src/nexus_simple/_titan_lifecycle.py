"""N07d. Владение процессом, каталогом и служебными потоками одной сессии."""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .native_engine import NativeConfig


class DriverV1(Protocol):
    version: int

    def workspace(self): ...
    def meter(self, gpu: bool): ...
    def launch(self, argv: list[str], logfile: Path): ...
    def reader(self, box, stream): ...
    def detail(self, process, model: Path): ...


class SystemDriver:
    version = 1

    def workspace(self):
        return tempfile.TemporaryDirectory(prefix="nexus-engine-")

    def meter(self, gpu):
        from .native_metrics import Meter

        return Meter(gpu)

    def launch(self, argv, logfile):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        with logfile.open("wb") as disk:
            return subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=disk,
                shell=False,
                creationflags=flags,
            )

    def reader(self, box, stream):
        worker = threading.Thread(target=box.drain, args=(stream,), name="nexus-worker-reader", daemon=True)
        worker.start()
        return worker

    def detail(self, process, model):
        from .native_metrics import detail

        return detail(process, model)


def _require(driver):
    version = getattr(driver, "version", None)
    if (
        type(version) is not int
        or version != 1
        or not all(
            callable(getattr(driver, method, None))
            for method in ("workspace", "meter", "launch", "reader", "detail")
        )
    ):
        raise ValueError("invalid lifecycle driver")


class _Activity:
    """Маркер нельзя опубликовать между окончанием заявки и следующей активацией."""

    def __init__(self):
        self._lock = threading.Lock()
        self._live = False

    def set(self):
        with self._lock:
            self._live = True

    def clear(self):
        with self._lock:
            self._live = False

    def is_set(self):
        with self._lock:
            return self._live

    def signal(self, session):
        with self._lock:
            marker = session._cancel
            if not self._live or marker is None:
                return False
            try:
                marker.touch()
            except FileNotFoundError:
                return False
            return True


def _profile(c, error):
    if not (c.telemetry and c.gpu_mib and c.variant != "manual" and c.device is None):
        return c
    planned = c.diagnose().get("gpu_mib")
    if type(planned) is not int or planned < 0:
        raise error("gpu_admission", stage="startup")
    # Явный нулевой план — CPU, не NVIDIA только ради измерителя.
    try:
        return replace(c, gpu_mib=min(c.gpu_mib, planned))
    except ValueError as exc:
        raise error("gpu_admission", stage="startup") from exc


def _budget(c, meter, error):
    if not c.gpu_mib or meter is None:
        return c
    samples = getattr(meter, "idle", None)
    if not isinstance(samples, (list, tuple)) or not samples:
        raise error("gpu_admission", stage="startup")
    values = [row.get("free_mib") if isinstance(row, dict) else None for row in samples]
    if any(type(n) is not int or n < 0 for n in values):
        raise error("gpu_admission", stage="startup")
    limit = min(c.gpu_mib, min(values) - c.gpu_reserve_mib - c.scratch_mib)
    if limit <= c.moe_cache_mib:
        raise error("gpu_admission", stage="startup")
    return replace(c, gpu_mib=limit)


def _stop_child(process, graceful):
    """Только принадлежащий нам Popen. При повторной уборке не дублировать quit."""
    if process.poll() is not None:
        return
    if graceful:
        try:
            line = b'{"op":"quit"}\n'
            if process.stdin.write(line) != len(line):
                raise BrokenPipeError("short quit")
            process.stdin.flush()
            process.wait(timeout=2)
            return
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        try:
            process.kill()
        except ProcessLookupError:
            if process.poll() is None:
                raise
        process.wait(timeout=10)


class LifecycleV1:
    """Жизненный цикл сериализован с ExchangeV1; cancel доступен при занятой сессии."""

    _driver = SystemDriver()
    _config_type: type[NativeConfig]
    _error_type: type[Exception]

    @classmethod
    def with_driver(cls, provider: DriverV1):
        _require(provider)

        class BoundSession(cls):
            _driver = provider

        return BoundSession

    @classmethod
    def auto(cls, executable, model, *, namespace="default", **kwargs):
        config = cls._config_type.for_model(executable, model, **kwargs)
        return cls(config, namespace=namespace)

    def __init__(self, config: NativeConfig, *, namespace="default"):
        _require(type(self)._driver)
        self.config, self.namespace = config, namespace
        self.ready = self.telemetry = None
        self._lock = threading.Lock()
        self._active = _Activity()
        self._dir = self._meter = self._cancel = None
        self._process = self._reader = self._mailbox = self._queue = None
        self._counter = self._attempts = self.restarts = 0
        self._pending = self._closed = self._quit_sent = False
        self._retired = True

    @property
    def pid(self):
        process = self._process
        return process.pid if process is not None and process.poll() is None else None

    def _outside_request(self):
        if self._exchange_owner == threading.get_ident():
            raise self._error_type("reentrant_request")

    def cancel(self):
        return self._active.signal(self)

    def _acquire(self):
        driver = type(self)._driver
        self._open_mailbox(self.config.stream_queue)
        self._retired = False
        self._dir = driver.workspace()
        root = Path(self._dir.name)
        self._cancel = root / "cancel"
        selected = _profile(self.config, self._error_type)
        if selected.telemetry:
            self._meter = driver.meter(bool(selected.gpu_mib))
            if self._meter is None:
                raise self._error_type("telemetry_unavailable", stage="startup")
        selected = _budget(selected, self._meter, self._error_type)
        start = time.monotonic()
        self._process = driver.launch(selected.command(self._cancel), root / "native.log")
        self._reader = driver.reader(self._mailbox, self._process.stdout)
        if self._meter is not None:
            self._meter.start(self._process.pid)
        hello = self._read(start + selected.startup_timeout)
        if not (
            hello.get("event") == "ready" and type(hello.get("version")) is int and hello["version"] == 1
        ):
            raise self._error_type("protocol_mismatch", stage="startup")
        self.ready = {**hello, "process_startup_ms": (time.monotonic() - start) * 1000}

    def _start(self):
        if self._closed:
            raise self._error_type("session_closed")
        if self._pending:
            raise self._error_type("worker_cleanup_pending", stage="startup")
        if self._process is not None:
            if self._process.poll() is None:
                return self.ready
            self._shutdown()
        self._attempts += 1
        self.restarts = self._attempts - 1
        self.ready = self.telemetry = None
        self._quit_sent = False
        try:
            self._acquire()
        except BaseException as original:
            try:
                self._shutdown()
            except BaseException as cleanup:
                raise original from cleanup
            raise
        return self.ready

    def start(self):
        self._outside_request()
        with self._lock:
            return self._start()

    def detail(self):
        self._outside_request()
        with self._lock:
            if self._meter is None or self.pid is None or self._pending or self._meter.process is None:
                return None
            return type(self)._driver.detail(self._meter.process, Path(self.config.model))

    def _shutdown(self):
        """Ошибка одного ресурса не пропускает остальные независимые шаги очистки."""
        faults = []

        def attempt(action):
            try:
                action()
                return True
            except BaseException as exc:  # noqa: BLE001 - retain as cause until every resource has been tried
                faults.append(exc)
                return False

        self._pending = True
        self.ready = None
        if not self._retired and attempt(self._mailbox.retire):
            self._retired = True
        if self._meter is not None and attempt(self._finish_meter):
            self._meter = None
        child = self._process
        stopped = child is None
        if child is not None:
            first = not self._quit_sent
            self._quit_sent = True
            attempt(lambda: _stop_child(child, first))
            try:
                stopped = child.poll() is not None
            except BaseException as exc:  # noqa: BLE001 - preserve ownership and report this failure below
                faults.append(exc)
        # Не закрываем чужие дескрипторы из-под живого читателя. Сохраняем
        # собственность для явной повторной очистки, если завершение не доказано.
        if stopped and self._reader is not None and attempt(self._join_reader):
            self._reader = None
        if stopped and self._reader is None:
            if child is not None:
                one = attempt(lambda: _close_pipe(child.stdin))
                two = attempt(lambda: _close_pipe(child.stdout))
                if one and two:
                    self._process = None
            self._cancel = None
            if self._dir is not None and attempt(lambda: _cleanup_dir_retry(self._dir)):
                self._dir = None
        if faults or not stopped:
            reason = self._error_type("worker_cleanup_failed", stage="shutdown")
            if faults:
                raise reason from faults[0]
            raise reason
        self._pending = False

    def _finish_meter(self):
        self.telemetry = self._meter.finish()

    def _join_reader(self):
        self._reader.join(timeout=3)
        if self._reader.is_alive():
            raise TimeoutError("reader still running")

    def suspend(self):
        self._outside_request()
        with self._lock:
            self._shutdown()
            return self.telemetry

    def recover(self, *, lower_pressure=False):
        self._outside_request()
        self.cancel()
        with self._lock:
            if self._closed:
                raise self._error_type("session_closed")
            self._shutdown()
            if lower_pressure:
                self.config = self.config.lower_pressure()
            return self._start()

    def close(self):
        self._outside_request()
        try:
            self.cancel()
        finally:
            with self._lock:
                self._closed = True
                self._shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.close()
        except BaseException as cleanup:
            original = _[1] if len(_) > 1 else None
            if original is not None:
                raise original from cleanup
            raise


def _close_pipe(pipe):
    if pipe is not None and not pipe.closed:
        pipe.close()


def _cleanup_dir_retry(temp_dir):
    for attempt_idx in range(6):
        try:
            temp_dir.cleanup()
            return
        except OSError:
            if attempt_idx == 5:
                raise
            time.sleep(0.05)
