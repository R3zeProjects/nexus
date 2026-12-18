"""Linux-only process adapter for the explicit standalone client; no discovery."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import select
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns
from typing import Protocol

from ._standalone_answers import AnswerOptions
from ._standalone_checkpoints import CheckpointOptions
from ._standalone_wire import MAX_LINE, TitanProcessError, TitanProtocolError

PathArg = str | os.PathLike[str]


@dataclass(frozen=True, slots=True)
class Launch:
    worker: PathArg
    model: PathArg
    profile: str
    sha256: str | None
    session_bytes: int | None = None  # explicitly requested prefix only
    checkpoints: CheckpointOptions | None = None
    answers: AnswerOptions | None = None
    chat_enabled: bool = False


class EndpointV1(Protocol):
    version: int
    worker_sha256: str

    @property
    def pid(self) -> int | None: ...
    def identify(self) -> None: ...
    def send(self, data: bytes, deadline: int) -> None: ...
    def receive(self, deadline: int) -> bytes: ...
    def boundary(self) -> None: ...
    def signal(self) -> None: ...
    def clear(self) -> None: ...
    def shutdown(self, graceful: bool) -> None: ...


def after(milliseconds: int) -> int:
    return monotonic_ns() + milliseconds * 1_000_000


def _left(deadline: int) -> int:
    remaining = deadline - monotonic_ns()
    if remaining <= 0:
        raise TitanProcessError("transport_timeout")
    return (remaining + 999999) // 1_000_000


def _wait(fd: int, mask: int, deadline: int) -> None:
    wait = select.poll()
    wait.register(fd, mask)
    while not wait.poll(_left(deadline)):
        _left(deadline)
    _left(deadline)


class Pipes:
    """One owner; file descriptors belong to the Popen instance, not this adapter."""

    def __init__(self, source: int, target: int):
        self._source = source
        self._target = target
        self._pending = bytearray()
        os.set_blocking(source, False)
        os.set_blocking(target, False)

    def send(self, data: bytes, deadline: int) -> None:
        view = memoryview(data)
        try:
            while view:
                _wait(self._target, select.POLLOUT, deadline)
                try:
                    n = os.write(self._target, view)
                except BlockingIOError:
                    continue
                if n <= 0:
                    raise TitanProcessError("worker_write")
                view = view[n:]
        except OSError:
            raise TitanProcessError("worker_write") from None

    def receive(self, deadline: int, *, limit: int = MAX_LINE) -> bytes:
        pending = self._pending
        start = 0
        try:
            while True:
                _left(deadline)
                end = pending.find(b"\n", start)
                if end >= 0:
                    frame = bytes(pending[: end + 1])
                    del pending[: end + 1]
                    return frame
                if len(pending) > limit:
                    raise TitanProtocolError("frame_too_large")
                _wait(self._source, select.POLLIN, deadline)
                try:
                    data = os.read(self._source, min(65536, limit + 1 - len(pending)))
                except BlockingIOError:
                    continue
                if not data:
                    raise TitanProcessError("worker_eof")
                start = len(pending)
                pending.extend(data)
        except OSError:
            raise TitanProcessError("worker_read") from None

    def expect_eof(self, deadline: int) -> None:
        """A one-shot worker must close stdout after its single frame."""
        if self._pending:
            raise TitanProtocolError("unsolicited_output")
        while True:
            _wait(self._source, select.POLLIN, deadline)
            try:
                if os.read(self._source, 1):
                    raise TitanProtocolError("unsolicited_output")
                return
            except BlockingIOError:
                continue
            except OSError:
                raise TitanProcessError("worker_read") from None

    def boundary(self) -> None:
        if self._pending:
            raise TitanProtocolError("unsolicited_output")
        try:
            if os.read(self._source, 1):
                raise TitanProtocolError("unsolicited_output")
            raise TitanProcessError("worker_eof")
        except BlockingIOError:
            return
        except OSError:
            raise TitanProcessError("worker_read") from None


def _identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _regular(path: PathArg, code: str) -> Path:
    try:
        item = Path(path)
        if not item.is_absolute() or "\0" in str(item):
            raise ValueError("absolute paths required")
        item = item.resolve(strict=True)
        if not stat.S_ISREG(item.stat().st_mode):
            raise TitanProcessError(code)
        return item
    except (OSError, RuntimeError):
        raise TitanProcessError(code) from None
    except TypeError:
        raise ValueError("absolute paths required") from None


def _hash(stream, pin: str | None, deadline: int) -> str:
    block = stream.read(1 << 20)
    if block[:6] != b"\x7fELF\x02\x01" or block[18:20] != b"\x3e\x00":
        raise TitanProcessError("worker_format")
    digest = hashlib.sha256()
    while block:
        _left(deadline)
        digest.update(block)
        block = stream.read(1 << 20)
    signature = digest.hexdigest()
    if pin is not None and pin != signature:
        raise TitanProcessError("worker_hash_mismatch")
    return signature


def reap(child: subprocess.Popen, graceful: bool) -> None:
    """Do not confuse sending a signal with having collected a child."""
    try:
        if graceful:
            try:
                child.wait(timeout=0.75)
                return
            except subprocess.TimeoutExpired:
                pass
        if child.poll() is None:
            child.terminate()
        try:
            child.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        raise TitanProcessError("worker_not_reaped") from None
    finally:
        if child.stdin is not None:
            child.stdin.close()
        if child.stdout is not None:
            child.stdout.close()


class Endpoint:
    version = 1

    def __init__(
        self, child: subprocess.Popen, directory: tempfile.TemporaryDirectory, identity: tuple, signature: str
    ):
        self._child = child
        self._dir = directory
        self._identity = identity
        self.worker_sha256 = signature
        self.marker = Path(directory.name) / "cancel"
        self._closed = False
        self._pipes = Pipes(child.stdout.fileno(), child.stdin.fileno())

    @property
    def pid(self) -> int | None:
        if self._closed or self._child.poll() is not None:
            return None
        return self._child.pid

    def identify(self) -> None:
        try:
            actual = _identity(os.stat(f"/proc/{self._child.pid}/exe"))
        except OSError:
            raise TitanProcessError("worker_unavailable") from None
        if actual != self._identity or self.pid is None:
            raise TitanProcessError("worker_identity")

    def send(self, data: bytes, deadline: int) -> None:
        self._pipes.send(data, deadline)

    def receive(self, deadline: int) -> bytes:
        return self._pipes.receive(deadline)

    def boundary(self) -> None:
        self._pipes.boundary()

    def signal(self) -> None:
        try:
            try:
                fd = os.open(self.marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
            except FileExistsError:
                if not stat.S_ISREG(self.marker.lstat().st_mode):
                    raise TitanProcessError("cancel_channel_error") from None
            else:
                os.close(fd)
        except OSError:
            raise TitanProcessError("cancel_channel_error") from None

    def clear(self) -> None:
        try:
            self.marker.unlink(missing_ok=True)
        except OSError:
            raise TitanProcessError("cancel_channel_error") from None

    def shutdown(self, graceful: bool) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if graceful and self._child.poll() is None:
                try:
                    self.send(b'{"op":"quit"}\n', after(500))
                except TitanProcessError:
                    graceful = False
            reap(self._child, graceful)
        finally:
            try:
                self._dir.cleanup()
            except OSError:
                raise TitanProcessError("cleanup_failed") from None


def start(spec: Launch, deadline: int) -> Endpoint:
    """Pin the caller's exact executable via its open descriptor. No shell or PATH search."""
    if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise TitanProcessError("unsupported_platform")
    if type(spec.profile) is not str or spec.profile not in ("direct", "staged"):
        raise ValueError("invalid profile")
    if type(spec.chat_enabled) is not bool:
        raise ValueError("invalid chat mode")
    if spec.session_bytes is not None and (
        type(spec.session_bytes) is not int or not 1 <= spec.session_bytes <= 1 << 30
    ):
        raise ValueError("invalid session budget")
    if spec.checkpoints is not None and (
        type(spec.checkpoints) is not CheckpointOptions or spec.session_bytes is None
    ):
        raise ValueError("invalid checkpoint settings")
    if spec.answers is not None and (type(spec.answers) is not AnswerOptions or spec.session_bytes is None):
        raise ValueError("invalid answer settings")
    if spec.sha256 is not None and (
        type(spec.sha256) is not str or not re.fullmatch("[0-9a-f]{64}", spec.sha256)
    ):
        raise ValueError("expected lowercase SHA-256")
    _left(deadline)
    worker = _regular(spec.worker, "worker_unavailable")
    model = _regular(spec.model, "model_unavailable")
    if not os.access(worker, os.X_OK):
        raise TitanProcessError("worker_unavailable")
    directory = None
    child = None
    try:
        with worker.open("rb") as image:
            fd = image.fileno()
            identity = _identity(os.fstat(fd))
            signature = _hash(image, spec.sha256, deadline)
            if _identity(os.fstat(fd)) != identity:
                raise TitanProcessError("worker_changed")
            directory = tempfile.TemporaryDirectory(prefix="nexus-titan-")
            marker = Path(directory.name) / "cancel"
            extra = [] if spec.session_bytes is None else ["--session-bytes", str(spec.session_bytes)]
            service = "--serve-v3" if extra else "--serve-v2"
            if spec.checkpoints is not None:
                service = "--serve-v5" if spec.checkpoints.codec == "delta" else "--serve-v4"
                extra.extend(spec.checkpoints.arguments())
            if spec.answers is not None:
                service = "--serve-v6"
                extra.extend(spec.answers.arguments())
            if spec.chat_enabled:
                service = "--serve-v7"
            if spec.checkpoints is not None and (spec.chat_enabled or spec.answers is not None):
                extra.extend(["--snapshot-codec", spec.checkpoints.codec])
            _left(deadline)
            child = subprocess.Popen(
                [
                    str(worker),
                    service,
                    str(model),
                    "--profile",
                    spec.profile,
                    "--cancel-file",
                    str(marker),
                    *extra,
                ],
                executable=f"/proc/self/fd/{fd}",
                pass_fds=(fd,),
                cwd=directory.name,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                env={"PATH": "", "LC_ALL": "C"},
            )
            return Endpoint(child, directory, identity, signature)
    except BaseException as exc:
        try:
            if child is not None:
                reap(child, False)
        finally:
            if directory is not None:
                directory.cleanup()
        if isinstance(exc, (OSError, subprocess.SubprocessError)):
            raise TitanProcessError("worker_launch") from None
        raise
