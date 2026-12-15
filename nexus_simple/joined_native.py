"""Explicit one-turn S26 route for a joined Titan kit, never a default loader."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import stat
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic_ns

from ._standalone_io import PathArg
from .joined_engine import JoinedEngine
from .standalone import TitanError

__all__ = ["JoinedNative", "JoinedNativeError", "JoinedNativeResult"]

_S26_ENGINE = "6a25f2a6809f20261a377686a2b72dad4fc3807b"
_S26_PARALLEL_ENGINE = "8175e0536a0b1937db8d7352c8e7cae49e9f0ceb"
_S26_SOURCE = Path(__file__).with_name("_joined_s26") / "_engine_source.txt"
_SHA256 = re.compile("[0-9a-f]{64}")
_PROTOCOL = "titan-qwen2-chat/1"
_MAX_TIME = 86_400_000


class JoinedNativeError(TitanError):
    """The explicitly selected native route was refused or failed."""


def _bounded(value: int, maximum: int, name: str) -> None:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be 1..{maximum}")


def _client(engine_commit: str):
    if engine_commit not in (_S26_ENGINE, _S26_PARALLEL_ENGINE):
        raise JoinedNativeError("native_s26_engine_unsupported")
    try:
        source = _S26_SOURCE.read_text(encoding="ascii")
    except (OSError, UnicodeError):
        raise JoinedNativeError("native_s26_wheel_unstamped") from None
    if source != engine_commit + "\n":
        raise JoinedNativeError("native_s26_source_mismatch")
    try:
        from ._joined_s26._standalone_wire import TitanError as S26Error
        from ._joined_s26.qwen2_cpu import Qwen2CPU
    except ImportError:
        raise JoinedNativeError("native_s26_client_unavailable") from None
    return Qwen2CPU, S26Error


def _identity(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _time_left(deadline: int) -> int:
    left = (deadline - monotonic_ns()) // 1_000_000
    if left <= 0:
        raise JoinedNativeError("transport_timeout")
    return left


@contextmanager
def _verified_model(source: PathArg, expected: str, deadline: int):
    # The approved worker reopens a local file by path. Keep a descriptor from
    # hashing through return and reject detected changes, but require a trusted
    # path not being concurrently rewritten by another owner.
    try:
        path = Path(source).expanduser().resolve(strict=True)
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except (OSError, RuntimeError, TypeError, ValueError):
        raise JoinedNativeError("native_model_unavailable") from None
    with os.fdopen(fd, "rb") as stream:
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise JoinedNativeError("native_model_unavailable")
            identity = _identity(info)
            digest = hashlib.sha256()
            _time_left(deadline)
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
                _time_left(deadline)
            _same_model(path, fd, identity)
        except OSError:
            raise JoinedNativeError("native_model_unavailable") from None
        if digest.hexdigest() != expected:
            raise JoinedNativeError("native_model_hash_mismatch")
        yield path
        _same_model(path, fd, identity)


def _same_model(path: Path, fd: int, identity: tuple) -> None:
    try:
        if _identity(os.fstat(fd)) == _identity(path.stat()) == identity:
            return
    except OSError:
        pass
    raise JoinedNativeError("native_model_changed")


@dataclass(frozen=True, slots=True)
class JoinedNativeResult:
    output: str = field(repr=False)
    token_ids: tuple[int, ...] = field(repr=False)
    finish_reason: str
    input_tokens: int
    window_bytes: int
    protocol: str
    titan_commit: str
    engine_commit: str
    worker: str
    worker_sha256: str
    model_sha256: str


@dataclass(frozen=True, slots=True, kw_only=True)
class JoinedNative:
    """One explicit, pinned Linux CPU turn, independent of NexusSession/NexusMemory.

    Keep the local model in a trusted, stable directory. It is checked against
    the caller's SHA-256 and checked for changes, not downloaded or modified.
    The timeout covers model verification and the one-shot engine exchange.
    Two projection workers require the accepted 0.8.57 kit and two eligible CPUs.
    """

    lock: PathArg
    lock_sha256: str
    model: PathArg = field(repr=False)
    model_sha256: str
    timeout_ms: int = 120000
    window_bytes: int = 1 << 20
    work_bytes: int = 128 << 20
    projection_workers: int = 1
    _engine: JoinedEngine = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.model_sha256) is not str or not _SHA256.fullmatch(self.model_sha256):
            raise JoinedNativeError("native_model_pin_invalid")
        _bounded(self.timeout_ms, _MAX_TIME, "timeout_ms")
        _bounded(self.window_bytes, 64 << 20, "window_bytes")
        _bounded(self.work_bytes, 1 << 30, "work_bytes")
        if type(self.projection_workers) is not int or self.projection_workers not in (1, 2):
            raise ValueError("projection_workers must be 1 or 2")
        object.__setattr__(self, "_engine", JoinedEngine(lock=self.lock, lock_sha256=self.lock_sha256))

    def generate(
        self, prompt: str, *, system: str | None = None, max_tokens: int = 256
    ) -> JoinedNativeResult:
        """Generate one S26 ChatML turn with approved greedy/EOS and strict text."""
        _bounded(max_tokens, 256, "max_tokens")
        if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
            raise JoinedNativeError("unsupported_platform")
        deadline = monotonic_ns() + self.timeout_ms * 1_000_000
        engine_commit = self._engine.engine_commit
        client, engine_error = _client(engine_commit)
        parallel = {}
        if self.projection_workers == 2:
            if engine_commit != _S26_PARALLEL_ENGINE:
                raise JoinedNativeError("native_s26_projection_unsupported")
            parallel["projection_workers"] = 2
        with _verified_model(self.model, self.model_sha256, deadline) as model:
            try:
                reply = client(
                    worker=self._engine.worker,
                    model=model,
                    sha256=self._engine.worker_sha256,
                    window_bytes=self.window_bytes,
                    work_bytes=self.work_bytes,
                    timeout_ms=_time_left(deadline),
                    **parallel,
                ).chat(prompt, system=system, max_tokens=max_tokens)
            except engine_error as error:
                raise JoinedNativeError(error.code) from None
        _time_left(deadline)
        return JoinedNativeResult(
            reply.output,
            reply.token_ids,
            reply.finish_reason,
            reply.prefill,
            reply.window_bytes,
            _PROTOCOL,
            self._engine.titan_commit,
            self._engine.engine_commit,
            str(self._engine.worker),
            reply.worker_sha256,
            self.model_sha256,
        )
