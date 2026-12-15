"""Explicit Titan wheel + installed CPU worker pairing; never a default loader."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ._standalone_io import PathArg
from .standalone import TitanError, TitanSession

__all__ = ["JoinedEngine", "TitanJoinError"]

_LOCK_LIMIT = 4096
_LOCK_KEYS = {"schema", "titan_commit", "engine_commit", "worker_sha256"}
_COMMIT = re.compile("[0-9a-f]{40}")
_SHA256 = re.compile("[0-9a-f]{64}")
_SOURCE = "_joined_source.txt"
_WORKER = Path("worker/bin/nexus-titan")


class TitanJoinError(TitanError):
    """The requested kit cannot be matched to the installed Titan wheel."""


def _unique_pairs(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise TitanJoinError("join_lock_invalid")
        row[key] = value
    return row


def _read_lock(path: Path, sha256: str) -> dict:
    try:
        if not path.is_file():
            raise TitanJoinError("join_lock_unavailable")
        with path.open("rb") as stream:
            payload = stream.read(_LOCK_LIMIT + 1)
    except OSError:
        raise TitanJoinError("join_lock_unavailable") from None
    if len(payload) > _LOCK_LIMIT:
        raise TitanJoinError("join_lock_invalid")
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise TitanJoinError("join_lock_hash_mismatch")
    try:
        row = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_pairs)
    except (UnicodeError, ValueError, RecursionError):
        raise TitanJoinError("join_lock_invalid") from None
    if (
        type(row) is not dict
        or row.keys() != _LOCK_KEYS
        or type(row["schema"]) is not int
        or row["schema"] != 1
        or any(type(row[key]) is not str for key in _LOCK_KEYS - {"schema"})
        or not _COMMIT.fullmatch(row["titan_commit"])
        or not _COMMIT.fullmatch(row["engine_commit"])
        or not _SHA256.fullmatch(row["worker_sha256"])
    ):
        raise TitanJoinError("join_lock_invalid")
    return row


def _source_id() -> str:
    try:
        return resources.files(__package__).joinpath(_SOURCE).read_text(encoding="ascii")
    except (OSError, UnicodeError):
        raise TitanJoinError("join_wheel_unstamped") from None


@dataclass(frozen=True, slots=True, init=False)
class JoinedEngine:
    """A trusted lock for an explicit, individually installed Linux CPU worker.

    Get the lock SHA-256 from the kit builder or a trusted release record, not
    the directory being verified. The engine commit is builder provenance.
    The existing transport verifies the actual executable image on every open.
    Nothing launches until open() is called; selection does not persist.
    """

    titan_commit: str
    engine_commit: str
    worker: Path
    worker_sha256: str

    def __init__(self, *, lock: PathArg, lock_sha256: str):
        if type(lock_sha256) is not str or not _SHA256.fullmatch(lock_sha256):
            raise TitanJoinError("join_lock_pin_invalid")
        try:
            path = Path(lock).resolve(strict=True)
        except (OSError, RuntimeError, TypeError, ValueError):
            raise TitanJoinError("join_lock_unavailable") from None
        row = _read_lock(path, lock_sha256)
        if _source_id() != row["titan_commit"] + "\n":
            raise TitanJoinError("join_titan_source_mismatch")
        object.__setattr__(self, "titan_commit", row["titan_commit"])
        object.__setattr__(self, "engine_commit", row["engine_commit"])
        object.__setattr__(self, "worker", path.parent / _WORKER)
        object.__setattr__(self, "worker_sha256", row["worker_sha256"])

    def open(
        self,
        *,
        model: PathArg,
        profile: str = "direct",
        startup_timeout_ms: int = 120000,
        transport_timeout_ms: int = 30000,
    ) -> TitanSession:
        """Open strict v2 once. A failure never selects another worker."""
        return TitanSession(
            worker=self.worker,
            model=model,
            sha256=self.worker_sha256,
            profile=profile,
            startup_timeout_ms=startup_timeout_ms,
            transport_timeout_ms=transport_timeout_ms,
        )
