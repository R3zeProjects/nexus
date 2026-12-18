"""Bounded, durable fact store. Exact identity is independent of semantic retrieval.

All writes are explicit, revision-checked transactions. SQLite provides crash atomicity.
Limits are for logical payloads, not an upper bound on SQLite file size/RSS.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import threading
import unicodedata

from .._sqlite import close_sqlite_conn, configure_sqlite_conn


class CapacityError(RuntimeError):
    """Raised when FactStore capacity or payload budget limits are exceeded."""


class ConflictError(RuntimeError):
    """Raised on optimistic-concurrency revision mismatch."""


def normalize(s: str) -> str:
    """Normalize text with NFKC, casefolding, and collapsed whitespace."""
    if not isinstance(s, str):
        raise TypeError("expected str")
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def check(s: str, limit: int, name: str, empty: bool = False) -> str:
    """Validate string type, non-null bytes, non-emptiness, and UTF-8 byte length."""
    if not isinstance(s, str):
        raise TypeError(name)
    if (not empty and not s.strip()) or "\x00" in s or len(s.encode("utf-8")) > limit:
        raise ValueError(f"{name}: invalid or over {limit} UTF-8 bytes")
    return s


@dataclass(frozen=True, slots=True)
class Fact:
    namespace: str
    entity: str
    relation: str
    value: str
    revision: int
    source: str
    confidence: float


class FactStore:
    """Transactional SQLite-backed exact `(entity, relation) -> value` store."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        capacity: int = 4096,
        payload_budget: int = 16 * 1024 * 1024,
        audit_limit: int = 4096,
    ) -> None:
        if not (1 <= capacity <= 1_000_000 and 1 <= payload_budget <= 2**40 and 0 <= audit_limit <= 1_000_000):
            raise ValueError("limits")
        self.capacity = capacity
        self.payload_budget = payload_budget
        self.audit_limit = audit_limit
        self._lock = threading.RLock()
        self._closed = False
        self.db = sqlite3.connect(str(path), timeout=10, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON").close()
        configure_sqlite_conn(self.db, db_path=str(path), synchronous="FULL", cache_size=-65536)
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v INTEGER NOT NULL);
            INSERT OR IGNORE INTO meta VALUES('revision',0),('count',0),('bytes',0),('schema',1);
            CREATE TABLE IF NOT EXISTS facts(
              ns TEXT NOT NULL, ek TEXT NOT NULL, rk TEXT NOT NULL, entity TEXT NOT NULL,
              relation TEXT NOT NULL, value TEXT NOT NULL, revision INTEGER NOT NULL,
              source TEXT NOT NULL, confidence REAL NOT NULL, size INTEGER NOT NULL,
              PRIMARY KEY(ns,ek,rk));
            CREATE TABLE IF NOT EXISTS audit(
              revision INTEGER PRIMARY KEY, ns TEXT NOT NULL, ek TEXT NOT NULL,
              rk TEXT NOT NULL, action TEXT NOT NULL, previous INTEGER);
            CREATE INDEX IF NOT EXISTS facts_relation ON facts(ns,rk);
            """
        )
        try:
            if self._meta("schema") != 1:
                raise ValueError("unsupported schema")
            with self._tx():
                for k, v in [("capacity", capacity), ("payload_budget", payload_budget), ("audit_limit", audit_limit)]:
                    self.db.execute("INSERT OR IGNORE INTO meta VALUES(?,?)", (k, v))
                    if self._meta(k) != v:
                        raise ValueError("store limits must match on reopen: " + k)
                actual = self.db.execute("SELECT COUNT(*), COALESCE(SUM(size), 0) FROM facts").fetchone()
                if tuple(actual) != (self._meta("count"), self._meta("bytes")):
                    raise RuntimeError("store metadata mismatch")
                if actual[0] > capacity or actual[1] > payload_budget:
                    raise CapacityError("existing store exceeds configured limits")
        except BaseException:
            self.close()
            raise

    def _meta(self, k: str) -> int:
        return self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()[0]

    def _set(self, k: str, v: int) -> None:
        self.db.execute("UPDATE meta SET v=? WHERE k=?", (v, k))

    def _ensure(self) -> None:
        if self._closed:
            raise RuntimeError("closed store")

    @contextmanager
    def _tx(self):
        with self._lock:
            self._ensure()
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield
                self.db.execute("COMMIT")
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute("ROLLBACK")
                raise

    @staticmethod
    def _key(namespace: str, entity: str, relation: str) -> tuple[str, str, str]:
        return tuple(
            normalize(check(s, lim, n))
            for s, lim, n in ((namespace, 128, "namespace"), (entity, 1024, "entity"), (relation, 512, "relation"))
        )

    @staticmethod
    def _fact(row) -> Fact | None:
        if row is None:
            return None
        return Fact(
            row["ns"],
            row["entity"],
            row["relation"],
            row["value"],
            row["revision"],
            row["source"],
            row["confidence"],
        )

    def _row(self, key: tuple[str, str, str]):
        return self.db.execute("SELECT * FROM facts WHERE ns=? AND ek=? AND rk=?", key).fetchone()

    def _audit(self, rev: int, key: tuple[str, str, str], action: str, previous: int) -> None:
        if self.audit_limit:
            self.db.execute("INSERT INTO audit VALUES(?,?,?,?,?,?)", (rev, *key, action, previous))
        self.db.execute("DELETE FROM audit WHERE revision <= ?", (rev - self.audit_limit,))

    def _put(
        self,
        entity: str,
        relation: str,
        value: str,
        *,
        namespace: str = "default",
        source: str = "confirmed",
        confidence: float = 1.0,
        expected_revision: int | None = None,
    ) -> Fact:
        key = self._key(namespace, entity, relation)
        check(value, 65536, "value", True)
        check(source, 4096, "source")
        confidence = float(confidence)
        if not 0 <= confidence <= 1:
            raise ValueError("confidence")
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 0):
            raise ValueError("expected_revision")
        size = sum(len(s.encode("utf-8")) for s in (*key, entity, relation, value, source))
        old = self._row(key)
        prev = old["revision"] if old else 0
        if expected_revision is not None and expected_revision != prev:
            raise ConflictError(f"expected {expected_revision}, actual {prev}")
        count = self._meta("count") + (old is None)
        used = self._meta("bytes") + size - (old["size"] if old else 0)
        if count > self.capacity or used > self.payload_budget:
            raise CapacityError("fact capacity or payload budget exceeded; no changes committed")
        rev = self._meta("revision") + 1
        self.db.execute(
            "INSERT OR REPLACE INTO facts VALUES(?,?,?,?,?,?,?,?,?,?)",
            (*key, entity, relation, value, rev, source, confidence, size),
        )
        for k, v in [("revision", rev), ("count", count), ("bytes", used)]:
            self._set(k, v)
        self._audit(rev, key, "put", prev)
        return self._fact(self._row(key))

    def put(
        self,
        entity: str,
        relation: str,
        value: str,
        *,
        namespace: str = "default",
        source: str = "confirmed",
        confidence: float = 1.0,
        expected_revision: int | None = None,
    ) -> Fact:
        """Insert or update a fact inside an atomic transaction."""
        with self._tx():
            return self._put(
                entity,
                relation,
                value,
                namespace=namespace,
                source=source,
                confidence=confidence,
                expected_revision=expected_revision,
            )

    def put_many(
        self,
        rows,
        *,
        namespace: str = "default",
        source: str = "confirmed",
        confidence: float = 1.0,
        replace: bool = False,
    ) -> list[Fact]:
        """All-or-nothing batch. Default is create-only; replace=True authorizes overwrites."""
        with self._tx():
            out: list[Fact] = []
            for i, (e, r, v) in enumerate(rows):
                if i >= 100000:
                    raise CapacityError("batch size limit")
                out.append(
                    self._put(
                        e,
                        r,
                        v,
                        namespace=namespace,
                        source=source,
                        confidence=confidence,
                        expected_revision=None if replace else 0,
                    )
                )
            return out

    def get_many(self, keys, *, namespace: str = "default") -> list[Fact | None]:
        """Read a consistent snapshot; no partial results on failure."""
        with self._lock:
            self._ensure()
            self.db.execute("BEGIN")
            try:
                out: list[Fact | None] = []
                for i, (e, r) in enumerate(keys):
                    if i >= 100000:
                        raise CapacityError("batch size limit")
                    out.append(self._fact(self._row(self._key(namespace, e, r))))
                self.db.execute("COMMIT")
                return out
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute("ROLLBACK")
                raise

    def get(self, entity: str, relation: str, *, namespace: str = "default") -> Fact | None:
        key = self._key(namespace, entity, relation)
        with self._lock:
            self._ensure()
            return self._fact(self._row(key))

    def delete(
        self,
        entity: str,
        relation: str,
        *,
        namespace: str = "default",
        expected_revision: int | None = None,
    ) -> bool:
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 0):
            raise ValueError("expected_revision")
        key = self._key(namespace, entity, relation)
        with self._tx():
            old = self._row(key)
            prev = old["revision"] if old else 0
            if expected_revision is not None and expected_revision != prev:
                raise ConflictError("stale revision")
            if old is None:
                return False
            rev = self._meta("revision") + 1
            self.db.execute("DELETE FROM facts WHERE ns=? AND ek=? AND rk=?", key)
            self._set("revision", rev)
            self._set("count", self._meta("count") - 1)
            self._set("bytes", self._meta("bytes") - old["size"])
            self._audit(rev, key, "delete", prev)
            return True

    def list(self, *, namespace: str = "default", relation: str | None = None, limit: int = 4096) -> list[Fact]:
        if not 1 <= limit <= 1_000_000:
            raise ValueError("limit")
        ns = normalize(check(namespace, 128, "namespace"))
        with self._lock:
            self._ensure()
            if relation is None:
                rows = self.db.execute("SELECT * FROM facts WHERE ns=? ORDER BY ek, rk LIMIT ?", (ns, limit)).fetchall()
            else:
                rk = normalize(check(relation, 512, "relation"))
                rows = self.db.execute(
                    "SELECT * FROM facts WHERE ns=? AND rk=? ORDER BY ek LIMIT ?", (ns, rk, limit)
                ).fetchall()
            return [self._fact(r) for r in rows]

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._ensure()
            return {k: self._meta(k) for k in ("revision", "count", "bytes")}

    def audit(self, limit: int = 100) -> list[dict]:
        if not 1 <= limit <= 10000:
            raise ValueError("limit")
        with self._lock:
            self._ensure()
            return [dict(x) for x in self.db.execute("SELECT * FROM audit ORDER BY revision DESC LIMIT ?", (limit,))]

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                close_sqlite_conn(self.db)
                self._closed = True

    def __enter__(self) -> "FactStore":
        return self

    def __exit__(self, *_) -> None:
        self.close()
