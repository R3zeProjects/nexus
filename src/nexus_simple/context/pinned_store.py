"""Dedicated persistent Vector DB for permanent ('Important') context always injected into prompts.

Unlike sliding-window hot turns or on-demand cold archive records, entries stored in
``PinnedVectorMemory`` live in a separate SQLite vector database (``pinned_important.sqlite``)
and are **always** surfaced into the active prompt context (core highest-priority rules +
cosine-matched important memories for the current query).
"""
from __future__ import annotations

from array import array
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import re
import sqlite3
from threading import RLock
import time
from typing import Any

from .._sqlite import close_sqlite_conn, configure_sqlite_conn
from ..retrieval.embeddings import BaseEmbedder, EmbedderConfig, create_embedder

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None


@dataclass(frozen=True, slots=True)
class PinnedRecord:
    """Single permanent important memory record stored in the dedicated vector DB."""

    record_id: int
    category: str
    priority: float
    source: str
    text: str
    created_at: float
    updated_at: float


_RULE_PATTERNS = (
    re.compile(
        r"\b(запомни|важно|обязательно|всегда|никогда|не\s+забывай|главное\s+правило|строго|помни|"
        r"remember|important|always|never|must|critical|strictly|do\s+not\s+forget|hard\s+rule)\b",
        re.IGNORECASE | re.UNICODE,
    ),
    re.compile(r"^\s*(?:pin|важно|правило)\s*:", re.IGNORECASE | re.UNICODE),
)

_CONSTRAINT_PATTERNS = (
    re.compile(
        r"\b(ограничени[ея]|лимит|резерв|минимум|максимум|запрещено|нельзя|не\s+коммит|не\s+пуш|"
        r"только\s+ветки|защитн\w+\s+порог|constraint|reserve|safety\s+floor|forbidden|"
        r"never\s+push|do\s+not\s+commit|budget|quota)\b",
        re.IGNORECASE | re.UNICODE,
    ),
)

_IDENTITY_ARCH_PATTERNS = (
    re.compile(
        r"\b(меня\s+зовут|я\s+работаю|наш\s+проект|главная\s+цель|цель\s+проекта|архитектур\w+|"
        r"основная\s+модель|по\s+умолчанию|дефолт|стек\s+проекта|"
        r"my\s+name\s+is|our\s+project|project\s+goal|architecture|tech\s+stack|default\s+model)\b",
        re.IGNORECASE | re.UNICODE,
    ),
)


def classify_importance(text: str) -> tuple[bool, float, str]:
    """Heuristically detect permanent/critical context worthy of the dedicated Important Vector DB.

    Returns ``(is_important, priority, category)``.
    """
    cleaned = (text or "").strip()
    if len(cleaned) < 12 or len(cleaned) > 1200:
        return False, 0.0, ""

    explicit_pin = bool(_RULE_PATTERNS[1].search(cleaned))
    has_rule = any(p.search(cleaned) for p in _RULE_PATTERNS)
    has_constraint = any(p.search(cleaned) for p in _CONSTRAINT_PATTERNS)
    has_arch = any(p.search(cleaned) for p in _IDENTITY_ARCH_PATTERNS)

    # Pure questions are usually queries, not permanent facts, unless explicitly pinned.
    if cleaned.endswith("?") and not explicit_pin and not re.search(r"\b(запомни|remember)\b", cleaned, re.I):
        return False, 0.0, ""

    if explicit_pin:
        return True, 3.0, "rule"
    if has_rule and has_constraint:
        return True, 2.8, "constraint"
    if has_rule:
        return True, 2.4, "rule"
    if has_constraint:
        return True, 2.1, "constraint"
    if has_arch:
        return True, 1.8, "architecture"
    return False, 0.0, ""


_WORD_RE = re.compile(r"\w+", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def _pack_vec(vec: list[float]) -> bytes:
    arr = array("f", vec)
    return arr.tobytes()


def _unpack_vec(blob: bytes) -> list[float]:
    arr = array("f")
    arr.frombytes(blob)
    return list(arr)


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    if _np is not None:
        va = _np.asarray(a, dtype=_np.float32)
        vb = _np.asarray(b, dtype=_np.float32)
        denom = float(_np.linalg.norm(va) * _np.linalg.norm(vb))
        return float(_np.dot(va, vb) / denom) if denom > 1e-12 else 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.hypot(*a)
    nb = math.hypot(*b)
    return dot / (na * nb) if (na > 1e-12 and nb > 1e-12) else 0.0


class PinnedVectorMemory:
    """Dedicated SQLite Vector DB for permanent important context always injected into prompts."""

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        namespace: str = "default",
        embedder: BaseEmbedder | None = None,
        embed_dim: int = 256,
        max_records: int = 256,
    ) -> None:
        self.db_path = db_path
        self.namespace = namespace
        self.max_records = max(8, int(max_records))
        self._embedder = embedder or create_embedder(EmbedderConfig(provider="hash_offline", dim=embed_dim))
        self._lock = RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._records: list[PinnedRecord] = []
        self._vecs: list[list[float]] = []
        self._low_texts: list[str] = []
        self._hashes: dict[str, int] = {}
        self._rec_hashes: list[str] = []
        self._norm_mat = None
        self._mat_dirty: bool = True
        self._rev: int = 0
        self._search_cache: OrderedDict[tuple[int, str, int, float], list[tuple[float, PinnedRecord]]] = OrderedDict()
        try:
            configure_sqlite_conn(self._conn, db_path=db_path, synchronous="NORMAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS pinned_important ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "namespace TEXT NOT NULL, "
                "content_hash TEXT NOT NULL, "
                "category TEXT NOT NULL DEFAULT 'rule', "
                "priority REAL NOT NULL DEFAULT 2.0, "
                "source TEXT NOT NULL DEFAULT 'auto', "
                "text TEXT NOT NULL, "
                "vec BLOB NOT NULL, "
                "created_at REAL NOT NULL, "
                "updated_at REAL NOT NULL)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pinned_ns_hash ON pinned_important (namespace, content_hash)"
            )
            self._conn.commit()
            self._hydrate_unlocked()
        except BaseException:
            close_sqlite_conn(self._conn)
            raise

    @staticmethod
    def _hash_text(text: str) -> str:
        norm = _WS_RE.sub(" ", text.strip().casefold())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]

    def _hydrate_unlocked(self) -> None:
        self._records.clear()
        self._vecs.clear()
        self._low_texts.clear()
        self._hashes.clear()
        self._rec_hashes.clear()
        self._norm_mat = None
        self._mat_dirty = True
        self._rev += 1
        self._search_cache.clear()
        rows = self._conn.execute(
            "SELECT id, content_hash, category, priority, source, text, vec, created_at, updated_at "
            "FROM pinned_important WHERE namespace = ? ORDER BY priority DESC, updated_at DESC, id DESC",
            (self.namespace,),
        ).fetchall()
        for rid, h, cat, prio, src, txt, blob, c_at, u_at in rows:
            txt_s = str(txt)
            h_s = str(h)
            rec = PinnedRecord(int(rid), str(cat), float(prio), str(src), txt_s, float(c_at), float(u_at))
            self._records.append(rec)
            self._vecs.append(_unpack_vec(blob))
            self._low_texts.append(txt_s.casefold())
            self._rec_hashes.append(h_s)
            self._hashes[h_s] = len(self._records) - 1

    def _sort_and_reindex_unlocked(self) -> None:
        if len(self._records) > 1:
            order = sorted(
                range(len(self._records)),
                key=lambda i: (self._records[i].priority, self._records[i].updated_at, self._records[i].record_id),
                reverse=True,
            )
            self._records = [self._records[i] for i in order]
            self._vecs = [self._vecs[i] for i in order]
            self._low_texts = [self._low_texts[i] for i in order]
            self._rec_hashes = [self._rec_hashes[i] for i in order]
        self._hashes = {h_s: idx for idx, h_s in enumerate(self._rec_hashes)}
        self._mat_dirty = True
        self._rev += 1
        self._search_cache.clear()

    def _ensure_norm_mat_unlocked(self):
        if _np is None or not self._vecs:
            self._norm_mat = None
            self._mat_dirty = False
            return None
        if self._mat_dirty or self._norm_mat is None or int(self._norm_mat.shape[0]) != len(self._vecs):
            dim0 = len(self._vecs[0])
            if dim0 > 0 and all(len(v) == dim0 for v in self._vecs):
                mat = _np.asarray(self._vecs, dtype=_np.float32)
                norms = _np.linalg.norm(mat, axis=1, keepdims=True)
                self._norm_mat = _np.where(norms > 1e-12, mat / _np.maximum(norms, 1e-12), 0.0)
            else:
                self._norm_mat = None
            self._mat_dirty = False
        return self._norm_mat

    def _embed_one(self, text: str) -> list[float]:
        vecs = self._embedder.embed([text])
        return list(vecs[0]) if vecs else []

    def pin(
        self,
        text: str,
        *,
        category: str = "rule",
        priority: float = 3.0,
        source: str = "user",
        dedup_cosine: float = 0.94,
    ) -> PinnedRecord | None:
        """Persist an important fact/rule into the dedicated vector DB (deduplicating exact & near-exact copies)."""
        cleaned = _WS_RE.sub(" ", (text or "").strip())
        if not cleaned:
            return None
        cleaned = cleaned[:1000]
        prio = max(0.5, min(5.0, float(priority)))
        cat = (category or "rule").strip().lower()[:32] or "rule"
        src = (source or "user").strip().lower()[:32] or "user"
        h = self._hash_text(cleaned)
        vec = self._embed_one(cleaned)
        now = time.time()

        with self._lock:
            # 1) Exact content hash match -> refresh priority & timestamp
            existing_idx = self._hashes.get(h)
            if existing_idx is None and vec and dedup_cosine < 1.0 and self._records:
                # 2) Vectorized semantic duplicate match inside pinned vector DB
                mat = self._ensure_norm_mat_unlocked()
                if mat is not None and len(vec) == int(mat.shape[1]):
                    qv = _np.asarray(vec, dtype=_np.float32)
                    qn = float(_np.linalg.norm(qv))
                    if qn > 1e-12:
                        sims = mat @ (qv / qn)
                        best_i = int(_np.argmax(sims))
                        if float(sims[best_i]) >= dedup_cosine:
                            existing_idx = best_i
                else:
                    for idx, old_vec in enumerate(self._vecs):
                        if _cosine(vec, old_vec) >= dedup_cosine:
                            existing_idx = idx
                            break

            if existing_idx is not None:
                old = self._records[existing_idx]
                new_prio = max(old.priority, prio)
                new_text = cleaned if len(cleaned) >= len(old.text) else old.text
                new_vec = vec if new_text == cleaned else self._vecs[existing_idx]
                new_rec = PinnedRecord(old.record_id, cat, new_prio, src, new_text, old.created_at, now)
                self._conn.execute(
                    "UPDATE pinned_important SET category = ?, priority = ?, source = ?, text = ?, vec = ?, updated_at = ? "
                    "WHERE id = ?",
                    (cat, new_prio, src, new_text, _pack_vec(new_vec), now, old.record_id),
                )
                self._conn.commit()
                self._records[existing_idx] = new_rec
                self._vecs[existing_idx] = new_vec
                self._low_texts[existing_idx] = new_text.casefold()
                self._sort_and_reindex_unlocked()
                return new_rec

            cur = self._conn.execute(
                "INSERT INTO pinned_important (namespace, content_hash, category, priority, source, text, vec, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (self.namespace, h, cat, prio, src, cleaned, _pack_vec(vec), now, now),
            )
            new_id = int(cur.lastrowid)
            new_rec = PinnedRecord(new_id, cat, prio, src, cleaned, now, now)
            # Enforce bounded capacity by evicting only lowest-priority oldest items if > max_records
            if len(self._records) + 1 > self.max_records:
                self._conn.execute(
                    "DELETE FROM pinned_important WHERE namespace = ? AND id NOT IN ("
                    "SELECT id FROM pinned_important WHERE namespace = ? "
                    "ORDER BY priority DESC, updated_at DESC, id DESC LIMIT ?)",
                    (self.namespace, self.namespace, self.max_records),
                )
                self._conn.commit()
                self._hydrate_unlocked()
                return next((r for r in self._records if r.record_id == new_id), None)

            self._conn.commit()
            self._records.append(new_rec)
            self._vecs.append(vec)
            self._low_texts.append(cleaned.casefold())
            self._rec_hashes.append(h)
            self._sort_and_reindex_unlocked()
            return new_rec

    def maybe_capture(self, text: str, *, source: str = "auto") -> PinnedRecord | None:
        """Auto-detect and store important context into the dedicated vector DB if it meets importance criteria."""
        is_imp, prio, cat = classify_importance(text)
        if not is_imp:
            return None
        return self.pin(text, category=cat, priority=prio, source=source)

    def list_records(self, *, limit: int = 32) -> list[PinnedRecord]:
        with self._lock:
            return list(self._records[: max(1, int(limit))])

    def search(self, query: str, *, top_k: int = 5, min_score: float = 0.05) -> list[tuple[float, PinnedRecord]]:
        """Cosine vector search inside the dedicated Important Vector DB."""
        q = (query or "").strip()
        k = max(1, int(top_k))
        with self._lock:
            if not self._records:
                return []
            if not q:
                return [(r.priority, r) for r in self._records[:k]]
            cache_key = (self._rev, q, k, float(min_score))
            cached = self._search_cache.get(cache_key)
            if cached is not None:
                self._search_cache.move_to_end(cache_key)
                return list(cached)

            q_vec = self._embed_one(q)
            q_low = q.casefold()
            q_words = tuple(w for w in _WORD_RE.findall(q_low) if len(w) >= 4)

            mat = self._ensure_norm_mat_unlocked()
            if mat is not None and q_vec and len(q_vec) == int(mat.shape[1]):
                qv = _np.asarray(q_vec, dtype=_np.float32)
                qn = float(_np.linalg.norm(qv))
                cosines = (mat @ (qv / qn)).tolist() if qn > 1e-12 else [0.0] * len(self._records)
            else:
                cosines = [_cosine(q_vec, r_vec) for r_vec in self._vecs]

            scored: list[tuple[float, PinnedRecord]] = []
            for rec, low_txt, cos in zip(self._records, self._low_texts, cosines):
                # Boost exact keyword overlap for short technical identifiers/Russian stems
                lex_bonus = 0.15 if (q_words and any(w in low_txt for w in q_words)) else 0.0
                if (cos + lex_bonus) >= min_score:
                    score = cos + lex_bonus + 0.04 * rec.priority
                    scored.append((round(score, 4), rec))
            scored.sort(key=lambda item: (item[0], item[1].priority, item[1].updated_at), reverse=True)
            out = scored[:k]
            self._search_cache[cache_key] = out
            if len(self._search_cache) > 64:
                self._search_cache.popitem(last=False)
            return list(out)

    def format_block(
        self,
        query: str = "",
        *,
        max_chars: int = 900,
        max_items: int = 8,
        always_top: int = 4,
    ) -> str:
        """Render the always-included Important Context block (core top pins + vector-matched pins for query)."""
        if max_chars <= 0 or max_items <= 0:
            return ""
        with self._lock:
            if not self._records:
                return ""
            picked: list[PinnedRecord] = []
            seen_ids: set[int] = set()

            # 1) Core permanent context: ALWAYS include top highest-priority records
            for rec in self._records[: max(1, min(always_top, max_items))]:
                picked.append(rec)
                seen_ids.add(rec.record_id)

            # 2) Vector-matched important records relevant to the current query
            if query and len(picked) < max_items:
                for _score, rec in self.search(query, top_k=max_items):
                    if rec.record_id in seen_ids:
                        continue
                    picked.append(rec)
                    seen_ids.add(rec.record_id)
                    if len(picked) >= max_items:
                        break

        lines = ["[PINNED IMPORTANT CONTEXT]"]
        used = len(lines[0]) + 1
        for rec in picked:
            snippet = rec.text if len(rec.text) <= 220 else (rec.text[:217] + "...")
            line = f"- [{rec.category}] {snippet}"
            if used + len(line) + 1 > max_chars and len(lines) > 1:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines) if len(lines) > 1 else ""

    def unpin(self, *, record_id: int | None = None, query: str | None = None) -> int:
        """Remove a pinned entry by ID or substring match."""
        with self._lock:
            if record_id is not None:
                cur = self._conn.execute(
                    "DELETE FROM pinned_important WHERE namespace = ? AND id = ?",
                    (self.namespace, int(record_id)),
                )
                self._conn.commit()
                self._hydrate_unlocked()
                return int(cur.rowcount or 0)
            q = (query or "").strip().casefold()
            if not q:
                return 0
            drop_ids = [r.record_id for r in self._records if q in r.text.casefold()]
            if not drop_ids:
                return 0
            ph = ",".join("?" * len(drop_ids))
            self._conn.execute(f"DELETE FROM pinned_important WHERE namespace = ? AND id IN ({ph})", [self.namespace, *drop_ids])
            self._conn.commit()
            self._hydrate_unlocked()
            return len(drop_ids)

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "pinned_count": len(self._records),
                "db_path": self.db_path,
                "namespace": self.namespace,
            }

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM pinned_important WHERE namespace = ?", (self.namespace,))
            self._conn.commit()
            self._records.clear()
            self._vecs.clear()
            self._low_texts.clear()
            self._hashes.clear()
            self._rec_hashes.clear()
            self._norm_mat = None
            self._mat_dirty = True
            self._rev += 1
            self._search_cache.clear()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                close_sqlite_conn(self._conn)
                self._conn = None
