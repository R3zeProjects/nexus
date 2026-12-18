"""Tiered Hot/Cold Context Manager: compact fast Hot tier + full Cold archive with auto-escalation & promotion."""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import heapq
import json
import math
import re
import sqlite3
from threading import RLock
from typing import Any, Sequence

from . import _round3_cold as _r3
from .._sqlite import close_sqlite_conn, configure_sqlite_conn
from ..memory_core.language import terms as _lang_terms
from .working_memory import extract_entities

_IDENT_RE = re.compile(
    r"\b(?:"
    r"[a-z]+_[a-z0-9_]+"
    r"|[a-z]+[A-Z][A-Za-z0-9]*"
    r"|[A-Z][a-zA-Z0-9]{2,}"
    r"|[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|jsx|mjs|cjs|rs|go|cpp|cc|c|hpp|h|java|kt|cs|rb|php|sql|html|css|scss|vue|svelte|json|db|md|toml|yaml|yml|txt)"
    r")\b"
)
_QUOTED_RE = re.compile(r"['\"`]([^'\"`\n]{2,64})['\"`]")
_NUMBER_UNIT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:MHz|kHz|Hz|ms|s|K|KB|MB|GB|TB|%|px)?\b", re.I)
_ALNUM_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")

_STOP_FOCUS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "what", "which", "when", "where",
    "who", "how", "why", "are", "was", "were", "does", "did", "can", "could", "should",
    "would", "will", "into", "using", "only", "all", "any", "each", "must", "need", "want",
    "make", "sure", "write", "create", "build", "implement", "module", "code", "file",
    "class", "function", "method", "return", "true", "false", "none", "null", "unknown",
    "complete", "self", "contained", "strictly", "matching", "every", "requirement",
    "behavior", "type", "types", "export", "exported", "pure", "engine", "ui", "component",
    "have", "has", "also", "then", "than", "more", "some", "your",
    "что", "как", "где", "когда", "какой", "какая", "какие", "для", "или", "это", "этот",
    "нужно", "сделай", "создай", "напиши", "проверь", "если", "при", "его", "него", "них",
})


@dataclass(frozen=True, slots=True)
class HotEntry:
    """Compact high-value knowledge entry pinned or promoted into the Hot Context tier."""

    entry_id: int
    source: str
    text: str
    priority: float
    hits: int
    created_rev: int
    last_hit_rev: int


@dataclass(frozen=True, slots=True)
class ColdRecord:
    """Full, untruncated archival document/turn stored in the Cold Context tier."""

    record_id: int
    source: str
    doc_id: str
    text: str
    entities: tuple[str, ...]
    created_rev: int

    @property
    def char_len(self) -> int:
        return len(self.text)


@dataclass(frozen=True, slots=True)
class CoverageReport:
    """Pre-flight assessment of whether Hot Context covers the query sufficiently."""

    sufficient: bool
    coverage: float
    query_terms: tuple[str, ...]
    missing_terms: tuple[str, ...]
    cold_match_count: int
    reason: str
    prefetched_ids: tuple[tuple[int, float], ...] = ()


@lru_cache(maxsize=512)
def _extract_focus_terms_cached(query: str, max_terms: int) -> tuple[str, ...]:
    src = (query or "").strip()
    if not src:
        return ()
    out: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        cleaned = tok.strip().strip(".,;:!?()[]{}")
        if len(cleaned) < 2:
            return
        low = cleaned.casefold()
        if low in _STOP_FOCUS or low in seen:
            return
        seen.add(low)
        out.append(cleaned)

    for m in _IDENT_RE.finditer(src):
        _add(m.group(0))
    for m in _QUOTED_RE.finditer(src):
        inner = m.group(1).strip()
        if len(inner) <= 40:
            _add(inner)
    for ent in extract_entities(src, max_items=10):
        _add(ent)
    for num in _NUMBER_UNIT_RE.findall(src):
        _add(num)
    for term in _lang_terms(src):
        if len(term) >= 3:
            _add(term)
        if len(out) >= max_terms:
            break
    return tuple(out[:max_terms])


def extract_focus_terms(query: str, *, max_terms: int = 24) -> list[str]:
    """Extract high-signal identifiers, entities, literals, and stemmed RU/EN terms from a query."""
    return list(_extract_focus_terms_cached(query, int(max_terms)))


def _extract_best_window(text: str, focus_terms: Sequence[str], *, window_chars: int = 900) -> str:
    """Extract the densest relevant section from a long cold document without cutting mid-line."""
    if len(text) <= window_chars:
        return text
    lines = text.splitlines()
    if len(lines) <= 2:
        low = text.casefold()
        best_pos = 0
        for ft in focus_terms:
            pos = low.find(ft.casefold())
            if pos != -1:
                best_pos = max(0, pos - window_chars // 3)
                break
        snippet = text[best_pos : best_pos + window_chars].strip()
        if best_pos > 0:
            snippet = "..." + snippet
        if best_pos + window_chars < len(text):
            snippet = snippet + "..."
        return snippet

    lowered_terms = [t.casefold() for t in focus_terms if t]
    line_scores = [
        sum(2 if ("_" in t or "." in t) else 1 for t in lowered_terms if t in ln.casefold())
        for ln in lines
    ]
    best_idx = max(range(len(lines)), key=lambda i: (line_scores[i], -i), default=0)
    if line_scores[best_idx] == 0:
        return text[:window_chars].rstrip() + ("\n..." if len(text) > window_chars else "")

    picked = [best_idx]
    used = len(lines[best_idx]) + 1
    lo, hi = best_idx - 1, best_idx + 1
    while (lo >= 0 or hi < len(lines)) and used < window_chars:
        grew = False
        if lo >= 0 and used + len(lines[lo]) + 1 <= window_chars:
            picked.insert(0, lo)
            used += len(lines[lo]) + 1
            lo -= 1
            grew = True
        if hi < len(lines) and used + len(lines[hi]) + 1 <= window_chars:
            picked.append(hi)
            used += len(lines[hi]) + 1
            hi += 1
            grew = True
        if not grew:
            break
    body = "\n".join(lines[i] for i in picked)
    if picked[0] > 0:
        body = "...\n" + body
    if picked[-1] < len(lines) - 1:
        body = body + "\n..."
    return body


_RAW_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_COMPOUND_IDENT_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+(?:[-_.][A-Za-zА-Яа-яЁё0-9]+)+", re.UNICODE)
_CAMEL_PART_RE = re.compile(r"[A-ZА-ЯЁ]?[a-zа-яё]+|[A-ZА-ЯЁ]+(?=[A-ZА-ЯЁ]|$)|[0-9]+", re.UNICODE)


def _extract_index_terms(cleaned: str, tok_set: Sequence[str], entities: Sequence[str] = ()) -> list[str]:
    """Build candidate-lookup terms covering stems, raw forms, filenames, identifiers, and CamelCase parts."""
    terms_out: set[str] = set()
    for t in tok_set:
        if t:
            terms_out.add(t)
    low = cleaned.casefold()
    for w in _RAW_WORD_RE.findall(low):
        if len(w) >= 2:
            terms_out.add(w)
    for m in _COMPOUND_IDENT_RE.finditer(cleaned):
        ident = m.group(0).casefold()
        if len(ident) >= 2:
            terms_out.add(ident)
    for tok in re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", cleaned):
        parts = _CAMEL_PART_RE.findall(tok)
        if len(parts) > 1:
            for part in parts:
                p_low = part.casefold()
                if len(p_low) >= 2:
                    terms_out.add(p_low)
    for ent in entities:
        e_low = ent.strip().casefold()
        if len(e_low) >= 2:
            terms_out.add(e_low)
        for st in _lang_terms(ent):
            if st:
                terms_out.add(st)
    return sorted(terms_out)


class HotColdContextManager:
    """Manages fast Hot Context (RAM + SQLite) and full Cold Context Archive with auto-escalation."""

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        namespace: str = "default",
        hot_limit: int = 32,
    ) -> None:
        if hot_limit < 1:
            raise ValueError("hot_limit must be >= 1")
        self.db_path = db_path
        self.namespace = namespace
        self.hot_limit = hot_limit
        self._lock = RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._hot_cache: OrderedDict[int, HotEntry] = OrderedDict()
        self._hot_hash_to_id: dict[str, int] = {}
        self._hot_low_by_id: dict[int, str] = {}
        self._cold_hashes: set[str] = set()
        self._df: Counter[str] = Counter()
        self._cold_count = 0
        self._archive_rev = 0
        self._has_fts5 = False
        self._last_search_texts_read = 0
        self._probe_cache: OrderedDict[tuple[Any, ...], tuple[tuple[int, float], ...]] = OrderedDict()
        self._cold_search_cache: OrderedDict[tuple[Any, ...], list[tuple[float, ColdRecord, str]]] = OrderedDict()
        self._parsed_meta_cache: dict[int, tuple[frozenset[str], tuple[str, ...]]] = {}
        self._stats = {
            "hot_hits": 0,
            "cold_searches": 0,
            "cold_escalations": 0,
            "promotions": 0,
            "hot_evictions": 0,
        }
        try:
            configure_sqlite_conn(self._conn, db_path=db_path, synchronous="NORMAL", cache_size=-16384)
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS cold_records ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "namespace TEXT NOT NULL, "
                "content_hash TEXT NOT NULL, "
                "source TEXT NOT NULL, "
                "doc_id TEXT NOT NULL DEFAULT '', "
                "text TEXT NOT NULL, "
                "entities_json TEXT NOT NULL DEFAULT '[]', "
                "tokens_json TEXT NOT NULL DEFAULT '[]', "
                "created_rev INTEGER NOT NULL DEFAULT 0)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cold_ns_hash ON cold_records (namespace, content_hash)"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS cold_postings ("
                "namespace TEXT NOT NULL, "
                "term TEXT NOT NULL, "
                "record_id INTEGER NOT NULL, "
                "PRIMARY KEY (namespace, term, record_id)) WITHOUT ROWID"
            )
            try:
                self._conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS cold_fts USING fts5("
                    "text, content='cold_records', content_rowid='id', tokenize='trigram')"
                )
                self._has_fts5 = True
            except sqlite3.OperationalError:
                self._has_fts5 = False
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS hot_entries ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "namespace TEXT NOT NULL, "
                "content_hash TEXT NOT NULL, "
                "source TEXT NOT NULL, "
                "text TEXT NOT NULL, "
                "priority REAL NOT NULL DEFAULT 2.0, "
                "hits INTEGER NOT NULL DEFAULT 1, "
                "created_rev INTEGER NOT NULL DEFAULT 0, "
                "last_hit_rev INTEGER NOT NULL DEFAULT 0)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_hot_ns_hash ON hot_entries (namespace, content_hash)"
            )
            self._conn.commit()
            self._hydrate_unlocked()
        except BaseException:
            self._conn.close()
            raise

    def _hydrate_unlocked(self) -> None:
        self._hot_cache.clear()
        self._cold_hashes.clear()
        self._df.clear()
        self._probe_cache.clear()
        self._cold_search_cache.clear()
        self._parsed_meta_cache.clear()
        self._cold_count = 0

        _r3.hydrate_stats(self)

        # Backfill inverted/FTS5 indexes transparently if opening a pre-index archive.
        if self._cold_count > 0:
            has_postings = self._conn.execute(
                "SELECT 1 FROM cold_postings WHERE namespace = ? LIMIT 1",
                (self.namespace,),
            ).fetchone()
            if has_postings is None:
                posting_rows: list[tuple[str, str, int]] = []
                fts_rows: list[tuple[int, str]] = []
                for rid, text, ent_json, tok_json in self._conn.execute(
                    "SELECT id, text, entities_json, tokens_json FROM cold_records WHERE namespace = ?",
                    (self.namespace,),
                ):
                    try:
                        tok_set = json.loads(tok_json)
                        entities = json.loads(ent_json)
                    except ValueError:
                        tok_set = sorted(set(_lang_terms(text)))
                        entities = ()
                    for idx_term in _extract_index_terms(text, tok_set, entities):
                        posting_rows.append((self.namespace, idx_term, int(rid)))
                    if self._has_fts5:
                        fts_rows.append((int(rid), text))
                if posting_rows:
                    self._conn.executemany(
                        "INSERT OR IGNORE INTO cold_postings (namespace, term, record_id) VALUES (?, ?, ?)",
                        posting_rows,
                    )
                if self._has_fts5 and fts_rows:
                    self._conn.executemany(
                        "INSERT OR IGNORE INTO cold_fts(rowid, text) VALUES (?, ?)",
                        fts_rows,
                    )
                self._conn.commit()

        rows = self._conn.execute(
            "SELECT id, source, text, priority, hits, created_rev, last_hit_rev "
            "FROM hot_entries WHERE namespace = ? ORDER BY priority DESC, hits DESC, last_hit_rev DESC, id DESC LIMIT ?",
            (self.namespace, self.hot_limit),
        ).fetchall()
        self._hot_cache.clear()
        self._hot_hash_to_id.clear()
        self._hot_low_by_id.clear()
        for r in rows:
            entry = HotEntry(int(r[0]), r[1], r[2], float(r[3]), int(r[4]), int(r[5]), int(r[6]))
            self._hot_cache[entry.entry_id] = entry
            self._hot_hash_to_id[self._hash(entry.text)] = entry.entry_id
            self._hot_low_by_id[entry.entry_id] = entry.text.casefold()

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.blake2b(text.strip().encode("utf-8"), digest_size=16).hexdigest()

    def record_cold(
        self,
        text: str,
        *,
        source: str = "turn",
        doc_id: str = "",
        rev: int = 0,
    ) -> int:
        """Archive an untruncated text record into Cold Storage (deduplicated by content)."""
        cleaned = (text or "").strip()
        if not cleaned:
            return 0
        ch = self._hash(cleaned)
        with self._lock:
            if ch in self._cold_hashes:
                row = self._conn.execute(
                    "SELECT id FROM cold_records WHERE namespace = ? AND content_hash = ?",
                    (self.namespace, ch),
                ).fetchone()
                if row is not None:
                    self._conn.execute(
                        "UPDATE cold_records SET created_rev = ? WHERE id = ?",
                        (int(rev), int(row[0])),
                    )
                    self._conn.commit()
                    return int(row[0])

            entities = extract_entities(cleaned, max_items=12)
            tok_set = sorted(set(_lang_terms(cleaned)))
            cur = self._conn.execute(
                "INSERT INTO cold_records "
                "(namespace, content_hash, source, doc_id, text, entities_json, tokens_json, created_rev) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.namespace,
                    ch,
                    source or "turn",
                    doc_id or "",
                    cleaned,
                    json.dumps(entities, ensure_ascii=False),
                    json.dumps(tok_set, ensure_ascii=False),
                    int(rev),
                ),
            )
            rid = int(cur.lastrowid)
            idx_terms = _extract_index_terms(cleaned, tok_set, entities)
            if idx_terms:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO cold_postings (namespace, term, record_id) VALUES (?, ?, ?)",
                    [(self.namespace, term, rid) for term in idx_terms],
                )
            if self._has_fts5:
                self._conn.execute("INSERT INTO cold_fts(rowid, text) VALUES (?, ?)", (rid, cleaned))
            self._conn.commit()
            self._cold_hashes.add(ch)
            self._cold_count += 1
            self._archive_rev += 1
            self._probe_cache.clear()
            for tok in tok_set:
                self._df[tok] += 1
            return rid

    def record_cold_many(
        self,
        items: Sequence[tuple[str, str, str]],
        *,
        rev: int = 0,
    ) -> int:
        """Batch-archive ``(text, source, doc_id)`` records into Cold Storage in a single transaction."""
        return _r3.batch_archive(self, items, rev, extract_entities, _lang_terms, _extract_index_terms)

    def promote_to_hot(
        self,
        text: str,
        *,
        source: str = "cold_promoted",
        priority: float = 2.0,
        rev: int = 0,
        max_snippet_chars: int = 900,
        _commit: bool = True,
    ) -> int:
        """Promote a compact verified nugget into Hot Context, evicting low-utility items if full."""
        cleaned = (text or "").strip()
        if not cleaned:
            return 0
        if len(cleaned) > max_snippet_chars:
            cleaned = _extract_best_window(cleaned, extract_focus_terms(cleaned, max_terms=10), window_chars=max_snippet_chars)
        ch = self._hash(cleaned)
        with self._lock:
            cached_id = self._hot_hash_to_id.get(ch)
            cached_entry = self._hot_cache.get(cached_id) if cached_id is not None else None
            if cached_entry is not None:
                eid = cached_entry.entry_id
                hits = cached_entry.hits + 1
                new_prio = max(cached_entry.priority, float(priority))
                self._conn.execute(
                    "UPDATE hot_entries SET hits = ?, priority = ?, last_hit_rev = ? WHERE id = ?",
                    (hits, new_prio, int(rev), eid),
                )
                if _commit:
                    self._conn.commit()
                entry = HotEntry(eid, source, cleaned, new_prio, hits, cached_entry.created_rev, int(rev))
                self._hot_cache[eid] = entry
                self._hot_cache.move_to_end(eid)
                self._hot_low_by_id[eid] = cleaned.casefold()
                return eid

            row = self._conn.execute(
                "SELECT id, hits, priority FROM hot_entries WHERE namespace = ? AND content_hash = ?",
                (self.namespace, ch),
            ).fetchone()
            if row is not None:
                eid = int(row[0])
                hits = int(row[1]) + 1
                new_prio = max(float(row[2]), float(priority))
                self._conn.execute(
                    "UPDATE hot_entries SET hits = ?, priority = ?, last_hit_rev = ? WHERE id = ?",
                    (hits, new_prio, int(rev), eid),
                )
                if _commit:
                    self._conn.commit()
                entry = HotEntry(eid, source, cleaned, new_prio, hits, int(rev), int(rev))
                self._hot_cache[eid] = entry
                self._hot_cache.move_to_end(eid)
                self._hot_hash_to_id[ch] = eid
                self._hot_low_by_id[eid] = cleaned.casefold()
                return eid

            cur = self._conn.execute(
                "INSERT INTO hot_entries "
                "(namespace, content_hash, source, text, priority, hits, created_rev, last_hit_rev) "
                "VALUES (?, ?, ?, ?, ?, 1, ?, ?)",
                (self.namespace, ch, source or "cold_promoted", cleaned, float(priority), int(rev), int(rev)),
            )
            eid = int(cur.lastrowid)
            entry = HotEntry(eid, source or "cold_promoted", cleaned, float(priority), 1, int(rev), int(rev))
            self._hot_cache[eid] = entry
            self._hot_hash_to_id[ch] = eid
            self._hot_low_by_id[eid] = cleaned.casefold()

            # Evict excess lowest-utility hot items back to cold-only archive (skip SELECT when under limit in RAM!).
            if len(self._hot_cache) > self.hot_limit:
                rows = self._conn.execute(
                    "SELECT id, priority, hits, last_hit_rev FROM hot_entries WHERE namespace = ?",
                    (self.namespace,),
                ).fetchall()
                if len(rows) > self.hot_limit:
                    ranked = sorted(
                        rows,
                        key=lambda r: (float(r[1]) + 0.3 * math.log1p(int(r[2])), int(r[3]), int(r[0])),
                    )
                    to_remove = [int(r[0]) for r in ranked[: len(rows) - self.hot_limit] if int(r[0]) != eid]
                    if to_remove:
                        placeholders = ",".join("?" for _ in to_remove)
                        self._conn.execute(f"DELETE FROM hot_entries WHERE id IN ({placeholders})", to_remove)
                        for dead_id in to_remove:
                            dead_e = self._hot_cache.pop(dead_id, None)
                            if dead_e is not None:
                                self._hot_hash_to_id.pop(self._hash(dead_e.text), None)
                            self._hot_low_by_id.pop(dead_id, None)
                        self._stats["hot_evictions"] += len(to_remove)

            if _commit:
                self._conn.commit()
            self._stats["promotions"] += 1
            return eid

    def select_hot(self, query: str, *, max_chars: int = 750, rev: int = 0) -> list[HotEntry]:
        """Select query-relevant Hot Context entries within a strict char budget."""
        if max_chars <= 0:
            return []
        with self._lock:
            if not self._hot_cache:
                return []
            q_terms = {t.casefold() for t in extract_focus_terms(query, max_terms=20)}
            scored: list[tuple[float, HotEntry]] = []
            for entry in self._hot_cache.values():
                low = self._hot_low_by_id.get(entry.entry_id)
                if low is None:
                    low = entry.text.casefold()
                    self._hot_low_by_id[entry.entry_id] = low
                hits_q = sum(1 for t in q_terms if t in low) if q_terms else 0
                overlap = hits_q / max(1, len(q_terms)) if q_terms else 0.0
                score = entry.priority + 0.15 * min(entry.hits, 10) + 2.5 * overlap
                if q_terms and hits_q == 0 and entry.priority < 3.0:
                    continue
                scored.append((score, entry))
            scored.sort(key=lambda item: (item[0], item[1].last_hit_rev, item[1].entry_id), reverse=True)

            chosen: list[HotEntry] = []
            used = 0
            for _, entry in scored:
                cost = len(entry.text) + len(entry.source) + 8
                if chosen and used + cost > max_chars:
                    continue
                if not chosen and cost > max_chars:
                    continue
                chosen.append(entry)
                used += cost
            if chosen:
                self._stats["hot_hits"] += len(chosen)
                upd_rows: list[tuple[int, int, int]] = []
                for e in chosen:
                    updated = HotEntry(e.entry_id, e.source, e.text, e.priority, e.hits + 1, e.created_rev, int(rev or e.last_hit_rev))
                    self._hot_cache[e.entry_id] = updated
                    self._hot_cache.move_to_end(e.entry_id)
                    upd_rows.append((updated.hits, updated.last_hit_rev, e.entry_id))
                self._conn.executemany(
                    "UPDATE hot_entries SET hits = ?, last_hit_rev = ? WHERE id = ?",
                    upd_rows,
                )
                self._conn.commit()
            chosen.sort(key=lambda e: (e.created_rev, e.entry_id))
            return chosen

    def format_hot_block(self, query: str, *, max_chars: int = 750, rev: int = 0) -> str:
        chosen = self.select_hot(query, max_chars=max_chars, rev=rev)
        if not chosen:
            return ""
        lines = ["[HOT MEMORY (promoted active knowledge)]"]
        for entry in chosen:
            lines.append(f"- [{entry.source}] {entry.text}")
        return "\n".join(lines)

    def _prepare_cold_query(
        self,
        query: str,
        missing_terms: Sequence[str] = (),
    ) -> tuple[list[str], set[str], list[str], list[str]]:
        focus = extract_focus_terms(query, max_terms=24)
        seen_f = {f.casefold() for f in focus}
        for mt in missing_terms:
            if mt and mt.casefold() not in seen_f:
                focus.insert(0, mt)
                seen_f.add(mt.casefold())
        q_stems = {t.casefold() for t in _lang_terms(" ".join([query, *missing_terms]))}
        focus_low = [f.casefold() for f in focus if f]
        missing_low = [mt.casefold() for mt in missing_terms if mt]
        return focus, q_stems, focus_low, missing_low

    def _select_candidate_ids_unlocked(
        self,
        query: str,
        q_stems: set[str],
        focus_low: list[str],
        missing_low: list[str],
        *,
        candidate_cap: int,
    ) -> list[int]:
        if self._cold_count == 0:
            return []
        lookup_terms: set[str] = set(q_stems)
        for src in (query, *focus_low, *missing_low):
            if not src:
                continue
            for w in _RAW_WORD_RE.findall(src.casefold()):
                if len(w) >= 2:
                    lookup_terms.add(w)
            for m in _COMPOUND_IDENT_RE.finditer(src):
                lookup_terms.add(m.group(0).casefold())
            for tok in _ALNUM_WORD_RE.findall(src):
                parts = _CAMEL_PART_RE.findall(tok)
                if len(parts) > 1:
                    for part in parts:
                        p_low = part.casefold()
                        if len(p_low) >= 2:
                            lookup_terms.add(p_low)
        for ft in focus_low:
            if len(ft) >= 2:
                lookup_terms.add(ft)
                for st in _lang_terms(ft):
                    lookup_terms.add(st)

        n_docs = max(1, self._cold_count)
        term_weights: dict[str, float] = {}
        focus_set = set(focus_low)
        for term in lookup_terms:
            if not term:
                continue
            df = max(1, self._df.get(term, 1))
            w = math.log(1.0 + n_docs / df)
            if term in focus_set:
                w += 2.4 if ("_" in term or "." in term or "-" in term or any(c.isdigit() for c in term)) else 1.1
            term_weights[term] = w

        cand_scores: dict[int, float] = {}
        cand_hits: dict[int, int] = {}

        # Aggregate weighted postings hits inside SQLite C to return only top candidates (zero giant Python dicts).
        term_items = sorted(term_weights.items())
        sql_limit = max(candidate_cap * 2, 64)
        for i in range(0, len(term_items), 150):
            chunk = term_items[i : i + 150]
            rows = (
                _r3.exact_shortcut(self._conn, self.namespace, chunk, sql_limit, self._df, self._cold_count)
                if (len(chunk) == 1 or self._cold_count > 1000)
                else None
            )
            if rows is None:
                values_sql = ",".join("(?,?)" for _ in chunk)
                params: list[Any] = []
                for term, weight in chunk:
                    params.append(term)
                    params.append(weight)
                params.append(self.namespace)
                params.append(sql_limit)
                rows = self._conn.execute(
                    f"WITH q(term, w) AS (VALUES {values_sql}) "
                    "SELECT p.record_id, SUM(q.w) AS s, COUNT(*) AS h "
                    "FROM q JOIN cold_postings p ON p.namespace = ? AND p.term = q.term "
                    "GROUP BY p.record_id ORDER BY s DESC, h DESC, p.record_id DESC LIMIT ?",
                    params,
                ).fetchall()
            for rid, score_sum, hit_cnt in rows:
                rid_i = int(rid)
                cand_scores[rid_i] = cand_scores.get(rid_i, 0.0) + float(score_sum)
                cand_hits[rid_i] = cand_hits.get(rid_i, 0) + int(hit_cnt)

        # Substring safety net via FTS5 trigram for focus/missing fragments >=3 chars not directly matched in postings.
        if self._has_fts5:
            uniq_cands: list[str] = []
            seen_cands: set[str] = set()
            plain_cands: list[str] = []
            for ft in [*missing_low, *focus_low]:
                clean_ft = ft.strip()
                if len(clean_ft) < 3 or clean_ft in seen_cands:
                    continue
                seen_cands.add(clean_ft)
                uniq_cands.append(clean_ft)
                if "_" not in clean_ft and "." not in clean_ft and "-" not in clean_ft:
                    plain_cands.append(clean_ft)

            found_exact: set[str] = set()
            if plain_cands:
                ph = ",".join("?" * len(plain_cands))
                found_exact = {
                    row[0]
                    for row in self._conn.execute(
                        f"SELECT DISTINCT term FROM cold_postings WHERE namespace = ? AND term IN ({ph})",
                        [self.namespace, *plain_cands],
                    )
                }

            fts_probes = [
                ft
                for ft in uniq_cands
                if ("_" in ft or "." in ft or "-" in ft) or (ft not in found_exact)
            ]
            for ft in fts_probes[:8]:
                phrase = '"' + ft.replace('"', '""') + '"'
                try:
                    fts_rows = self._conn.execute(
                        "SELECT c.id FROM cold_fts f "
                        "JOIN cold_records c ON c.id = f.rowid "
                        "WHERE cold_fts MATCH ? AND c.namespace = ? LIMIT 128",
                        (phrase, self.namespace),
                    ).fetchall()
                except sqlite3.OperationalError:
                    fts_rows = []
                for (rid,) in fts_rows:
                    rid_i = int(rid)
                    cand_scores[rid_i] = cand_scores.get(rid_i, 0.0) + 2.5
                    cand_hits[rid_i] = cand_hits.get(rid_i, 0) + 1

        if not cand_scores:
            return []

        top_pairs = heapq.nlargest(
            candidate_cap,
            cand_scores.items(),
            key=lambda kv: (kv[1], cand_hits.get(kv[0], 0), kv[0]),
        )
        return [rid for rid, _ in top_pairs]

    def _score_cold_rows_unlocked(
        self,
        rows: Sequence[tuple[Any, ...]],
        *,
        focus: list[str],
        q_stems: set[str],
        focus_low: list[str],
        missing_terms: Sequence[str],
        exclude_text: str,
        build_excerpts: bool,
        excerpt_window: int,
    ) -> list[tuple[float, ColdRecord, str]]:
        n_docs = max(1, self._cold_count)
        excl_low = exclude_text.casefold() if exclude_text else ""
        idf_map = {t: math.log(1.0 + n_docs / max(1, self._df.get(t, 1))) for t in q_stems}
        focus_weighted = [
            (ft, 2.4 if ("_" in ft or "." in ft or any(c.isdigit() for c in ft)) else 1.1)
            for ft in focus_low
        ]
        missing_folded = [mt.casefold() for mt in missing_terms if mt]
        scored: list[tuple[float, ColdRecord, str]] = []
        for rid, src, doc_id, text, ent_json, tok_json, created_rev in rows:
            if excl_low and len(text) <= 700 and text.strip().casefold() in excl_low:
                continue
            low_txt = text.casefold()
            rid_i = int(rid)
            cached_meta = self._parsed_meta_cache.get(rid_i)
            if cached_meta is not None:
                rec_toks, entities = cached_meta
            else:
                try:
                    rec_toks = frozenset(json.loads(tok_json))
                    entities = tuple(str(e) for e in json.loads(ent_json))
                except ValueError:
                    rec_toks = frozenset(_lang_terms(text))
                    entities = ()
                if len(self._parsed_meta_cache) >= 4096:
                    self._parsed_meta_cache.clear()
                self._parsed_meta_cache[rid_i] = (rec_toks, entities)

            overlap_stems = q_stems & rec_toks
            score = sum(idf_map[term] for term in overlap_stems)

            focus_hits = 0
            for ft, weight in focus_weighted:
                if ft in low_txt:
                    focus_hits += 1
                    score += weight
            missing_hits = 0
            for mt_low in missing_folded:
                if mt_low in low_txt:
                    missing_hits += 1
                    score += 2.5

            # Require either >=2 distinct overlapping terms/focus tokens OR a strong rare score/identifier match
            if score <= 0.0 or (len(overlap_stems) + focus_hits + missing_hits < 2 and score < 4.5):
                continue
            rec = ColdRecord(int(rid), src, doc_id, text, entities, int(created_rev))
            excerpt = _extract_best_window(text, focus, window_chars=excerpt_window) if build_excerpts else ""
            if build_excerpts and excl_low and excerpt.strip().casefold() in excl_low:
                continue
            scored.append((score, rec, excerpt))
        return scored

    def _search_candidates_unlocked(
        self,
        query: str,
        *,
        missing_terms: Sequence[str] = (),
        top_k: int = 4,
        max_chars: int = 2400,
        exclude_text: str = "",
        build_excerpts: bool = True,
    ) -> list[tuple[float, ColdRecord, str]]:
        focus, q_stems, focus_low, missing_low = self._prepare_cold_query(query, missing_terms)
        self._last_search_texts_read = 0
        if self._cold_count == 0 or top_k < 1 or max_chars <= 0:
            return []

        candidate_cap = max(32, top_k * 16)
        cand_ids = self._select_candidate_ids_unlocked(
            query,
            q_stems,
            focus_low,
            missing_low,
            candidate_cap=candidate_cap,
        )
        if not cand_ids:
            return []

        window_chars = min(950, max_chars)
        batch_size = max(16, top_k * 6)
        all_scored: list[tuple[float, ColdRecord, str]] = []
        for start in range(0, len(cand_ids), batch_size):
            batch_ids = cand_ids[start : start + batch_size]
            placeholders = ",".join("?" * len(batch_ids))
            rows = self._conn.execute(
                f"SELECT id, source, doc_id, text, entities_json, tokens_json, created_rev "
                f"FROM cold_records WHERE namespace = ? AND id IN ({placeholders}) "
                f"ORDER BY created_rev DESC, id DESC",
                [self.namespace, *batch_ids],
            ).fetchall()
            self._last_search_texts_read += len(rows)
            all_scored.extend(
                self._score_cold_rows_unlocked(
                    rows,
                    focus=focus,
                    q_stems=q_stems,
                    focus_low=focus_low,
                    missing_terms=missing_terms,
                    exclude_text=exclude_text,
                    build_excerpts=build_excerpts,
                    excerpt_window=window_chars,
                )
            )
            if len(all_scored) >= top_k * 2:
                break

        all_scored.sort(key=lambda item: (item[0], item[1].created_rev, item[1].record_id), reverse=True)
        return all_scored[:top_k]

    def search_cold(
        self,
        query: str,
        *,
        missing_terms: Sequence[str] = (),
        top_k: int = 4,
        max_chars: int = 2400,
        exclude_text: str = "",
    ) -> list[tuple[float, ColdRecord, str]]:
        """Search full Cold Storage via two-stage candidate index + IDF/identifier rerank and excerpt extraction."""
        if top_k < 1 or max_chars <= 0:
            return []
        with self._lock:
            self._stats["cold_searches"] += 1
            cache_key = (self._archive_rev, query, tuple(missing_terms), top_k, max_chars, exclude_text)
            cached = self._cold_search_cache.get(cache_key)
            if cached is not None:
                self._cold_search_cache.move_to_end(cache_key)
                return list(cached)
            res = self._search_candidates_unlocked(
                query,
                missing_terms=missing_terms,
                top_k=top_k,
                max_chars=max_chars,
                exclude_text=exclude_text,
                build_excerpts=True,
            )
            self._cold_search_cache[cache_key] = list(res)
            if len(self._cold_search_cache) > 32:
                self._cold_search_cache.popitem(last=False)
            return res

    def assess_sufficiency(
        self,
        query: str,
        hot_context_text: str,
        *,
        retrieval_mode: str = "",
        trimmed: bool = False,
        intent_overflow: int = 0,
    ) -> CoverageReport:
        """Determine whether Hot Context covers the full query and cache ranked candidate IDs for one-pass escalation."""
        focus = extract_focus_terms(query, max_terms=18)
        with self._lock:
            has_cold = self._cold_count > 0
        if not has_cold:
            return CoverageReport(True, 1.0, tuple(focus), (), 0, "cold_empty")

        hot_low = (hot_context_text or "").casefold()
        present = [t for t in focus if t.casefold() in hot_low]
        missing = [t for t in focus if t.casefold() not in hot_low]
        cov = len(present) / max(1, len(focus)) if focus else 1.0

        prefetched: tuple[tuple[int, float], ...] = ()
        cold_match_count = 0
        if missing or retrieval_mode == "miss" or trimmed or intent_overflow > 0:
            excl_hash = self._hash(hot_context_text) if hot_context_text else ""
            with self._lock:
                self._stats["cold_searches"] += 1
                hits = self._search_candidates_unlocked(
                    query,
                    missing_terms=missing,
                    top_k=6,
                    max_chars=2400,
                    exclude_text=hot_context_text,
                    build_excerpts=False,
                )
                prefetched = tuple((rec.record_id, float(score)) for score, rec, _ in hits)
                cold_match_count = len(hits[:3])
                cache_key = (self._archive_rev, query, tuple(missing), excl_hash)
                self._probe_cache[cache_key] = prefetched
                if len(self._probe_cache) > 8:
                    self._probe_cache.popitem(last=False)

        if intent_overflow > 0 and cold_match_count:
            return CoverageReport(False, cov, tuple(focus), tuple(missing), cold_match_count, "intent_overflow", prefetched)
        if retrieval_mode == "miss" and cold_match_count:
            return CoverageReport(False, cov, tuple(focus), tuple(missing), cold_match_count, "hot_miss_cold_hit", prefetched)
        if trimmed and cold_match_count:
            return CoverageReport(False, cov, tuple(focus), tuple(missing), cold_match_count, "hot_trimmed_cold_hit", prefetched)
        if missing and cold_match_count and cov < 0.72:
            return CoverageReport(False, cov, tuple(focus), tuple(missing), cold_match_count, "low_hot_coverage", prefetched)
        return CoverageReport(True, cov, tuple(focus), tuple(missing), cold_match_count, "hot_sufficient", prefetched)

    def escalate_and_memorize(
        self,
        query: str,
        hot_context_text: str,
        *,
        missing_terms: Sequence[str] = (),
        top_k: int = 4,
        max_chars: int = 2400,
        rev: int = 0,
        promote: bool = True,
        coverage: CoverageReport | None = None,
    ) -> dict[str, Any]:
        """Retrieve missing details from Cold Storage (reusing coverage probe IDs when available) and promote to Hot Memory."""
        excl_hash = self._hash(hot_context_text) if hot_context_text else ""
        focus, _, _, _ = self._prepare_cold_query(query, missing_terms)
        excl_low = hot_context_text.casefold() if hot_context_text else ""
        window_chars = min(950, max(1, max_chars))

        hits: list[tuple[float, ColdRecord, str]] = []
        with self._lock:
            prefetched = coverage.prefetched_ids if coverage is not None else ()
            if not prefetched:
                cache_key = (self._archive_rev, query, tuple(missing_terms), excl_hash)
                prefetched = self._probe_cache.get(cache_key, ())

            if prefetched:
                # Build excerpts once using the final max_chars while preserving duplicate exclusion filtering.
                wanted_ids = [rid for rid, _ in prefetched[: max(top_k + 2, top_k * 2)]]
                score_by_id = {rid: sc for rid, sc in prefetched}
                placeholders = ",".join("?" * len(wanted_ids))
                rows = self._conn.execute(
                    f"SELECT id, source, doc_id, text, entities_json, tokens_json, created_rev "
                    f"FROM cold_records WHERE namespace = ? AND id IN ({placeholders})",
                    [self.namespace, *wanted_ids],
                ).fetchall()
                row_map = {int(r[0]): r for r in rows}
                self._last_search_texts_read = len(row_map)
                for rid in wanted_ids:
                    row = row_map.get(rid)
                    if row is None:
                        continue
                    _, src, doc_id, text, ent_json, _, created_rev = row
                    try:
                        entities = tuple(str(e) for e in json.loads(ent_json))
                    except ValueError:
                        entities = ()
                    excerpt = _extract_best_window(text, focus, window_chars=window_chars)
                    if excl_low and excerpt.strip().casefold() in excl_low:
                        continue
                    rec = ColdRecord(int(rid), src, doc_id, text, entities, int(created_rev))
                    hits.append((score_by_id[rid], rec, excerpt))
                    if len(hits) >= top_k:
                        break
            else:
                hits = self.search_cold(
                    query,
                    missing_terms=missing_terms,
                    top_k=top_k,
                    max_chars=max_chars,
                    exclude_text=hot_context_text,
                )

        if not hits:
            return {"used": False, "block": "", "matched": 0, "promoted": 0, "sources": []}

        lines = ["[COLD ARCHIVE RECALL (checked long storage & promoted to hot memory)]"]
        used = len(lines[0]) + 1
        sources: list[str] = []
        promoted = 0
        with self._lock:
            for score, rec, excerpt in hits:
                row_txt = f"- [{rec.source} | score={score:.1f}] {excerpt}"
                if len(sources) > 0 and used + len(row_txt) + 1 > max_chars:
                    continue
                if not sources and len(row_txt) + 1 > max_chars:
                    row_txt = row_txt[: max(120, max_chars - 20)] + "..."
                lines.append(row_txt)
                used += len(row_txt) + 1
                sources.append(rec.source)
                if promote:
                    self.promote_to_hot(
                        excerpt,
                        source=f"promoted:{rec.source}",
                        priority=2.3,
                        rev=rev or rec.created_rev,
                        _commit=False,
                    )
                    promoted += 1

            if promoted:
                self._conn.commit()

            if not sources:
                return {"used": False, "block": "", "matched": 0, "promoted": 0, "sources": []}

            self._stats["cold_escalations"] += 1
            return {
                "used": True,
                "block": "\n".join(lines),
                "matched": len(sources),
                "promoted": promoted,
                "sources": sources,
            }

    def forget_entity(self, entity: str) -> int:
        if not entity or not entity.strip():
            return 0
        pattern = re.compile(rf"(?<!\w){re.escape(entity.strip())}(?!\w)", re.IGNORECASE)
        removed = 0
        with self._lock:
            dead_hot = [
                int(r[0])
                for r in self._conn.execute(
                    "SELECT id, text FROM hot_entries WHERE namespace = ?",
                    (self.namespace,),
                )
                if pattern.search(r[1])
            ]
            if dead_hot:
                placeholders = ",".join("?" for _ in dead_hot)
                self._conn.execute(f"DELETE FROM hot_entries WHERE id IN ({placeholders})", dead_hot)
                for did in dead_hot:
                    self._hot_cache.pop(did, None)
                removed += len(dead_hot)

            dead_cold = [
                int(r[0])
                for r in self._conn.execute(
                    "SELECT id, text FROM cold_records WHERE namespace = ?",
                    (self.namespace,),
                )
                if pattern.search(r[1])
            ]
            if dead_cold:
                placeholders = ",".join("?" for _ in dead_cold)
                self._conn.execute(
                    f"DELETE FROM cold_postings WHERE namespace = ? AND record_id IN ({placeholders})",
                    [self.namespace, *dead_cold],
                )
                if self._has_fts5:
                    for did in dead_cold:
                        row_t = self._conn.execute("SELECT text FROM cold_records WHERE id = ?", (did,)).fetchone()
                        if row_t is not None:
                            self._conn.execute("INSERT INTO cold_fts(cold_fts, rowid, text) VALUES ('delete', ?, ?)", (did, row_t[0]))
                self._conn.execute(f"DELETE FROM cold_records WHERE id IN ({placeholders})", dead_cold)
                removed += len(dead_cold)
            if removed:
                self._archive_rev += 1
                self._conn.commit()
                self._hydrate_unlocked()
        return removed

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM hot_entries WHERE namespace = ?", (self.namespace,))
            self._conn.execute("DELETE FROM cold_postings WHERE namespace = ?", (self.namespace,))
            if self._has_fts5:
                for rid, txt in self._conn.execute("SELECT id, text FROM cold_records WHERE namespace = ?", (self.namespace,)):
                    self._conn.execute("INSERT INTO cold_fts(cold_fts, rowid, text) VALUES ('delete', ?, ?)", (rid, txt))
            self._conn.execute("DELETE FROM cold_records WHERE namespace = ?", (self.namespace,))
            self._conn.commit()
            self._hot_cache.clear()
            self._hot_hash_to_id.clear()
            self._hot_low_by_id.clear()
            self._cold_hashes.clear()
            self._df.clear()
            self._probe_cache.clear()
            self._cold_search_cache.clear()
            self._parsed_meta_cache.clear()
            self._archive_rev += 1
            self._cold_count = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hot_entries": len(self._hot_cache),
                "cold_records": self._cold_count,
                "last_search_texts_read": self._last_search_texts_read,
                **self._stats,
            }

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                close_sqlite_conn(self._conn)
                self._conn = None
