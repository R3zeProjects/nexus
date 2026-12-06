"""Tiered Hot/Cold Context Manager: compact fast Hot tier + full Cold archive with auto-escalation & promotion."""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
import re
import sqlite3
from threading import RLock
from typing import Any, Sequence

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

_STOP_FOCUS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "what", "which", "when", "where",
    "who", "how", "why", "are", "was", "were", "does", "did", "can", "could", "should",
    "would", "will", "into", "using", "only", "all", "any", "each", "must", "need", "want",
    "make", "sure", "write", "create", "build", "implement", "module", "code", "file",
    "class", "function", "method", "return", "true", "false", "none", "null", "unknown",
    "complete", "self", "contained", "strictly", "matching", "every", "requirement",
    "behavior", "type", "types", "export", "exported", "pure", "engine", "ui", "component",
    "what", "were", "have", "has", "also", "then", "than", "more", "some", "your",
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


def extract_focus_terms(query: str, *, max_terms: int = 24) -> list[str]:
    """Extract high-signal identifiers, entities, literals, and stemmed RU/EN terms from a query."""
    src = (query or "").strip()
    if not src:
        return []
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
    return out[:max_terms]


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
        self._cold_hashes: set[str] = set()
        self._df: Counter[str] = Counter()
        self._cold_count = 0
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
        self._cold_count = 0

        for ch, tok_json in self._conn.execute(
            "SELECT content_hash, tokens_json FROM cold_records WHERE namespace = ?",
            (self.namespace,),
        ):
            self._cold_hashes.add(ch)
            self._cold_count += 1
            try:
                toks = json.loads(tok_json)
            except ValueError:
                toks = []
            for tok in set(toks):
                self._df[str(tok)] += 1

        rows = self._conn.execute(
            "SELECT id, source, text, priority, hits, created_rev, last_hit_rev "
            "FROM hot_entries WHERE namespace = ? ORDER BY priority DESC, hits DESC, last_hit_rev DESC, id DESC LIMIT ?",
            (self.namespace, self.hot_limit),
        ).fetchall()
        for r in rows:
            entry = HotEntry(int(r[0]), r[1], r[2], float(r[3]), int(r[4]), int(r[5]), int(r[6]))
            self._hot_cache[entry.entry_id] = entry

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
            self._conn.commit()
            self._cold_hashes.add(ch)
            self._cold_count += 1
            for tok in tok_set:
                self._df[tok] += 1
            return int(cur.lastrowid)

    def record_cold_many(
        self,
        items: Sequence[tuple[str, str, str]],
        *,
        rev: int = 0,
    ) -> int:
        """Batch-archive ``(text, source, doc_id)`` records into Cold Storage in a single transaction."""
        if not items:
            return 0
        rows_to_insert: list[tuple[Any, ...]] = []
        new_toks: list[str] = []
        with self._lock:
            for raw_text, src, doc_id in items:
                cleaned = (raw_text or "").strip()
                if not cleaned:
                    continue
                ch = self._hash(cleaned)
                if ch in self._cold_hashes:
                    continue
                self._cold_hashes.add(ch)
                entities = extract_entities(cleaned, max_items=12)
                tok_set = sorted(set(_lang_terms(cleaned)))
                new_toks.extend(tok_set)
                rows_to_insert.append((
                    self.namespace,
                    ch,
                    src or "turn",
                    doc_id or "",
                    cleaned,
                    json.dumps(entities, ensure_ascii=False),
                    json.dumps(tok_set, ensure_ascii=False),
                    int(rev),
                ))
            if not rows_to_insert:
                return 0
            self._conn.executemany(
                "INSERT INTO cold_records "
                "(namespace, content_hash, source, doc_id, text, entities_json, tokens_json, created_rev) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows_to_insert,
            )
            self._conn.commit()
            self._cold_count += len(rows_to_insert)
            for tok in new_toks:
                self._df[tok] += 1
            return len(rows_to_insert)

    def promote_to_hot(
        self,
        text: str,
        *,
        source: str = "cold_promoted",
        priority: float = 2.0,
        rev: int = 0,
        max_snippet_chars: int = 900,
    ) -> int:
        """Promote a compact verified nugget into Hot Context, evicting low-utility items if full."""
        cleaned = (text or "").strip()
        if not cleaned:
            return 0
        if len(cleaned) > max_snippet_chars:
            cleaned = _extract_best_window(cleaned, extract_focus_terms(cleaned, max_terms=10), window_chars=max_snippet_chars)
        ch = self._hash(cleaned)
        with self._lock:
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
                self._conn.commit()
                entry = HotEntry(eid, source, cleaned, new_prio, hits, int(rev), int(rev))
                self._hot_cache[eid] = entry
                self._hot_cache.move_to_end(eid)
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

            # Evict excess lowest-utility hot items back to cold-only archive.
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
                        self._hot_cache.pop(dead_id, None)
                    self._stats["hot_evictions"] += len(to_remove)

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
                low = entry.text.casefold()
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
                for e in chosen:
                    updated = HotEntry(e.entry_id, e.source, e.text, e.priority, e.hits + 1, e.created_rev, int(rev or e.last_hit_rev))
                    self._hot_cache[e.entry_id] = updated
                    self._hot_cache.move_to_end(e.entry_id)
                    self._conn.execute(
                        "UPDATE hot_entries SET hits = ?, last_hit_rev = ? WHERE id = ?",
                        (updated.hits, updated.last_hit_rev, e.entry_id),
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

    def search_cold(
        self,
        query: str,
        *,
        missing_terms: Sequence[str] = (),
        top_k: int = 4,
        max_chars: int = 2400,
        exclude_text: str = "",
    ) -> list[tuple[float, ColdRecord, str]]:
        """Search full Cold Storage via IDF + identifier + entity overlap and extract clean excerpts."""
        if top_k < 1 or max_chars <= 0:
            return []
        focus = extract_focus_terms(query, max_terms=24)
        for mt in missing_terms:
            if mt and mt.casefold() not in {f.casefold() for f in focus}:
                focus.insert(0, mt)
        q_stems = {t.casefold() for t in _lang_terms(" ".join([query, *missing_terms]))}
        focus_low = [f.casefold() for f in focus]

        with self._lock:
            self._stats["cold_searches"] += 1
            if self._cold_count == 0:
                return []
            rows = self._conn.execute(
                "SELECT id, source, doc_id, text, entities_json, tokens_json, created_rev "
                "FROM cold_records WHERE namespace = ? ORDER BY created_rev DESC, id DESC",
                (self.namespace,),
            ).fetchall()

            n_docs = max(1, self._cold_count)
            scored: list[tuple[float, ColdRecord, str]] = []
            excl_low = exclude_text.casefold() if exclude_text else ""
            for rid, src, doc_id, text, ent_json, tok_json, created_rev in rows:
                if excl_low and len(text) <= 700 and text.strip().casefold() in excl_low:
                    continue
                low_txt = text.casefold()
                try:
                    rec_toks = set(json.loads(tok_json))
                    entities = tuple(str(e) for e in json.loads(ent_json))
                except ValueError:
                    rec_toks = set(_lang_terms(text))
                    entities = ()

                overlap_stems = q_stems & rec_toks
                score = 0.0
                for term in overlap_stems:
                    df = max(1, self._df.get(term, 1))
                    score += math.log(1.0 + n_docs / df)

                focus_hits = 0
                for ft in focus_low:
                    if ft in low_txt:
                        focus_hits += 1
                        weight = 2.4 if ("_" in ft or "." in ft or any(c.isdigit() for c in ft)) else 1.1
                        score += weight
                missing_hits = 0
                for mt in missing_terms:
                    if mt and mt.casefold() in low_txt:
                        missing_hits += 1
                        score += 2.5

                # Require either >=2 distinct overlapping terms/focus tokens OR a strong rare score/identifier match
                if score <= 0.0 or (len(overlap_stems) + focus_hits + missing_hits < 2 and score < 4.5):
                    continue
                rec = ColdRecord(int(rid), src, doc_id, text, entities, int(created_rev))
                excerpt = _extract_best_window(text, focus, window_chars=min(950, max_chars))
                if excl_low and excerpt.strip().casefold() in excl_low:
                    continue
                scored.append((score, rec, excerpt))

        scored.sort(key=lambda item: (item[0], item[1].created_rev, item[1].record_id), reverse=True)
        return scored[:top_k]

    def assess_sufficiency(
        self,
        query: str,
        hot_context_text: str,
        *,
        retrieval_mode: str = "",
        trimmed: bool = False,
        intent_overflow: int = 0,
    ) -> CoverageReport:
        """Determine whether Hot Context covers the full query or if Cold Archive needs checking."""
        focus = extract_focus_terms(query, max_terms=18)
        with self._lock:
            has_cold = self._cold_count > 0
        if not has_cold:
            return CoverageReport(True, 1.0, tuple(focus), (), 0, "cold_empty")

        hot_low = (hot_context_text or "").casefold()
        present = [t for t in focus if t.casefold() in hot_low]
        missing = [t for t in focus if t.casefold() not in hot_low]
        cov = len(present) / max(1, len(focus)) if focus else 1.0

        # Probe whether Cold Archive actually holds records containing any missing focus terms.
        cold_hits = self.search_cold(query, missing_terms=missing, top_k=3, max_chars=1200, exclude_text=hot_context_text) if (missing or retrieval_mode == "miss" or trimmed or intent_overflow > 0) else []

        if intent_overflow > 0 and cold_hits:
            return CoverageReport(False, cov, tuple(focus), tuple(missing), len(cold_hits), "intent_overflow")
        if retrieval_mode == "miss" and cold_hits:
            return CoverageReport(False, cov, tuple(focus), tuple(missing), len(cold_hits), "hot_miss_cold_hit")
        if trimmed and cold_hits:
            return CoverageReport(False, cov, tuple(focus), tuple(missing), len(cold_hits), "hot_trimmed_cold_hit")
        if missing and cold_hits and cov < 0.72:
            return CoverageReport(False, cov, tuple(focus), tuple(missing), len(cold_hits), "low_hot_coverage")
        return CoverageReport(True, cov, tuple(focus), tuple(missing), len(cold_hits), "hot_sufficient")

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
    ) -> dict[str, Any]:
        """Retrieve missing details from Cold Storage and promote them into Hot Memory."""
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
                )
                promoted += 1

        if not sources:
            return {"used": False, "block": "", "matched": 0, "promoted": 0, "sources": []}

        with self._lock:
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
                self._conn.execute(f"DELETE FROM cold_records WHERE id IN ({placeholders})", dead_cold)
                removed += len(dead_cold)
            if removed:
                self._conn.commit()
                self._hydrate_unlocked()
        return removed

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM hot_entries WHERE namespace = ?", (self.namespace,))
            self._conn.execute("DELETE FROM cold_records WHERE namespace = ?", (self.namespace,))
            self._conn.commit()
            self._hot_cache.clear()
            self._cold_hashes.clear()
            self._df.clear()
            self._cold_count = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hot_entries": len(self._hot_cache),
                "cold_records": self._cold_count,
                **self._stats,
            }

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                close_sqlite_conn(self._conn)
                self._conn = None
