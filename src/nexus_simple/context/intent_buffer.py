"""Persistent, query-adaptive buffer for user wishes, goals, and constraints."""
from __future__ import annotations

from dataclasses import dataclass
import re
import sqlite3
from threading import RLock
from typing import Sequence

from .._sqlite import close_sqlite_conn, configure_sqlite_conn

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{6}\b")
_FILE_REF_RE = re.compile(
    r"\b[A-Za-z0-9_.-]+\.(?:html|css|scss|js|jsx|ts|tsx|mjs|py|rs|go|cpp|cc|c|hpp|h|java|kt|cs|rb|php|sql|vue|svelte|md|json|yaml|yml|toml)\b"
)
_FENCE_OPEN_RE = re.compile(r"```[A-Za-z0-9_+-]*")
_QUOTED_OR_AFTER_COLON_RE = re.compile(r"(?:must say|say|brand must be|must be)\s*:\s*([^\n.;]+)", re.IGNORECASE)
_INTENT_CUE_RE = re.compile(
    r"\b(i want|i need|always|never|must|prefer|make sure|remember to|"
    r"хочу|нужно|всегда|никогда|обязательно|запомни|сделай так)\b",
    re.IGNORECASE | re.UNICODE,
)


@dataclass(frozen=True, slots=True)
class IntentEntry:
    intent_id: int
    text: str
    priority: float
    turn_id: int


def looks_like_user_intent(text: str) -> bool:
    """Return True if an utterance expresses a standing user wish, goal, or constraint."""
    return bool(text and len(text) <= 600 and _INTENT_CUE_RE.search(text))


class IntentBuffer:
    """SQLite-backed buffer of user goals/wishes with dynamic query-aware selection."""

    def __init__(self, db_path: str = ":memory:", *, namespace: str = "default") -> None:
        self.db_path = db_path
        self.namespace = namespace
        self._lock = RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        try:
            configure_sqlite_conn(self._conn, db_path=db_path, synchronous="NORMAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS user_intents ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "namespace TEXT NOT NULL, "
                "text TEXT NOT NULL, "
                "priority REAL NOT NULL DEFAULT 2.0, "
                "turn_id INTEGER NOT NULL DEFAULT 0)"
            )
            self._conn.commit()
        except BaseException:
            self._conn.close()
            raise

    def pin(self, text: str, *, priority: float = 2.0, turn_id: int = 0) -> int:
        """Store or update a user wish/goal in the buffer and return its ID."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("intent text must be non-empty")
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM user_intents WHERE namespace = ? AND text = ?",
                (self.namespace, cleaned),
            ).fetchone()
            if row is not None:
                intent_id = int(row[0])
                self._conn.execute(
                    "UPDATE user_intents SET priority = ?, turn_id = ? WHERE id = ?",
                    (float(priority), int(turn_id), intent_id),
                )
                self._conn.commit()
                return intent_id
            cur = self._conn.execute(
                "INSERT INTO user_intents (namespace, text, priority, turn_id) VALUES (?, ?, ?, ?)",
                (self.namespace, cleaned, float(priority), int(turn_id)),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list(self, *, limit: int = 100) -> list[IntentEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text, priority, turn_id FROM user_intents "
                "WHERE namespace = ? ORDER BY priority DESC, id DESC LIMIT ?",
                (self.namespace, int(limit)),
            ).fetchall()
        return [IntentEntry(int(r[0]), r[1], float(r[2]), int(r[3])) for r in rows]

    def remove(self, intent_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM user_intents WHERE id = ? AND namespace = ?",
                (int(intent_id), self.namespace),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def clear(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM user_intents WHERE namespace = ?", (self.namespace,))
            self._conn.commit()
            return int(cur.rowcount)

    def select_for_query_with_overflow(self, query: str, *, max_chars: int = 800) -> tuple[list[IntentEntry], int]:
        """Select query-relevant intents fitting within ``max_chars`` and report skipped overflow count."""
        if max_chars <= 0:
            entries = self.list(limit=200)
            return [], len(entries)
        entries = self.list(limit=200)
        if not entries:
            return [], 0
        q_terms = {t.casefold() for t in _TOKEN_RE.findall(query) if len(t) > 1}

        def _score(item: IntentEntry) -> tuple[float, int]:
            i_terms = {t.casefold() for t in _TOKEN_RE.findall(item.text) if len(t) > 1}
            overlap = len(q_terms & i_terms) / max(1, len(q_terms)) if q_terms else 0.0
            # Pinned priority (>=2.0) stays dominant; lexical relevance breaks ties & promotes matching wishes.
            return (item.priority + overlap * 1.5, item.intent_id)

        ranked = sorted(entries, key=_score, reverse=True)
        selected: list[IntentEntry] = []
        overflow = 0
        used = 0
        for item in ranked:
            cost = len(item.text) + 4
            if selected and used + cost > max_chars:
                overflow += 1
                continue
            if not selected and cost > max_chars:
                overflow += 1
                continue
            selected.append(item)
            used += cost
        # Present in chronological insertion order for coherent prompt reading.
        selected.sort(key=lambda e: e.intent_id)
        return selected, overflow

    def select_for_query(self, query: str, *, max_chars: int = 800) -> list[IntentEntry]:
        """Dynamically select pinned/query-relevant user wishes fitting within ``max_chars``."""
        selected, _ = self.select_for_query_with_overflow(query, max_chars=max_chars)
        return selected

    def format_block(self, query: str, *, max_chars: int = 800) -> str:
        """Render selected user intents as a compact prompt section."""
        chosen = self.select_for_query(query, max_chars=max_chars)
        if not chosen:
            return ""
        lines = ["[USER INTENT BUFFER (standing wishes & constraints)]"]
        lines.extend(f"- {item.text}" for item in chosen)
        return "\n".join(lines)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                close_sqlite_conn(self._conn)
                self._conn = None


def extract_intent_markers(entries: Sequence[IntentEntry]) -> list[str]:
    """Extract verifiable literal markers (colors, filenames, explicit phrases) from intents."""
    markers: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        cleaned = val.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            markers.append(cleaned)

    for entry in entries:
        for color in _HEX_COLOR_RE.findall(entry.text):
            _add(color)
        for fname in _FILE_REF_RE.findall(entry.text):
            _add(fname)
        for m in _QUOTED_OR_AFTER_COLON_RE.finditer(entry.text):
            phrase = m.group(1).strip().rstrip(".")
            if 2 <= len(phrase) <= 80:
                _add(phrase)
    return markers


def find_response_issues(
    response_text: str,
    entries: Sequence[IntentEntry],
    *,
    required_terms: Sequence[str] = (),
) -> list[str]:
    """Detect missing standing markers or truncated HTML in an LLM response."""
    issues: list[str] = []
    text = (response_text or "").strip()
    if not text:
        return ["empty response"]
    low = text.lower()
    if ("<!doctype html" in low or "<html" in low) and "</html>" not in low:
        issues.append("missing closing </html> tag (truncated HTML)")
    if len(_FENCE_OPEN_RE.findall(text)) % 2 == 1:
        issues.append("unclosed markdown code block ``` (truncated code)")

    checks = list(extract_intent_markers(entries))
    for term in required_terms:
        if term and term.strip() and term.casefold() not in {c.casefold() for c in checks}:
            checks.append(term.strip())

    for marker in checks:
        if marker.lower() not in low:
            issues.append(f"missing required constraint: {marker}")
    return issues
