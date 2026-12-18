"""Persistent conversational working memory for topic tracking and coreference."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import sqlite3
from threading import RLock

from .._sqlite import close_sqlite_conn, configure_sqlite_conn

_ENTITY_RE = re.compile(
    r"\b(?:"
    r"[A-Z][A-Za-z0-9_-]{1,}(?:\s+[A-Z0-9][A-Za-z0-9_-]{0,})*"
    r"|[А-ЯЁ][А-ЯЁа-яё0-9_-]{2,}(?:\s+[А-ЯЁ0-9][А-ЯЁа-яё0-9_-]{1,})*"
    r"|[a-z]+_[a-z0-9_]+"
    r")\b"
)
_FOLLOWUP_RE = re.compile(
    r"\b(it|its|this|that|they|their|them|there|same|above|previous|earlier|limit|rule|continue|"
    r"он|она|оно|они|его|него|её|ее|неё|нее|нему|ней|ним|ними|них|им|их|"
    r"это|этот|эта|этого|этой|этих|этом|там|туда|тут|дальше|продолжи|добавь|измени|"
    r"исправь|почини|улучши|покажи|объясни|подробнее|почему|зачем|выше|ранее|прошл\w*|"
    r"такой|такая|такие|таком|именно|кстати|теперь)\b",
    re.IGNORECASE | re.UNICODE,
)
_STOP_ENTITIES = frozenset({
    "The", "This", "That", "These", "Those", "It", "Its", "He", "His", "Him", "She", "Her",
    "They", "Their", "Them", "We", "Our", "Us", "You", "Your", "There", "Here", "What",
    "Where", "When", "Which", "Who", "Whom", "Whose", "How", "Why", "Now", "Let", "Yes", "No",
    "Ok", "Okay", "Please", "Wait", "Right", "Sure", "Well", "Note", "Noted", "Keep", "Check",
    "Switch", "Focus", "Inspect", "Return", "Build", "Make", "Create", "Generate", "Include",
    "Follow", "Remember", "Always", "Never", "Does", "Did", "Do", "Is", "Are", "Was", "Were",
    "Can", "Could", "Would", "Should", "May", "Might", "Will", "Answer", "Question", "Unknown",
    "UNKNOWN", "Dr", "Mr", "Mrs", "Ms", "Prof", "HTML", "HTML5", "CSS", "JSON", "SQL", "MHz",
    "KHz", "kHz", "GHz", "Hz", "ms", "KB", "MB", "GB", "TB",
    "Что", "Где", "Когда", "Как", "Почему", "Зачем", "Какой", "Какая", "Какие", "Какое", "Какого",
    "Сделай", "Создай", "Добавь", "Запомни", "Продолжи", "Исправь", "Почини", "Улучши", "Покажи",
    "Объясни", "Проверь", "Запусти", "Выгрузи", "Сохрани", "Удали", "Открой", "Напиши", "Расскажи",
    "Посмотри", "Найди", "Собери", "Выполни", "Измени", "Подключи", "Включи", "Выключи", "Убери",
    "Да", "Нет", "Ок", "Ладно", "Привет", "Здравствуйте", "Спасибо", "Пожалуйста", "Хорошо",
    "Также", "Кроме", "Потом", "Затем", "Теперь", "Сейчас", "Нужно", "Надо", "Можно", "Будет",
    "Здесь", "Там", "Тут", "Вот", "Если", "Чтобы", "Пока", "После", "Перед", "Через", "Для",
    "При", "Без", "Про", "Все", "Всё", "Этот", "Эта", "Это", "Эти", "Этом", "Этой", "Этих",
    "Мой", "Моя", "Мои", "Моё", "Наш", "Наша", "Наши", "Наше", "Ваш", "Ваша", "Ваши",
    "Его", "Её", "Их", "Она", "Оно", "Они", "Мы", "Вы", "Он", "Ты", "Тоже", "Только",
    "Пользователь", "Ассистент", "Ответ", "Вопрос", "Итог", "Результат", "Ошибка", "Успешно",
    "User", "Assistant", "System", "Result", "Error", "Summary", "Recent",
})
_GENERIC_SINGLE_STARTS = frozenset({
    "A", "An", "As", "At", "By", "For", "From", "In", "Into", "Of", "On", "Or", "So", "To",
    "With", "Without", "After", "Before", "During", "Until", "While", "Then", "Here", "There",
    "Good", "Great", "Fine", "Sorry", "Thanks", "Thank", "Hello", "Hi", "Hey", "Got", "Understood",
    "Everything", "Nothing", "Something", "Anything", "Someone", "Anyone", "Also", "Only", "Both",
    "Each", "Every", "Many", "Most", "Some", "Such", "Very", "Much", "More", "Less", "Just",
    "Still", "Even", "Often", "Today", "Tomorrow", "Yesterday", "Alright", "Instead",
    "Давай", "Попробуй", "Смотри", "Понял", "Ясно", "Отлично", "Готово", "Конечно", "Сначала",
    "Далее", "Ниже", "Выше", "Ранее", "Сегодня", "Завтра", "Вчера", "Обычно", "Иногда", "Кстати",
})
_SENTENCE_BREAK_RE = re.compile(r"[.!?\n\r]+\s*$")
_STOP_ENTITIES_FOLDED = frozenset(s.casefold() for s in _STOP_ENTITIES)


@dataclass(frozen=True, slots=True)
class DialogueTurn:
    """Single stored dialogue turn in working memory."""

    turn_id: int
    role: str
    text: str


def _is_meaningful_entity(cand: str, prefix: str) -> bool:
    """Return True if candidate looks like a genuine entity or identifier rather than sentence chrome."""
    if len(cand) < 2 or cand in _STOP_ENTITIES or cand.casefold() in _STOP_ENTITIES_FOLDED:
        return False
    if " " not in cand:
        if any(c.isdigit() or c in "-_" for c in cand):
            return True
        if any(c.isupper() for c in cand[1:]):
            return True
        at_sentence_start = (not prefix.strip()) or bool(_SENTENCE_BREAK_RE.search(prefix))
        if at_sentence_start and (cand in _GENERIC_SINGLE_STARTS or not cand.isascii()):
            return False
    return True


def extract_entities(text: str, *, max_items: int = 6) -> list[str]:
    """Extract likely named entities / technical identifiers from a text."""
    source = text or ""
    found: list[str] = []
    seen: set[str] = set()
    for match in _ENTITY_RE.finditer(source):
        cand = match.group(0).strip()
        # Trim leading stop-word determiner/honorific if merged into a span (e.g. "Dr Kirov" -> "Kirov").
        parts = cand.split()
        while parts and parts[0] in _STOP_ENTITIES:
            parts.pop(0)
        while parts and parts[-1] in _STOP_ENTITIES:
            parts.pop()
        if not parts:
            continue
        cand = " ".join(parts)
        prefix = source[: match.start()]
        if not _is_meaningful_entity(cand, prefix):
            continue
        key = cand.casefold()
        if key not in seen:
            seen.add(key)
            found.append(cand)
            if len(found) >= max_items:
                break
    return found


def needs_context_expansion(query: str) -> bool:
    """Return True if query uses pronouns/ellipses or is too short to stand alone."""
    cleaned = (query or "").strip()
    if not cleaned:
        return False
    return bool(_FOLLOWUP_RE.search(cleaned)) or len(cleaned.split()) <= 5


class WorkingMemory:
    """SQLite-backed rolling working memory: recent dialogue + active topic entities."""

    def __init__(self, db_path: str = ":memory:", *, namespace: str = "default", max_turns: int = 8) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.db_path = db_path
        self.namespace = namespace
        self.max_turns = max_turns
        self._lock = RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._entities_cache: list[str] = []
        self._topic_cache: str = ""
        try:
            configure_sqlite_conn(self._conn, db_path=db_path, synchronous="NORMAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS dialogue_turns ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "namespace TEXT NOT NULL, "
                "role TEXT NOT NULL, "
                "text TEXT NOT NULL)"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS working_state ("
                "namespace TEXT PRIMARY KEY, "
                "active_topic TEXT NOT NULL DEFAULT '', "
                "entities_json TEXT NOT NULL DEFAULT '[]')"
            )
            self._conn.commit()
            self._hydrate_state_unlocked()
        except BaseException:
            self._conn.close()
            raise

    def _hydrate_state_unlocked(self) -> None:
        row = self._conn.execute(
            "SELECT active_topic, entities_json FROM working_state WHERE namespace = ?",
            (self.namespace,),
        ).fetchone()
        if not row:
            self._topic_cache = ""
            self._entities_cache = []
            return
        self._topic_cache = str(row[0] or "")
        try:
            data = json.loads(row[1])
            self._entities_cache = [str(x) for x in data if isinstance(x, str)]
        except ValueError:
            self._entities_cache = []

    def _merge_entities_unlocked(self, new_entities: list[str]) -> tuple[list[str], str]:
        old_entities = self._entities_cache
        if not new_entities:
            return list(old_entities), self._topic_cache
        merged = list(new_entities)
        seen = {e.casefold() for e in merged}
        for old in old_entities:
            if old.casefold() not in seen:
                merged.append(old)
                seen.add(old.casefold())
        merged = merged[:8]
        return merged, merged[0]

    def record_turn(self, role: str, text: str, *, extra_entities: list[str] | None = None) -> None:
        """Persist a dialogue turn and refresh active entities/topic."""
        cleaned = (text or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._conn.execute(
                "INSERT INTO dialogue_turns (namespace, role, text) VALUES (?, ?, ?)",
                (self.namespace, role, cleaned[:1200]),
            )
            self._conn.execute(
                "DELETE FROM dialogue_turns WHERE namespace = ? AND id NOT IN ("
                "SELECT id FROM dialogue_turns WHERE namespace = ? ORDER BY id DESC LIMIT ?)",
                (self.namespace, self.namespace, self.max_turns * 2),
            )
            current_topic = self._load_topic_unlocked()
            # User turns and explicit extra_entities drive topic switches; assistant replies only backfill if empty.
            if role == "assistant" and current_topic and not extra_entities:
                new_entities: list[str] = []
            else:
                new_entities = extract_entities(cleaned)
            if extra_entities:
                for e in extra_entities:
                    stripped = e.strip()
                    if stripped and stripped not in new_entities:
                        new_entities.insert(0, stripped)
            entities, topic = self._merge_entities_unlocked(new_entities)
            self._entities_cache = list(entities)
            self._topic_cache = topic
            self._conn.execute(
                "INSERT OR REPLACE INTO working_state (namespace, active_topic, entities_json) VALUES (?, ?, ?)",
                (self.namespace, topic, json.dumps(entities, ensure_ascii=False)),
            )
            self._conn.commit()

    def touch_entities(self, text: str) -> None:
        """Update active topic/entities from an ingested fact without adding dialogue history."""
        new_entities = extract_entities(text)
        if not new_entities:
            return
        with self._lock:
            merged, topic = self._merge_entities_unlocked(new_entities)
            if merged == self._entities_cache and topic == self._topic_cache:
                return
            self._entities_cache = list(merged)
            self._topic_cache = topic
            self._conn.execute(
                "INSERT OR REPLACE INTO working_state (namespace, active_topic, entities_json) VALUES (?, ?, ?)",
                (self.namespace, topic, json.dumps(merged, ensure_ascii=False)),
            )
            self._conn.commit()

    def _load_entities_unlocked(self) -> list[str]:
        return list(self._entities_cache)

    def _load_topic_unlocked(self) -> str:
        return self._topic_cache

    def active_entities(self) -> list[str]:
        with self._lock:
            return self._load_entities_unlocked()

    def active_topic(self) -> str:
        with self._lock:
            return self._load_topic_unlocked()

    def recent_turns(self, limit: int | None = None) -> list[DialogueTurn]:
        k = self.max_turns if limit is None else max(1, int(limit))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, text FROM dialogue_turns WHERE namespace = ? ORDER BY id DESC LIMIT ?",
                (self.namespace, k),
            ).fetchall()
        rows.reverse()
        return [DialogueTurn(int(r[0]), r[1], r[2]) for r in rows]

    def expand_query(self, query: str) -> str:
        """Enrich follow-up / anaphoric queries with the active topic entity for accurate retrieval."""
        cleaned = (query or "").strip()
        if not cleaned or not needs_context_expansion(cleaned):
            return cleaned
        # If the query already names an explicit entity, local pronouns bind to it rather than older turns.
        if extract_entities(cleaned, max_items=1):
            return cleaned
        with self._lock:
            entities = self._load_entities_unlocked()
            topic = self._load_topic_unlocked()
        if not entities and not topic:
            return cleaned
        low = cleaned.casefold()
        candidates = [topic] + [e for e in entities if e != topic] if topic else list(entities)
        add_ents: list[str] = []
        for ent in candidates:
            if ent and ent.casefold() not in low:
                add_ents.append(ent)
                if len(add_ents) >= 2:
                    break
        if add_ents:
            return f"{cleaned} ({', '.join(add_ents)})"
        return cleaned

    def remove_entity(self, entity: str) -> int:
        """Remove an entity from active entities and purge recent turns mentioning it."""
        target = (entity or "").strip()
        if not target:
            return 0
        pattern = re.compile(rf"(?<!\w){re.escape(target)}(?!\w)", re.IGNORECASE)
        with self._lock:
            entities = [e for e in self._load_entities_unlocked() if not pattern.search(e)]
            topic = entities[0] if entities else ""
            self._entities_cache = list(entities)
            self._topic_cache = topic
            self._conn.execute(
                "INSERT OR REPLACE INTO working_state (namespace, active_topic, entities_json) VALUES (?, ?, ?)",
                (self.namespace, topic, json.dumps(entities, ensure_ascii=False)),
            )
            rows = self._conn.execute(
                "SELECT id, text FROM dialogue_turns WHERE namespace = ?",
                (self.namespace,),
            ).fetchall()
            drop_ids = [int(r[0]) for r in rows if pattern.search(r[1])]
            if drop_ids:
                placeholders = ",".join("?" * len(drop_ids))
                self._conn.execute(f"DELETE FROM dialogue_turns WHERE id IN ({placeholders})", drop_ids)
            self._conn.commit()
            return len(drop_ids)

    def format_block(self, *, max_chars: int = 700) -> str:
        """Render active topic and recent conversation turns within ``max_chars``."""
        if max_chars <= 0:
            return ""
        with self._lock:
            entities = self._load_entities_unlocked()
            turns = self.recent_turns(limit=4)
        if not entities and not turns:
            return ""
        lines = ["[ACTIVE CONVERSATION CONTEXT]"]
        if entities:
            lines.append(f"Active topic/entities: {', '.join(entities[:4])}")
        used = sum(len(ln) + 1 for ln in lines)
        turn_lines: list[str] = []
        for t in reversed(turns):
            snippet = t.text if len(t.text) <= 140 else (t.text[:137] + "...")
            line = f"- {t.role}: {snippet}"
            if used + len(line) + 1 > max_chars:
                break
            turn_lines.append(line)
            used += len(line) + 1
        turn_lines.reverse()
        lines.extend(turn_lines)
        if len(lines) == 1:
            return ""
        return "\n".join(lines)

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM dialogue_turns WHERE namespace = ?", (self.namespace,))
            self._conn.execute("DELETE FROM working_state WHERE namespace = ?", (self.namespace,))
            self._conn.commit()
            self._entities_cache.clear()
            self._topic_cache = ""

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                close_sqlite_conn(self._conn)
                self._conn = None
