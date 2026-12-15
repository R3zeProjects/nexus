"""Opt-in F04 S07: recent dialogue and current topic, not facts, rights, or intent pins."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from ._archive_io import access
from ._archive_types import ArchiveMismatch, guard, permission, require
from ._dialogue_archive import current, origins, resolve
from ._dialogue_index import Index, packed
from ._dialogue_policy import expand, extract_entities, merge, needs_context_expansion, render, target_pattern
from ._dialogue_values import (
    MAX_QUERY,
    MAX_TURNS,
    ROLES,
    DialogueSnapshot,
    DialogueTurn,
    Entity,
    Request,
    Row,
    SequenceConflict,
    bounded,
    hints,
)
from ._document_types import _number
from ._hot_reader import Reader
from ._hot_types import MAX_INT
from .archive import ColdArchive
from .intents import Origin

__all__ = [
    "DialogueSnapshot",
    "DialogueStore",
    "DialogueTurn",
    "Entity",
    "Request",
    "SequenceConflict",
    "extract_entities",
    "needs_context_expansion",
]
Check = Callable[[Request], bool]


def _archive(value):
    if type(value) is not ColdArchive:
        raise TypeError("ColdArchive required")


def _apply(state, req, reader, max_turns):
    origin = req.origin
    current(reader, origin, stored=False)
    fingerprint = guard("f04-dialogue-input-v1", req.action, packed(origin), req.extra_entities)
    if req.sequence < state.sequence:
        raise SequenceConflict("out-of-order dialogue input")
    if req.sequence == state.sequence:
        if state.fingerprint != fingerprint:
            raise SequenceConflict("sequence already belongs to another input")
        return next((r.row_id for r in state.rows if r.sequence == req.sequence), None)
    raw = reader.read(origin.reference)
    state.sequence = req.sequence
    state.fingerprint = fingerprint
    if not raw.strip():
        return None
    state.focus = merge(state.focus, origin, raw, req.extra_entities)
    if req.action == "touch_entities":
        return None
    state.serial += 1
    row = Row(state.serial, req.sequence, origin)
    state.rows = (*state.rows, row)[-2 * max_turns :]
    return row.row_id


def _snapshot(stream_id, state, reader, limit):
    rows = state.rows[-limit:] if limit else ()
    sources = [r.origin for r in (*rows, *state.focus)]
    texts = resolve(reader, sources)
    turns = tuple(r.project(texts[r.origin.reference]) for r in rows)
    require(all(t.text for t in turns))
    for e in state.focus:
        raw = texts[e.origin.reference]
        require(bool(raw.strip()) and (e.explicit or e.text in extract_entities(raw)))
    return DialogueSnapshot(stream_id, turns, state.focus)


@dataclass(frozen=True, slots=True, repr=False)
class DialogueStore:
    """One local stream bound to an owner, archive and namespace. No persistent connection."""

    _index: Index
    _archive: ColdArchive

    def __post_init__(self):
        if type(self._index) is not Index:
            raise TypeError("use DialogueStore.create or DialogueStore.open")
        _archive(self._archive)
        b = self._index.binding
        if (b.store_id, b.namespace) != (self._archive.store_id, self._archive.namespace):
            raise ArchiveMismatch("dialogue belongs to another archive")

    @classmethod
    def create(
        cls, path: str | Path, archive: ColdArchive, owner: str, *, max_turns: int = 8, timeout_ms: int = 5000
    ) -> DialogueStore:
        _archive(archive)
        _number("max_turns", max_turns, 1, MAX_TURNS)
        with access(archive._handle):
            return cls(Index.connect(path, archive, owner, max_turns, timeout_ms), archive)

    @classmethod
    def open(
        cls, path: str | Path, archive: ColdArchive, owner: str, *, timeout_ms: int = 5000
    ) -> DialogueStore:
        _archive(archive)
        with access(archive._handle):
            return cls(Index.connect(path, archive, owner, None, timeout_ms), archive)

    @property
    def stream_id(self) -> str:
        return self._index.binding.stream_id

    @property
    def max_turns(self) -> int:
        return self._index.binding.max_turns

    @contextmanager
    def _session(self, req: Request, check: Check | None, *, write: bool):
        if check is None:
            raise PermissionError("a current admission decision is required")
        if not callable(check):
            raise TypeError("check must be callable")
        permission(check(req))
        requests = [req]

        def recheck():
            for item in requests:
                permission(check(item))

        with (
            closing(Reader(self._archive._handle)) as reader,
            reader.snapshot(),
            self._index.operation(write=write, recheck=recheck) as saved,
        ):
            state = saved if write else replace(saved)
            previous = origins(state)
            for origin in previous:
                labels = tuple(e.text for e in state.focus if e.origin == origin and e.explicit)
                item = replace(req, origin=origin, sequence=None, extra_entities=labels)
                permission(check(item))
                requests.append(item)
            if req.action != "clear":
                visible = {o for o in previous if current(reader, o, stored=True)}
                state.rows = tuple(r for r in state.rows if r.origin in visible)
                state.focus = tuple(e for e in state.focus if e.origin in visible)
            yield state, reader

    def _submit(self, action, origin, sequence, extra_entities, retain, check):
        permission(retain)
        if type(origin) is not Origin:
            raise TypeError("dialogue origin required")
        _number("sequence", sequence, 1, MAX_INT)
        hints(extra_entities)
        allowed = ROLES if action == "record_turn" else ("document", "user")
        if origin.role not in allowed or (origin.role in ("system", "tool") and extra_entities):
            raise PermissionError("role cannot perform this dialogue operation")
        binding = self._index.binding
        k = origin.reference.key
        if (k.namespace, k.owner) != (binding.namespace, binding.owner):
            raise ArchiveMismatch("wrong dialogue origin scope")
        req = binding.request(action, origin=origin, sequence=sequence, extra_entities=extra_entities)
        with self._session(req, check, write=True) as (state, reader):
            return _apply(state, req, reader, self.max_turns)

    def record_turn(
        self,
        origin: Origin,
        *,
        sequence: int,
        extra_entities: tuple[str, ...] = (),
        retain: bool = False,
        check: Check | None = None,
    ) -> int | None:
        """Return a local row ID. Never synthesize a source event number from this ID."""
        return self._submit("record_turn", origin, sequence, extra_entities, retain, check)

    def touch_entities(
        self, origin: Origin, *, sequence: int, retain: bool = False, check: Check | None = None
    ) -> None:
        """Use an authorized document or user observation without adding dialogue."""
        self._submit("touch_entities", origin, sequence, (), retain, check)

    @contextmanager
    def _view(self, action, limit, check):
        if limit is None:
            limit = self.max_turns
        _number("limit", limit, 0, MAX_INT)
        req = self._index.binding.request(action)
        with self._session(req, check, write=False) as (state, reader):
            yield _snapshot(self.stream_id, state, reader, limit)

    def snapshot(self, *, limit: int | None = None, check: Check | None = None) -> DialogueSnapshot:
        with self._view("snapshot", limit, check) as view:
            return view

    def recent_turns(self, limit: int | None = None, *, check: Check | None = None) -> list[DialogueTurn]:
        with self._view("recent_turns", limit, check) as view:
            return list(view.recent_turns)

    def active_entities(self, *, check: Check | None = None) -> list[str]:
        with self._view("active_entities", 0, check) as view:
            return list(view.active_entities)

    def active_topic(self, *, check: Check | None = None) -> str:
        with self._view("active_topic", 0, check) as view:
            return view.active_topic

    def expand_query(self, query: str, *, check: Check | None = None) -> str:
        bounded(query, "query", MAX_QUERY)
        with self._view("expand_query", 0, check) as view:
            return expand(query, view.active_topic)

    def format_block(self, *, max_chars: int = 700, check: Check | None = None) -> str:
        _number("max_chars", max_chars, 0, MAX_INT)
        with self._view("format_block", 4, check) as view:
            return render(view, max_chars)

    def clear(self, *, check: Check | None = None) -> None:
        req = self._index.binding.request("clear")
        with self._session(req, check, write=True) as (state, _):
            state.rows = ()
            state.focus = ()

    def remove_entity(self, entity: str, *, check: Check | None = None) -> int:
        """Forget locally by literal name against full originals, never truncated snippets."""
        pattern = target_pattern(entity)
        req = self._index.binding.request("remove_entity", target=entity.strip())
        with self._session(req, check, write=True) as (state, reader):
            if pattern is None:
                return 0
            texts = resolve(reader, origins(state))
            drop = {ref for ref, text in texts.items() if pattern.search(text)}
            drop.update(e.origin.reference for e in state.focus if pattern.search(e.text))
            count = len(state.rows)
            state.rows = tuple(r for r in state.rows if r.origin.reference not in drop)
            state.focus = tuple(e for e in state.focus if e.origin.reference not in drop)
            return count - len(state.rows)
