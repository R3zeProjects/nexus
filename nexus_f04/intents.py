"""Opt-in F04 S06. Active intent rules are distinct from archived texts or hot quotes."""

from __future__ import annotations

import hashlib
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import _archive_records
from ._archive_io import access
from ._archive_types import ArchiveMismatch, permission, require
from ._document_types import _number
from ._hot_reader import Reader
from ._hot_types import MAX_INT, MAX_SLOTS, weight
from ._intent_registry import Registry, Rule, State
from ._intent_values import (
    HEADER,
    MAX_AUTO,
    MAX_RULE,
    Check,
    IntentEntry,
    Origin,
    Rank,
    Request,
    check_query,
    choose,
    lexical_order,
    looks_like_user_intent,
)
from .archive import ColdArchive
from .bounds import _check
from .documents import DigestCollision, ReferenceMismatch

__all__ = [
    "IntentEntry",
    "IntentStore",
    "Origin",
    "Request",
    "lexical_order",
    "looks_like_user_intent",
]


def _digest(cleaned):
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def _archive(value):
    if type(value) is not ColdArchive:
        raise TypeError("ColdArchive required")


def _visible(reader, rule):
    ref = rule.origin.reference
    length = reader.current_length(ref)
    if length is None:
        # Only a genuinely newer version may silently retire a stored rule.
        k = ref.key
        row = reader.connection.execute(
            "SELECT MAX(version) FROM f04_versions WHERE ns=? AND owner=? AND doc_id=?",
            (k.namespace, k.owner, k.doc_id),
        ).fetchone()
        require(type(row[0]) is int and row[0] > k.version)
        return False
    require(0 < length <= (MAX_AUTO if rule.automatic else MAX_RULE))
    return True


def _entry(reader, rule):
    text = reader.read(rule.origin.reference).strip()
    require(bool(text) and _digest(text) == rule.label_hash)
    return IntentEntry(rule.intent_id, text, rule.priority, rule.origin, rule.automatic)


def _project(reader, rules):
    """S04 authenticates the whole batch. Never restore it once for every rule."""
    if len(rules) < 2:
        return [_entry(reader, r) for r in rules]
    scope = rules[0].origin.reference.key
    pending = {(r.origin.reference.key.doc_id, r.origin.reference.key.version): r for r in rules}
    require(len(pending) == len(rules))
    db, h = reader.connection, reader.handle
    docs = [key[0] for key in pending]
    placeholders = ",".join("?" for _ in docs)
    rows = db.execute(
        "SELECT doc_id, version, batch_id FROM f04_positions "
        "WHERE ns=? AND owner=? AND doc_id IN (" + placeholders + ") ORDER BY batch_id,ordinal",
        (scope.namespace, scope.owner, *docs),
    )
    batches = {}
    with closing(rows):
        for doc, version, batch in rows:
            rule = pending.pop((doc, version), None)
            if rule is not None:
                batches.setdefault(batch, []).append(rule)
                if not pending:
                    break
    require(not pending)
    projected = {}
    for batch, members in batches.items():
        receipt = _archive_records.lookup(db, h, batch)
        require(receipt is not None)
        snapshot = _archive_records.load(db, h, receipt)
        for rule in members:
            projected[rule.intent_id] = _entry(snapshot, rule)
        del snapshot
    return [projected[r.intent_id] for r in rules]


def _save(state: State, reader, request, admit, capacity):
    origin = request.origin
    ref = origin.reference
    length = reader.current_length(ref)
    if length is None:
        raise ReferenceMismatch("origin not present or superseded")
    turn = origin.turn_id
    if request.automatic and turn <= state.last_turn:
        if turn == state.last_turn:
            for rule in state.rules.values():
                if rule.automatic and rule.origin == origin:
                    admit(rule)
                    _entry(reader, rule)
                    return rule.intent_id
        return None

    state.last_turn = max(state.last_turn, turn)
    if request.automatic and length > MAX_AUTO:
        return None
    _check("intent_chars", MAX_RULE, length)
    raw = reader.read(ref)
    if request.automatic and not looks_like_user_intent(raw):
        return None
    text = raw.strip()
    if not text:
        raise ValueError("intent must be non-empty")
    digest = _digest(text)
    prior = None
    for rid, rule in tuple(state.rules.items()):
        if not _visible(reader, rule):
            admit(rule)
            del state.rules[rid]
        elif rule.label_hash == digest:
            admit(rule)
            if _entry(reader, rule).text != text:
                raise DigestCollision("intent text digest collision")
            prior = rule

    if prior is None:
        _check("intent_capacity", capacity, len(state.rules) + 1)
        _check("intent_id", MAX_INT, state.serial + 1)
        state.serial += 1
        rid = state.serial
    else:
        rid = prior.intent_id
        if request.automatic and not prior.automatic:
            return rid
    state.rules[rid] = Rule(rid, digest, origin, request.automatic, request.priority)
    return rid


@dataclass(frozen=True, slots=True, repr=False)
class IntentStore:
    """One explicit owner and local file generation. No retained database connections."""

    _registry: Registry
    _archive: ColdArchive

    def __post_init__(self):
        if type(self._registry) is not Registry:
            raise TypeError("use IntentStore.create or IntentStore.open")
        _archive(self._archive)
        b = self._registry.binding
        if (b.store_id, b.namespace) != (self._archive.store_id, self._archive.namespace):
            raise ArchiveMismatch("registry bound to another archive")

    @classmethod
    def create(
        cls,
        path: str | Path,
        archive: ColdArchive,
        owner: str,
        *,
        capacity: int = MAX_SLOTS,
        timeout_ms: int = 5000,
    ) -> IntentStore:
        _archive(archive)
        _number("capacity", capacity, 1, MAX_SLOTS)
        with access(archive._handle):
            return cls(Registry.connect(path, archive, owner, capacity, timeout_ms), archive)

    @classmethod
    def open(
        cls, path: str | Path, archive: ColdArchive, owner: str, *, timeout_ms: int = 5000
    ) -> IntentStore:
        _archive(archive)
        with access(archive._handle):
            return cls(Registry.connect(path, archive, owner, None, timeout_ms), archive)

    @property
    def registry_id(self) -> str:
        return self._registry.binding.registry_id

    @property
    def capacity(self) -> int:
        return self._registry.binding.capacity

    @contextmanager
    def _session(self, req: Request, check: Check | None, *, write: bool):
        if check is None:
            raise PermissionError("a current admission decision is required")
        if not callable(check):
            raise TypeError("check must be callable")
        permission(check(req))
        requests = [req]

        def admit(rule):
            item = self._registry.binding.request(
                req.action, rule.origin, rule.intent_id, rule.automatic, rule.priority
            )
            permission(check(item))
            requests.append(item)

        def recheck():
            for item in requests:
                permission(check(item))

        with (
            closing(Reader(self._archive._handle)) as reader,
            reader.snapshot(),
            self._registry.operation(write=write, recheck=recheck) as state,
        ):
            yield state, reader, admit

    def _pin(self, origin, priority, automatic, check, retain):
        permission(retain)
        if type(origin) is not Origin:
            raise TypeError("whole verified Origin required")
        if origin.role != "user":
            raise PermissionError("only a user origin may become a standing intent")
        if automatic and not origin.turn_id:
            raise ValueError("automatic pinning requires a positive turn")
        key = origin.reference.key
        binding = self._registry.binding
        if (key.namespace, key.owner) != (binding.namespace, binding.owner):
            raise ArchiveMismatch("wrong origin scope")
        req = binding.request(
            "auto_pin" if automatic else "pin", origin, None, automatic, weight("priority", priority)
        )
        with self._session(req, check, write=True) as (state, reader, admit):
            return _save(state, reader, req, admit, self.capacity)

    def pin(
        self, origin: Origin, *, priority: float = 2.0, check: Check | None = None, retain: bool = False
    ) -> int:
        """Insert a manual rule or replace its priority and provenance, preserving active ID."""
        return self._pin(origin, priority, False, check, retain)

    def auto_pin(self, origin: Origin, *, check: Check | None = None, retain: bool = False) -> int | None:
        """An authorized user turn may pin a cue, but may not replace an explicit rule."""
        return self._pin(origin, 1.5, True, check, retain)

    def remove(self, intent_id: int, *, check: Check | None = None) -> bool:
        _number("intent_id", intent_id, 1, MAX_INT)
        req = self._registry.binding.request("remove", intent_id=intent_id)
        with self._session(req, check, write=True) as (state, _, admit):
            if intent_id not in state.rules:
                return False
            admit(state.rules[intent_id])
            del state.rules[intent_id]
            return True

    def clear(self, *, check: Check | None = None) -> int:
        req = self._registry.binding.request("clear")
        with self._session(req, check, write=True) as (state, _, admit):
            for rule in state.rules.values():
                admit(rule)
            count = len(state.rules)
            state.rules.clear()
            return count

    @contextmanager
    def _entries(self, action, check, limit=None):
        req = self._registry.binding.request(action)
        with self._session(req, check, write=False) as (state, reader, admit):
            rules = [r for r in state.rules.values() if _visible(reader, r)]
            for rule in rules:
                admit(rule)
            if limit is not None:
                rules.sort(key=lambda r: (r.priority, r.intent_id), reverse=True)
                rules = rules[:limit]
            yield _project(reader, rules)

    def list(self, *, limit: int = 100, check: Check | None = None) -> list[IntentEntry]:
        _number("limit", limit, 0, MAX_INT)
        with self._entries("list", check, limit) as entries:
            return entries

    def select_for_query_with_overflow(
        self, query: str, *, max_chars: int = 800, rank: Rank = lexical_order, check: Check | None = None
    ) -> tuple[list[IntentEntry], int]:
        check_query(query, max_chars, rank)
        with self._entries("select", check) as entries:
            return choose(entries, query, max_chars, rank)

    def select_for_query(
        self, query: str, *, max_chars: int = 800, rank: Rank = lexical_order, check: Check | None = None
    ) -> list[IntentEntry]:
        return self.select_for_query_with_overflow(query, max_chars=max_chars, rank=rank, check=check)[0]

    def format_block(
        self, query: str, *, max_chars: int = 800, rank: Rank = lexical_order, check: Check | None = None
    ) -> str:
        """Unlike the old selector, charge the header and actual separators as well."""
        check_query(query, max_chars, rank)
        with self._entries("format", check) as entries:
            selected, _ = choose(entries, query, max_chars, rank, render=True)
            return HEADER + "".join("\n- " + e.text for e in selected) if selected else ""
