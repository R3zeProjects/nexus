"""Unified context orchestration: coreference expansion, bilingual bridging, and budget assembly."""
from __future__ import annotations

from functools import lru_cache
import re
from typing import TYPE_CHECKING, Any

from ..memory_core.language import canonical, stem
from ..lexical_data import LEXICAL_RULES
from .intent_buffer import IntentBuffer, looks_like_user_intent
from .pinned_store import PinnedVectorMemory
from .tiered_store import HotColdContextManager, extract_focus_terms
from .working_memory import WorkingMemory

if TYPE_CHECKING:
    from ..memory_core.controller import ControllerContext

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _compact_search_query(question: str, max_len: int = 850) -> str:
    """Summarize long prompts using head + key identifiers/entities + tail instead of dropping the start."""
    cleaned = (question or "").strip()
    if len(cleaned) <= max_len:
        return cleaned
    focus = " ".join(extract_focus_terms(cleaned, max_terms=14))
    head = cleaned[:360].strip()
    tail = cleaned[-320:].strip()
    parts = [head]
    if focus:
        parts.append(f"[focus: {focus[:150]}]")
    if tail and tail not in head:
        parts.append(tail)
    return "\n".join(parts)[:max_len]


@lru_cache(maxsize=1)
def _alias_token_map() -> dict[str, str]:
    """Build a reverse map from stemmed alias tokens (e.g. 'порт', 'температур') to canonical English keys."""
    mapping: dict[str, str] = {}
    aliases = LEXICAL_RULES.get("aliases", {})
    for canonical_key, variants in aliases.items():
        if not canonical_key.isascii():
            continue
        for variant in variants:
            vtoks = [t.casefold() for t in _TOKEN_RE.findall(variant) if len(t) >= 3]
            if not vtoks or all(t.isascii() for t in vtoks):
                continue
            for tok in vtoks:
                s = stem(tok)
                if len(s) >= 3 and s not in mapping:
                    mapping[s] = canonical_key
    return mapping


def bilingual_relation_hints(query: str, *, max_hints: int = 4) -> list[str]:
    """Return canonical ASCII relation hints when a non-ASCII query uses known bilingual aliases."""
    q_tokens = _TOKEN_RE.findall((query or "").casefold())
    if not q_tokens or all(t.isascii() for t in q_tokens):
        return []
    alias_map = _alias_token_map()
    hints: list[str] = []
    seen: set[str] = set()
    low = query.casefold()
    for tok in q_tokens:
        if tok.isascii() or len(tok) < 3:
            continue
        target = alias_map.get(stem(tok))
        if target and target not in low and target not in seen:
            seen.add(target)
            hints.append(target)
            if len(hints) >= max_hints:
                break
    return hints


class ContextPipeline:
    """Coordinates WorkingMemory, IntentBuffer, Hot/Cold tiered store, and controller retrieval."""

    def __init__(
        self,
        ctrl,
        working: WorkingMemory,
        intents: IntentBuffer,
        *,
        max_context_chars: int,
        tiered: HotColdContextManager | None = None,
        pinned: PinnedVectorMemory | None = None,
    ) -> None:
        self.ctrl = ctrl
        self.working = working
        self.intents = intents
        self.max_context_chars = max_context_chars
        self.tiered = tiered
        self.pinned = pinned
        self.last_context_meta: dict[str, Any] = {
            "tier": "hot",
            "cold_checked": False,
            "cold_promoted": 0,
            "pinned_used": False,
            "coverage": 1.0,
            "reason": "init",
            "intent_overflow": 0,
        }

    def prepare_search_query(self, raw_query: str) -> tuple[str, bool]:
        """Return ``(search_query, is_canonical)`` enriched with active topic and bilingual hints."""
        is_canon = canonical(raw_query) is not None
        if is_canon:
            return raw_query, True
        expanded = self.working.expand_query(raw_query)
        hints = bilingual_relation_hints(expanded)
        if hints:
            expanded = f"{expanded} [{' '.join(hints)}]"
        return expanded, False

    def build_context(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        max_chars: int | None = None,
        check_cold: bool = True,
        promote_cold: bool = True,
    ) -> ControllerContext:
        """Assemble concise Hot Context and automatically escalate/memorize from Cold Archive when incomplete."""
        raw_q = _compact_search_query(question)
        search_q, is_canon = self.prepare_search_query(raw_q)
        ctx = self.ctrl.build_context(search_q, top_k=top_k, min_score=min_score)

        limit = self.max_context_chars if max_chars is None else max_chars
        pinned_block = ""
        if self.pinned is not None and limit >= 160 and not is_canon:
            pinned_budget = min(int(limit * 0.28), 950)
            pinned_block = self.pinned.format_block(search_q, max_chars=pinned_budget, max_items=8, always_top=4)

        intent_cap = 2200 if limit >= 1800 else 800
        intent_budget = min(int(limit * 0.36), intent_cap) if limit >= 120 else 0
        intent_overflow = 0
        intent_block = ""
        if intent_budget > 0:
            chosen_intents, intent_overflow = self.intents.select_for_query_with_overflow(search_q, max_chars=intent_budget)
            if chosen_intents:
                lines = ["[USER INTENT BUFFER (standing wishes & constraints)]"]
                lines.extend(f"- {item.text}" for item in chosen_intents)
                intent_block = "\n".join(lines)

        hot_block = ""
        if self.tiered is not None and limit >= 180 and not is_canon:
            hot_budget = min(int(limit * 0.22), 900)
            hot_block = self.tiered.format_hot_block(search_q, max_chars=hot_budget, rev=ctx.revision or 0)

        working_budget = min(int(limit * 0.22), 750) if (limit >= 200 and self.working.recent_turns(limit=1)) else 0
        working_block = self.working.format_block(max_chars=working_budget) if working_budget > 0 else ""

        prefix_parts = [p for p in (pinned_block, intent_block, hot_block, working_block) if p]
        prefix = "\n\n".join(prefix_parts)
        mem_limit = max(64, limit - len(prefix) - 2) if prefix else limit
        mem_text = ctx.prompt_context
        was_trimmed = False
        if len(mem_text) > mem_limit:
            was_trimmed = True
            mem_text = mem_text[:mem_limit] + "\n...[context trimmed to budget]"
        combined = f"{prefix}\n\n{mem_text}" if prefix else mem_text

        meta: dict[str, Any] = {
            "tier": "hot",
            "cold_checked": False,
            "cold_promoted": 0,
            "pinned_used": bool(pinned_block),
            "coverage": 1.0,
            "reason": "hot_only" if self.tiered is None else "hot_sufficient",
            "intent_overflow": intent_overflow,
        }

        if self.tiered is not None and check_cold and not is_canon:
            cold_query = search_q or question
            cov = self.tiered.assess_sufficiency(
                cold_query,
                combined,
                retrieval_mode=ctx.mode,
                trimmed=was_trimmed,
                intent_overflow=intent_overflow,
            )
            meta["coverage"] = round(cov.coverage, 3)
            meta["reason"] = cov.reason
            if not cov.sufficient:
                meta["cold_checked"] = True
                cold_budget = min(2400, max(900, int(limit * 0.55)))
                esc = self.tiered.escalate_and_memorize(
                    cold_query,
                    combined,
                    missing_terms=cov.missing_terms,
                    top_k=4,
                    max_chars=cold_budget,
                    rev=ctx.revision or 0,
                    promote=promote_cold,
                    coverage=cov,
                )
                if esc["used"]:
                    combined = f"{combined}\n\n{esc['block']}" if combined else esc["block"]
                    meta["tier"] = "hot+cold_preflight"
                    meta["cold_promoted"] = esc["promoted"]

        self.last_context_meta = meta
        if combined != ctx.prompt_context:
            return type(ctx)(combined, ctx.mode, ctx.retrieved_value, ctx.revision)
        return ctx

    def record_turn(
        self,
        role: str,
        text: str,
        *,
        auto_pin_intent: bool = False,
        turn_id: int = 0,
    ) -> None:
        """Persist dialogue turn into Hot WorkingMemory, Cold Archive, and auto-pin standing directives."""
        self.working.record_turn(role, text)
        if self.tiered is not None and text and text.strip():
            self.tiered.record_cold(text, source=f"{role}_turn_{turn_id}", doc_id="dialogue", rev=turn_id)
        if role == "user" and auto_pin_intent and looks_like_user_intent(text):
            self.intents.pin(text, priority=1.5, turn_id=turn_id)
        if role == "user" and self.pinned is not None and text and text.strip():
            self.pinned.maybe_capture(text, source="user_turn")

    def working_snapshot(self) -> dict:
        """Return serializable active topic, entities, and recent turns."""
        snap = {
            "active_topic": self.working.active_topic(),
            "active_entities": self.working.active_entities(),
            "recent_turns": [
                {"id": t.turn_id, "role": t.role, "text": t.text}
                for t in self.working.recent_turns()
            ],
        }
        if self.tiered is not None:
            snap["tiered_context"] = self.tiered.stats()
        if self.pinned is not None:
            snap["pinned_important"] = self.pinned.stats()
        return snap
