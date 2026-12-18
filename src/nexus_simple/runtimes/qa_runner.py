"""Execution helpers for local LLM question answering, caching, reasoning modes, and live streams."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import hashlib
import json
import queue
import re
import threading
import time
from typing import Any, Callable, Iterator, Sequence

from ..context.intent_buffer import find_response_issues
from ..lexical_data import LEXICAL_RULES
from .local_llm import (
    REASONING_MODES,
    ThinkingEvent,
    resolve_reasoning_mode,
)

DEFAULT_SYSTEM_PROMPT = (
    "Follow all constraints in [USER INTENT BUFFER], use [HOT MEMORY] and [ACTIVE CONVERSATION CONTEXT] to resolve "
    "pronouns/follow-ups, and answer concisely using ONLY the [MEMORY] / [COLD ARCHIVE RECALL] records below. "
    "If multiple turns appear, the HIGHER turn_N is ALWAYS the latest update. "
    "If the answer is not in memory, reply UNKNOWN."
)

_REPAIR_SYSTEM_PROMPT = (
    "You are performing a targeted repair pass. Keep the valid structure of your draft "
    "and fix ALL listed missing constraints or truncated endings. Output ONLY the complete corrected result."
)
_NEED_COLD_RE = re.compile(r"\[NEED_COLD_CONTEXT:\s*([^\]]+)\]", re.IGNORECASE)
_UNRESOLVED_REPLY_RE = re.compile(
    r"^(?:unknown\b.*)|(?:i\s+(?:do not|don't)\s+know\b)|(?:not\s+(?:provided|mentioned|in\s+memory))|"
    r"(?:неизвестн)|(?:нет\s+(?:данных|информации))",
    re.IGNORECASE,
)
_STREAM_DONE_SENTINEL = object()


def _emit_event(
    on_event: Callable[[ThinkingEvent], None] | None,
    stage: str,
    kind: str,
    text: str,
    t0: float,
    mode: str,
    meta: dict[str, Any] | None = None,
) -> None:
    if on_event is None:
        return
    on_event(
        ThinkingEvent(
            stage=stage,
            kind=kind,
            text=text,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            reasoning_mode=mode,
            meta=meta or {},
        )
    )


class QARunner:
    """Runs memory-grounded LLM generation with fast/thinking/extended modes, caching, and streaming."""

    def __init__(self, memory, *, cache_size: int = 128) -> None:
        self.memory = memory
        self._cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.RLock()
        self.cache_hits = 0
        self.cache_misses = 0

    def invalidate_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    def set_reasoning_mode(self, mode: str, *, stream: bool | None = None) -> str:
        """Switch the active reasoning mode ('fast' | 'thinking' | 'extended' | 'auto') at runtime."""
        normalized = mode.strip().lower()
        resolve_reasoning_mode(normalized)
        disable = normalized == "fast"
        cfg = self.memory.llm.cfg
        updates: dict[str, Any] = {
            "reasoning_mode": normalized,
            "disable_thinking": disable,
        }
        if stream is not None:
            updates["stream"] = bool(stream)
        self.memory.llm.cfg = replace(cfg, **updates)
        return normalized

    def _cache_key(
        self,
        question: str,
        mode: str,
        sys_p: str,
        rf: dict | None,
        fast_exact: bool,
    ) -> tuple[Any, ...]:
        mem_rev = getattr(self.memory, "_mutation_rev", 0)
        rf_key = json.dumps(rf, sort_keys=True) if rf else ""
        sys_hash = hashlib.blake2b(sys_p.encode("utf-8"), digest_size=8).hexdigest()
        return (mem_rev, question.strip(), mode, sys_hash, rf_key, fast_exact)

    def _full_cache_key(
        self,
        question: str,
        mode: str,
        sys_p: str,
        rf: dict | None,
        allow_fast_nl: bool,
        ctx_limit: int,
        max_tokens: int | None,
        enable_cold_fallback: bool,
        cold_retry_policy: str,
        model: Any,
    ) -> tuple[Any, ...]:
        return self._cache_key(question, mode, sys_p, rf, allow_fast_nl) + (
            ctx_limit,
            max_tokens,
            enable_cold_fallback,
            cold_retry_policy,
            model,
        )

    def _lookup_cache(
        self,
        ckey: tuple[Any, ...],
        t0: float,
        mode: str,
        on_event: Callable[[ThinkingEvent], None] | None,
        on_think: Callable[[str], None] | None,
        on_token: Callable[[str], None] | None,
    ) -> dict[str, Any] | None:
        with self._cache_lock:
            cached = self._cache.get(ckey)
            if cached is None:
                self.cache_misses += 1
                return None
            self._cache.move_to_end(ckey)
            self.cache_hits += 1
            hit_res = {
                **cached,
                "cache_hit": True,
                "wall_ms": 0.0,
                "retrieve_ms": 0.0,
                "ttft_ms": 0.0,
                "llm_calls": 0,
            }
        _emit_event(on_event, "context", "status", f"cache_hit mode={hit_res['mode']}", t0, mode)
        if hit_res.get("thinking"):
            if on_think is not None:
                on_think(hit_res["thinking"])
            _emit_event(on_event, "thinking", "think_delta", hit_res["thinking"], t0, mode)
        if hit_res.get("answer"):
            if on_token is not None:
                on_token(hit_res["answer"])
            _emit_event(on_event, "answer", "answer_delta", hit_res["answer"], t0, mode)
        _emit_event(on_event, "done", "metrics", "cache_hit=True (0.0ms)", t0, mode, {"result": hit_res})
        return hit_res

    def _store_cache(self, ckey: tuple[Any, ...], result: dict[str, Any]) -> None:
        with self._cache_lock:
            self._cache[ckey] = result
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    @staticmethod
    def _make_fast_reply(
        ctx: Any,
        mode: str,
        retrieve_ms: float,
        budget_meta: dict[str, Any],
        t0: float,
        on_event: Callable[[ThinkingEvent], None] | None,
        metric_label: str,
    ) -> dict[str, Any]:
        _emit_event(on_event, "answer", "answer_delta", ctx.retrieved_value, t0, mode)
        res = {
            "answer": ctx.retrieved_value,
            "thinking": "",
            "mode": ctx.mode,
            "reasoning_mode": mode,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "retrieve_ms": round(retrieve_ms, 2),
            "wall_ms": 0.0,
            "ttft_ms": 0.0,
            "tok_per_sec": 0.0,
            "cache_hit": False,
            "llm_calls": 0,
            **budget_meta,
        }
        _emit_event(on_event, "done", "metrics", metric_label, t0, mode, {"result": res})
        return res

    def _try_exact_fast_path(
        self,
        question: str,
        ctx: Any,
        mode: str,
        retrieve_ms: float,
        budget_meta: dict[str, Any],
        *,
        allow_fast_nl: bool,
        intents_n: int,
        system_prompt: str | None,
        json_mode: bool,
        t0: float,
        on_event: Callable[[ThinkingEvent], None] | None,
    ) -> dict[str, Any] | None:
        is_exact = (
            ctx.mode == "exact_fact"
            and ctx.retrieved_value is not None
            and system_prompt is None
            and not json_mode
            and len(question) <= 600
        )
        if not is_exact:
            return None
        if allow_fast_nl and not intents_n:
            return self._make_fast_reply(ctx, mode, retrieve_ms, budget_meta, t0, on_event, "exact_fact_fast_path=0ms")
        if self.memory.literal_fact_reply and re.fullmatch(
            LEXICAL_RULES["retrieval"]["exact_lookup"], question.strip(), re.I
        ):
            from ..memory_core.language import canonical

            proposal = canonical(question)
            if proposal is not None and proposal.intent == "read" and proposal.route == "canonical":
                return self._make_fast_reply(ctx, mode, retrieve_ms, budget_meta, t0, on_event, "literal_fast_path=0ms")
        return None

    @staticmethod
    def _build_chat_kwargs(
        cfg: Any,
        mode: str,
        *,
        reasoning_mode: str | None,
        stream: bool | None,
        rf: dict | None,
        temperature: float | None,
        max_tokens: int | None,
        on_event: Callable[[ThinkingEvent], None] | None,
        on_think: Callable[[str], None] | None,
        on_token: Callable[[str], None] | None,
    ) -> dict[str, Any]:
        call_kw: dict[str, Any] = {
            key: val
            for key, val in (
                ("stream", stream),
                ("response_format", rf),
                ("temperature", temperature),
                ("max_tokens", max_tokens),
                ("on_event", on_event),
                ("on_think", on_think),
                ("on_token", on_token),
            )
            if val is not None
        }
        if reasoning_mode is not None or getattr(cfg, "reasoning_mode", None) is not None:
            call_kw["reasoning_mode"] = mode
        return call_kw

    def _maybe_cold_fallback(
        self,
        question: str,
        ctx: Any,
        ctx_meta: dict[str, Any],
        reply: Any,
        sys_p: str,
        call_kw: dict[str, Any],
        *,
        mode: str,
        t0: float,
        enable_cold_fallback: bool,
        cold_retry_policy: str,
        json_mode: bool,
        on_event: Callable[[ThinkingEvent], None] | None,
    ) -> Any | None:
        tiered = getattr(self.memory, "tiered", None)
        if not enable_cold_fallback or tiered is None or json_mode or ctx.mode == "exact_fact":
            return None
        need_match = _NEED_COLD_RE.search(reply.text or "")
        looks_unresolved = bool(need_match) or bool(_UNRESOLVED_REPLY_RE.match((reply.text or "").strip()))
        may_retry = cold_retry_policy == "allow" or (
            cold_retry_policy == "new_terms" and (need_match is not None or not ctx_meta.get("cold_checked", False))
        )
        if not (may_retry and looks_unresolved):
            return None
        extra_terms = [need_match.group(1).strip()] if need_match else []
        esc = tiered.escalate_and_memorize(
            f"{question} {' '.join(extra_terms)}".strip(),
            ctx.prompt_context,
            missing_terms=extra_terms,
            top_k=4,
            max_chars=2200,
            rev=ctx.revision or 0,
            promote=True,
        )
        ctx_meta["cold_checked"] = True
        if not esc["used"]:
            return None
        ctx_meta["tier"] = "hot+cold_fallback"
        ctx_meta["cold_promoted"] = ctx_meta.get("cold_promoted", 0) + esc["promoted"]
        _emit_event(
            on_event,
            "memory",
            "status",
            f"cold_fallback -> promoted {esc['promoted']} item(s) from cold archive; retrying",
            t0,
            mode,
        )
        retry_ctx = f"{ctx.prompt_context}\n\n{esc['block']}"
        return self.memory.llm.chat(sys_p, f"{retry_ctx}\n\nQuestion: {question}", **call_kw)

    @staticmethod
    def _emit_nonstream_callbacks(
        thinking: str,
        answer: str,
        t0: float,
        r_mode: str,
        on_think: Callable[[str], None] | None,
        on_token: Callable[[str], None] | None,
        on_event: Callable[[ThinkingEvent], None] | None,
    ) -> None:
        if thinking:
            if on_think is not None:
                on_think(thinking)
            if on_event is not None:
                _emit_event(on_event, "thinking", "think_delta", thinking, t0, r_mode)
        if answer:
            if on_token is not None:
                on_token(answer)
            if on_event is not None:
                _emit_event(on_event, "answer", "answer_delta", answer, t0, r_mode)

    def ask(
        self,
        question: str,
        *,
        model_ctx_tokens: int | None = None,
        system_prompt: str | None = None,
        reasoning_mode: str | None = None,
        stream: bool | None = None,
        json_mode: bool = False,
        response_format: dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        fast_exact_reply: bool | None = None,
        use_cache: bool | None = None,
        enable_cold_fallback: bool = True,
        cold_retry_policy: str = "allow",
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        if cold_retry_policy not in ("allow", "new_terms", "never"):
            raise ValueError("invalid cold_retry_policy")
        mem = self.memory
        cfg = mem.llm.cfg
        ctx_limit = model_ctx_tokens or cfg.ctx_tokens
        mode = resolve_reasoning_mode(
            reasoning_mode if reasoning_mode is not None else getattr(cfg, "reasoning_mode", None),
            question=question,
            disable_thinking=getattr(cfg, "disable_thinking", True),
        )
        profile = REASONING_MODES[mode]
        sys_p = system_prompt or DEFAULT_SYSTEM_PROMPT
        rf = response_format if response_format is not None else ({"type": "json_object"} if json_mode else None)
        allow_fast_nl = getattr(mem, "fast_exact_reply", False) if fast_exact_reply is None else fast_exact_reply

        eff_temp = cfg.temperature if temperature is None else temperature
        separate_budget = (
            getattr(getattr(mem, "components", None), "retrieval_budget_provider", None) is not None
        )
        # The opt-in provider owns its state. We have no trustworthy revision
        # for it in the answer cache, so do not reuse or store its answers.
        cache_enabled = (
            not separate_budget
            and (getattr(mem, "enable_answer_cache", True) if use_cache is None else use_cache)
            and self._cache_size > 0
            and eff_temp == 0.0
        )

        t0 = time.perf_counter()
        ckey = (
            self._full_cache_key(
                question, mode, sys_p, rf, allow_fast_nl,
                ctx_limit, max_tokens, enable_cold_fallback, cold_retry_policy, getattr(cfg, "model", None),
            )
            if cache_enabled
            else None
        )
        if ckey is not None:
            hit = self._lookup_cache(ckey, t0, mode, on_event, on_think, on_token)
            if hit is not None:
                return hit

        max_mem_toks = 2200 if profile.deep_context else (1600 if ctx_limit >= 6144 else 1200)
        dyn = mem.ask_context_dynamic(
            question,
            model_ctx_tokens=ctx_limit,
            reserve_reply_tokens=cfg.max_tokens,
            max_mem_tokens=max_mem_toks,
        )
        retrieve_ms = (time.perf_counter() - t0) * 1000.0
        ctx = dyn["context"]
        budget_meta = {
            "retrieval_budget": {
                "top_k": dyn["dynamic_top_k"],
                "min_score": dyn["dynamic_min_score"],
                "mem_token_budget": dyn["mem_token_budget"],
                "gate": dyn["bpcn_gate"],
            }
        } if separate_budget else {}
        ctx_meta = dict(getattr(mem.pipeline, "last_context_meta", {}) or {})
        topic = mem.working.active_topic() if hasattr(mem, "working") else ""
        intents_n = len(mem.intents.list(limit=100)) if hasattr(mem, "intents") else 0
        _emit_event(
            on_event,
            "context",
            "status",
            f"retrieval={ctx.mode}, tier={ctx_meta.get('tier', 'hot')}, top_k={dyn['dynamic_top_k']}, "
            f"mem~={dyn['est_context_tokens']}tok, topic={topic or '-'}, intents={intents_n}",
            t0,
            mode,
            {
                "retrieval_mode": ctx.mode,
                "context_tier": ctx_meta.get("tier", "hot"),
                "cold_checked": ctx_meta.get("cold_checked", False),
                "cold_promoted": ctx_meta.get("cold_promoted", 0),
                "top_k": dyn["dynamic_top_k"],
                "est_context_tokens": dyn["est_context_tokens"],
                "active_topic": topic,
                "intents": intents_n,
                **budget_meta,
            },
        )

        # Deterministic fast path: either canonical lookup (literal_fact_reply) or opt-in NL exact_fact bypass.
        fast_res = self._try_exact_fast_path(
            question, ctx, mode, retrieve_ms, budget_meta,
            allow_fast_nl=allow_fast_nl, intents_n=intents_n,
            system_prompt=system_prompt, json_mode=json_mode, t0=t0, on_event=on_event,
        )
        if fast_res is not None:
            return fast_res

        call_kw = self._build_chat_kwargs(
            cfg, mode, reasoning_mode=reasoning_mode, stream=stream, rf=rf,
            temperature=temperature, max_tokens=max_tokens,
            on_event=on_event, on_think=on_think, on_token=on_token,
        )
        reply = mem.llm.chat(sys_p, f"{ctx.prompt_context}\n\nQuestion: {question}", **call_kw)
        llm_calls = 1
        total_prompt = reply.prompt_tokens
        total_completion = reply.completion_tokens
        total_reasoning = getattr(reply, "reasoning_tokens", 0)
        total_wall = reply.wall_ms
        thinking = getattr(reply, "thinking", "")
        r_mode = getattr(reply, "reasoning_mode", mode)
        ttft_ms = getattr(reply, "ttft_ms", 0.0)
        tps = getattr(reply, "tok_per_sec", 0.0)

        retry_reply = self._maybe_cold_fallback(
            question, ctx, ctx_meta, reply, sys_p, call_kw,
            mode=mode, t0=t0, enable_cold_fallback=enable_cold_fallback,
            cold_retry_policy=cold_retry_policy, json_mode=json_mode, on_event=on_event,
        )
        if retry_reply is not None:
            reply = retry_reply
            llm_calls += 1
            total_prompt += reply.prompt_tokens
            total_completion += reply.completion_tokens
            total_reasoning += getattr(reply, "reasoning_tokens", 0)
            total_wall = round(total_wall + reply.wall_ms, 2)
            if getattr(reply, "thinking", ""):
                thinking = (thinking + "\n\n---\n\n" + reply.thinking).strip()
            r_mode = getattr(reply, "reasoning_mode", mode)

        if stream is False:
            self._emit_nonstream_callbacks(thinking, reply.text, t0, r_mode, on_think, on_token, on_event)

        result = {
            "answer": reply.text,
            "thinking": thinking,
            "mode": ctx.mode,
            "context_tier": ctx_meta.get("tier", "hot"),
            "cold_checked": bool(ctx_meta.get("cold_checked", False)),
            "cold_promoted": int(ctx_meta.get("cold_promoted", 0)),
            "reasoning_mode": r_mode,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "reasoning_tokens": total_reasoning,
            "retrieve_ms": round(retrieve_ms, 2),
            "wall_ms": total_wall,
            "ttft_ms": ttft_ms,
            "tok_per_sec": tps,
            "cache_hit": False,
            "llm_calls": llm_calls,
            **budget_meta,
        }
        if ckey is not None and reply.text:
            self._store_cache(ckey, result)

        _emit_event(
            on_event,
            "done",
            "metrics",
            f"prompt={total_prompt}tok, think={total_reasoning}tok, comp={total_completion}tok, "
            f"tier={ctx_meta.get('tier', 'hot')}, ttft={ttft_ms}ms, speed={tps}tok/s",
            t0,
            r_mode,
            {"result": result},
        )
        return result

    def ask_refined(
        self,
        question: str,
        *,
        required_terms: Sequence[str] | None = None,
        max_repairs: int | None = None,
        model_ctx_tokens: int | None = None,
        system_prompt: str | None = None,
        reasoning_mode: str | None = None,
        stream: bool | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        cfg = self.memory.llm.cfg
        mode = resolve_reasoning_mode(
            reasoning_mode if reasoning_mode is not None else getattr(cfg, "reasoning_mode", None),
            question=question,
            disable_thinking=getattr(cfg, "disable_thinking", True),
        )
        repairs_limit = max(1, REASONING_MODES[mode].auto_refine_rounds) if max_repairs is None else max_repairs
        if repairs_limit < 0:
            raise ValueError("max_repairs must be >= 0")

        t0 = time.perf_counter()
        res = self.ask(
            question,
            model_ctx_tokens=model_ctx_tokens,
            system_prompt=system_prompt,
            reasoning_mode=reasoning_mode,
            stream=stream,
            use_cache=False,
            on_event=on_event,
            on_think=on_think,
            on_token=on_token,
        )
        if res["prompt_tokens"] == 0 and res["wall_ms"] == 0.0:
            return {**res, "repair_rounds": 0, "issues_initial": [], "issues_remaining": []}

        entries = self.memory.intents.list(limit=100)
        req = tuple(required_terms or ())
        initial_issues = find_response_issues(res["answer"], entries, required_terms=req)
        issues = list(initial_issues)
        rounds = 0
        total_prompt = res["prompt_tokens"]
        total_completion = res["completion_tokens"]
        total_reasoning = res.get("reasoning_tokens", 0)
        total_wall = res["wall_ms"]
        think_trace = [res["thinking"]] if res.get("thinking") else []

        while issues and rounds < repairs_limit:
            rounds += 1
            _emit_event(
                on_event,
                "repair",
                "status",
                f"round {rounds}/{repairs_limit}: fixing {len(issues)} issue(s): {'; '.join(issues)}",
                t0,
                mode,
            )
            draft = res["answer"][:5000] if res["answer"] else "(empty)"
            issue_list = "\n".join(f"- {item}" for item in issues)
            cold_addon = ""
            tiered = getattr(self.memory, "tiered", None)
            if tiered is not None:
                esc = tiered.escalate_and_memorize(
                    f"{question}\n{'; '.join(issues)}",
                    "",
                    missing_terms=issues,
                    top_k=3,
                    max_chars=1600,
                    promote=True,
                )
                if esc["used"]:
                    cold_addon = f"\n\n{esc['block']}"
            repair_user = (
                f"Original task:\n{question[:800]}\n\n"
                f"Detected issues in previous draft:\n{issue_list}{cold_addon}\n\n"
                f"Previous draft:\n{draft}"
            )
            rep_kw: dict[str, Any] = {}
            if reasoning_mode is not None or getattr(cfg, "reasoning_mode", None) is not None:
                rep_kw["reasoning_mode"] = mode
            if stream is not None:
                rep_kw["stream"] = stream
            if on_event is not None:
                rep_kw["on_event"] = on_event
            if on_think is not None:
                rep_kw["on_think"] = on_think
            if on_token is not None:
                rep_kw["on_token"] = on_token

            rep = self.memory.llm.chat(_REPAIR_SYSTEM_PROMPT, repair_user, **rep_kw)
            total_prompt += rep.prompt_tokens
            total_completion += rep.completion_tokens
            total_reasoning += getattr(rep, "reasoning_tokens", 0)
            total_wall = round(total_wall + rep.wall_ms, 2)
            if getattr(rep, "thinking", ""):
                think_trace.append(rep.thinking)
            if rep.text:
                res["answer"] = rep.text
            issues = find_response_issues(res["answer"], entries, required_terms=req)

        return {
            **res,
            "thinking": "\n\n---\n\n".join(think_trace),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "reasoning_tokens": total_reasoning,
            "wall_ms": total_wall,
            "repair_rounds": rounds,
            "issues_initial": initial_issues,
            "issues_remaining": issues,
        }

    def chat(
        self,
        user_message: str,
        *,
        remember_turn: bool = True,
        remember_reply: bool = False,
        auto_pin_intent: bool = True,
        model_ctx_tokens: int | None = None,
        reasoning_mode: str | None = None,
        stream: bool | None = None,
        json_mode: bool = False,
        fast_exact_reply: bool | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        mem = self.memory
        res = self.ask(
            user_message,
            model_ctx_tokens=model_ctx_tokens,
            reasoning_mode=reasoning_mode,
            stream=stream,
            json_mode=json_mode,
            fast_exact_reply=fast_exact_reply,
            on_event=on_event,
            on_think=on_think,
            on_token=on_token,
        )
        if remember_turn:
            mem.ingest(user_message)
            mem.pipeline.record_turn(
                "user",
                user_message,
                auto_pin_intent=auto_pin_intent,
                turn_id=mem.ctrl.turn_count,
            )
            if hasattr(mem, "_bump_mutation"):
                mem._bump_mutation()
        if res["answer"] and res["answer"] != "UNKNOWN":
            mem.pipeline.record_turn("assistant", res["answer"])
            if remember_reply:
                mem.ingest(res["answer"])
            if hasattr(mem, "_bump_mutation"):
                mem._bump_mutation()
        return res

    def _stream_call(self, fn: Callable[..., dict], *args: Any, **kwargs: Any) -> Iterator[ThinkingEvent]:
        events: queue.Queue[Any] = queue.Queue()
        errors: list[BaseException] = []

        def on_ev(ev: ThinkingEvent) -> None:
            events.put(ev)

        def worker() -> None:
            try:
                fn(*args, **kwargs, stream=True, on_event=on_ev)
            except BaseException as exc:  # pragma: no cover - surfaced on consumer thread
                errors.append(exc)
            finally:
                events.put(_STREAM_DONE_SENTINEL)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        while True:
            item = events.get()
            if item is _STREAM_DONE_SENTINEL:
                break
            yield item
        thread.join()
        if errors:
            raise errors[0]

    def stream_ask(self, question: str, **kwargs: Any) -> Iterator[ThinkingEvent]:
        """Yield live ThinkingEvent items (context -> thinking deltas -> answer deltas -> done)."""
        return self._stream_call(self.ask, question, **kwargs)

    def stream_chat(self, user_message: str, **kwargs: Any) -> Iterator[ThinkingEvent]:
        """Yield live ThinkingEvent items for a stateful chat turn."""
        return self._stream_call(self.chat, user_message, **kwargs)

    def ask_weightopt(self, question: str, client, *, max_new_bytes: int | None = None) -> dict:
        question_bytes = question.encode("utf-8")
        if not question_bytes or len(question_bytes) > 62:
            raise ValueError("question must contain 1 to 62 UTF-8 bytes")
        ctx = self.memory.ask_context(question)
        suffix = b"\n" + question_bytes + b"\n"
        available = 64 - len(suffix)
        context_bytes = ctx.prompt_context.encode("utf-8")[:available]
        context = context_bytes.decode("utf-8", errors="ignore")
        prompt = context + suffix.decode("utf-8")
        return {
            "answer": client.generate(prompt, max_new_bytes=max_new_bytes),
            "mode": ctx.mode,
            "prompt_bytes": len(prompt.encode("utf-8")),
            "context_truncated": len(ctx.prompt_context.encode("utf-8")) > available,
        }
