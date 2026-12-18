"""nexus_simple: Local-LLM-first O(1)-VRAM dynamic memory, hybrid retrieval & Tree Map-Reduce."""
from __future__ import annotations

import hashlib
from contextlib import ExitStack
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Iterator, Sequence

from .components import ComponentFactories
from .context.chunking import chunk_text as chunk_text
from .context.intent_buffer import IntentBuffer
from .context.pinned_store import PinnedVectorMemory
from .context.pipeline import ContextPipeline
from .context.tiered_store import HotColdContextManager
from .context.working_memory import WorkingMemory
from .memory_core.controller import ControllerContext, SVYAZContextController, SVYAZControllerConfig
from .memory_core.language import canonical as _canonical_proposal
from .memory_core.patterns import controlled_pattern as _controlled_pattern
from .memory_core.store import normalize as _normalize_key
from .media.runner import MediaRunner
from .retrieval.vector_store import EmbedderConfig, VectorDBConfig
from .runtimes.agent_modes import AgentRunner, ToolRegistry
from .runtimes.local_llm import LOCAL_LLM_PRESETS, LocalLLMConfig, ThinkingEvent
from .runtimes.ops_modes import OpsRunner
from .runtimes.qa_runner import QARunner


class NexusMemory:
    """Unified, persistent, giant-query-capable SVYAZ + Vector DB + WorkingMemory facade."""

    def __init__(
        self,
        *,
        save_dir: str | Path | None = None,
        namespace: str = "default",
        fact_db_path: str | None = None,
        vector_backend: str = "sqlite",
        vector_db_path: str | None = None,
        local_backend: str = "lmstudio",
        embed_provider: str = "local_http",
        embed_model: str = "text-embedding-nomic-embed-text-v1.5",
        embed_url: str | None = None,
        llm_url: str | None = None,
        llm_model: str = "local-model",
        llm_ctx_tokens: int = 4096,
        llm_max_tokens: int = 512,
        disable_thinking: bool = True,
        use_bpcn: bool = True,
        bpcn_seed: int = 11,
        bpcn_compressed_path: str | Path | None = None,
        min_score: float = 0.35,
        top_k: int = 3,
        dedup: bool = True,
        chunk_chars: int = 600,
        chunk_overlap: int = 100,
        max_context_chars: int = 2400,
        literal_fact_reply: bool = False,
        fast_exact_reply: bool = False,
        enable_answer_cache: bool = True,
        answer_cache_size: int = 128,
        vector_sqlite_compression: bool = False,
        bpcn_compact_recurrence: bool = False,
        bpcn_packed_bits: int | None = None,
        components: ComponentFactories | None = None,
        use_vector_db: bool = True,
        embed_dim: int = 384,
        embed_api_key: str | None = None,
        embed_callable: Callable | None = None,
        llm_temperature: float = 0.0,
        llm_timeout_s: float = 120.0,
        reasoning_mode: str | None = None,
        reasoning_effort: str | None = None,
        reasoning_budget_tokens: int | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
        stream: bool = False,
        fact_capacity: int = 4096,
        fact_payload_bytes: int = 16 * 1024 * 1024,
        fact_audit_limit: int = 4096,
        evidence_max_bytes: int = 32 * 1024 * 1024,
        evidence_max_sentences: int = 100000,
        hot_memory_limit: int = 32,
        vector_block_rows: int = 0,
    ):
        self.components = components or ComponentFactories()
        if chunk_chars < 1 or not 0 <= chunk_overlap < chunk_chars or max_context_chars < 1:
            raise ValueError("invalid chunk or context budget")

        preset = LOCAL_LLM_PRESETS.get(local_backend, LOCAL_LLM_PRESETS["lmstudio"])
        effective_disable_thinking = disable_thinking if reasoning_mode is None else (reasoning_mode == "fast")
        llm_config = LocalLLMConfig(
            endpoint_url=llm_url or preset["llm_url"],
            model=llm_model,
            ctx_tokens=llm_ctx_tokens,
            max_tokens=llm_max_tokens,
            disable_thinking=effective_disable_thinking,
            temperature=llm_temperature,
            timeout_s=llm_timeout_s,
            reasoning_mode=reasoning_mode,
            reasoning_effort=reasoning_effort,
            reasoning_budget_tokens=reasoning_budget_tokens,
            top_p=top_p,
            min_p=min_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
            stream=stream,
        )

        if save_dir is not None:
            sdir = Path(save_dir)
            sdir.mkdir(parents=True, exist_ok=True)
            fact_db_path = fact_db_path or str(sdir / f"facts_{namespace}.db")
            vector_db_path = vector_db_path or str(sdir / f"vectors_{namespace}.db")
            intent_db_path = str(sdir / f"intents_{namespace}.db")
            working_db_path = str(sdir / f"working_{namespace}.db")
            tiered_db_path = str(sdir / f"tiered_{namespace}.db")
            pinned_db_path = str(sdir / f"pinned_important_{namespace}.sqlite")
        else:
            fact_db_path = fact_db_path or ":memory:"
            vector_db_path = vector_db_path or ":memory:"
            intent_db_path = ":memory:"
            working_db_path = ":memory:"
            tiered_db_path = ":memory:"
            pinned_db_path = ":memory:"

        cfg = SVYAZControllerConfig(
            fact_db_path=fact_db_path,
            namespace=namespace,
            use_vector_db=use_vector_db,
            use_bpcn=use_bpcn,
            bpcn_seed=bpcn_seed,
            bpcn_compact_recurrence=bpcn_compact_recurrence,
            bpcn_packed_bits=bpcn_packed_bits,
            bpcn_compressed_path=str(bpcn_compressed_path) if bpcn_compressed_path is not None else None,
            vector_db=VectorDBConfig(
                backend=vector_backend,
                db_path=vector_db_path,
                top_k=top_k,
                min_score=min_score,
                sqlite_compression=vector_sqlite_compression,
                vector_block_rows=vector_block_rows,
            ),
            embedder=EmbedderConfig(
                provider=embed_provider,
                model_name=embed_model,
                endpoint_url=embed_url or preset["embed_url"],
                dim=embed_dim,
                api_key=embed_api_key,
                custom_fn=embed_callable,
            ),
            fact_capacity=fact_capacity,
            fact_payload_bytes=fact_payload_bytes,
            fact_audit_limit=fact_audit_limit,
            evidence_max_bytes=evidence_max_bytes,
            evidence_max_sentences=evidence_max_sentences,
        )

        self.dedup = dedup
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self.max_context_chars = max_context_chars
        self.literal_fact_reply = literal_fact_reply
        self.fast_exact_reply = fast_exact_reply
        self.enable_answer_cache = enable_answer_cache
        self._seen_hashes: set[str] = set()
        self.dedup_skipped = 0
        self._mutation_rev = 0
        self._lock = RLock()
        self._extensions: dict[str, Any] = {}
        self._closed = False

        with ExitStack() as rollback:
            self.intents = IntentBuffer(intent_db_path, namespace=namespace)
            rollback.callback(self.intents.close)
            self.working = WorkingMemory(working_db_path, namespace=namespace)
            rollback.callback(self.working.close)
            self.tiered = HotColdContextManager(tiered_db_path, namespace=namespace, hot_limit=hot_memory_limit)
            rollback.callback(self.tiered.close)
            self.pinned = PinnedVectorMemory(
                pinned_db_path,
                namespace=namespace,
                embed_dim=min(256, max(64, int(embed_dim))),
            )
            rollback.callback(self.pinned.close)
            self.llm = self.components.text_client(llm_config)
            close = getattr(self.llm, "close", None)
            if close is not None:
                rollback.callback(close)
            self.ctrl = SVYAZContextController(cfg, components=self.components)
            rollback.callback(self.ctrl.close)
            self._restore_records()
            self.pipeline = ContextPipeline(
                self.ctrl,
                self.working,
                self.intents,
                max_context_chars=max_context_chars,
                tiered=self.tiered,
                pinned=self.pinned,
            )
            self.qa = QARunner(self, cache_size=answer_cache_size)
            self.agent = AgentRunner(self)
            self.ops = OpsRunner(self)
            self.media = MediaRunner(self)
            self.long_query = self.components.long_query(self, self.components.chunker)
            close = getattr(self.long_query, "close", None)
            if close is not None:
                rollback.callback(close)
            rollback.pop_all()

    @classmethod
    def from_config(cls, config, *, components=None):
        """Construct from the typed NexusConfig without initializing unused runtimes."""
        return cls(**config.memory_options(), components=components)

    def _bump_mutation(self) -> int:
        with self._lock:
            self._mutation_rev += 1
            return self._mutation_rev

    def invalidate_cache(self) -> None:
        self.qa.invalidate_cache()

    @staticmethod
    def _text_hash(text: str) -> str:
        return hashlib.blake2b(text.strip().encode("utf-8"), digest_size=16).hexdigest()

    @staticmethod
    def _parse_fact_write(text: str):
        prop = _canonical_proposal(text)
        if prop is None:
            prop = _controlled_pattern(text)
        if prop is not None and prop.intent == "write":
            return prop
        return None

    def _has_pending_text(self, text: str) -> bool:
        pending = getattr(self.ctrl, "_pending_vec", None)
        if not pending:
            return False
        return any(ptext == text for _, _, ptext in pending)

    def _restore_records(self) -> None:
        for record in self.ctrl.restore_records():
            if self._parse_fact_write(record.text) is not None:
                continue
            self._seen_hashes.add(self._text_hash(record.text))

    def _is_dup(
        self,
        text: str,
        *,
        mark: bool = True,
        staged_facts: dict[tuple[str, str], str] | None = None,
        staged_hashes: set[str] | None = None,
    ) -> bool:
        if not self.dedup:
            return False
        prop = self._parse_fact_write(text)
        with self._lock:
            if self._has_pending_text(text):
                return False
            if prop is not None:
                fact_key = (_normalize_key(prop.entity), _normalize_key(prop.relation))
                if staged_facts is not None and fact_key in staged_facts:
                    cur_val = staged_facts[fact_key]
                else:
                    existing = self.ctrl.svyaz.session._exact(prop.entity, prop.relation)
                    cur_val = existing.value if existing is not None else None
                if cur_val is not None and cur_val == prop.value:
                    self.dedup_skipped += 1
                    return True
                if staged_facts is not None:
                    staged_facts[fact_key] = prop.value
                return False
            h = self._text_hash(text)
            if h in self._seen_hashes or (staged_hashes is not None and h in staged_hashes):
                self.dedup_skipped += 1
                return True
            if staged_hashes is not None:
                staged_hashes.add(h)
            if mark:
                self._seen_hashes.add(h)
            return False

    def ingest(self, text: str, trusted: bool = True) -> str:
        """Ingest a turn or automatically chunk & batch-index a giant text (with Cold Archive backup)."""
        parts = self.components.chunker(text, max_chars=self.chunk_chars, overlap=self.chunk_overlap)
        if not parts:
            return "empty"
        if len(parts) == 1:
            part = parts[0]
            if self._is_dup(part, mark=False):
                return "dedup_skipped"
            status = self.ctrl.ingest_turn(part, trusted=trusted, allow_update=True, flush_vectors=True)
            if self._parse_fact_write(part) is None and not self._has_pending_text(part):
                with self._lock:
                    self._seen_hashes.add(self._text_hash(part))
            if trusted and text and text.strip():
                self.tiered.record_cold(text, source="ingest", rev=self.ctrl.turn_count)
            if trusted and len(part) <= 400:
                self.working.touch_entities(part)
            if trusted and text and text.strip():
                self.pinned.maybe_capture(part, source="ingest")
            self._bump_mutation()
            return status
        statuses = self._ingest_many_impl(parts, trusted=trusted, record_cold=False)
        if trusted and text and text.strip():
            self.tiered.record_cold(text, source="ingest", rev=self.ctrl.turn_count)
        return f"chunked:{len(parts)}:{statuses[-1] if statuses else 'empty'}"

    def ingest_document(self, doc_id: str, text: str, trusted: bool = True) -> dict:
        """Chunk, deduplicate, batch-ingest, and archive the full untruncated document into Cold Storage."""
        parts = self.components.chunker(text, max_chars=self.chunk_chars, overlap=self.chunk_overlap)
        tagged = [f"[{doc_id}#{i+1}] {p}" for i, p in enumerate(parts)]
        statuses = self._ingest_many_impl(tagged, trusted=trusted, record_cold=False)
        if trusted and text and text.strip():
            self.tiered.record_cold(text, source=f"doc:{doc_id}", doc_id=doc_id, rev=self.ctrl.turn_count)
        return {"doc_id": doc_id, "chunks": len(parts), "statuses": len(statuses)}

    def ingest_many(self, texts: list[str], trusted: bool = True) -> list[str]:
        return self._ingest_many_impl(texts, trusted=trusted, record_cold=True)

    def _ingest_many_impl(self, texts: list[str], *, trusted: bool = True, record_cold: bool = True) -> list[str]:
        staged_facts: dict[tuple[str, str], str] = {}
        staged_hashes: set[str] = set()
        filtered: list[str] = []
        statuses: list[str] = []
        for raw in texts:
            for part in self.components.chunker(raw, max_chars=self.chunk_chars, overlap=self.chunk_overlap):
                if self._is_dup(part, mark=False, staged_facts=staged_facts, staged_hashes=staged_hashes):
                    statuses.append("dedup_skipped")
                    continue
                filtered.append(part)
        if filtered:
            statuses.extend(self.ctrl.ingest_many(filtered, trusted=trusted, allow_update=True))
            if staged_hashes:
                with self._lock:
                    self._seen_hashes.update(staged_hashes)
            if record_cold and trusted and texts:
                self.tiered.record_cold_many(
                    [(t, f"ingest_many#{idx}", "") for idx, t in enumerate(texts, 1) if t and t.strip()],
                    rev=self.ctrl.turn_count,
                )
            self._bump_mutation()
        return statuses

    def pin_intent(self, text: str, *, priority: float = 2.0) -> int:
        """Pin a user wish, goal, or constraint into persistent IntentBuffer + Cold Archive."""
        with self._lock:
            out = self.intents.pin(text, priority=priority, turn_id=self.ctrl.turn_count)
            self.tiered.record_cold(text, source=f"intent:{out}", doc_id="intents", rev=self.ctrl.turn_count)
            self._bump_mutation()
            return out

    def pin_important(
        self,
        text: str,
        *,
        category: str = "rule",
        priority: float = 3.0,
        source: str = "user",
    ) -> dict | None:
        """Store a permanent important fact/rule into the dedicated Important Vector DB (always injected)."""
        with self._lock:
            rec = self.pinned.pin(text, category=category, priority=priority, source=source)
            if rec is None:
                return None
            self._bump_mutation()
            return {
                "id": rec.record_id,
                "category": rec.category,
                "priority": rec.priority,
                "source": rec.source,
                "text": rec.text,
            }

    def list_important(self, limit: int = 32) -> list[dict]:
        """List permanent important context records from the dedicated Important Vector DB."""
        return [
            {
                "id": r.record_id,
                "category": r.category,
                "priority": r.priority,
                "source": r.source,
                "text": r.text,
            }
            for r in self.pinned.list_records(limit=limit)
        ]

    def search_important(self, query: str, *, top_k: int = 5) -> list[dict]:
        """Vector search inside the dedicated Important Vector DB."""
        return [
            {
                "id": r.record_id,
                "score": score,
                "category": r.category,
                "priority": r.priority,
                "text": r.text,
            }
            for score, r in self.pinned.search(query, top_k=top_k)
        ]

    def unpin_important(self, *, record_id: int | None = None, query: str | None = None) -> int:
        """Remove a permanent important record by ID or substring."""
        with self._lock:
            removed = self.pinned.unpin(record_id=record_id, query=query)
            if removed:
                self._bump_mutation()
            return removed

    def promote_hot(self, text: str, *, source: str = "pinned_hot", priority: float = 3.0) -> int:
        """Explicitly place or promote a compact verified nugget into the Hot Context tier."""
        with self._lock:
            out = self.tiered.promote_to_hot(text, source=source, priority=priority, rev=self.ctrl.turn_count)
            self._bump_mutation()
            return out

    def search_cold(self, query: str, *, top_k: int = 4, max_chars: int = 2400) -> list[dict]:
        """Inspect matching verbatim excerpts from the full Cold Archive."""
        hits = self.tiered.search_cold(query, top_k=top_k, max_chars=max_chars)
        return [
            {
                "record_id": rec.record_id,
                "source": rec.source,
                "doc_id": rec.doc_id,
                "score": round(score, 3),
                "created_rev": rec.created_rev,
                "excerpt": excerpt,
            }
            for score, rec, excerpt in hits
        ]

    def list_intents(self, limit: int = 100) -> list[dict]:
        """List active user wishes/goals in priority order."""
        return [
            {"id": e.intent_id, "text": e.text, "priority": e.priority, "turn_id": e.turn_id}
            for e in self.intents.list(limit=limit)
        ]

    def forget_intent(self, intent_id: int) -> bool:
        with self._lock:
            ok = self.intents.remove(intent_id)
            if ok:
                self._bump_mutation()
            return ok

    def clear_intents(self) -> int:
        with self._lock:
            removed = self.intents.clear()
            if removed:
                self._bump_mutation()
            return removed

    def working_context(self) -> dict:
        """Inspect current active topic, entities, and recent dialogue turns."""
        return self.pipeline.working_snapshot()

    def ask_context(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        max_chars: int | None = None,
        check_cold: bool = True,
        promote_cold: bool = True,
    ) -> ControllerContext:
        return self.pipeline.build_context(
            question,
            top_k=top_k,
            min_score=min_score,
            max_chars=max_chars,
            check_cold=check_cold,
            promote_cold=promote_cold,
        )

    def ask_context_dynamic(
        self,
        question: str,
        *,
        model_ctx_tokens: int = 8192,
        reserve_reply_tokens: int = 512,
        min_mem_tokens: int = 128,
        max_mem_tokens: int = 1200,
    ) -> dict:
        """Dynamically adapt retrieval depth and token budget to query and memory size."""
        count = self.ctrl.vec_db.record_count() if self.ctrl.vec_db is not None else 0
        provider = self.components.retrieval_budget_provider
        budget = self.components.context_budget(
            question,
            count,
            self.ctrl.bpcn if provider is None else provider,
            model_ctx_tokens=model_ctx_tokens,
            reserve_reply_tokens=reserve_reply_tokens,
            min_mem_tokens=min_mem_tokens,
            max_mem_tokens=max_mem_tokens,
        )
        if budget.top_k < 1 or not 0 <= budget.min_score <= 1 or budget.mem_token_budget < 1:
            raise ValueError("invalid retrieval budget from policy")
        ctx = self.ask_context(
            question,
            top_k=budget.top_k,
            min_score=budget.min_score,
            max_chars=int(budget.mem_token_budget * 3.5),
        )
        return {
            "context": ctx,
            "dynamic_top_k": budget.top_k,
            "dynamic_min_score": budget.min_score,
            "mem_token_budget": budget.mem_token_budget,
            "est_context_tokens": max(1, int(len(ctx.prompt_context) / 3.5)),
            "bpcn_gate": budget.gate,
        }

    def map_reduce_query(
        self,
        giant_text: str,
        llm_call: Callable[[str, str], str],
        *,
        task_instruction: str = "Summarize and synthesize all key facts from the entire input.",
        max_prompt_chars: int = 10000,
        overlap: int = 200,
        max_workers: int = 1,
    ) -> dict:
        return self.long_query.map_reduce_query(
            giant_text,
            llm_call,
            task_instruction=task_instruction,
            max_prompt_chars=max_prompt_chars,
            overlap=overlap,
            max_workers=max_workers,
        )

    def process_giant_query(
        self,
        giant_query: str,
        llm_call: Callable[[str, str], str],
        *,
        task_instruction: str = "Analyze the text below using the retrieved memory context and answer the final question.",
        max_prompt_chars: int = 12000,
        pre_filter_top_k: int = 5,
        mode: str = "auto",
    ) -> dict:
        return self.long_query.process_giant_query(
            giant_query,
            llm_call,
            task_instruction=task_instruction,
            max_prompt_chars=max_prompt_chars,
            pre_filter_top_k=pre_filter_top_k,
            mode=mode,
        )

    def run_dynamic(
        self,
        user_input: str,
        llm_call: Callable[[str, str], str],
        *,
        model_ctx_tokens: int = 8192,
        reserve_reply_tokens: int = 512,
    ) -> dict:
        """Unified dynamic execution: direct adaptive context, prefilter, or map-reduce."""
        est_tokens = int(len(user_input) / 3.5)
        max_prompt_chars = int((model_ctx_tokens - reserve_reply_tokens) * 3.5)
        if est_tokens <= int(model_ctx_tokens * 0.45):
            dyn = self.ask_context_dynamic(
                user_input,
                model_ctx_tokens=model_ctx_tokens,
                reserve_reply_tokens=reserve_reply_tokens,
            )
            ctx = dyn["context"]
            sys_p = (
                "Follow all constraints in [USER INTENT BUFFER] and answer concisely using ONLY the [MEMORY] records below. "
                "If multiple turns appear, the HIGHER turn_N is ALWAYS the latest update. "
                "If absent, reply UNKNOWN."
            )
            ans = llm_call(sys_p, f"{ctx.prompt_context}\n\nQuestion: {user_input}")
            return {"strategy": f"dynamic_{ctx.mode}", "answer": ans, **{k: v for k, v in dyn.items() if k != "context"}}
        return self.process_giant_query(user_input, llm_call, max_prompt_chars=max_prompt_chars, mode="auto")

    def set_reasoning_mode(self, mode: str, *, stream: bool | None = None) -> str:
        """Configure active reasoning mode ('fast' | 'thinking' | 'extended' | 'auto') at runtime."""
        return self.qa.set_reasoning_mode(mode, stream=stream)

    def ask_weightopt(self, question: str, client, *, max_new_bytes: int | None = None) -> dict:
        return self.qa.ask_weightopt(question, client, max_new_bytes=max_new_bytes)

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
        return self.qa.ask(
            question,
            model_ctx_tokens=model_ctx_tokens,
            system_prompt=system_prompt,
            reasoning_mode=reasoning_mode,
            stream=stream,
            json_mode=json_mode,
            response_format=response_format,
            temperature=temperature,
            max_tokens=max_tokens,
            fast_exact_reply=fast_exact_reply,
            use_cache=use_cache,
            enable_cold_fallback=enable_cold_fallback,
            cold_retry_policy=cold_retry_policy,
            on_event=on_event,
            on_think=on_think,
            on_token=on_token,
        )

    def ask_with_tools(
        self,
        question: str,
        *,
        tools: ToolRegistry | bool = True,
        max_tool_rounds: int = 3,
        reasoning_mode: str | None = None,
        stream: bool | None = None,
        system_prompt: str | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        """Answer using registered/memory tools alongside RAG and working context."""
        return self.agent.ask_with_tools(
            question,
            tools=tools,
            max_tool_rounds=max_tool_rounds,
            reasoning_mode=reasoning_mode,
            stream=stream,
            system_prompt=system_prompt,
            on_event=on_event,
            on_think=on_think,
            on_token=on_token,
        )

    def plan(
        self,
        goal: str,
        *,
        execute: bool = False,
        reasoning_mode: str = "thinking",
        step_reasoning_mode: str | None = None,
        max_steps: int = 5,
        tools: ToolRegistry | bool | None = None,
        stream: bool | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        """Plan Mode: generate a structured checklist plan and optionally execute it."""
        return self.agent.plan(
            goal,
            execute=execute,
            reasoning_mode=reasoning_mode,
            step_reasoning_mode=step_reasoning_mode,
            max_steps=max_steps,
            tools=tools,
            stream=stream,
            on_event=on_event,
            on_think=on_think,
            on_token=on_token,
        )

    def stream_plan(self, goal: str, **kwargs) -> Iterator[ThinkingEvent]:
        """Yield live events across planning and optional step execution."""
        return self.agent.stream_plan(goal, **kwargs)

    def run_goal(
        self,
        goal: str,
        *,
        success_criteria: Sequence[str] | None = None,
        max_iterations: int = 4,
        reasoning_mode: str = "thinking",
        step_reasoning_mode: str | None = None,
        execution_mode: str = "plan",
        tools: ToolRegistry | bool | None = None,
        verifier_fn: Callable[[str, dict], tuple[bool, str]] | None = None,
        stream: bool | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        """Goal Mode: iterate execute -> verify until success_criteria pass."""
        return self.agent.run_goal(
            goal,
            success_criteria=success_criteria,
            max_iterations=max_iterations,
            reasoning_mode=reasoning_mode,
            step_reasoning_mode=step_reasoning_mode,
            execution_mode=execution_mode,
            tools=tools,
            verifier_fn=verifier_fn,
            stream=stream,
            on_event=on_event,
            on_think=on_think,
            on_token=on_token,
        )

    def stream_goal(self, goal: str, **kwargs) -> Iterator[ThinkingEvent]:
        """Yield live events across Goal Mode iterations and verification passes."""
        return self.agent.stream_goal(goal, **kwargs)

    def deploy(
        self,
        target_dir: str | Path = ".",
        *,
        build_cmd: str | Sequence[str] | None = None,
        deploy_cmd: str | Sequence[str] | None = None,
        test_cmd: str | Sequence[str] | None = None,
        dry_run: bool = False,
        stop_on_build_failure: bool = True,
        timeout_s: float = 120.0,
        use_llm_diagnosis: bool = True,
        reasoning_mode: str = "fast",
        env_extra: dict[str, str] | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        stream: bool | None = None,
    ) -> dict:
        """Deploy Mode: build, deploy, run tests, generate structured bug list, and persist findings."""
        return self.ops.deploy(
            target_dir,
            build_cmd=build_cmd,
            deploy_cmd=deploy_cmd,
            test_cmd=test_cmd,
            dry_run=dry_run,
            stop_on_build_failure=stop_on_build_failure,
            timeout_s=timeout_s,
            use_llm_diagnosis=use_llm_diagnosis,
            reasoning_mode=reasoning_mode,
            env_extra=env_extra,
            on_event=on_event,
            on_think=on_think,
            stream=stream,
        )

    def stream_deploy(self, target_dir: str | Path = ".", **kwargs) -> Iterator[ThinkingEvent]:
        """Stream live deploy build/test/bug-list events."""
        return self.ops.stream_deploy(target_dir, **kwargs)

    def configurate(
        self,
        target_dir: str | Path = ".",
        *,
        packages: Sequence[str] = (),
        binaries: Sequence[str] = ("git", "cmake", "nvidia-smi"),
        include_optional: bool = False,
        require_cuda: bool = False,
        apply: bool = False,
        verify: bool = True,
        pip_index_url: str | None = None,
        pip_args: Sequence[str] = (),
        use_llm_advisor: bool = False,
        reasoning_mode: str = "fast",
        timeout_s: float = 300.0,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        stream: bool | None = None,
    ) -> dict:
        """Configurate Mode: audit hardware/dependencies, resolve complex toolchains, apply & verify."""
        return self.ops.configurate(
            target_dir,
            packages=packages,
            binaries=binaries,
            include_optional=include_optional,
            require_cuda=require_cuda,
            apply=apply,
            verify=verify,
            pip_index_url=pip_index_url,
            pip_args=pip_args,
            use_llm_advisor=use_llm_advisor,
            reasoning_mode=reasoning_mode,
            timeout_s=timeout_s,
            on_event=on_event,
            on_think=on_think,
            stream=stream,
        )

    configure = configurate

    def stream_configurate(self, target_dir: str | Path = ".", **kwargs) -> Iterator[ThinkingEvent]:
        """Stream live dependency resolution, installation, and verification events."""
        return self.ops.stream_configurate(target_dir, **kwargs)

    def generate_image(self, prompt: str = "", **kwargs) -> dict:
        """Image-Generator Mode: white canvas -> contour dataset -> pixel tensor PNG executor."""
        return self.media.generate_image(prompt, **kwargs)

    def stream_image(self, prompt: str = "", **kwargs) -> Iterator[ThinkingEvent]:
        """Stream live image planning, contour extraction, rasterization, and memory events."""
        return self.media.stream_image(prompt, **kwargs)

    def generate_video(self, prompt: str = "", **kwargs) -> dict:
        """Video-Generator Mode: white canvas -> contour keyframes -> physics tensor APNG/AVI executor."""
        return self.media.generate_video(prompt, **kwargs)

    def stream_video(self, prompt: str = "", **kwargs) -> Iterator[ThinkingEvent]:
        """Stream live video physics planning, keyframe contour, and frame rendering events."""
        return self.media.stream_video(prompt, **kwargs)

    def generate_sound(self, prompt: str = "", **kwargs) -> dict:
        """Sound-Generator Mode: silence canvas -> acoustic contour dataset -> DSP tensor WAV executor."""
        return self.media.generate_sound(prompt, **kwargs)

    generate_audio = generate_sound

    def stream_sound(self, prompt: str = "", **kwargs) -> Iterator[ThinkingEvent]:
        """Stream live audio contour synthesis and WAV rendering events."""
        return self.media.stream_sound(prompt, **kwargs)

    stream_audio = stream_sound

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
        return self.qa.ask_refined(
            question,
            required_terms=required_terms,
            max_repairs=max_repairs,
            model_ctx_tokens=model_ctx_tokens,
            system_prompt=system_prompt,
            reasoning_mode=reasoning_mode,
            stream=stream,
            on_event=on_event,
            on_think=on_think,
            on_token=on_token,
        )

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
        return self.qa.chat(
            user_message,
            remember_turn=remember_turn,
            remember_reply=remember_reply,
            auto_pin_intent=auto_pin_intent,
            model_ctx_tokens=model_ctx_tokens,
            reasoning_mode=reasoning_mode,
            stream=stream,
            json_mode=json_mode,
            fast_exact_reply=fast_exact_reply,
            on_event=on_event,
            on_think=on_think,
            on_token=on_token,
        )

    def stream_ask(self, question: str, **kwargs) -> Iterator[ThinkingEvent]:
        """Stream real-time context, thinking, answer, and metrics events for a query."""
        return self.qa.stream_ask(question, **kwargs)

    def stream_chat(self, user_message: str, **kwargs) -> Iterator[ThinkingEvent]:
        """Stream real-time events for a stateful dialogue turn."""
        return self.qa.stream_chat(user_message, **kwargs)

    def run_local(self, user_input: str, *, model_ctx_tokens: int | None = None) -> dict:
        return self.run_dynamic(
            user_input,
            self.llm,
            model_ctx_tokens=model_ctx_tokens or self.llm.cfg.ctx_tokens,
            reserve_reply_tokens=self.llm.cfg.max_tokens,
        )

    def list_facts(self, limit: int = 100) -> list[dict]:
        facts = self.ctrl.svyaz.store.list(namespace=self.ctrl.config.namespace, limit=limit)
        return [{"entity": f.entity, "relation": f.relation, "value": f.value, "revision": f.revision} for f in facts]

    def forget_entity(self, entity: str) -> int:
        """Remove an entity from FactStore, vector index, evidence, working memory, tiered store, and dedup cache."""
        with self._lock:
            deleted_facts, deleted_texts = self.ctrl.forget_entity(entity)
            self.working.remove_entity(entity)
            self.tiered.forget_entity(entity)
            for txt in deleted_texts:
                h = hashlib.blake2b(txt.strip().encode("utf-8"), digest_size=16).hexdigest()
                self._seen_hashes.discard(h)
            self._bump_mutation()
            return deleted_facts

    def compact(self) -> dict[str, int]:
        with self._lock:
            return self.ctrl.compact()

    def inspect_query(self, question: str) -> dict:
        ctx = self.ask_context(question)
        search_q = question if len(question) <= 600 else question[-350:]
        vec_hits = self.ctrl.vec_db.search(search_q) if self.ctrl.vec_db else []
        return {
            "mode": ctx.mode,
            "context_chars": len(ctx.prompt_context),
            "vector_top": [{"turn_id": h.turn_id, "score": round(h.score, 4), "text": h.text[:80]} for h in vec_hits],
        }

    def reset(self) -> None:
        with self._lock:
            self._seen_hashes.clear()
            self.dedup_skipped = 0
            self.intents.clear()
            self.working.clear()
            self.tiered.clear()
            self.pinned.clear()
            self.ctrl.reset()
            self._restore_records()
            self.qa.invalidate_cache()
            self._bump_mutation()

    def bpcn_status(self) -> dict:
        if self.ctrl.bpcn is None:
            return {"enabled": False}
        return self.ctrl.bpcn.telemetry()

    def stats(self) -> dict:
        return {
            "namespace": self.ctrl.config.namespace,
            "turns_indexed": self.ctrl.turn_count,
            "dedup_skipped": self.dedup_skipped,
            "fact_store": self.ctrl.svyaz.store.stats(),
            "vector_items": self.ctrl.vec_db.record_count() if self.ctrl.vec_db is not None else 0,
            "query_cache_entries": self.ctrl.vec_db.query_cache_size() if self.ctrl.vec_db is not None else 0,
            "answer_cache": {"hits": self.qa.cache_hits, "misses": self.qa.cache_misses},
            "user_intents": len(self.intents.list(limit=1000)),
            "active_topic": self.working.active_topic(),
            "tiered_context": self.tiered.stats(),
            "pinned_important": self.pinned.stats(),
            "extensions": list(self._extensions),
            "bpcn": self.bpcn_status(),
        }

    def register_extension(self, extension: Any) -> Any:
        """Attach a NexusExtension module onto this memory host (idempotent by extension name)."""
        name = str(getattr(extension, "name", "") or type(extension).__name__)
        with self._lock:
            prev = self._extensions.get(name)
            if prev is extension:
                return extension
            if prev is not None:
                detach_prev = getattr(prev, "detach", None)
                if detach_prev is not None:
                    detach_prev()
            self._extensions[name] = extension
        attach_fn = getattr(extension, "attach", None)
        if attach_fn is not None:
            attach_fn(self)
        return extension

    def unregister_extension(self, name: str) -> bool:
        """Detach and remove a named extension module."""
        with self._lock:
            ext = self._extensions.pop(name, None)
        if ext is None:
            return False
        detach_fn = getattr(ext, "detach", None)
        if detach_fn is not None:
            detach_fn()
        return True

    def get_extension(self, name: str) -> Any | None:
        return self._extensions.get(name)

    def list_extensions(self) -> list[dict[str, str]]:
        return [
            {"name": k, "version": str(getattr(v, "version", "0.0.0"))}
            for k, v in self._extensions.items()
        ]

    def extension_tools(self) -> list[Any]:
        """Collect all ToolSpec instances registered by attached extensions."""
        collected: list[Any] = []
        for ext in self._extensions.values():
            tools_fn = getattr(ext, "tools", None)
            if callable(tools_fn):
                collected.extend(tools_fn())
        return collected

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with ExitStack() as stack:
            for ext in list(self._extensions.values()):
                detach_fn = getattr(ext, "detach", None)
                if detach_fn is not None:
                    stack.callback(detach_fn)
            self._extensions.clear()
            stack.callback(self.pinned.close)
            stack.callback(self.tiered.close)
            stack.callback(self.working.close)
            stack.callback(self.intents.close)
            stack.callback(self.ctrl.close)
            close = getattr(self.llm, "close", None)
            if close is not None:
                stack.callback(close)
            close = getattr(self.long_query, "close", None)
            if close is not None:
                stack.callback(close)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
