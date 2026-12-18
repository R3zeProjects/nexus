"""Unified SVYAZ Memory & Logic Controller for external LLMs.

Combines:
- SVYAZ Core (FactStore SQLite WAL + Session policy + controlled grammar + BM25 EvidenceIndex)
- Configurable VectorMemoryIndex (sqlite / memory / faiss + user-selectable embedding model)
- Chronological hybrid resolution (prevents stale FactStore entries from shadowing newer updates)
"""
from __future__ import annotations
import logging
import re
from dataclasses import dataclass, field
from contextlib import ExitStack
from threading import RLock
from ..components import ComponentFactories
from nexus_simple.memory_core.system import SVYAZ
from nexus_simple.retrieval.vector_store import EmbedderConfig, VectorDBConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SVYAZControllerConfig:
    fact_db_path: str = ":memory:"
    namespace: str = "default"
    use_vector_db: bool = True
    use_bpcn: bool = True
    bpcn_seed: int = 11
    vector_db: VectorDBConfig = field(default_factory=VectorDBConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    bpcn_compressed_path: str | None = None
    bpcn_compact_recurrence: bool = False
    bpcn_packed_bits: int | None = None
    fact_capacity: int = 4096
    fact_payload_bytes: int = 16 * 1024 * 1024
    fact_audit_limit: int = 4096
    evidence_max_bytes: int = 32 * 1024 * 1024
    evidence_max_sentences: int = 100000


@dataclass(frozen=True, slots=True)
class ControllerContext:
    prompt_context: str
    mode: str  # 'exact_fact' | 'hybrid_fact+vec' | 'vector' | 'evidence' | 'miss'
    retrieved_value: str | None = None
    revision: int | None = None


class SVYAZContextController:
    """Unified O(1)-VRAM memory & logic controller with pluggable Vector DB and Embedder."""

    def __init__(
        self,
        config: SVYAZControllerConfig | None = None,
        *,
        db_path: str = ":memory:",
        namespace: str = "default",
        components: ComponentFactories | None = None,
    ):
        if config is None:
            config = SVYAZControllerConfig(fact_db_path=db_path, namespace=namespace)
        if config.bpcn_compact_recurrence and not config.use_bpcn:
            raise ValueError("compact BPCN requires use_bpcn=True")
        self.config = config
        self.components = components or ComponentFactories()
        self.fact_turns: dict[tuple[str, str], int] = {}
        self.turn_count = 0
        self._pending_vec: list[tuple[int, str, str]] = []
        self._lock = RLock()
        self.svyaz = None
        self.vec_db = None
        self.bpcn = None
        self._embedder = None
        self._closed = True
        self._open()

    def _open(self):
        cfg = self.config
        with ExitStack() as rollback:
            svyaz = SVYAZ(path=cfg.fact_db_path, namespace=cfg.namespace, router=False,
                          capacity=cfg.fact_capacity, payload_budget=cfg.fact_payload_bytes,
                          audit_limit=cfg.fact_audit_limit, fact_factory=self.components.fact_store,
                          evidence_factory=self.components.evidence,
                          evidence_max_bytes=cfg.evidence_max_bytes,
                          evidence_max_sentences=cfg.evidence_max_sentences)
            rollback.callback(svyaz.close)
            embedder = vec_db = bpcn = None
            if cfg.use_vector_db:
                embedder = self.components.embedder(cfg.embedder)
                close = getattr(embedder, 'close', None)
                if close is not None:
                    rollback.callback(close)
                vec_db = self.components.vector_index(cfg.vector_db, cfg.embedder, embedder)
                rollback.callback(vec_db.close)
            if cfg.use_bpcn:
                try:
                    bpcn = self.components.budget(cfg)
                except Exception as exc:
                    # Preserve legacy optional-dependency fallback for the default BPCN only.
                    from ..components import make_budget
                    if (cfg.bpcn_compressed_path is not None or cfg.bpcn_compact_recurrence
                            or cfg.bpcn_packed_bits is not None
                            or self.components.budget is not make_budget):
                        raise
                    logger.warning("Default BPCN initialization failed; continuing without BPCN: %s", exc)
                close = getattr(bpcn, 'close', None)
                if close is not None:
                    rollback.callback(close)
            self.svyaz, self.vec_db, self.bpcn, self._embedder = svyaz, vec_db, bpcn, embedder
            self._closed = False
            rollback.pop_all()

    def restore_records(self):
        """Rehydrate evidence, turn IDs, and fact_turns using only the public index contract."""
        if self.vec_db is not None:
            for record in self.vec_db.records():
                self.turn_count = max(self.turn_count, record.turn_id)
                self.svyaz.add_document(record.source, record.text)
                proposal = self.svyaz.session.propose(record.text) if hasattr(self.svyaz, "session") else None
                if proposal is not None and proposal.intent == "write" and proposal.entity and proposal.relation:
                    key = (proposal.entity.casefold(), proposal.relation.casefold())
                    self.fact_turns[key] = max(self.fact_turns.get(key, 0), record.turn_id)
                yield record

    def reset(self):
        with self._lock:
            self.close()
            self._open()
            self.fact_turns.clear()
            self._pending_vec.clear()
            self.turn_count = 0

    def ingest_turn(
        self,
        text: str,
        trusted: bool = True,
        allow_update: bool = True,
        flush_vectors: bool = True,
        *,
        step_bpcn: bool = True,
    ) -> str:
        with self._lock:
            prepare_add = getattr(self.vec_db, "_prepare_add", None) if self.vec_db is not None else None
            commit_prepared = getattr(self.vec_db, "_commit_prepared", None) if self.vec_db is not None else None
            pending_statuses = getattr(self, "_pending_statuses", None)
            if pending_statuses is None:
                pending_statuses = {}
                self._pending_statuses = pending_statuses

            if flush_vectors and self.vec_db is not None and self._pending_vec:
                for ptid, _, ptext in self._pending_vec:
                    if ptext == text:
                        self.flush_vectors()
                        return pending_statuses.pop(ptid, "written")

            next_tid = self.turn_count + 1
            src = f"turn_{next_tid}"
            prepared = None
            if flush_vectors and self.vec_db is not None and prepare_add is not None and commit_prepared is not None:
                prepared = prepare_add([*self._pending_vec, (next_tid, src, text)])

            self.turn_count = next_tid
            self.svyaz.add_document(src, text)
            res = self.svyaz.process(text, mode="controlled", trusted=trusted, allow_update=allow_update)
            if res.status == "written" and res.fact is not None:
                self.fact_turns[(res.fact.entity.casefold(), res.fact.relation.casefold())] = self.turn_count
            if step_bpcn and self.bpcn is not None:
                self.bpcn.step(text, write=(res.status == "written"))
            if self.vec_db is not None:
                if prepared is not None and commit_prepared is not None:
                    try:
                        commit_prepared(prepared)
                    except Exception:
                        self._pending_vec.append((next_tid, src, text))
                        pending_statuses[next_tid] = res.status
                        raise
                    self._pending_vec.clear()
                    pending_statuses.clear()
                else:
                    self._pending_vec.append((next_tid, src, text))
                    pending_statuses[next_tid] = res.status
                    if flush_vectors:
                        self.flush_vectors()
            return res.status

    def ingest_many(self, texts: list[str], trusted: bool = True, allow_update: bool = True) -> list[str]:
        with self._lock:
            if not texts:
                return []
            prepare_add = getattr(self.vec_db, "_prepare_add", None) if self.vec_db is not None else None
            commit_prepared = getattr(self.vec_db, "_commit_prepared", None) if self.vec_db is not None else None
            pending_statuses = getattr(self, "_pending_statuses", None)
            if pending_statuses is None:
                pending_statuses = {}
                self._pending_statuses = pending_statuses

            if self.vec_db is not None and self._pending_vec:
                pending_texts = [t for _, _, t in self._pending_vec]
                if len(pending_texts) >= len(texts) and pending_texts[-len(texts):] == list(texts):
                    pending_tail = self._pending_vec[-len(texts):]
                    recovered = [pending_statuses.get(tid, "written") for tid, _, _ in pending_tail]
                    self.flush_vectors()
                    return recovered

            planned_vec = [
                (self.turn_count + 1 + idx, f"turn_{self.turn_count + 1 + idx}", text)
                for idx, text in enumerate(texts)
            ]
            prepared = None
            if self.vec_db is not None and prepare_add is not None and commit_prepared is not None:
                prepared = prepare_add([*self._pending_vec, *planned_vec])

            step_many = getattr(self.bpcn, "step_many", None) if self.bpcn is not None else None
            if step_many is None:
                statuses = [
                    self.ingest_turn(t, trusted=trusted, allow_update=allow_update, flush_vectors=False)
                    for t in texts
                ]
            else:
                statuses = []
                bpcn_batch: list[tuple[str, bool]] = []
                for t in texts:
                    st = self.ingest_turn(t, trusted=trusted, allow_update=allow_update, flush_vectors=False, step_bpcn=False)
                    statuses.append(st)
                    bpcn_batch.append((t, st == "written"))
                step_many(bpcn_batch)

            if self.vec_db is not None:
                if prepared is not None and commit_prepared is not None:
                    try:
                        commit_prepared(prepared)
                    except Exception:
                        raise
                    self._pending_vec.clear()
                    pending_statuses.clear()
                else:
                    self.flush_vectors()
            return statuses

    def flush_vectors(self):
        with self._lock:
            if self.vec_db is not None and self._pending_vec:
                self.vec_db.add_many(self._pending_vec)
                self._pending_vec.clear()
                pending_statuses = getattr(self, "_pending_statuses", None)
                if pending_statuses is not None:
                    pending_statuses.clear()

    def compact(self) -> dict[str, int]:
        """Physically purge tombstoned entries from vector and evidence indexes."""
        with self._lock:
            vec_purged = 0
            ev_purged = 0
            if self.vec_db is not None:
                compact_vec = getattr(self.vec_db, "compact", None)
                if compact_vec is not None:
                    vec_purged = compact_vec()
            evidence = getattr(self.svyaz, "evidence", None)
            if evidence is not None:
                compact_ev = getattr(evidence, "compact", None)
                if compact_ev is not None:
                    ev_purged = compact_ev()
            return {"vector_purged": vec_purged, "evidence_purged": ev_purged}

    def forget_entity(self, entity: str) -> tuple[int, list[str]]:
        """Delete an entity from FactStore and tombstone matching vector/evidence records."""
        if not entity or not entity.strip():
            return 0, []
        with self._lock:
            self.flush_vectors()
            target = entity.casefold()
            pattern = re.compile(rf"(?<!\w){re.escape(entity.strip())}(?!\w)", re.IGNORECASE)
            deleted_facts = 0
            for f in self.svyaz.store.list(namespace=self.config.namespace, limit=10000):
                if f.entity.casefold() == target or pattern.search(f.entity):
                    if self.svyaz.store.delete(f.entity, f.relation, namespace=self.config.namespace):
                        deleted_facts += 1
            for key in [k for k in self.fact_turns if k[0] == target or pattern.search(k[0])]:
                del self.fact_turns[key]
            turn_ids: list[int] = []
            sources: set[str] = set()
            deleted_texts: list[str] = []
            if self.vec_db is not None:
                for record in self.vec_db.records():
                    if pattern.search(record.text):
                        turn_ids.append(record.turn_id)
                        sources.add(record.source)
                        deleted_texts.append(record.text)
                delete_turns = getattr(self.vec_db, "delete_turns", None)
                if delete_turns is not None and turn_ids:
                    delete_turns(turn_ids)

            evidence = getattr(self.svyaz, "evidence", None)
            if evidence is not None:
                for doc in getattr(evidence, "docs", ()):
                    if doc.source not in sources and pattern.search(doc.text):
                        sources.add(doc.source)
                        deleted_texts.append(doc.text)
                delete_sources = getattr(evidence, "delete_sources", None)
                if delete_sources is not None and sources:
                    delete_sources(sources)

            return deleted_facts, deleted_texts

    def build_context(self, question: str, *, top_k: int | None = None,
                      min_score: float | None = None) -> ControllerContext:
        with self._lock:
            self.flush_vectors()
            if self.bpcn is not None:
                self.bpcn.step(question, write=False)
            res = self.svyaz.ask(question)

            vec_hits = []
            if self.vec_db is not None:
                min_s = self.config.vector_db.min_score if min_score is None else min_score
                k = self.config.vector_db.top_k if top_k is None else top_k
                vec_hits = [h for h in self.vec_db.search(question, top_k=k) if h.score >= min_s]

            ev_hits = self.svyaz.search_evidence(question, top_k=3)
            fused_sorted = self.components.fusion(vec_hits, ev_hits)

            if res.status == "read" and res.fact is not None:
                fturn = self.fact_turns.get((res.fact.entity.casefold(), res.fact.relation.casefold()), 0)
                if top_k is not None and top_k > 4:
                    extra = [(tid, src, txt) for tid, (src, txt) in fused_sorted if tid != fturn]
                else:
                    extra = [(tid, src, txt) for tid, (src, txt) in fused_sorted if tid > fturn]
                if extra:
                    lines = [
                        "[MEMORY RECORDS (chronological — ALWAYS prefer the HIGHEST turn_N if it updates the same entity)]",
                        f"- [turn_{fturn}] {res.fact.entity} — {res.fact.relation}: {res.fact.value}",
                    ]
                    lines.extend(f"- [{src}] {txt}" for _, src, txt in extra)
                    return ControllerContext("\n".join(lines), "hybrid_fact+vec", res.fact.value, res.fact.revision)
                lines = [f"[FACTSTORE | turn_{fturn} | rev={res.fact.revision}] {res.fact.entity} | {res.fact.relation} = {res.fact.value}"]
                return ControllerContext("\n".join(lines), "exact_fact", res.fact.value, res.fact.revision)

            if fused_sorted:
                lines = ["[VECTOR+BM25 MEMORY (chronological)]"] + [f"- [{src}] {txt}" for _, (src, txt) in fused_sorted]
                return ControllerContext("\n".join(lines), "vector", None, None)

            return ControllerContext("[NO VERIFIED RECORD IN MEMORY]", "miss", None, None)

    def close(self):
        if self._closed:
            return
        self._closed = True
        with ExitStack() as stack:
            stack.callback(self.svyaz.close)
            close = getattr(self._embedder, 'close', None)
            if close is not None:
                stack.callback(close)
            if self.vec_db is not None:
                stack.callback(self.vec_db.close)
            close = getattr(self.bpcn, 'close', None)
            if close is not None:
                stack.callback(close)
            self.bpcn = None
            self._embedder = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
