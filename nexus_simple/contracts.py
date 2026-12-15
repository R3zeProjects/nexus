"""Public structural contracts for replaceable Nexus components.

Factories must return fresh, owned instances unless explicitly documented otherwise.
The host owns the lifecycle; no plugin discovery or dynamic code execution is implicit.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Protocol, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from .memory import NexusMemory
    from .memory_core.store import Fact
    from .retrieval.evidence import Evidence
    from .retrieval.vector_store import VectorHit
    from .runtimes.local_llm import LocalLLMConfig, LocalLLMReply


@dataclass(frozen=True, slots=True)
class VectorRecord:
    turn_id: int
    source: str
    text: str


@dataclass(frozen=True, slots=True)
class RetrievalBudget:
    top_k: int
    min_score: float
    mem_token_budget: int
    gate: dict | None = None


class FactBackend(Protocol):
    def get(self, entity: str, relation: str, *, namespace: str = 'default') -> Fact | None: ...
    def put(self, entity: str, relation: str, value: str, **policy: Any) -> Fact: ...
    def list(self, *, namespace: str = 'default', relation: str | None = None,
             limit: int = 4096) -> list[Fact]: ...
    def delete(self, entity: str, relation: str, **policy: Any) -> bool: ...
    def stats(self) -> dict: ...
    def close(self) -> None: ...


class EvidenceBackend(Protocol):
    def add(self, source: str, text: str) -> Any: ...
    def search(self, text: str, top_k: int = 3) -> list[Evidence]: ...


class EmbeddingBackend(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class VectorBackend(Protocol):
    """Records contain metadata only; implementations need not expose internal vectors."""
    def add_many(self, items: list[tuple[int, str, str]], batch_size: int = 32) -> None: ...
    def search(self, query: str, top_k: int | None = None) -> list[VectorHit]: ...
    def records(self) -> Iterable[VectorRecord]: ...
    def record_count(self) -> int: ...
    def query_cache_size(self) -> int: ...
    def close(self) -> None: ...


class BudgetProvider(Protocol):
    def recommend_budget(self, question: str) -> dict: ...


class BudgetBackend(BudgetProvider, Protocol):
    def step(self, text: str, *, write: bool = False) -> dict: ...
    def telemetry(self) -> dict: ...
    def reset(self) -> None: ...


class TextClient(Protocol):
    cfg: LocalLLMConfig
    def chat(self, system_prompt: str, user_prompt: str, **options: Any) -> LocalLLMReply: ...
    def __call__(self, system_prompt: str, user_prompt: str) -> str: ...


class Chunker(Protocol):
    def __call__(self, text: str, max_chars: int = 600, overlap: int = 100) -> list[str]: ...


class FusionPolicy(Protocol):
    def __call__(self, vector_hits: Sequence[VectorHit], evidence_hits: Sequence[Evidence]) -> list[tuple[int, tuple[str, str]]]: ...


class ContextBudgetPolicy(Protocol):
    def __call__(self, question: str, count: int, bpcn: BudgetProvider | None, *,
                 model_ctx_tokens: int, reserve_reply_tokens: int,
                 min_mem_tokens: int, max_mem_tokens: int) -> RetrievalBudget: ...


class LongQueryBackend(Protocol):
    def map_reduce_query(self, text: str, llm_call: Any, **options: Any) -> dict: ...
    def process_giant_query(self, text: str, llm_call: Any, **options: Any) -> dict: ...


class GenerationBackend(Protocol):
    def ask(self, memory: NexusMemory, question: str, *, max_new_bytes: int | None,
            max_new_tokens: int) -> dict: ...
    def chat(self, memory: NexusMemory, message: str, *, max_new_bytes: int | None,
             max_new_tokens: int, **options: Any) -> dict: ...
    def close(self) -> None: ...


class ExpertPredictor(Protocol):
    """Numeric feature batches and explicit task IDs; never a text-LLM contract."""
    def predict(self, features: Any, tasks: Any) -> Any: ...
    def close(self) -> None: ...
    def stats(self) -> Mapping[str, Any]: ...


class NexusExtension(Protocol):
    """Pluggable extension contract anchored cleanly to a NexusMemory host."""
    name: str
    version: str
    def attach(self, memory: NexusMemory) -> Any: ...
    def detach(self) -> None: ...
    def tools(self) -> Sequence[Any]: ...
