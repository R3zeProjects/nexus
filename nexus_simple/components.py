"""Per-engine dependency injection. Default factories import optional code on demand."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, TYPE_CHECKING
from .contracts import (FactBackend, EvidenceBackend, EmbeddingBackend, VectorBackend,
                        BudgetBackend, BudgetProvider, TextClient, Chunker, FusionPolicy, ContextBudgetPolicy,
                        ExpertPredictor, LongQueryBackend)
from .context.chunking import chunk_text
from .context.budget import adaptive_budget
from .retrieval.fusion import reciprocal_rank_fusion

if TYPE_CHECKING:
    from .retrieval.vector_store import EmbedderConfig, VectorDBConfig
    from .runtimes.local_llm import LocalLLMConfig
    from .memory_core.controller import SVYAZControllerConfig
    from .distributed.config import DistributedConfig
    from .memory import NexusMemory


def make_fact(path, **limits):
    from .memory_core.store import FactStore
    return FactStore(path, **limits)


def make_evidence(**limits):
    from .retrieval.evidence import EvidenceIndex
    return EvidenceIndex(**limits)


def make_embedder(config):
    from .retrieval.vector_store import create_embedder
    return create_embedder(config)


def make_vector(config, embed_config, embedder):
    from .retrieval.vector_store import VectorMemoryIndex
    return VectorMemoryIndex(config, embed_config, embedder=embedder)


def make_budget(config):
    from .bpcn.bridge import BPCNEngine
    return BPCNEngine(seed=config.bpcn_seed, compressed_path=config.bpcn_compressed_path,
                      compact_recurrence=config.bpcn_compact_recurrence,
                      packed_bits=config.bpcn_packed_bits)


def make_text(config):
    from .runtimes.local_llm import LocalLLMClient
    return LocalLLMClient(config)


def make_experts(config):
    from .distributed.runtime import build_predictor
    return build_predictor(config)


def make_weightopt(archive, **options):
    from .runtimes.weight_compression import WeightOptClient
    return WeightOptClient(archive, **options)


def make_acsoe(model_path, **options):
    from .runtimes.acsoe import ACSOEClient
    return ACSOEClient(model_path, **options)


def make_long_query(context, chunker):
    from .context.long_query import LongQueryProcessor
    return LongQueryProcessor(context, chunker)


@dataclass(frozen=True, slots=True)
class ComponentFactories:
    """Replace individual algorithms with callables conforming to public contracts."""
    fact_store: Callable[..., FactBackend] = make_fact
    evidence: Callable[..., EvidenceBackend] = make_evidence
    embedder: Callable[[EmbedderConfig], EmbeddingBackend] = make_embedder
    vector_index: Callable[[VectorDBConfig, EmbedderConfig, EmbeddingBackend], VectorBackend] = make_vector
    budget: Callable[[SVYAZControllerConfig], BudgetBackend] = make_budget
    text_client: Callable[[LocalLLMConfig], TextClient] = make_text
    chunker: Chunker = chunk_text
    fusion: FusionPolicy = reciprocal_rank_fusion
    context_budget: ContextBudgetPolicy = adaptive_budget
    expert_predictor: Callable[[DistributedConfig], ExpertPredictor] = make_experts
    weightopt_client: Callable = make_weightopt
    acsoe_client: Callable = make_acsoe
    long_query: Callable[[NexusMemory, Chunker], LongQueryBackend] = make_long_query
    retrieval_budget_provider: BudgetProvider | None = None
