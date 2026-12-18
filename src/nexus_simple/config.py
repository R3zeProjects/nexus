"""Typed configuration for independent Nexus subsystems; JSON never executes plugins."""
from __future__ import annotations
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Mapping
import json
import math
from .distributed.config import DistributedConfig


@dataclass(frozen=True, slots=True)
class StorageSettings:
    save_dir: str | Path | None = None
    namespace: str = 'default'
    fact_db_path: str | None = None
    vector_db_path: str | None = None
    fact_capacity: int = 4096
    fact_payload_bytes: int = 16 * 1024**2
    fact_audit_limit: int = 4096
    evidence_max_bytes: int = 32 * 1024**2
    evidence_max_sentences: int = 100000


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    enabled: bool = True
    vector_backend: str = 'sqlite'
    vector_sqlite_compression: bool = False
    embed_provider: str = 'local_http'
    embed_model: str = 'text-embedding-nomic-embed-text-v1.5'
    embed_url: str | None = None
    embed_dim: int = 384
    min_score: float = 0.35
    top_k: int = 3
    vector_block_rows: int = 0

    def __post_init__(self):
        if min(self.embed_dim, self.top_k) < 1 or not 0 <= self.min_score <= 1:
            raise ValueError('invalid retrieval settings')


@dataclass(frozen=True, slots=True)
class ContextSettings:
    dedup: bool = True
    chunk_chars: int = 600
    chunk_overlap: int = 100
    max_context_chars: int = 2400
    literal_fact_reply: bool = False

    def __post_init__(self):
        if self.chunk_chars < 1 or not 0 <= self.chunk_overlap < self.chunk_chars or self.max_context_chars < 1:
            raise ValueError('invalid context settings')


@dataclass(frozen=True, slots=True)
class LLMSettings:
    local_backend: str = 'lmstudio'
    llm_url: str | None = None
    llm_model: str = 'local-model'
    llm_ctx_tokens: int = 4096
    llm_max_tokens: int = 512
    disable_thinking: bool = True
    llm_temperature: float = 0.0
    llm_timeout_s: float = 120.0
    reasoning_mode: str | None = None
    reasoning_effort: str | None = None
    reasoning_budget_tokens: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    seed: int | None = None
    stream: bool = False

    def __post_init__(self):
        if (min(self.llm_ctx_tokens, self.llm_max_tokens) < 1
                or self.llm_max_tokens >= self.llm_ctx_tokens
                or not math.isfinite(self.llm_timeout_s) or self.llm_timeout_s <= 0
                or not math.isfinite(self.llm_temperature) or self.llm_temperature < 0):
            raise ValueError('invalid LLM settings')
        if self.reasoning_mode is not None and self.reasoning_mode.strip().lower() not in ('fast', 'thinking', 'extended', 'auto'):
            raise ValueError('invalid reasoning_mode')
        if self.reasoning_effort is not None and self.reasoning_effort not in ('low', 'medium', 'high'):
            raise ValueError('invalid reasoning_effort')
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError('invalid top_p')


@dataclass(frozen=True, slots=True)
class BPCNSettings:
    use_bpcn: bool = True
    bpcn_seed: int = 11
    bpcn_compressed_path: str | Path | None = None
    bpcn_compact_recurrence: bool = False
    bpcn_packed_bits: int | None = None

    def __post_init__(self):
        if not self.use_bpcn and self.bpcn_compact_recurrence:
            raise ValueError('compact BPCN requires BPCN to be enabled')
        if self.bpcn_packed_bits is not None and self.bpcn_packed_bits not in (4, 8):
            raise ValueError('bpcn_packed_bits must be 4, 8, or None')


@dataclass(frozen=True, slots=True)
class WeightOptSettings:
    archive: str | Path | None = None
    mode: str = 'packed'
    max_new_bytes: int = 64

    def __post_init__(self):
        if self.max_new_bytes < 1:
            raise ValueError('invalid WeightOpt generation limit')


@dataclass(frozen=True, slots=True)
class ACSOESettings:
    model_path: str | Path | None = None
    work_dir: str | Path | None = None
    executable: str | Path | None = None
    page_tokens: int = 128
    cache_pages: int = 8
    chunk_tokens: int = 128
    max_context: int | None = None
    allow_extended: bool = False
    retain_latest: bool = False

    def __post_init__(self):
        if (self.model_path is None) != (self.work_dir is None):
            raise ValueError('ACSOE model_path and work_dir are required together')
        if min(self.page_tokens, self.chunk_tokens) < 1 or self.cache_pages < 0 or (self.max_context is not None and self.max_context < 1):
            raise ValueError('invalid ACSOE settings')


@dataclass(frozen=True, slots=True)
class NexusConfig:
    storage: StorageSettings = field(default_factory=StorageSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    context: ContextSettings = field(default_factory=ContextSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    bpcn: BPCNSettings = field(default_factory=BPCNSettings)
    weightopt: WeightOptSettings = field(default_factory=WeightOptSettings)
    acsoe: ACSOESettings = field(default_factory=ACSOESettings)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    def memory_options(self):
        result = {}
        for group in (self.storage, self.retrieval, self.context, self.llm, self.bpcn):
            result.update({f.name: getattr(group, f.name) for f in fields(group)})
        result['use_vector_db'] = result.pop('enabled')
        return result

    @classmethod
    def from_mapping(cls, data: Mapping):
        known = dict(storage=StorageSettings, retrieval=RetrievalSettings,
                     context=ContextSettings, llm=LLMSettings, bpcn=BPCNSettings,
                     weightopt=WeightOptSettings, acsoe=ACSOESettings,
                     distributed=DistributedConfig.from_mapping)
        extra = set(data) - known.keys()
        if extra:
            raise ValueError(f'unknown configuration sections: {sorted(extra)}')
        return cls(**{name: factory(value) if name == 'distributed' else factory(**value)
                      for name, value in data.items() for factory in (known[name],)})

    @classmethod
    def from_json(cls, path):
        return cls.from_mapping(json.loads(Path(path).read_text(encoding='utf-8')))
