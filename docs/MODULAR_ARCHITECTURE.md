# Modular Nexus architecture

The active Python package is organized around explicit replaceable component contracts. The historical research archive, bundled BPCN checkpoint format, native C++23 sources, RNC/WeightOpt implementations, and existing public import paths are retained. The source of the new distributed subsystem is `R3zeProjects/nexus-other` at commit `75cf66d89579dd61d1b88d0b777ceea781a87343` (v0.8), integrated at the repository owner's request. Its independent v0.7 experiment remains in its source repository. No third-party license for that source is inferred from repository visibility.

## Layout

| Package / file | Responsibility |
|---|---|
| `engine.py` | Composition, named text backend dispatch, lazy numeric experts, lifecycle |
| `memory.py` | Stable memory facade, ingestion, context and text calls |
| `config.py` | Typed per-subsystem settings and strict JSON section selection |
| `contracts.py` | Public structural interfaces and metadata records |
| `components.py` | Per-instance factories; default algorithm wiring |
| `memory_core/` | Trusted fact storage, sessions, grammar, neural proposals, controller |
| `retrieval/embeddings.py` | Embedding providers and token feature cache |
| `retrieval/vector_store.py` | Vector index, storage and search |
| `retrieval/vector_codec.py` | Versioned lossless BLOB encoding and legacy decoding |
| `retrieval/evidence.py` | Packed lexical BM25 |
| `retrieval/fusion.py` | Reciprocal rank fusion |
| `context/` | Chunking, context budget, Map-Reduce and IDF prefilter |
| `runtimes/` | Local HTTP, WeightOpt, ACSOE and text generation adapters |
| `distributed/` | Numeric expert models, TCP/TLS, rate pacing, adaptive batching, replicas, local execution |
| `bpcn/`, `vendor/`, `native/acsoe/` | Research core, codecs and native runtime; retained |

Old module paths such as `nexus_simple.vector_store`, `nexus_simple.store`, `nexus_simple.local_llm`, and `nexus_simple.controller` resolve to the new implementation modules (not duplicate classes). Direct imports of legacy symbols still work. New development should use the domain paths or package-root exports.

## Typed configuration

```python
from nexus_simple import (NexusEngine, NexusConfig, StorageSettings, RetrievalSettings,
                          ContextSettings, BPCNSettings)

config = NexusConfig(
    storage=StorageSettings(save_dir='memory-data', namespace='app'),
    retrieval=RetrievalSettings(embed_provider='hash_offline', vector_backend='sqlite',
                                vector_sqlite_compression=True, embed_dim=384),
    context=ContextSettings(literal_fact_reply=True),
    bpcn=BPCNSettings(use_bpcn=False),
)
with NexusEngine(config=config) as engine:
    engine.memory.ingest('Unit A is active.')
    result = engine.memory.ask_context('Unit A status?')
```

`NexusConfig.from_json('examples/nexus-config.json')` is also supported. Unknown sections or unknown dataclass fields are rejected, and no module names or executable plugins are loaded from JSON. Paths are relative to the process working directory. Legacy constructor keyword arguments continue to work; do not combine them with a `NexusConfig`. Secrets belong in environment variables or trusted Python code, not committed settings files. The optional `embed_api_key` and `embed_callable` remain Python-only `NexusMemory` options; use `ComponentFactories.embedder` for a typed-config custom provider.

## Replacement contracts

A factory is selected per engine or memory instance. The host calls the factory and owns the returned component; factories should create fresh instances, not return a singleton shared across engines. A custom index no longer needs `_items`, `_qcache`, or `db_cfg`. It exposes `records()` (metadata only), `record_count()`, `query_cache_size()`, `add_many()`, `search(query, top_k)`, and `close()`.

| Factory | Arguments | Required output |
|---|---|---|
| `fact_store` | path, `capacity`, `payload_budget`, `audit_limit` | `FactBackend` |
| `evidence` | `max_bytes`, `max_sentences` | `EvidenceBackend`; optional `close()` |
| `embedder` | `EmbedderConfig` | `EmbeddingBackend`; optional `close()` |
| `vector_index` | `VectorDBConfig`, `EmbedderConfig`, embedder instance | `VectorBackend` |
| `budget` | `SVYAZControllerConfig` | `BudgetBackend`; optional `close()` |
| `text_client` | `LocalLLMConfig` | `TextClient`; optional `close()` |
| `chunker` | text, `max_chars`, `overlap` | bounded list of strings |
| `fusion` | vector hits, evidence hits | chronological `(turn_id, (source,text))` pairs |
| `context_budget` | question, record count, BPCN, token limits | `RetrievalBudget` |
| `long_query` | context provider, chunker | `LongQueryBackend`; optional `close()` |
| `weightopt_client` | archive, runtime options | compatible byte generator |
| `acsoe_client` | model path, native paging options | compatible ACSOE generator |
| `expert_predictor` | `DistributedConfig` | `ExpertPredictor` |

For example, replace the hash embedding dimension/algorithm without editing memory or generation:

```python
from nexus_simple import ComponentFactories, NexusEngine
from nexus_simple.retrieval.embeddings import HashOfflineEmbedder

components = ComponentFactories(embedder=lambda cfg: HashOfflineEmbedder(cfg.dim))
with NexusEngine(config=config, components=components) as engine:
    engine.memory.ingest('Unit A is active.')
```

A different embedding space is not interchangeable with previously stored vectors. Use a fresh vector database or rebuild it before switching models, dimensions, or normalization. The library does not automatically migrate existing data. The same applies to a custom fact store or codec with a different schema.

Text generation is dispatched by name, not a hardcoded model branch. The built-in `local`, `weightopt`, `acsoe` names preserve the original contracts. Register a trusted custom object via `generation_backends={'custom': backend}`; it implements `ask(memory, question, max_new_bytes=..., max_new_tokens=...)`, `chat(...)` and `close()`. `GenerationAdapter` provides the optional remember-turn/reply behavior. Numeric expert prediction is deliberately separate: `engine.predict_experts(features, tasks)` requires explicit expert configuration and does not fabricate text completions. A complete alternative GPU or native numeric implementation can be passed as `expert_backend` or built by `expert_predictor`.

## Behavioral decisions

- Dynamic top-k, min-score, and token budget are request-local; storage configuration is not reconstructed. In particular SQLite compression and compact BPCN remain configured after queries.
- Persistent reset reopens and rehydrates vector metadata, deduplication and turn IDs rather than restarting IDs at zero against an existing database. It is not a destructive clear operation. Historical fact-turn mappings are not yet persisted independently.
- Disabled vector and BPCN modules are not constructed. Distributed expert loading is lazy until the first `predict_experts` call. Existing configured ACSOE and WeightOpt clients are still initialized at engine construction. Importing the package with `python -S` requires no ML dependency.
- Failed initialization releases successfully constructed resources. Close is idempotent for the facade and controller, and clears default vector buffers. Model/session disk files are not implicitly deleted.
- The facade serializes its operations; a `NexusMemory` instance should remain on its creating thread with the default SQLite backend. Custom backends must honor their own thread-safety and resource contracts. No automatic live plugin reload or untrusted code execution is implemented.
- Existing native execution and BPCN numerical algorithms are retained, not rewritten to CUDA. WeightOpt, ACSOE, and BPCN resource gains remain workload-specific; distributed execution is not a guarantee of lower total RAM or latency.

## Verification

```sh
python -m pip install -e '.[distributed]'
python -m unittest discover -s tests -p 'test_distributed*.py' -v
python -S -m unittest discover -s tests -p test_modular.py -v
python benchmarks/distributed_ab.py --epochs 10 --repeats 3
```

The full CI also preserves previous Python, FAISS, ASan/UBSan, native C++23, A/B retrieval, BPCN, and packaging gates. The dedicated NumPy-only distributed matrix covers Linux, Windows and macOS. GPU testing remains manual on a trusted configured NVIDIA runner. See [DISTRIBUTED_RUNTIME.md](DISTRIBUTED_RUNTIME.md).
