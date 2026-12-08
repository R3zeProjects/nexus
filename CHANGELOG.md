# Changelog

## [Unreleased]

### Performance
- Optional fused Triton NF3 dequantization kernel (`runtimes/triton_dequant.py`): unpacks 3-bit indices, applies the level table and group scale in one pass. Output is bit-identical to the PyTorch path, so compression ratio and accuracy are unchanged. Measured on RTX 4060 Ti with real Qwen4-35B-A3B tensors: NF3 `PackedLinear` forward 2.3-2.8x faster; an 8-expert NF3 MoE block 3.1x (decode) to 3.6x (batch 64) faster. Falls back automatically when Triton/CUDA is unavailable or for fp32; set `NEXUS_NO_TRITON=1` to force the PyTorch path.

### Added
- Typed per-subsystem configuration and replaceable backend contracts.
- Optional Nexus Other v0.8 numeric expert runtime, local/remote predictors, and dedicated cross-platform CI.

### Changed
- Organize active Python implementations into memory, retrieval, context, generation and distributed domains; retain legacy import aliases.
- Keep dynamic retrieval parameters request-local and rehydrate persistent vector metadata on reset.

### Fixed
- Preserve configured SQLite compression and compact BPCN options across dynamic queries.
- Release owned resources after failed composition and close.

## [0.0.1-alpha] - 2026-12-04

### Added
- Initial alpha release of the unified Nexus Simple package with local Qwen inference, RNC-compressed BPCN memory core, WeightOpt runtime integration, and experimental ACSOE CPU runtime.
- Recorded end-to-end result: RNC 2-bit BPCN core archive of 83,350 bytes (28.94× smaller than its dense tensor payload); Nexus retrieval supplied the reactor record to Qwen3-8B-Q4_K_M, which returned the exact stored code and status.
- Added expanded GitHub Actions coverage for Python 3.10–3.12, AI/API contract checks, native Linux and Windows builds, and wheel build/import verification.

### Project note
- Developed by one person over two weeks. This is an alpha release; the recorded Qwen result is one end-to-end scenario, not a broad quality benchmark.
- The 28.94× RNC result is an archive-size ratio only. The current BPCN loader expands weights to dense FP32 tensors for execution; compressed-in-RAM execution remains unimplemented.

## [0.1.0] - 2026-12-02

### Added
- Standalone `nexus_simple` package (`pyproject.toml`, `LICENSE`, English `README.md`).
- `NexusMemory` unified facade with automatic sentence-aware chunking (`chunk_text`, `ingest_document`), `blake2b` turn deduplication, and `save_dir` + `namespace` disk persistence.
- `VectorMemoryIndex` supporting `sqlite` (binary `float32` BLOBs + WAL mode), `memory`, and `faiss` backends, NumPy-accelerated cosine search, and LRU query embedding cache.
- Pluggable embedder providers: `openai_http`, `sentence_transformers`, `callable`, and `hash_offline`.
- Reciprocal Rank Fusion (RRF) combining Vector DB + BM25 `EvidenceIndex` with chronological turn resolution (`hybrid_fact+vec`).
- Dynamic token & fact budget adaptation (`ask_context_dynamic`, `run_dynamic`).
- Giant-query handling: hierarchical IDF pre-filter (`>50K` chars, tested up to `2.52M` chars) and Recursive Tree Map-Reduce (`map_reduce_query` with optional `max_workers` parallelism).

### Fixed
- **Lazy `torch` import (`neural.py`):** Allowed `Session` and `SVYAZ` to run in pure Python without PyTorch when `router=False`.
- **Optional `nltk` fallback (`language.py`):** Added built-in lightweight stemmer fallback and removed duplicate module-level imports.
- **Controlled grammar and entity normalization (`patterns.py`):**
  - Added frequency retuning forms.
  - Added grammatical variants for node, gateway, server, router, and circuit designators.
  - Fixed greedy status pattern ordering so explicit state and operating-mode patterns precede generic entity-status patterns.
- **Persistence & retrieval bugs (`memory.py`, `controller.py`, `vector_store.py`):**
  - Restored `EvidenceIndex` and `turn_count` from SQLite on `save_dir` reopen.
  - Focused giant-query retrieval on the trailing question (`question[-350:]`) so large diagnostic payloads do not dilute embeddings.
  - Guarded `/v1/embeddings` inputs against embedder token limits (`[:2000]`).
