# Changelog

## [Unreleased]

## [0.7.0] - 2026-12-12

- Ship the native Nexus engine and the Python package together. `NativeConfig` and `NexusSession` run a local worker and support answering exact lookups from Nexus memory without starting it.
- Add resident KV pages, bounded expert weight windows, Vulkan staging controls, and per-request rewrite metrics.
- Verified Qwen4-35B-A3B Q5_K_M on Windows/Vulkan across three short requests. The sampled minima were 10,123 MiB of available RAM and 11,255 MiB of free VRAM.

## [0.6.8] - 2026-12-09

### Security & Governance
- Added `SECURITY.md`, `CONTRIBUTING.md`, `.github/CODEOWNERS` (`@R3zeProjects`), `docs/STABILITY.md`, `docs/THREAT_MODEL.md`, `.github/workflows/quality.yml`, `scripts/check_stability_coverage.py`, `scripts/release_check.py`, and offline retrieval harness `benchmarks/repro/run.py`.
- Added `.safetensors` zero-pickle support in `nexus_simple.vendor.weightopt.adapters.load_reference` while keeping strict `weights_only=True` across `.pt` checkpoint loaders.
- Changed licensing starting from `v0.3.1` to Dual License (`PolyForm-Noncommercial-1.0.0 OR LicenseRef-Nexus-Commercial`); versions `<= 0.3.0` remain under legacy MIT terms.

### Performance & Memory (`v0.5.5` – `v0.6.8`)
- `MoELowRankBank`, `MoEDeltaBank`, `TieredMoECompressor` (with `cold_mode="auto"` spectral quality gate and `find_optimal_rank`), and `MoEHybridBank` (SVD + affine-compensated residual), plus cached activation-dtype scale views in `MoELowRankBank.forward_topk`.
- Row-chunked O(1)-VRAM quantization (`_QUANT_CHUNK_ROWS = 2048`), CUDA `F.embedding` LUT dequantization, and hardware safety guardrails (`get_safe_memory_budgets(reserve_vram_gb=2.0, reserve_ram_gb=4.0)`, Win32 `enforce_process_ram_cap`, `nvidia-smi` WDDM cross-check).
- Lazy exports of `MoE*` classes in `nexus_simple` and lazy `sklearn` import in `nexus_simple.bpcn.vendor.reference_v01` so stdlib imports succeed without PyTorch or `scikit-learn`.
- Tuned `nano`/`ultra`/`eco` TaylorSeer-2 `step_cache_threshold = 0.34` and added universal packed QKV/SwiGLU utilities (`fuse_packed_qkv`, `fuse_packed_swiglu`).

### Performance (legacy entry)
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
