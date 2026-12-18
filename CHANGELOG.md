# Changelog

## [0.8.85] - 2026-12-18

### Codebase-Wide Performance Optimization & Static Lint Cleanup
- **Vectorized Important Memory DB (`src/nexus_simple/context/pinned_store.py`):**
  - Replaced per-insert full SQLite re-hydration and Python per-vector cosine loops with incremental in-memory updates, cached lowercase strings, precompiled regexes, lazy row-L2-normalized FP32 BLAS matrix (`mat @ q_norm`), and a revision-keyed 64-entry query search cache (`439.9 -> 14.2 ms` for 150 searches = **`31.0×` faster**; `format_block`: `451.9 -> 14.0 ms` = **`32.3×` faster**; 150 inserts: `452.0 -> 265.4 ms` = **`1.70×` faster**).
- **Batched Hot/Cold Context Store (`src/nexus_simple/context/tiered_store.py`):**
  - Added bounded 512-entry LRU tuple cache behind `extract_focus_terms()`, RAM-indexed `_hot_hash_to_id` / `_hot_low_by_id` lookups, batch `executemany()` hit updates, and single-commit batching in `escalate_and_memorize()` (`ask_context_60`: `576.2 -> 401.6 ms`, **`-30%`** end-to-end).
- **Exact Bit-Dictionary & Arbitrary-Width Bitpacker (`src/nexus_simple/runtimes/erpack.py`):**
  - Replaced `np.unique(return_inverse=True)` on `uint8`/`uint16` planes with exact O(N) `np.bincount` + short-circuit rejection + LUT indexing, early 4K-prefix rejection on `uint32` planes, and byte-lane uint64 packers/unpackers for 3-bit and 5..15-bit dictionaries (2 MiB `Q5_1` encode: `135.8 -> 38.1 ms` = **`3.56×`**, decode: **`1.88×`**; 9-bit pack/unpack: **`3.66×` / `5.00×`**).
- **Fused FWHT Rotation Matrices & Byte-LUT Unpack (`src/nexus_simple/runtimes/turboquant.py`):**
  - Cached fused `diag(s) @ H` and `H @ diag(s)` matrices, vectorized 3-bit unpack, and added 256-entry NumPy byte-to-centroid LUTs (`tq3_matvec5`: `876.8 -> 334.1 ms` = **`2.62×` faster**, bit-exact).
- **Validated-Once `TriGate v0` Rollout & Lint Cleanup (`src/nexus_simple/runtimes/trigate_state.py`, `tests/`):**
  - Moved shape/NaN/aliasing checks once before `state_rollout()` loop with scratch-reusing `_state_step_unchecked()` (`1024`-step rollout: `268.8 -> 136.8 ms` = **`1.96×` faster**, bit-identical `uint32` output) and eliminated host sync inside PyTorch step loops.
  - Cleaned all remaining `F401`/`F841` unused imports/variables across `src/nexus_simple/` and `tests/` (`0` lint errors).

## [0.8.84] - 2026-12-18

### Native Layer-Wise Mixed-Bit GGUF Repacker (`nexus_simple.runtimes.gguf_layerwise`)
- **Executable Layer-Wise GGUF Builder (`src/nexus_simple/runtimes/gguf_layerwise.py`, `src/nexus_simple/runtimes/__init__.py`):**
  - Added `plan_layerwise_gguf()`, `build_layerwise_gguf()`, `find_llama_quantize_binary()`, and profiles (`lw_quality`, `lw_balanced`, `lw_max_speed`).
  - Preserves all sensitive tensors verbatim at their original GGML types (`token_embd`, `per_layer_token_embd` `Q5_1`, `output`, `norm`, `router`, `attn_*`, `ssm_*`, `shexp`, `hc_*`, `nextn.*` MTP heads, and outer MoE layers) using anchored regex overrides (`^name$=type`) so zero unintended requantization or up-casting occurs; compresses only deep/middle routed MoE experts to `q3_K` / `q2_K`.
  - **Live End-to-End A/B Verification on Real 40.88 GB `Qwen4-35B-A3B-Q5_K_M.gguf` in `nexus-engine-titan.exe` (RTX 4060 Ti, identical `7,546 MiB` safe VRAM budget under 95% background GPU load):**
    - File size: `38.07 -> 27.23 GiB`; GPU weights: `23.74 -> 12.90 GiB` (`-45.7%`); GPU-resident MoE layers: **`10/41 -> 21/41`** at `7.5 GiB` VRAM (**`38–41/41`** at `12–14 GiB` VRAM).
    - Full `K=8/8` (`exact` + `MTP k=2`, `chat=True`): **`7.91 -> 11.47 tok/s` (`+45%`)**, TTFT **`13.14 s -> 6.30 s` (`-52%`, `2.08×` faster)** with 100% exact Russian/Python/Math parity (`78 видеокарт`, clean `is_balanced`).
    - `performance` (`K=8/4` + `MTP k=2`, `chat=True`): **`13.92 tok/s` avg (peak `15.21 tok/s`)**, TTFT **`3.33 s`** (`3.95×` faster than baseline exact).
- **Tests (`tests/test_gguf_layerwise.py`):**
  - Added unit tests verifying sensitive role preservation, non-up-casting of `q4_k`, middle MoE compression across all profiles, anchored rule rendering, and in-place overwrite refusal.

## [0.8.83] - 2026-12-18

### Spec 0.1 First Engineering Slice: ERPACK v0 (`P0/P1`), Isolated Formula Audit (`F01–F03`), and TriGate v0 State Cell (`S1/S2`)
- **PACK / ERPACK v0 Exact Lossless GGML Sidecar (`src/nexus_simple/runtimes/erpack.py`):**
  - Verified exact GGML struct layouts (`Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) against pinned `third_party/nexus_llama/ggml/src/ggml-common.h` with reversible SoA field splitting (`split_ggml_fields` / `merge_ggml_fields`) and gapless GGUF span parser (`parse_gguf_full_spans`, preserving header & alignment padding).
  - Implemented exact deterministic bit-word dictionary formula (`evaluate_bit_dict_decision`, `encode_field_exact` / `decode_field_exact`, never using float equality; preserves `-0.0` and NaN payloads) evaluated independently from entropy coders, with strict RAW fallback when container size does not shrink.
  - Added `ErpackWriter` / `ErpackReader` with pre-decode header/index SHA-256, bounds/overflow/overlap/bomb checks, `read_verified()` (refuses to return or cache corrupt blocks), full byte-exact `export_verified()` SHA-256 check, and separated ACMF trace metrics (`ExpertTraceMetrics`).
  - Measured on real **40.88 GB `Qwen4-35B-A3B-Q5_K_M.gguf`**: pure lossless `FIELD_DICT` saves **`+6.652%`** on the 14.31 GiB `Q5_1` tensor (beating `RAW_ZLIB` `+1.365%` and `FIELD_ZLIB` `+5.979%`); on `Q5_K` (`18.37 GiB`) and `Q6_K` (`4.81 GiB`), `FIELD_DICT` saves `+0.537%`/`+0.289%` and `FIELD_ZLIB` saves `+1.057%`/`+2.257%` with 100% SHA-256 verified round-trip.
- **Isolated Formula & Scale Audit (`src/nexus_simple/runtimes/formula_audit.py`):**
  - Added `audit_f01_rms` (control `x/r` vs reciprocal `x*(1/r)` across zeros, subnormals, extreme scales, NaN/Inf, near-tie top-k flips, ULP diff, and separate timing; confirms `strict_eligible=False` with 29.37% 1-ULP bit diffs), `audit_f02_shared_scales` (honest cost accounting including bitmask + RAW outlier scales: recovers `+10.78 dB` SNR over pure median while retaining `+6.615%` net savings), and `audit_f03_affine_correction` (held-out calibration).
- **Candidate State Cell `TriGate v0` & S1/S2 Controls (`src/nexus_simple/runtimes/trigate_state.py`):**
  - Implemented exact atomic `state_step(x, previous, parameters, scratch, next_state, active_mask=...)`, versioned cell-bound `StateCheckpoint` (refusing cross-cell GRU/TriGate loads), bit-exact `-0.0` preservation on `g==0` / inactive mask, NaN/Inf & aliasing rejection, zero-drift checkpoint resume across `1..1024` steps, and PyTorch controls (`TriGateCellTorch`, `DiagSigmoidCellTorch`, `DiagHardGateCellTorch`, `GRUControlTorch`).
- **Tests (`tests/test_compression_state_spec.py`):**
  - Added 16 comprehensive tests covering gates `P0`, `P1`, `F1`, `S1`, and `S2`.

## [0.8.82] - 2026-12-18

### Layer-Wise Bit Quantization + TurboQuant Engine (`nexus_simple.runtimes.turboquant`)
- **Orthogonal Walsh-Hadamard + Exact Gaussian Lloyd-Max Quantizer (`src/nexus_simple/runtimes/turboquant.py`, `src/nexus_simple/runtimes/__init__.py`):**
  - Implemented data-oblivious blockwise Rademacher-Hadamard rotation (`fwht_rotate_np` / `fwht_unrotate_np`), exact `N(0,1)` optimal Lloyd-Max 1/2/3/4-bit codebooks (`LLOYD_MAX_CENTROIDS`, `LLOYD_MAX_THRESHOLDS`), tight 1/2/3/4-bit packing (`pack_indices_np` / `unpack_indices_np`), rotated-domain matvec (`TurboQuantTensor.matvec()` without unrotating weights), and optional 1-bit QJL inner-product residual (`qjl_residual=True`).
  - Measured on real **40.88 GB Qwen4-35B-A3B** weights (`blk.0.ffn_gate_shexp`, kurtosis `105.75`): TurboQuant 2-bit lifts SNR from `-0.20 dB` (naive RTN) to `+9.46 dB` (`+9.66 dB`, output cosine `0.746 -> 0.941`; `+QJL -> 0.969` / `12.00 dB`); 3-bit hits `14.87 dB` (`cos=0.983`); 4-bit hits `20.49 dB` (`cos=0.9955`).
- **Sensitivity-Driven Layer-Wise Planner (`plan_layerwise_turboquant`, `TURBOQUANT_PROFILES`):**
  - Protects norms/routers (`16-bit`), embeddings/outer edges (`4-bit`), classifies host-resident PLE tables (`ple_host`), promotes high-kurtosis tensors (`kurtosis > 12`), and compresses deep middle routed MoE experts to `2/3-bit`.
  - On real 40.88 GB Qwen4-35B-A3B (`912` tensors, `38.06 GiB`): shrinks to `20.66–24.87 GiB`, increasing GPU-resident MoE layers at `12 GiB` VRAM from **`18/41 -> 33/41` (`tq_quality`), `40/41` (`tq_balanced`), and `41/41` (`tq_max_speed`, 0 CPU MoE spill!)**.
- **Fused Coalesced `int32` Triton CUDA GEMV & 2/3/4-bit KV Cache (`TurboQuantLinear`, `TurboQuantKVCache`):**
  - Column-major `[K_words, M]` `int32` fused Triton kernels for 2-bit (branchless ALU), 3-bit (register-symmetric tree), and 4-bit (L1-constant LUT) with pre-fused `diag(s) @ H` activation rotation and `forward_rotated()`.
  - Measured on RTX 4060 Ti (`4096×11008`): **`1.89–2.14×` faster than cuBLAS FP16** (`394.7 -> 186–209 µs` at 4-bit, `193 µs` at 2-bit, `232 µs` at 3-bit) with **`3.76–7.11×` less VRAM**, and `TurboQuantKVCache` compresses `128K×40L` KV from `20.00 GiB -> 2.81–5.31 GiB`.
- **Tests (`tests/test_turboquant.py`):**
  - Added 25 unit tests covering FWHT orthogonality/inner-product invariance, 1/2/3/4-bit packing round-trips, outlier superiority vs naive RTN, QJL residual improvement, layer-wise MoE planning + kurtosis boost, and PyTorch `TurboQuantLinear` + `TurboQuantKVCache`.

## [0.8.81] - 2026-12-18

### Dedicated Pinned Important Vector DB (`PinnedVectorMemory`) + Real High-Speed `performance` & `max_speed` Presets
- **Permanent Important Context in a Separate Vector DB (`src/nexus_simple/context/pinned_store.py`, `pipeline.py`, `memory.py`, `__init__.py`, `docs/STABILITY.md`):**
  - Added `PinnedVectorMemory`, `PinnedRecord`, and bilingual RU/EN `classify_importance()`, backed by its own dedicated SQLite vector database (`pinned_important_<namespace>.sqlite`).
  - Auto-captures critical rules, constraints, safety floors, project goals, and architecture declarations on `record_turn("user", ...)` & `ingest()`, deduplicates exact & near-exact cosine matches (`>= 0.94`), and **always** injects `[PINNED IMPORTANT CONTEXT]` (core top-priority pins + vector-matched pins) at the top of `ContextPipeline.build_context()` regardless of chat length.
  - Added explicit `NexusMemory` API: `pin_important()`, `list_important()`, `search_important()`, `unpin_important()`.
- **High-Speed `performance` & `max_speed` Presets (`src/nexus_simple/native_engine.py`):**
  - Fixed `performance` preset traps (previously defaulted to `ram_cap_mib=2800` VirtualUnlock thrashing, `mtp_draft=0`, and rigid `12200 MiB` VRAM that triggered `low_gpu_memory` when background apps held VRAM).
  - `performance` (`K=8/4`) now auto-enables native lossless `mtp_draft=2`, `q8_0` KV cache, dynamic live VRAM budget (`min(12200, free_vram - 2200)`), and warm RAM (`ram_cap_mib=0` when `>= 12 GiB` free).
  - Added `max_speed` preset (`K=4/3` + `mtp_draft=3` + `q8_0` KV + dynamic GPU MoE suffix + warm RAM): measured **`+60–80%` faster decode** (`5.42–6.04 -> 9.77 tok/s` even under 55% background GPU load) and **`-54%` TTFT** (`8.25 s -> 3.79 s`), with zero `low_gpu_memory` errors.
- **Tests (`tests/test_pinned_memory.py`):**
  - Added 4 unit tests covering bilingual importance classification, separate `pinned_important_*.sqlite` persistence across restarts, always-on context injection across 30+ intervening turns, deduplication, and `performance`/`max_speed` preset defaults.

## [0.8.80] - 2026-12-18

### Standard Repository Architecture (`src/`, `include/`, `tests/`, `scripts/`, `docs/`, `benchmarks/`, `examples/`, `third_party/`, `cmake/`)
- **PEP 517 `src/` Layout & C/C++ `include/` Layout:**
  - Moved Python packages (`nexus_simple`, `nexus_image`, `nexus_studio`, `nexus_f04`, `nexus_f05`) into `src/` and configured `pyproject.toml` (`where = ["src"]`, `pythonpath = ["src"]`).
  - Promoted native C++ headers (`titan/`, `nexus_next/`, `acsoe/`) into root `include/`, C++ sources (`src/` + `app/`) into `src/native/`, CMake config into root `CMakeLists.txt` + `cmake/titan_modules.cmake`, and native docs/tools into `docs/native/` & `scripts/native/`.
- **Unified `tests/`, `scripts/`, `benchmarks/`, `docs/`, `examples/`, `third_party/`:**
  - Consolidated `tests_image/` -> `tests/image/`, `tests_studio/` -> `tests/studio/`, and `titan_native/tests/` -> `tests/native/`.
  - Moved loose root scripts into `scripts/install/`, `scripts/diagnostics/`, and `benchmarks/`; moved loose root guides/reports into `docs/guides/` and `docs/reports/`; moved `local_telegram_analog/` -> `examples/local_telegram_analog/` and `nexus_llama/` + `patches/` -> `third_party/`.
- **Updated Tooling & CI:**
  - Updated `scripts/check_import_boundaries.py`, `scripts/check_stability_coverage.py`, `scripts/release_check.py`, `scripts/release_smoke.py`, `.github/workflows/{guards,quality}.yml`, `.gitignore`, and test path references.

## [0.8.79] - 2026-12-18

### Security Hardening (URL Scheme SSRF Guard & O(1) Contract Scan) + Cold Search LRU & WorkingMemory Cache
- **Strict `http://`/`https://` URL Scheme Guards (`nexus_simple/retrieval/embeddings.py`, `nexus_simple/runtimes/local_llm.py`):**
  - Validated endpoint URL scheme before `urllib.request.urlopen()` so non-HTTP schemes (`file://`, `ftp://`, etc.) are rejected with `ValueError` instead of permitting local file reads.
- **Cold Archive Search LRU Cache (`nexus_simple/context/tiered_store.py`):**
  - Added bounded 32-entry `_cold_search_cache` keyed by `_archive_rev` (auto-invalidated on writes/clear/rehydrate), accelerating repeated `search_cold` queries by **~27×** (`194.5 ms -> 7.1 ms` over 25 calls, bit-exact).
- **In-Memory WorkingMemory State Cache (`nexus_simple/context/working_memory.py`):**
  - Cached active topic & entities in RAM (synchronized on `record_turn`/`touch_entities`/`remove_entity`/`clear`), avoiding redundant SQLite reads and no-op writes.
- **O(1) Bounded Artifact Contract Regex Window (`nexus_simple/runtimes/department.py`):**
  - Capped regex scanning in `extract_artifact_contract()` to a 32 KiB head+tail window (ReDoS/huge-output protection).
- **Tests (`tests/test_working_memory.py`):**
  - Added `test_cold_search_cache_invalidation_and_url_scheme_guard`.

## [0.8.78] - 2026-12-18

### Department Engine Empirical Optimization (Auto-Continue KV/SSM, Artifact Contracts, Prewarm, Dynamic RAM Cap & Prefill Dedup)
- **Zero-Prefill KV/SSM Auto-Continuation & Context Guard (`nexus_simple/runtimes/department.py`, `nexus_simple/runtimes/__init__.py`):**
  - Added `auto_continue` & `max_continuations` fields to `DepartmentNode` and `generate_with_auto_continue()`, seamlessly continuing `finish_reason == "length"` turns via native `kv_continue_v1` (`continue_last=True, reset=False`) with zero re-prefill and zero merge-seam duplication (plus overlap-trimming text fallback for non-KV backends).
  - Added proactive context-window budgeting and 1-shot `context_exceeded` recovery so multi-parent DAG waves stay safely within `config.context`.
  - Added `recommended_department_timeout()` so long multi-pass code-gen turns never hit premature 180s request timeouts.
- **Cross-Node Artifact Contracts & Recall Deduplication (`nexus_simple/runtimes/department.py`):**
  - Added `extract_artifact_contract()` and `format_artifact_contract()` (extracting HTML `#ids`/`.classes`, JS `window.*`/functions/data schema keys, CSS selectors, Python symbols), auto-persisted into `SharedDepartmentMemory` under `contract:{node_id}` and injected into downstream node prompts.
  - Added `exclude_node_ids` deduplication to `SharedDepartmentMemory.recall()` and a bounded total upstream budget in `_build_node_prompts()`, eliminating duplicate parent prefill (`-28%` to `-55%` prompt size, `-33%` TTFT).
- **Dynamic Safe RAM Cap & Background Pool Pre-warming (`nexus_simple/runtimes/department.py`):**
  - Added `compute_slot_ram_cap_mib()` to avoid `VirtualUnlock` thrashing when abundant RAM is free (up to `6144 MiB`/slot) while strictly enforcing the `>= 2 GiB RAM` hard safety floor.
  - Added `ModelInstancePool.prewarm_async()` (gated by `can_spawn_fn` and leak-free on `close_all()`), reducing Wave 2/3 parallel slot acquire wait from `6–11 s` to `0.0 s`.
- **Tests (`tests/test_department_graph.py`):**
  - Expanded to 15 tests covering dynamic slot RAM caps, timeout scaling, artifact contract extraction/injection, zero-prefill KV auto-continuation & fallback, recall deduplication, `context_exceeded` resilience, and guarded async pool pre-warming.

## [0.8.77] - 2026-12-18

### Infinite Context Continuity: Cyrillic WorkingMemory Tracking & Pronoun-Expanded Cold Escalation
- **WorkingMemory Cyrillic Entity & Coreference Fix (`nexus_simple/context/working_memory.py`):**
  - Extended `_ENTITY_RE` to extract Cyrillic proper entities & hyphenated identifiers (e.g., `Кристалл-774`, `Проект Титан`, `Байкал`) while filtering single-word sentence-start chrome so Russian conversations retain exact `active_topic` and `active_entities`.
  - Expanded `_FOLLOWUP_RE` with Russian continuation cues (`исправь`, `почини`, `улучши`, `покажи`, `объясни`, `подробнее`, `почему`, `выше`, `ранее`, etc.) and enriched `expand_query()` to carry up to 2 active topic entities.
- **Cold Archive Auto-Escalation Fix (`nexus_simple/context/pipeline.py`):**
  - Pass the coreference- and bilingual-expanded `search_q` (instead of raw unexpanded `question`) into `tiered.assess_sufficiency()` and `tiered.escalate_and_memorize()` so pronominal follow-ups (`"Какой у него порт?"`, `"Продолжи"`) accurately escalate archived facts from Cold Archive across arbitrarily long dialogues.
- **Tests (`tests/test_working_memory.py`):**
  - Added `test_cyrillic_entity_tracking_and_cold_pronoun_escalation`.

## [0.8.76] - 2026-12-18

### Hybrid Local + Global Cloud Department Employees & Hard 2 GiB RAM / 1 GiB VRAM Safety Floor
- **Per-Node Local / Cloud Model Selection (`nexus_simple/runtimes/department.py`, `nexus_simple/runtimes/__init__.py`):**
  - Extended `DepartmentNode` with `model_scope` (`"local"` | `"cloud"`), `cloud_provider`, `cloud_base_url`, `cloud_model_id`, and `cloud_api_key`, plus `CLOUD_PROVIDER_PRESETS` (`openai`, `deepseek`, `openrouter`, `groq`, `gemini`, `custom`) and built-in `hybrid-cloud-local` template.
  - Upgraded `DepartmentRunner` so cloud/global employees run truly in parallel alongside local workers without consuming local RAM/VRAM slots while sharing the exact same `SharedDepartmentMemory`.
- **Hard 2 GiB RAM / 1 GiB VRAM Protection (`MIN_SAFE_RAM_RESERVE_MIB = 2048`, `MIN_SAFE_VRAM_RESERVE_MIB = 1024`):**
  - Enforced non-reducible `>= 2 GiB RAM` and `>= 1 GiB VRAM` reserves in `estimate_safe_instances()`, added live `check_runtime_headroom()`, and wired `can_spawn_fn` into `ModelInstancePool` so spawning extra local models evicts idle workers or waits instead of breaching the safety floor.
- **Tests (`tests/test_department_graph.py`):**
  - Expanded to 10 tests verifying the 2 GiB RAM / 1 GiB VRAM hard floor, live headroom guard, idle eviction, and concurrent hybrid local + cloud execution on shared memory.

## [0.8.75] - 2026-12-18

### Multi-Instance Department Mode (DAG Orchestrator, Shared Memory & Resource-Gated Pool)
- **Department Workflow Engine (`nexus_simple/runtimes/department.py`, `nexus_simple/runtimes/__init__.py`):**
  - Added `DepartmentNode`, `DepartmentEdge`, `DepartmentGraph` (Kahn topological waves, cycle/self-loop validation, `{{node_id}}` upstream interpolation, 3 built-in templates: `dev-hierarchy`, `research-council`, `sequential-pipeline`).
  - Added `estimate_safe_instances()` / `ResourceBudget` computing safe concurrent model slots from live host RAM & GPU VRAM (with safety headroom reserves so multi-instance execution never OOMs the host).
  - Added `SharedDepartmentMemory` (thread-safe blackboard + persistent O(1)-VRAM `NexusMemory` shared across all department roles) and `ModelInstancePool` (bounded warm worker pool with multi-slot concurrency and clean LRU eviction on model switch).
  - Added event-driven `DepartmentRunner` scheduling sequential dependencies and parallel branches concurrently with live SSE-ready progress events (`dept_start`, `node_start`, `node_delta`, `node_done`, `dept_done`).
- **Thread-Safe SQLite VectorStore (`nexus_simple/retrieval/vector_store.py`):**
  - Enabled `check_same_thread=False` (matching `working_memory`, `tiered_store`, `intent_buffer`, and `memory_core/store`, already `RLock`-guarded) so `NexusMemory` can be safely shared across concurrent Department worker threads.
- **Tests (`tests/test_department_graph.py`):**
  - Added 7 unit tests verifying DAG waves, cycle rejection, RAM/VRAM resource guards, true overlapping parallel execution, shared persistent memory, `on_success` error skipping, and pool eviction.

## [0.8.74] - 2026-12-18

### BPCN Zero-Redundancy Probe Reuse, Eval Tensor Caching, Batched TieredStore & BM25 Hotpath
- **BPCN MergeCore & Bridge (`nexus_simple/bpcn/svyaz.py`, `nexus_simple/bpcn/bridge.py`):**
  - Skip dead FPN cell `prepare()` projections whenever `all(idle[q])` (eliminates 8 unused linear/softmax layers per normal text turn with 100% bit-exact parity).
  - Version-checked (`id` + `._version`) eval-only caching of `w * mask`, `input.weight * input_route`, `rates()`, and `group == 1`, plus cached `_cached_weight_bytes` and single-transfer `_bank_norms()`.
  - 1-slot probe handoff between `recommend_budget(question)` and `step(question, write=False)` eliminating the duplicate PyTorch forward pass inside `ask_context_dynamic()`.
- **TieredStore & BM25 Evidence (`nexus_simple/context/tiered_store.py`, `nexus_simple/retrieval/evidence.py`):**
  - Replaced per-term `SELECT 1 FROM cold_postings` probes with a single batched `SELECT DISTINCT term ... IN (...)` query, added bounded `_parsed_meta_cache` (4096 entries) eliminating redundant `json.loads()`, skipped wasted multi-term `exact_shortcut` round-trips when `_cold_count <= 1000`, and switched candidate ranking to `heapq.nlargest`.
  - Hoisted invariant BM25 constants and empty-deleted branch in `EvidenceIndex._score_python`.
- **Head-to-Head Parity Benchmark (`v0.8.72 → v0.8.74`, identical SHA-256 outputs & BPCN norms):**
  - `ingest(200)` (`use_bpcn=False`): `465.5 ms → 262.7 ms` (**`1.77×`**).
  - `ingest(100)` (`use_bpcn=True`): `633.0 ms → 362.6 ms` (**`1.75×`**).
  - `search_cold(100)` (300 docs): `354.2 ms → 304.6 ms` (**`1.16×`**).
  - `ask_context_dynamic(100)` (300 docs, `use_bpcn=True`): `1284.4 ms → 658.0 ms` (**`1.95×`**).

## [0.8.73] - 2026-12-18

### Engine-Wide Optimization, Memory Hotpath Speedup & Monolith Refactoring
- **Memory & Retrieval Hotpath Optimization (`working_memory.py`, `patterns.py`, `tiered_store.py`, `vector_store.py`, `embeddings.py`):**
  - Precomputed `_STOP_ENTITIES_FOLDED` frozenset in `working_memory.py` (eliminates 83k+ `str.casefold()` calls during entity extraction).
  - Added `lru_cache(maxsize=1024)` to `controlled_pattern` in `memory_core/patterns.py` (cuts redundant domain-grammar fullmatch passes by 3× per `NexusMemory.ingest()`).
  - Vectorized `_prepare_add()` in `retrieval/vector_store.py` (`np.isfinite`, `np.linalg.norm`, zero-copy `tobytes()`, `np.vstack`), precompiled `_TOKEN_RE` + `math.hypot` in `retrieval/embeddings.py`, and hoisted IDF/focus/missing-term weights out of the candidate scoring loop in `context/tiered_store.py`.
  - Measured pure-CPU `NexusMemory` speedup (`200` ingests + `50` `search_cold` queries): `ingest` **`454.6 ms → 191.8 ms` (`2.37×`)**, `search_cold` **`203.3 ms → 104.8 ms` (`1.94×`)**.
- **Monolith Decomposition & Static Hygiene (`qa_runner.py`, `heavy_bridge.py`, `z_image_backend.py`, `generative_diffusion.py`, `nexus_image/*`, `nexus_simple/runtimes/*`):**
  - Decomposed `QARunner.ask` (`CC 79 → 29`), `quantize_module_to_device` (`CC 65 → 26`, hoisting `has_fp8_tensor_cores()` out of layer walk), and `_dit_first_block_cache` (`CC 101 → 63`) into cohesive helpers without changing public APIs.
  - Eliminated redundant full-image bilinear resize in `generative_diffusion.py` and resolved all 28 actionable lint findings (`F401`, `F841`, `B033`, `ISC004`, `RUF012`, `FURB192`, `SIM114`, `PIE810`) across `nexus_simple` and `nexus_image` (`0` errors).

## [0.8.72] - 2026-12-17

### Engine Reliability, Windows Silent Subprocess & Offline SDXL / GGUF Text-Encoder Image Backends
- **Windows Temp-Dir Cleanup Retry & Silent `CREATE_NO_WINDOW` (`nexus_simple/_titan_lifecycle.py`, `_titan_policy.py`, `native_metrics.py`, `nexus_image/z_image_backend.py`):**
  retries `TemporaryDirectory.cleanup()` up to 6× during worker shutdown to eliminate `worker_cleanup_pending` under transient Windows handle locks, and sets `subprocess.CREATE_NO_WINDOW` on all background Windows subprocess calls so `nvidia-smi`, `--diagnose`, and workers never flash console windows.
- **Pure-PyTorch GGUF `Q8_0` Qwen3-4B Text Encoder (`nexus_image/gguf_te.py`, `nexus_image/z_image_backend.py`):**
  zero-dependency GGUF v2/v3 parser & `Q8_0`/`F32`/`F16`/`BF16` dequantizer supporting `Qwen3-4b-Z-Image-Turbo-AbliteratedV1` inside `Z-Image-Turbo` with isolated NF4+DQ `.nxsb` slab caching and RAM-warm text encoder retention (`max_ram_gb >= 8 GiB`).
- **Offline SDXL Single-File Backend (`nexus_image/sdxl_backend.py`):**
  adds local-only (`local_files_only=True`) SDXL `.safetensors` support (`Pony Diffusion V6 XL`, `NoobAI-XL`, `Juggernaut-XL`) with uniform `bfloat16`, `channels_last` UNet, `DPMSolver++` Karras scheduler, automatic `score_9` prefix + `clip_skip=2`, `txt2img` + `img2img` reference guidance + `4K` tiled polish, and smart VRAM placement (`5.6 GiB` `model_offload` fallback when free VRAM `< 10.5 GiB`).

## [0.8.71] - 2026-12-17

### Speed Breakthrough: Surgical LRU Ring, P1 GPU/CPU Shared-FFN Overlap, Native Qwen4Exp MTP & P0 Execution Passport
- **Surgical LRU `VirtualUnlock` Ring (`ggml-backend.cpp`, `main.cpp`, `titan/host/main.cpp`):**
  replaces blanket `SetProcessWorkingSetSize(-1, -1)` working-set flushes with an O(1) LRU of touched `CPU_Mapped` MoE expert slices, `PLE` rows, and host weights that unlocks only the coldest `512 MiB` when approaching `ram_cap_mib` (with blanket fallback only if WS still exceeds threshold). Preserves zero-overshoot (`Peak WS = 2.60 GiB` at `ram_cap_mib=3072`) while boosting capped decode speed by **`+34.4%`** (`5.52 → 7.42 avg`, `8.02 max tok/s`) and cutting TTFT `-26%` (`5.5 → 3.8 s`).
- **P1 Asynchronous GPU Shared-FFN / CPU Routed-MoE Overlap (`ggml.h`, `ggml-backend.cpp`, `qwen4exp.cpp`):**
  adds `GGML_TENSOR_FLAG_SPLIT_ASYNC` and expands `ffn_shexp` into its own GPU split right after the router before CPU `routed MoE`, unlocking `ggml_backend_sched_prefetch_inputs` so Vulkan0 executes Shared FFN concurrently with Ryzen 8-core Routed MoE across all 40 layers with the exact original `ggml_add(moe_out, ffn_shexp)` summation order (toggleable via `NEXUS_DISABLE_FFN_OVERLAP=1`).
  - **100% token-for-token bit-exact parity** on both `exact` (`K=8/8`) and `balanced` (`K=8/4`), `+0 MiB VRAM` (`2.595 GiB`).
  - Measured gain: `exact` warm **`+6.4…+7.6%`** (`8.35 / 8.94` vs `7.85 / 8.31 tok/s`, code TTFT **`-409 ms`**); `balanced` warm **`10.80` med / `12.16` max tok/s**; `balanced cap=3072` **`+4.6%`** (`6.43` med, Peak WS `2.61 GiB`).
- **P4 Native `Qwen4Exp` MTP Multi-Token Speculation (`mtp-draft.hpp`, `llama-model.cpp`, `layer_bridge.hpp`, `limits.hpp`, `main.cpp`, `titan/host/main.cpp`, `native_engine.py`, `_titan_policy.py`):**
  wires the built-in 1-layer `blk.40` MTP speculative block (`--mtp-draft 0..8`, `mtp_draft` in `NativeConfig`) with zero-copy GPU `h_nextn_dev` handoff, 4/8-expert fast drafting, fused `commit + step 0`, DeltaNet `n_rs_seq` rollback, and 100% lossless target verification:
  - `balanced` warm + P1 overlap: `k=0` `8.81 / 9.03 / 10.16` → **`mtp_draft=1`**: **`11.27 (+27.9%) / 11.93 (+32.1%) / 14.90 (+46.7%) tok/s`** (`77.1–90.0%` accept, `1.75–1.90 tok/fwd`) → **`mtp_draft=2`**: **`12.92 (+46.7%) / 13.41 (+48.5%) / 15.65 (+54.0%) tok/s`** (`61.8–73.7%` accept, `2.17–2.44 tok/fwd`, `3.05 GiB VRAM`).
  - `performance` (`12 GiB`, `ram_cap_mib=4096`): `k=0` `6.35` → **`mtp_draft=1`**: **`7.68 (+20.9%) / 7.91 avg / 8.91 max tok/s`** (`80.0–91.8%` accept, `1.80–1.90 tok/fwd`, Peak WS **`3.63 GiB`**).
- **P0 Execution Passport Telemetry (`limits.hpp`, `titan/host/limits.hpp`, `main.cpp`, `titan/host/main.cpp`):**
  exposes `host_ws_bytes`, `host_peak_ws_bytes`, `host_private_bytes`, and separate `trim_ms` per turn plus `ffn_overlap` and `planner` in `ready`.

## [0.8.70] - 2026-12-16

### Hard Zero-Overshoot Peak RAM Invariant (`<= 2.63 GiB` at 3 GB Cap, `-81.9%` vs Prior Nexus!)
- **All-Split Graph Peak-RAM Guard (`ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp`, `main.cpp`, `titan/host/main.cpp`):**
  exports `ggml_nexus_set_ram_cap_bytes()` and enforces the configured RAM cap (with `512 MiB`
  safety headroom) after **every** graph split in `ggml_backend_sched_compute_splits` (both CPU
  MoE splits and GPU splits that copy `CPU_Mapped` host tensors) and after large tensor uploads in
  `ggml_backend_tensor_set`.
- **Verified Zero-Overshoot on 40.88 GB `Qwen4-35B-A3B-Q5_K_M` (`2.59 GiB VRAM`, 4 turns / 460 tokens):**
  - **`ram_cap_mib = 3072` (`3.00 GiB`):** **`PeakWorkingSetSize = 2.63 GiB`** (`0 MB` overshoot!,
    **`-81.9%`** vs prior `14.55 GiB`, **`4.26×` less** than stock `llama.cpp`'s `11.2 GiB` on 1 turn
    and **`9–15×` less** than stock `llama.cpp` in chat!), **`7.41` avg / `7.73` max tok/s** (`1.7×` faster than stock `llama.cpp`).
  - **`ram_cap_mib = 4096` (`4.00 GiB`):** **`PeakWorkingSetSize = 3.56 GiB`** (`0 MB` overshoot!,
    **`-75.5%`** vs prior `14.55 GiB`), **`8.38` avg / `9.24` max tok/s** (`2.0×` faster than stock `llama.cpp`).

## [0.8.69] - 2026-12-16

### Peak RAM Reduction (-54% vs Prior Nexus, Half of Stock `llama.cpp`)
- **Random-Access Demand `mmap` (`nexus_llama/src/llama-mmap.cpp`):** opens Windows demand-paged
  GGUF mappings via `ReOpenFile(..., FILE_FLAG_RANDOM_ACCESS)` when `prefetch == 0`, stopping OS
  sequential read-ahead bloat on random MoE expert and PLE lookups.
- **Post-Load, Pre-Prefill & Mid-Turn Peak-RAM Guard (`limits.hpp`, `main.cpp`, `titan/host/main.cpp`, `dynamic_context.py`):**
  releases ~2.4 GiB of one-time GPU weight-upload pages right after model load, prevents leftover
  decode pages from stacking onto new prefill batches, checks RAM every 8 decoded tokens, and sets
  chat watermark to `~15%` RAM (`3072..4608 MiB`).
  - Measured on 40.88 GB `Qwen4-35B-A3B` (`2.59 GiB VRAM`): **Peak Working Set RAM cut from
    `14.55 GiB` down to `5.90 GiB` (180-token long + 120-token code) / `6.67 GiB` across 4 turns
    (460 tokens, `-54.2%`)** — nearly half of stock `llama.cpp`'s `11.2 GiB` on 1 turn and `4–6×`
    below stock `llama.cpp`'s `24–40 GiB` in chat, with **`3.66 GiB` Private RAM** and
    **`8.50–8.96 tok/s`** (`~2×` faster than stock `llama.cpp`).

## [0.8.68] - 2026-12-16

### Bottleneck Elimination (Speed, RAM & VRAM Across LLM, 4K Image, `titan_native`, `memory_core`)
- **Zero-Prefill Bit-Exact `kv_continue_v1` (`nexus_llama/nexus/core/main.cpp`, `titan/host/main.cpp`, `_titan_exchange.py`, `_titan_application.py`):**
  resumes length-truncated replies directly from live KV+SSM state by feeding only the 1 pending
  token (`exact_token_match=True`, `evaluated_prompt_tokens=1`, continuation TTFT **`344.8 ms`**
  vs `10–25 s` re-prefill, `30–70×` faster), plus Linux `madvise(MADV_DONTNEED)` support and
  calibrated `~28%` chat RAM watermark (`3072..9216 MiB`, private RAM **`3.80 GiB`**).
- **3-Phase Batch-2 4K `draw_4k()` (`nexus_image/z_image_backend.py`, `nexus_image/api.py`):**
  replaces 48× VAE CPU↔GPU transfers, 24× DiT block reloads, and 48× tile PNG disk cycles with
  `Batch VAE Encode (1×) → Persistent DiT batch=2 (1×) → Batch VAE Decode (1×)` and evicts
  cached `Qwen3-4B` text encoder before Stage 2: cuts 4K Peak RAM by **`-38.9%`**
  (`7.99 → 4.88 GiB`), lowers Peak VRAM to **`2.43 GiB` alloc / `2.88 GiB` reserved**
  (Stage 2 **`2.245 GiB`**), cuts PCIe streamed blocks **`1152 → 756 (-34.4%)`**, improves seam
  continuity (`1.137 → 1.099`), and cuts multi-prompt turnaround `23.1 → 9.21 s` (`2.5×`).
- **`memory_core` Rarest-Term Inverted Index (`nexus_simple/memory_core/session.py`):**
  revision-validated minimum-document-frequency index accelerates lexical lookups across 1,000
  facts **`31.1×`** (`5.255 → 0.169 ms/query`).
- **`titan_native` C++23 `RopeCache` & Reusable Attention Buffer (`titan_native/src/qcpu.cpp`):**
  precomputes bit-exact IEEE-754 `binary64` RoPE `pow/cos/sin` once per token position instead of
  `2×N_layers` times and reuses `KV::scores_` across layers (**825/825 CTest PASS**).

## [0.8.67] - 2026-12-16

### Championship Quality Booster & Low-RAM / High-Speed Refinements
- **Universal Test-Time Quality Booster (`nexus_simple/quality_booster.py`, integrated in `NexusSession.generate_dynamic`):**
  parses explicit formatting, word/sentence/paragraph/bullet count, punctuation (`no_comma`),
  strict JSON, casing, highlight, postscript, and Python `ast.parse()` constraints from any
  prompt, applies safe deterministic polish, and runs targeted self-repair when needed.
  - Raised official **`google/IFEval`** from `3/8 (37.5%)` (balanced) and `4/8 (50.0%)`
    (raw 100% exact model) to **`8/8 (100.0%)`** — bringing the 42-item official HuggingFace
    total to **`40/42 (95.2%)`**, beating even the raw unmodified 40.88 GB `exact` baseline
    (`36/42 = 85.7%`) by **`+9.5 п.п.`** at **`2.59 GiB VRAM`**!
- **Post-Timing RAM Trim & Tighter Dynamic Chat Watermark (`nexus_llama`, `dynamic_context.py`):**
  moved `trim_ram_after_turn` after elapsed timing (zero inflation of `decode_ms`), tightened
  dynamic chat RAM watermark to `~20%` physical RAM (`3072..6144 MiB`), lifting trimmed
  decode throughput to **`9.46–11.25 tok/s`** (`Hero` `+49%` to `9.38 tok/s`) with
  **`0.72–2.12 MiB`** post-trim RSS and **`4.12–4.28 GiB`** private RAM (`15.1–17.7 tok/s` warm).

## [0.8.66] - 2026-12-16

### Added & Verified (Dynamic Output Context, Dynamic Prefill/RAM, Official HF Benchmarks)
- **Dynamic Output Context & Auto-Continuation (`nexus_simple/dynamic_context.py`, `NexusSession.generate_dynamic`, `start.py --dynamic-output`):**
  classifies prompt intent (`mcq_short`, `json_structured`, `math_reasoning`, `code_generation`,
  `long_form`, `general`), allocates adaptive output budgets and `NexusMemory` RAG context
  windows without starving replies, and automatically continues length-truncated answers.
  Raised official `openai/gsm8k` accuracy from `60%` (fixed `max_tokens`) to **`100.0%` (`12/12`)**.
- **Dynamic Prefill Batching (`plan_qwen4_batch` → `batch=512, ubatch=256`):** accelerated
  long-context prefill (`1,320` tokens on 40.88 GB Qwen4) by **`3.32×`** (`84.35 s` → **`25.37 s`**,
  `15.6` → **`52.0 tok/s`**) for only `+39.7 MiB` VRAM (`2.59 GiB` total, strictly `< 3.0 GiB`).
- **Dynamic High-Watermark RAM Cap (`plan_dynamic_ram_cap_mib`):** strict `2800 MiB` cap for
  single-turn `ask` (`~2.1 MiB` post-turn RSS) and adaptive `~30%` physical-RAM high-watermark
  (`3072..10240 MiB`) for multi-turn `chat`, eliminating `low_host_memory` across 42-turn
  sessions (`peakRAM = 14.03 GiB`, `PrivateMem = 4.28 GiB`, `trimRAM = 2.1 MiB`).
- **Official HuggingFace Benchmark Verification (`benchmarks/results/official-hf-benchmarks-2026-12-16.json`):**
  42 real official items (`openai/gsm8k` 12, `openai/openai_humaneval` 10 live `check(candidate)`,
  `cais/mmlu` 12, `google/IFEval` 8) at `2.59 GiB VRAM`: `Titan exact` **`36/42 (85.7%)`**,
  `Titan balanced` & `Hero balanced` **`35/42 (83.3%)`** (`12/12` GSM8K, `10/10` HumanEval `pass@1`,
  `10/12` MMLU — **`97.2%`** quality retention vs full lossless model).

## [0.8.65] - 2026-12-16

### Improved & Verified (Seamless 4K Image Pipeline + Global LLM Evaluation Suite)
- **Seam-Free 4K Image Generation in `<= 3.0 GB VRAM` (`nexus_image.draw_4k`):** added
  built-in 2-stage tiled 4K pipeline (`refs` guidance on Stage 1 base + per-tile low-frequency
  tone anchoring + raised-cosine blending on Stage 2) delivering `7.34×` Laplacian sharpness
  gain over Lanczos (`3840×2160` in `2.59 GB` alloc / `3.00 GB` reserved VRAM, zero seams).
- **Fixed 3.0 GB VRAM Multi-Prompt Text-Encoder OOM (`nexus_image/z_image_backend.py`):**
  raised the CUDA staging threshold under tight `max_vram_gb` caps to `2.75 GiB` accounting
  for reserved/resident DiT blocks so consecutive distinct prompts run cleanly on CPU TE
  without OOM.
- **Global Benchmark Verification & Quality Floor (`benchmarks/results/global-llm-eval-2026-12-16.json`):**
  verified `Titan` and `hero` on 23 standard global tasks (GSM8K, MMLU-STEM, live-exec
  HumanEval `pass@1`, IFEval, RULER/NIAH, RuMMLU+Russian purity) at `2.56 GiB VRAM`:
  `Titan exact` `21/23` (`100%` on completed items), `Titan balanced` & `Hero balanced`
  `20/23` (`100%` HumanEval / IFEval / NIAH / Russian purity, `15.1–17.7 tok/s`), and
  upgraded `turbo` preset from `K8+mid3` (`52.2%`) to `K6+mid4` so all presets uphold the
  `>= 7/10` quality floor.

## [0.8.64] - 2026-12-15

### Merged, Optimized & Verified (Unified Titan + Hero Branch Cleanup)
- **Merged remaining upstream fixes & gates into `Titan`:** merged `codex/t-f15-lod-qa`
  (3D LOD `.glb`/`.obj` export pair verification & QA tests) and `titan-a` (9 parity,
  compatibility, ISA, migration, Studio wheel, and performance acceptance suites), with
  cross-platform Windows test fixes (**301 passed, 0 failed** across 28 pytest suites +
  **360/360** Windows Vulkan CTests + **825/825** WSL2 `titan_native` CTests).
- **Layer-Aware Qwen4-35B-A3B Presets (`--experts-active-mid`):** upgraded `balanced`
  (`K=8` on outer layers `0..3, 37..40` + `K=4` on middle layers `4..36`), `turbo`
  (`K=8` outer + `K=3` middle), and `performance` (`K=8` outer + `K=4` middle, `12200 MiB`
  VRAM), restoring spotless Russian/Math/C++ quality while reaching **`12.22 tok/s` (`exact`)**,
  **`14.89 tok/s` (`balanced`)**, **`17.13 tok/s` (`turbo`)** at **`2.56 GiB VRAM`**, and
  **`24.04 tok/s` (`performance`)** — verified live with `NexusMemory` unlimited context
  (`BPCN` + SQLite cold retrieval + grounded 40.88 GB Qwen4 answer).
- **Windows Non-ASCII MSVC Build Fix (`start.py`):** fixed `_windows_msvc_env()` to use
  `vswhere -utf8` and `chcp 65001` so `python start.py build` works on Cyrillic Windows
  Visual Studio paths.

## [0.8.63] - 2026-12-15 (Titan product release candidate, local)

- Qwen4-35B-A3B (40.88 GB, zero weight re-quantization) engine & product optimizations:
  - Added `--experts-active N` (router Top-K cap with automatic weight renormalization,
    preserving 100% dense shared expert, PLE, and 4-stream Hyper-Connections on GPU),
    `--moe-promote-crf F` (CRF-gated VRAM MoE cache promotion), `--hybrid-expert-window-mib N`
    (bounded `MapViewOfFile`/`UnmapViewOfFile` expert views in `ggml_compute_forward_mul_mat_id`),
    and `--ram-cap-mib N` (post-turn working-set trim in `limits.hpp`).
  - Eliminated 256-entry false-sharing atomic reset in `ggml-cpu.c` (`mul_mat_id`) and
    enabled active threadpool polling (`params.poll = 100`) for low-latency hybrid GPU↔CPU splits.
  - Added `NativeConfig.for_qwen4_budget(..., preset="exact|balanced|turbo|performance")`
    and `start.py --qwen4-preset` one-command product UX.
  - Enhanced `nexus doctor` (`nexus_simple/nexus_cli.py`) with automatic `nexus-engine-titan`
    and Vulkan GPU detection (works even with CPU-only PyTorch).
  - Verified **360/360** Windows MSVC+Vulkan CTests, **825/825** Linux GCC 14 `titan_native`
    CTests, unlimited-context & CLI pytest suite, and full Qwen4-35B-A3B comparison report
    ([docs/benchmarks/2026-12-15-qwen4-titan-vs-hero-llama-sota.ru.md](docs/benchmarks/2026-12-15-qwen4-titan-vs-hero-llama-sota.ru.md)).

## [0.8.62] - 2026-12-15 (Titan unified engine merge)

- Merged standalone `engine` (`0.8.61`, `d8d2da5`) into `Titan` (`0.8.59`, `3bb7c20`):
  - Full `titan_native` C++23 engine (`825/825` Linux CTest + S0 audit PASS),
    including `Qwen2.5` S25/S26 chat, `Qwen4Exp` vocab/PLE/HC-init/HC-prenorm/HC-combine,
    and SSE2 row-lane bit-exact matvec acceleration (`3.10×–6.63×` single-core speedup
    across `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
  - Full `Titan` product layer: `nexus_f04` (S08 multi-recipient delivery & S09 revocation),
    `nexus_f05` (BM25/lexical), `nexus_simple` unlimited context (`NexusMemory`,
    `HotColdContextManager`, `SVYAZContextController`, `RewritingEngine`, `BPCN`),
    `nexus_image`, `nexus_studio`, `nexus` CLI, and `start.py`.

## [0.8.59] - 2026-12-15 (Titan working candidate)

- Added explicit `--joined-projection-workers 2` and `JoinedNative(projection_workers=2)`
  for the exact accepted [engine 0.8.57 kit](docs/TITAN-NATIVE-S26.ru.md).
  The previous S26 kit and one worker remain supported. No fallback on one
  CPU, no automatic switch of the default `nexus native`, and no changes
  to chat/ask, Studio or memory.
- Added clean-install verification for both kits, model and worker pins,
  exact synthetic answers and explicit legacy rollback. A faster pair of
  projections does not close the Qwen2.5 latency gap against v0.7.4.

## [0.8.55] - 2026-12-15 (Titan working candidate)

- Added an explicit [S26 route for `nexus native`](docs/TITAN-NATIVE-S26.ru.md)
  with the exact accepted engine 0.8.54 CPU chat client, a verified kit lock,
  and a separately verified local Qwen2.5 GGUF. One turn, no automatic fallback.
- Added clean-install CLI/API checks and explicit rollback to the old native
  worker. The existing default, memory chat/ask, Studio and plain T-JOIN
  behavior are unchanged.

## [0.8.53] - 2026-12-15 (Titan working candidate)

- Added a Linux x86-64 opt-in [Titan + engine kit](docs/TITAN-JOIN.ru.md)
  with one source-pinned Titan wheel, a separately installed engine worker,
  and a SHA-256 lock. The new `nexus joined` CLI and `JoinedEngine` API verify
  the chosen binary and allow an explicit return to a previous kit.
- Added clean installation checks for direct/staged, invalid locks or
  workers, no hidden fallback, and rollback. Existing routes and default
  engine selection are unchanged; S25 and Studio are outside this candidate.

## [0.8.51] - 2026-12-15 (Titan working candidate)

- Added Linux regression gates for the [UTF-8 memory CLI](docs/TITAN-A-MEMORY-PARITY.ru.md)
  and [compaction](docs/TITAN-A-COMPACT-PARITY.ru.md), with an exact installed-wheel
  check and synthetic data. Coverage includes reopen, repeat forget, intact unrelated
  records, and read-only SQLite checks. These gates do not change runtime behavior
  or prove physical deletion.

## [0.8.49] - 2026-12-15 (Titan working candidate)

- Fixed [verified frequency retunes](docs/TITAN-RETUNE-FREQUENCY.ru.md) expressed
  with a bounded ordinal-run suffix. A trusted, permitted update now changes
  the direct fact value and revision rather than appearing only in prompt
  evidence. Other fact keys, ingestion order, storage and retrieval are unchanged.

## [0.8.47] - 2026-12-15 (Titan combined working candidate)

- Added opt-in [F04 P4 inventory verification](docs/TITAN-F04-INVENTORY.ru.md)
  for a complete ordered P2/P3 transfer set under one policy revision. A
  successful check returns archive counts, not a delivery acknowledgment.
- Added opt-in [F05 S03 BM25](docs/TITAN-F05-BM25.ru.md) with stable or legacy
  scoring order, source deletion, compaction, and an evidence factory.
  The default memory path and evidence index are unchanged.
- Fixed [Studio F13 MP4 exports](docs/TITAN-F13-EXPORT.ru.md) to use the frame
  timeline for audio, report the actual duration, and fail without registering
  partial output when encoding fails. Silent WebP/GIF remain available explicitly.

This candidate doesn't merge the engine or change the default runtime.

## [0.8.40] - 2026-12-15 (Titan working candidate)

- Added opt-in [F04 P4 inventory verification](docs/TITAN-F04-INVENTORY.ru.md)
  for ordered P2 and P3 records under one policy revision. This read-only
  check returns archive counts, not a delivery acknowledgment. The default
  memory path is unchanged.

## [0.8.61] - 2026-12-15 (engine local candidate, unreleased)

- Accelerated bit-exact ordered CPU matvec in `titan_native/src/numeric.cpp`
  with SSE2 independent row-lane kernels (strict per-row IEEE-754 binary64
  accumulation, `-fno-fast-math -ffp-contract=off`):
  - `Q4_0` 8-row/4-row SSE2 (`ordered_q4_eight`, `ordered_q4_four`, `ordered_q4_block`),
  - `Q8_0` 8-row/4-row SSE2 (`ordered_q8_eight`, `ordered_q8_four`, `ordered_q8_block`),
  - `Q4_K` / `Q5_K` / `Q6_K` 4-row SSE2 (`ordered_affine_k_four<4|5>`, `ordered_q6k_four`),
  - Enabled universal ordered `F32` / `Q2_K` / `Q3_K` paths across all architectures.
- Verified single-core paired AB/BA speedup (`benchmarks/engine_simd_rowlane/result-cpu.json`,
  `docs/benchmarks/2026-12-15-engine-simd-rowlane.ru.md`):
  - `llama_q4_0`: **6.63×** (`2709.80 -> 408.68 ms`, `−84.92%`),
  - `qwen2_q4_0`: **6.50×** (`2741.60 -> 421.50 ms`, `−84.63%`),
  - `llama_q8_0`: **5.30×** (`2702.32 -> 509.86 ms`, `−81.13%`),
  - `qwen2_q8_0`: **5.28×** (`2776.60 -> 526.00 ms`, `−81.06%`),
  - `llama_q5_k`: **4.77×** (`2657.43 -> 556.66 ms`, `−79.05%`),
  - `llama_q4_k`: **3.77×** (`1747.76 -> 463.85 ms`, `−73.46%`),
  - `llama_q6_k`: **3.10×** (`2007.31 -> 647.67 ms`, `−67.73%`),
  with 100% bit-exact token IDs and stdout SHA-256 digests (`stdout_digest_exact: true`).
- Full Linux GCC 14 CTest passes **825/825** and `titan_native/tools/audit.py` passes cleanly.

## [0.8.60] - 2026-12-15 (engine local candidate, unreleased)

- Integrated `E-QWEN4-HC-INIT` (`nexus-titan --qwen4-hc-init`): bounded Q5_K
  `token_embd.weight` row read into 4×2048 HC initial streams.
- Implemented `E-QWEN4-HC-ATTN-PRENORM` (`nexus-titan --qwen4-hc-attn-prenorm`):
  layer 0 per-stream RMSNorm (`eps=1e-6`) + `blk.0.hc_attn_norm.weight` F32 `[8192]`
  multiplication, verified 8192/8192 bitwise against Hero `v0.7.4` ggml CPU
  across 3 window sizes (`4096`, `8192`, `1 MiB`).
- Implemented `E-QWEN4-HC-COMBINE` (`nexus-titan --qwen4-hc-combine`):
  HC residual scatter-combine `residual + block_out * (2 * sigmoid(inject))`,
  verified 8192/8192 bitwise against Hero `v0.7.4` ggml CPU.
- Full Linux GCC 14 CTest suite passes 825/825. Default routing and S25/S26 unchanged.

## [0.8.57] - 2026-12-15 (engine candidate, unreleased)

- Add explicit [two-CPU gate/up scheduling](titan_native/docs/S26-gateup.ru.md)
  for S26 Qwen2.5 chat. Keep ordered per-row math, one identity-checked
  source, and the same aggregate window budget. Refuse insufficient
  CPU affinity instead of silently selecting another path.
- Verify identical logits, deterministic first error, cancellation and
  resource release. Literal S25, Q4 row kernels and default selection
  are unchanged.

## [0.8.56] - 2026-12-15 (engine candidate, unreleased)

- Add the explicit `nexus-titan --qwen4-encode` and `--qwen4-render`
  vocabulary commands for the checked Qwen4Exp GGUF profile. The standalone
  tokenizer handles Unicode marks, whole-piece lookup, literal/control tokens,
  and raw bytes. Text EOS is separate from PLE state. The profile does not
  read tensor data or enable inference, and does not change Qwen2 or routing.
  See [the vocabulary contract](titan_native/docs/Qwen4Exp-vocab.ru.md).

## [0.8.54] - 2026-12-15 (engine candidate, unreleased)

- Add one opt-in Qwen2.5 chat turn through `nexus-titan --qwen2-chat` and
  `Qwen2CPU.chat()` on the supported Linux CPU profile. The known ChatML
  formats keep caller markers literal, reject unknown templates and recognize
  the Instruct stop pair. The existing literal S25 API and default routing
  are unchanged. See [the standalone chat contract](titan_native/docs/S26-qwen2-chat.ru.md)
  and [the measured comparison](docs/benchmarks/2026-12-15-engine-qwen2-chat.ru.md).

## [0.8.52] - 2026-12-15 (engine candidate, unreleased)

- Integrate the checked literal Qwen2.5 Linux CPU input path
  (`nexus-titan --qwen2-decode-text`) and explicit installed-wheel client
  `Qwen2CPU`. Control EOS or fixed steps, bytes or strict text, resource
  limits and worker SHA-256. Chat, default routing, PLE and quantized math
  are unchanged. See [the standalone client contract](titan_native/docs/S25-python.ru.md).

## [0.8.50] - 2026-12-15 (engine candidate, unreleased)

- Integrate the independently checked Qwen4Exp PLE dependency chain and one
  explicit CPU step (`nexus-titan --qwen4-ple-step`): selected rows, projection,
  gate, causal convolution, and residual. The caller supplies hidden values and
  explicit history. This does not enable full Qwen4 inference or change S25.
  See [the supported CLI contract](titan_native/docs/Qwen4Exp-ple-step.ru.md).

## [0.8.48] - 2026-12-15 (engine candidate, unreleased)

- Evaluate four independent rows in the ordered Llama F32 output projection on
  Linux x86-64. The measured median improves for `--serve-v1`; cancellable
  requests keep the established path. See
  [E-PERF-LLAMA-HEAD](docs/benchmarks/2026-12-15-engine-llama-head.ru.md)
  for exact-logit checks, scope and mixed latency tails.

## [0.8.44] - 2026-12-15 (engine candidate, unreleased)

- Optimize ordered Llama CPU matrix-vector products for F32 and Q2_K through Q6_K
  while preserving column order, input checks and window limits.
  See [E-PERF-KDOT](docs/benchmarks/2026-12-15-engine-kdot.ru.md) for measured
  gains versus the prior engine and worse p95 on some workloads. Still slower
  than v0.7.4 on the matched resident tests. No Qwen or public API changes.

## [0.7.4] - 2026-12-14

### Fixed & Hardened (v0.7.3 4-Part Patchset)
- **CLI & Strict Precision (`01-cli-and-precision`):** `nexus native` now probes GGUF
  metadata before selecting expert vs dense weight windows, reads `output` cleanly with
  empty-output detection, supports strict `reference` mode keeping F32 dot inputs & KV,
  forwards `output` properly to `nexus_image.draw`/`edit`, validates `--region` as four
  normalized coordinates (`left,top,right,bottom`), and updates README & usage guides.
- **Fail-Closed Verified Install (`02-verified-install`):** `download_engine_for_host`
  now refuses missing, duplicate, corrupted, or mismatched `SHA256SUMS.txt` entries, never
  executes an unverified binary for smoke testing, and stages metadata before replacing the
  target executable.
- **Studio Lifecycle & Cache Keys (`03-studio-lifecycle`):** Studio marks interrupted
  streams cleanly without persisting partial replies into memory, keys image caches by model
  path, and synchronizes session selection/release across Studio operations.
- **Installed Release Gates & Safe ISA Defaults (`04-installed-release-gates`):** added
  `scripts/release_smoke.py` (`--contracts` + per-ISA `*.gate.json` with CTest,
  `--list-devices`, and synthetic GGUF decode verification), explicit `build-only` labeling
  for unverified AVX-512 artifacts, safe Windows auto-ISA cap at `avx2` until full AVX-512
  extensions are verified, and explicit `-DGGML_BMI2=OFF` for `avx`/`sse42`.

### Added (User-Friendly Installers)
- **Windows Double-Click Installer (`Install-Nexus.bat`) + Guided `install.ps1`:** checks
  Python 3.10+ (offering automatic `winget` install if missing), bypasses PowerShell policy
  safely, creates an isolated `.venv`, offers a simple 3-option preset menu (`Standard`,
  `Light`, `Full NVIDIA GPU`), downloads the verified engine, and creates double-click
  shortcuts (`Start-Nexus-Studio.bat` & `Nexus-Doctor.bat`).
- **Guided Linux Installer (`install.sh`):** plain-language `[1/5]..[5/5]` setup with
  isolated `.venv`, helpful `python3-venv` distro hints, interactive preset menu (`--preset`,
  `--yes`), and quick-start scripts (`start-nexus-studio.sh` & `nexus-doctor.sh`).

## [0.7.3] - 2026-12-13

### Added
- **First-class Linux + Windows cross-platform releases:** added `install.sh` for Linux
  (Ubuntu/Debian/Fedora/Arch), Linux x86_64 multi-ISA asset mapping
  (`nexus-engine-linux-x86_64-{avx512,avx2,avx,sse42}`) with automatic `chmod 0o755` in
  `nexus_simple/cpu_isa.py`, static `-DBUILD_SHARED_LIBS=OFF` builds in `start.py` across
  both OSes, and automated cross-platform release workflow (`.github/workflows/release.yml`).
- **Detailed bilingual usage manuals:** added comprehensive step-by-step Linux & Windows
  documentation covering all modes, hardware profiles, ISA dispatch, and troubleshooting in
  `docs/USAGE-GUIDE.md` (EN) and `docs/USAGE-GUIDE-RU.md` (RU).
- **OS-aware `nexus doctor` hints:** tailors install (`./install.sh` vs `.\install.ps1`) and
  Triton (`triton` vs `triton-windows`) guidance automatically per operating system.

## [0.7.2] - 2026-12-13

### Added
- **Automatic CPU ISA detection & multi-tier release dispatch (`nexus_simple/cpu_isa.py`):**
  pure-stdlib CPU capability prober (`CpuCapabilities`, `detect_cpu_capabilities`, Beta)
  using Win32 `kernel32.IsProcessorFeaturePresent`, Linux `/proc/cpuinfo`, and macOS `sysctl`.
  Automatically selects the fastest supported x86-64 tier (`avx512` → `avx2` → `avx` → `sse42`,
  or `arm64`), verifies `SHA256SUMS.txt`, runs a live `--list-devices` hardware smoke check,
  and steps down the fallback ladder if an instruction set fails on host silicon.
- **Multi-ISA prebuilt binaries & `nexus download-engine`:** GitHub Release `v0.7.2` ships
  static Windows x64 binaries for `avx512`, `avx2`, `avx`, and `sse42` alongside `SHA256SUMS.txt`
  and `isa-manifest.json`; `install.ps1` and `nexus download-engine` auto-pick the exact match.
- **Target ISA flags in `start.py build`:** added `--isa auto|native|avx512|avx2|avx|sse42`
  and `--skip-tests` for reproducible multi-ISA builds, plus automatic lookup of `bin/nexus-engine.exe`.
- **Expanded `nexus doctor` & offline test suite:** `nexus doctor` now reports host CPU ISA
  flags, selected tier, fallback chain, and installed binary ISA metadata; added `tests/test_cpu_isa.py`.

## [0.7.1] - 2026-12-13

### Added
- **Nexus Anchor native engine (`nexus_llama/` + `start.py` + `nexus_simple/native_*.py`):**
  integrated the self-contained C++ `nexus-engine` worker (Flow 2 protocol v2, Recovery
  split-SwiGLU `lean`/`repair`, Anchor dense windows, `bands` decode scheduling, native
  `qwen4` pre-tokenizer & MoE expert windows) and exported `NativeConfig`, `NexusSession`,
  and `EngineError` (Beta).
- **Qwen4-generated regression suite:** added `tests/test_qwen4_generated_suite.py`
  (10 offline pytest tests generated via local `Qwen4-35B-A3B-Uncensored-i1-Q5_K_M` on
  `nexus-engine`).
- **Windows MSVC + Ninja auto-detection in `start.py build`:** resolves `vswhere` +
  `vcvars64.bat` and `-G Ninja` automatically, including non-ASCII Visual Studio paths.
- **Unified `main` monorepo, `nexus` CLI & `install.ps1`:** merged `nexus-simple`,
  `nexus-llama`, `nexus-image` (with universal QKV/SwiGLU fusing & `HeavyZImageSession.unload()`),
  and `nexus-studio` onto `main`, added unified `nexus` CLI (`doctor`, `draw`, `edit`,
  `native`, `chat`, `studio`, `engine`), Windows one-command installer (`install.ps1`)
  for prebuilt `nexus-engine-win64-avx2.exe`, and Triton NF3/NF4→FP8 direct dequantization.

### Changed & Improved
- **Scan-resistant MRU retention in `ExpertWindow` (`--dense-policy anchor`):** replaced
  cyclic-scan LRU thrashing (0% hits on windows > 2x `lm_head`) with MRU eviction of
  unpinned views, raising `Qwen3-8B` hit rate at 1536 MiB from `0/4048` to `968/4048`
  (+34.5% decode throughput, identical output and RSS) with a new CTest invariant in
  `test-expert-admission.cpp`.
- **Full lazy-loading root `__init__.py`:** preserves all `0.6.8` public symbols
  (`MoEHybridBank`, `MIN_FREE_RAM_GB`..`get_safe_memory_budgets`) alongside the new
  `RewritingEngine` (`RewriteResult`, `RewriteError`) and native exports.
- **Restored `RewritingEngine` & `inference_3gb` conveniences:** restored owned
  `llm_client` cleanup on `close()`, `"professional"` style preset, `llm_client=` alias,
  `stream_rewrite()`, and 4 GiB `InferenceProfile3GB` presets (`2048/256`, `4096/512`).

## [Unreleased]

### Fixed
- **`import nexus_simple` no longer loads PyTorch.** `memory_core/neural.py` imports `torch`
  at module scope, and `memory_core/session.py` plus `memory_core/system.py` pulled that
  module in on import, so the base install paid ~2.9 s of startup and required PyTorch
  whenever it happened to be installed. `DEFAULT` (the router checkpoint path) is now
  computed in place, and `NeuralRouter` is imported inside `Session.__init__` only when
  `router=True`. Measured on the development machine: `import nexus_simple` went from
  ~3.0 s to ~0.25 s, and `torch` / `nexus_simple.memory_core.neural` no longer appear in
  `sys.modules` after import. This restores the `[0.1.0]` behaviour below; a regression
  had reintroduced the eager import.
- **`RewritingEngine` was non-functional.** Three independent defects: `await` on the
  synchronous `LocalLLMClient.chat`, a call to the non-existent `chat_stream` method, and
  `LocalLLMClient(endpoint_url=...)` where the constructor accepts `LocalLLMConfig | None`.
  The engine now runs blocking HTTP in a worker thread, streams through the existing
  `stream_chat(on_token=...)`, reports `tok_per_sec` from `LocalLLMReply` instead of a
  self-computed ratio, logs via `logging`, and closes only the resources it owns.
  Added optional `llm_client=` injection (already passed by `benchmark_qwen4_llama.py`).
- **Public API contract divergence.** `MoEHybridBank` was documented as Beta in
  `docs/STABILITY.md` and exported from `nexus_simple/runtimes/__init__.py`, but was absent
  from the root `__all__` and `_LAZY_RUNTIME_EXPORTS`, so `from nexus_simple import
  MoEHybridBank` raised `ImportError`. `MoEDeltaBank`, `MoELowRankBank`, `TieredMoECompressor`
  were lazy-only. All four are now declared in `__all__`. Also exported
  `MIN_FREE_RAM_GB`, `MIN_FREE_VRAM_GB`, `detect_cpu_topology`, `enforce_process_ram_cap`,
  `get_safe_memory_budgets`, which the stability table listed as Beta but `__all__` omitted.
- **`docs/STABILITY.md` was unreadable.** The file was double-encoded (UTF-8 read as
  CP1251). Restoration through CP1251 is impossible — the byte `0x98` is undefined in that
  code page and real Unicode characters are interleaved — so the document was rewritten
  from scratch. Symbol names and tiers were recoverable; prose was reconstructed.
  Four `Rewriting*` symbols added with tier Experimental and an explicit note that they do
  not work in `v0.6.8`.
- **`pyproject.toml` metadata.** `Homepage` pointed to `R3zeProjects/neuro-simple`; corrected
  to `R3zeProjects/nexus` with `Repository`, `Issues`, `Changelog` and `Security` added.
  Removed `native/acsoe/*.log` from package-data: `VERIFICATION_0_2_0.log` was shipped in
  the wheel.

### Added
- `scripts/check_import_boundaries.py` — static AST check of layer rules: the domain
  (`memory_core/`, `retrieval/`, `context/`) may not import adapters (`runtimes/`, `media/`,
  `distributed/`, `bpcn/`) or root facades at module level, and `contracts.py` imports
  nothing from the package at module level. Imports inside functions and under
  `if TYPE_CHECKING:` are exempt, because they do not execute on import.
- `scripts/check_stability_coverage.py` — reverse check. The script previously verified only
  that every `__all__` name appears in the document; it now also fails (exit code 3) when the
  table promises a symbol absent from `__all__`.
- `.github/workflows/guards.yml` — blocking architecture gate: stability coverage, import
  boundaries, and public API contract tests, on Python 3.11.
- `tests/conftest.py`, `tests/test_public_api.py`, `tests/test_rewriting_engine.py` — 18
  tests covering `__all__` resolvability, absence of duplicates, lazy-export discipline,
  eager-import regressions (`torch` and `memory_core.neural` must stay out of `sys.modules`),
  legacy shim identity, both guard scripts, and the working `RewritingEngine` contract
  (cache, batch order, streaming, backend failure fallback, ownership of injected
  dependencies) against a fake client.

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

## [0.0.1-alpha] - 2026-12-04

### Added
- Initial alpha release of the unified Nexus Simple package with local Qwen inference, RNC-compressed BPCN memory core, WeightOpt runtime integration, and experimental ACSOE CPU runtime.
- Recorded end-to-end result: RNC 2-bit BPCN core archive of 83,350 bytes (28.94× smaller than its dense tensor payload); Nexus retrieval supplied the reactor record to Qwen3-8B-Q4_K_M, which returned the exact stored code and status.
- Added expanded GitHub Actions coverage for Python 3.10–3.12, AI/API contract checks, native Linux and Windows builds, and wheel build/import verification.

### Project note
- Developed by one person over two weeks. This is an alpha release; the recorded Qwen result is one end-to-end scenario, not a broad quality benchmark.
- The 28.94× RNC result is an archive-size ratio only. The current BPCN loader expands weights to dense FP32 tensors for execution; compressed-in-RAM execution remains unimplemented.
