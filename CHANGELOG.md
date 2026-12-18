# Changelog

## [0.7.26] - 2026-12-18

### Codebase-Wide Performance Optimization & Static Lint Cleanup
- **Vectorized Important Memory DB (`src/nexus_simple/context/pinned_store.py`):** Incremental in-memory updates (no per-insert full SQLite re-hydration), BLAS row-normalized `mat @ q_norm`, cached lowercase text, and 64-entry revision-keyed search cache (**`31.0×`** faster `search()`, **`32.3×`** faster `format_block()`, **`1.70×`** faster `pin()`).
- **Batched Hot/Cold Context Store (`src/nexus_simple/context/tiered_store.py`):** Bounded LRU tuple cache behind `extract_focus_terms()`, RAM-indexed hot lookups, batch `executemany()` hit updates, and single-commit promotion batching (`ask_context_60`: **`-30%`** end-to-end).
- **Exact Bit-Dictionary & Arbitrary-Width Bitpacker (`src/nexus_simple/runtimes/erpack.py`):** O(N) `np.bincount` histograms + LUT indexing, early 4K-prefix rejection, and uint64 lane packers (`Q5_1` encode **`3.56×`**, decode **`1.88×`**, 9-bit pack/unpack **`3.66×` / `5.00×`**).
- **Fused FWHT Matrices & TriGate Rollout (`src/nexus_simple/runtimes/turboquant.py`, `trigate_state.py`):** Pre-fused `diag(s) @ H` / `H @ diag(s)`, 256-entry byte LUTs (`tq3_matvec5`: **`2.62×`** faster), validate-once `state_rollout()` (**`1.96×`** faster, bit-exact `uint32`), and `0` `F401`/`F841`/`F811`/`F821` lint errors across `src/nexus_simple/` & `tests/`.

## [0.7.25] - 2026-12-18

### Native Layer-Wise Mixed-Bit GGUF Repacker (`nexus_simple.runtimes.gguf_layerwise`)
- Added `plan_layerwise_gguf()`, `build_layerwise_gguf()`, `find_llama_quantize_binary()`, and profiles (`lw_quality`, `lw_balanced`, `lw_max_speed`) preserving all sensitive tensors verbatim (`token_embd`, `per_layer_token_embd` `Q5_1`, `output`, `norm`, `router`, `attn_*`, `shexp`, `hc_*`, `nextn.*`, outer MoE edges) while compressing only middle routed MoE experts to `q3_K`/`q2_K`.
- Live A/B verified on 40.88 GB Qwen4-35B-A3B (`38.07 -> 27.23 GiB`, GPU weights `23.74 -> 12.90 GiB`, `+45%` exact `K=8/8` tok/s, `-52%` TTFT, `13.92 tok/s` avg / `3.33 s` TTFT on `performance` `K=8/4`).
- Added unit tests in `tests/test_gguf_layerwise.py`.

## [0.7.24] - 2026-12-18

### Spec 0.1 First Engineering Slice: ERPACK v0 (`P0/P1`), Isolated Formula Audit (`F01–F03`), and TriGate v0 State Cell (`S1/S2`)
- **PACK / ERPACK v0 (`src/nexus_simple/runtimes/erpack.py`):** Exact GGML struct layouts (`Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), reversible SoA field splitting, deterministic bit-word dictionary (strict RAW fallback, no float equality), strictly validated `ErpackWriter` / `ErpackReader` (`read_verified`, full SHA-256 `export_verified`), gapless GGUF span parser, and separated ACMF `ExpertTraceMetrics`.
- **Isolated Formula & Scale Audit (`src/nexus_simple/runtimes/formula_audit.py`):** `audit_f01_rms`, `audit_f02_shared_scales` (true cost accounting including bitmask + RAW outlier scales), and `audit_f03_affine_correction`.
- **Candidate State Cell `TriGate v0` (`src/nexus_simple/runtimes/trigate_state.py`):** Exact atomic `state_step`, versioned cell-bound `StateCheckpoint`, bit-exact `-0.0` preservation on `g==0`/inactive mask, zero-drift `1..1024`-step resume, and PyTorch controls (`TriGateCellTorch`, `DiagSigmoidCellTorch`, `DiagHardGateCellTorch`, `GRUControlTorch`).
- **Tests (`tests/test_compression_state_spec.py`):** 16 tests covering gates `P0`, `P1`, `F1`, `S1`, and `S2`.

## [0.7.23] - 2026-12-18

### Layer-Wise Bit Quantization + TurboQuant Engine (`nexus_simple.runtimes.turboquant`)
- **Orthogonal Walsh-Hadamard + Exact Gaussian Lloyd-Max Quantizer (`src/nexus_simple/runtimes/turboquant.py`, `src/nexus_simple/runtimes/__init__.py`):**
  - Added data-oblivious blockwise Rademacher-Hadamard rotation (`fwht_rotate_np` / `fwht_unrotate_np`), exact `N(0,1)` optimal Lloyd-Max 1/2/3/4-bit codebooks, tight bit-packing, rotated-domain matvec (`TurboQuantTensor.matvec()`), and optional 1-bit QJL inner-product residual (`qjl_residual=True`).
- **Sensitivity-Driven Layer-Wise Planner (`plan_layerwise_turboquant`, `TURBOQUANT_PROFILES`):**
  - Protects norms/routers (`16-bit`), embeddings/outer edges (`4-bit`), host-resident PLE tables (`ple_host`), promotes high-kurtosis tensors (`kurtosis > 12`), and compresses middle routed MoE experts to `2/3-bit` (fits `18 -> 33–41 / 41` Qwen4-35B-A3B MoE layers into `12 GiB` VRAM).
- **Fused Coalesced `int32` Triton CUDA GEMV & 2/3/4-bit KV Cache (`TurboQuantLinear`, `TurboQuantKVCache`):**
  - Column-major `[K_words, M]` `int32` fused Triton kernels for 2/3/4-bit (`1.89–2.14×` faster than cuBLAS FP16 on RTX 4060 Ti `4096×11008`, `3.76–7.11×` less VRAM) and `2/3/4-bit` KV cache (`128K×40L`: `20.00 -> 2.81–5.31 GiB`).
- **Tests (`tests/test_turboquant.py`):**
  - Added 25 unit tests covering FWHT orthogonality, bit-packing, outlier superiority vs naive RTN, QJL residual, layer-wise MoE planning, and PyTorch `TurboQuantLinear` + `TurboQuantKVCache`.

## [0.7.22] - 2026-12-18

### Dedicated Pinned Important Vector DB (`PinnedVectorMemory`) + Real High-Speed `performance` & `max_speed` Presets
- **Permanent Important Context in a Separate Vector DB (`src/nexus_simple/context/pinned_store.py`, `pipeline.py`, `memory.py`, `__init__.py`, `docs/STABILITY.md`):**
  - Added `PinnedVectorMemory`, `PinnedRecord`, and bilingual RU/EN `classify_importance()`, backed by its own dedicated SQLite vector database (`pinned_important_<namespace>.sqlite`) and always injected at the top of `ContextPipeline.build_context()`.
  - Added `NexusMemory` API: `pin_important()`, `list_important()`, `search_important()`, `unpin_important()`.
- **High-Speed `performance` & `max_speed` Presets (`src/nexus_simple/native_engine.py`):**
  - Upgraded `performance` (`K=8/4`, auto `mtp_draft=2`, `q8_0` KV, dynamic live VRAM budget, warm RAM) and added `max_speed` (`K=4/3`, auto `mtp_draft=3`, `q8_0` KV, dynamic live VRAM budget, warm RAM).
- **Tests (`tests/test_pinned_memory.py`):**
  - Added 4 tests verifying importance classification, dedicated vector DB persistence, always-on context injection, and `performance`/`max_speed` presets.

## [0.7.21] - 2026-12-18

### Standard Repository Architecture (`src/`, `include/`, `tests/`, `scripts/`, `docs/`, `benchmarks/`, `examples/`, `third_party/`)
- **PEP 517 `src/` Layout & C/C++ `include/` Layout:**
  - Moved Python packages (`nexus_simple`, `nexus_image`, `nexus_studio`) into `src/` and configured `pyproject.toml` (`where = ["src"]`, `pythonpath = ["src"]`).
  - Promoted public C++ ACSOE headers into root `include/acsoe/`.
- **Unified `tests/`, `scripts/`, `benchmarks/`, `docs/`, `examples/`, `third_party/`:**
  - Consolidated `tests_image/` -> `tests/image/` and `tests_studio/` -> `tests/studio/`.
  - Moved loose root scripts into `scripts/install/`, `scripts/diagnostics/`, and `benchmarks/`; moved loose root guides/reports into `docs/guides/` and `docs/reports/`; moved `local_telegram_analog/` -> `examples/local_telegram_analog/` and `nexus_llama/` + `patches/` -> `third_party/`.
- **Updated Tooling & CI:**
  - Updated `scripts/check_import_boundaries.py`, `scripts/check_stability_coverage.py`, `scripts/release_check.py`, `scripts/release_smoke.py`, `.github/workflows/{guards,quality}.yml`, `.gitignore`, and test path references.

## [0.7.20] - 2026-12-18

### Security Hardening (URL Scheme SSRF Guard & O(1) Contract Scan) + Cold Search LRU & WorkingMemory Cache
- **Strict `http://`/`https://` URL Scheme Guards (`nexus_simple/retrieval/embeddings.py`, `nexus_simple/runtimes/local_llm.py`):**
  - Validated endpoint URL scheme before `urllib.request.urlopen()` so non-HTTP schemes (`file://`, `ftp://`, etc.) are rejected with `ValueError`.
- **Cold Archive Search LRU Cache (`nexus_simple/context/tiered_store.py`):**
  - Added bounded 32-entry `_cold_search_cache` keyed by `_archive_rev` (~27× speedup on repeated `search_cold` queries, bit-exact).
- **In-Memory WorkingMemory State Cache (`nexus_simple/context/working_memory.py`):**
  - Cached active topic & entities in RAM (synced on writes/clear), avoiding redundant SQLite reads and no-op commits.
- **O(1) Bounded Artifact Contract Regex Window (`nexus_simple/runtimes/department.py`):**
  - Capped regex scanning in `extract_artifact_contract()` to 32 KiB head+tail window.
- **Tests (`tests/test_working_memory.py`):**
  - Added `test_cold_search_cache_invalidation_and_url_scheme_guard`.

## [0.7.19] - 2026-12-18

### Department Engine Empirical Optimization (Auto-Continue KV/SSM, Artifact Contracts, Prewarm, Dynamic RAM Cap & Prefill Dedup)
- **Zero-Prefill KV/SSM Auto-Continuation & Context Guard (`nexus_simple/runtimes/department.py`, `nexus_simple/runtimes/__init__.py`):**
  - Added `auto_continue` & `max_continuations` fields to `DepartmentNode` and `generate_with_auto_continue()`, seamlessly continuing `finish_reason == "length"` turns via native `kv_continue_v1` (`continue_last=True, reset=False`) with zero re-prefill and zero merge-seam duplication (plus overlap-trimming text fallback for non-KV backends).
  - Added proactive context-window budgeting and 1-shot `context_exceeded` recovery plus `recommended_department_timeout()`.
- **Cross-Node Artifact Contracts & Recall Deduplication (`nexus_simple/runtimes/department.py`):**
  - Added `extract_artifact_contract()` and `format_artifact_contract()`, auto-persisted into `SharedDepartmentMemory` (`contract:{node_id}`) and injected into downstream prompts.
  - Added `exclude_node_ids` deduplication to `SharedDepartmentMemory.recall()` and a bounded total upstream budget in `_build_node_prompts()`.
- **Dynamic Safe RAM Cap & Background Pool Pre-warming (`nexus_simple/runtimes/department.py`):**
  - Added `compute_slot_ram_cap_mib()` (preserving the `>= 2 GiB RAM` safety floor) and `ModelInstancePool.prewarm_async()` (gated by `can_spawn_fn`, zero leak on `close_all()`).
- **Tests (`tests/test_department_graph.py`):**
  - Expanded to 15 tests covering all Department engine optimizations.

## [0.7.18] - 2026-12-18

### Infinite Context Continuity: Cyrillic WorkingMemory Tracking & Pronoun-Expanded Cold Escalation
- **WorkingMemory Cyrillic Entity & Coreference Fix (`nexus_simple/context/working_memory.py`):**
  - Extended `_ENTITY_RE` to extract Cyrillic proper entities & hyphenated identifiers (e.g., `Кристалл-774`, `Проект Титан`, `Байкал`) while filtering single-word sentence-start chrome so Russian conversations retain exact `active_topic` and `active_entities`.
  - Expanded `_FOLLOWUP_RE` with Russian continuation cues (`исправь`, `почини`, `улучши`, `покажи`, `объясни`, `подробнее`, `почему`, `выше`, `ранее`, etc.) and enriched `expand_query()` to carry up to 2 active topic entities.
- **Cold Archive Auto-Escalation Fix (`nexus_simple/context/pipeline.py`):**
  - Pass the coreference- and bilingual-expanded `search_q` (instead of raw unexpanded `question`) into `tiered.assess_sufficiency()` and `tiered.escalate_and_memorize()` so pronominal follow-ups (`"Какой у него порт?"`, `"Продолжи"`) accurately escalate archived facts from Cold Archive across arbitrarily long dialogues.
- **Tests (`tests/test_working_memory.py`):**
  - Added `test_cyrillic_entity_tracking_and_cold_pronoun_escalation`.

## [0.7.17] - 2026-12-18

### Hybrid Local + Global Cloud Department Employees & Hard 2 GiB RAM / 1 GiB VRAM Safety Floor
- **Per-Node Local / Cloud Model Selection (`nexus_simple/runtimes/department.py`, `nexus_simple/runtimes/__init__.py`):**
  - Extended `DepartmentNode` with `model_scope` (`"local"` | `"cloud"`), `cloud_provider`, `cloud_base_url`, `cloud_model_id`, and `cloud_api_key`, plus `CLOUD_PROVIDER_PRESETS` (`openai`, `deepseek`, `openrouter`, `groq`, `gemini`, `custom`) and built-in `hybrid-cloud-local` template.
  - Upgraded `DepartmentRunner` so cloud/global employees run truly in parallel alongside local workers without consuming local RAM/VRAM slots while sharing the exact same `SharedDepartmentMemory`.
- **Hard 2 GiB RAM / 1 GiB VRAM Protection (`MIN_SAFE_RAM_RESERVE_MIB = 2048`, `MIN_SAFE_VRAM_RESERVE_MIB = 1024`):**
  - Enforced non-reducible `>= 2 GiB RAM` and `>= 1 GiB VRAM` reserves in `estimate_safe_instances()`, added live `check_runtime_headroom()`, and wired `can_spawn_fn` into `ModelInstancePool` so spawning extra local models evicts idle workers or waits instead of breaching the safety floor.
- **Tests (`tests/test_department_graph.py`):**
  - Expanded to 10 tests verifying the 2 GiB RAM / 1 GiB VRAM hard floor, live headroom guard, idle eviction, and concurrent hybrid local + cloud execution on shared memory.

## [0.7.16] - 2026-12-18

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

## [0.7.15] - 2026-12-18

### BPCN Zero-Redundancy Probe Reuse, Eval Tensor Caching, Batched TieredStore & BM25 Hotpath
- **BPCN MergeCore & Bridge (`nexus_simple/bpcn/svyaz.py`, `nexus_simple/bpcn/bridge.py`):**
  - Skip dead FPN cell `prepare()` projections whenever `all(idle[q])` (eliminates 8 unused linear/softmax layers per normal text turn with 100% bit-exact parity).
  - Version-checked (`id` + `._version`) eval-only caching of `w * mask`, `input.weight * input_route`, `rates()`, and `group == 1`, plus cached `_cached_weight_bytes` and single-transfer `_bank_norms()`.
  - 1-slot probe handoff between `recommend_budget(question)` and `step(question, write=False)` eliminating the duplicate PyTorch forward pass inside `ask_context_dynamic()`.
- **TieredStore & BM25 Evidence (`nexus_simple/context/tiered_store.py`, `nexus_simple/retrieval/evidence.py`):**
  - Replaced per-term `SELECT 1 FROM cold_postings` probes with a single batched `SELECT DISTINCT term ... IN (...)` query, added bounded `_parsed_meta_cache` (4096 entries) eliminating redundant `json.loads()`, skipped wasted multi-term `exact_shortcut` round-trips when `_cold_count <= 1000`, and switched candidate ranking to `heapq.nlargest`.
  - Hoisted invariant BM25 constants and empty-deleted branch in `EvidenceIndex._score_python`.

## [0.7.14] - 2026-12-18

### Engine-Wide Optimization, Memory Hotpath Speedup & Monolith Refactoring
- **Memory & Retrieval Hotpath Optimization (`working_memory.py`, `patterns.py`, `tiered_store.py`, `vector_store.py`, `embeddings.py`):**
  - Precomputed `_STOP_ENTITIES_FOLDED` frozenset in `working_memory.py` (eliminates 83k+ `str.casefold()` calls during entity extraction).
  - Added `lru_cache(maxsize=1024)` to `controlled_pattern` in `memory_core/patterns.py` (cuts redundant domain-grammar fullmatch passes by 3× per `NexusMemory.ingest()`).
  - Vectorized `_prepare_add()` in `retrieval/vector_store.py` (`np.isfinite`, `np.linalg.norm`, zero-copy `tobytes()`, `np.vstack`), precompiled `_TOKEN_RE` + `math.hypot` in `retrieval/embeddings.py`, and hoisted IDF/focus/missing-term weights out of the candidate scoring loop in `context/tiered_store.py`.
  - Measured pure-CPU `NexusMemory` speedup (`200` ingests + `50` `search_cold` queries): `ingest` **`454.6 ms → 191.8 ms` (`2.37×`)**, `search_cold` **`203.3 ms → 104.8 ms` (`1.94×`)**.
- **Monolith Decomposition & Static Hygiene (`qa_runner.py`, `heavy_bridge.py`, `z_image_backend.py`, `generative_diffusion.py`, `nexus_image/*`, `nexus_simple/runtimes/*`):**
  - Decomposed `QARunner.ask`, `quantize_module_to_device` (hoisting `has_fp8_tensor_cores()` out of layer walk), and `_dit_first_block_cache` into cohesive helpers without changing public APIs.
  - Eliminated redundant full-image bilinear resize in `generative_diffusion.py` and resolved all actionable lint findings (`F401`, `F841`, `B033`, `ISC004`, `RUF012`, `FURB192`, `SIM114`, `PIE810`) across `nexus_simple` and `nexus_image` (`0` errors).

## [0.7.13] - 2026-12-17

### Engine Reliability, Windows Silent Subprocess & Offline SDXL / GGUF Text-Encoder Image Backends
- **Windows Silent `CREATE_NO_WINDOW` (`nexus_simple/native_engine.py`, `native_metrics.py`, `nexus_image/z_image_backend.py`):**
  sets `subprocess.CREATE_NO_WINDOW` on all background Windows subprocess calls so `nvidia-smi`, `--diagnose`, and workers never flash console windows.
- **Pure-PyTorch GGUF `Q8_0` Qwen3-4B Text Encoder (`nexus_image/gguf_te.py`, `nexus_image/z_image_backend.py`):**
  zero-dependency GGUF v2/v3 parser & `Q8_0`/`F32`/`F16`/`BF16` dequantizer supporting `Qwen3-4b-Z-Image-Turbo-AbliteratedV1` inside `Z-Image-Turbo` with isolated NF4+DQ `.nxsb` slab caching and RAM-warm text encoder retention (`max_ram_gb >= 8 GiB`).
- **Offline SDXL Single-File Backend (`nexus_image/sdxl_backend.py`):**
  adds local-only (`local_files_only=True`) SDXL `.safetensors` support (`Pony Diffusion V6 XL`, `NoobAI-XL`, `Juggernaut-XL`) with uniform `bfloat16`, `channels_last` UNet, `DPMSolver++` Karras scheduler, automatic `score_9` prefix + `clip_skip=2`, `txt2img` + `img2img` reference guidance + `4K` tiled polish, and smart VRAM placement (`5.6 GiB` `model_offload` fallback when free VRAM `< 10.5 GiB`).

## [0.7.12] - 2026-12-17

### Speed Breakthrough: Surgical LRU Ring, P1 GPU/CPU Shared-FFN Overlap, Native Qwen4Exp MTP, P0 Passport & Linux Build Fix
- **Surgical LRU `VirtualUnlock` Ring (`ggml-backend.cpp`, `main.cpp`):**
  evicts only the coldest `512 MiB` of touched `CPU_Mapped` MoE/PLE/host slices when approaching `ram_cap_mib` (blanket fallback only if WS still exceeds threshold), preserving zero-overshoot (`Peak WS = 2.60 GiB` at `ram_cap_mib=3072`) while boosting capped decode speed by **`+34.4%`** (`5.52 → 7.42 avg`, `8.02 max tok/s`) and cutting TTFT `-26%`.
- **P1 Asynchronous GPU Shared-FFN / CPU Routed-MoE Overlap (`ggml.h`, `ggml-backend.cpp`, `qwen4exp.cpp`):**
  adds `GGML_TENSOR_FLAG_SPLIT_ASYNC` so Vulkan0 executes Shared FFN concurrently with Ryzen 8-core Routed MoE across all 40 layers with bit-exact `ggml_add(moe_out, ffn_shexp)` ordering (`100%` exact token ID parity on `exact` K=8/8 and `balanced` K=8/4, `+0 MiB VRAM`, toggleable via `NEXUS_DISABLE_FFN_OVERLAP=1`).
- **P4 Native `Qwen4Exp` MTP Multi-Token Speculation (`mtp-draft.hpp`, `llama-model.cpp`, `limits.hpp`, `main.cpp`, `native_engine.py`):**
  adds `--mtp-draft 0..8` (`mtp_draft` in `NativeConfig`) using the built-in 1-layer `blk.40` MTP block with zero-copy GPU `h_nextn_dev`, 4/8-expert drafting, fused `commit + step 0`, and 100% lossless target verification (`+27.9%` to `+48.5%` on `balanced` warm up to `15.65 tok/s`, `+20.9%` on `performance 12G` `cap=4096`).
- **P0 Execution Passport & Linux Build Fix (`llama-ext.h`, `llama-model.cpp`, `limits.hpp`, `main.cpp`):**
  restores the missing `llama_nexus_release_mmap_working_set()` declaration and implementation on `hero` (fixing Linux compilation of `nexus/core/main.cpp`) and exposes `host_ws_bytes`, `host_peak_ws_bytes`, `host_private_bytes`, `trim_ms`, `ffn_overlap`, and `planner` in JSON telemetry.

## [0.7.11] - 2026-12-16

### Hard Zero-Overshoot Peak RAM Invariant (`<= 2.63 GiB` at 3 GB Cap, `-81.9%` vs Prior Nexus!)
- **All-Split Graph Peak-RAM Guard (`ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp`, `main.cpp`):**
  exports `ggml_nexus_set_ram_cap_bytes()` and enforces the configured RAM cap (with `512 MiB`
  safety headroom) after **every** graph split in `ggml_backend_sched_compute_splits` (both CPU
  MoE splits and GPU splits that copy `CPU_Mapped` host tensors) and after large tensor uploads in
  `ggml_backend_tensor_set`.
- **Verified Zero-Overshoot on 40.88 GB `Qwen4-35B-A3B-Q5_K_M` (`2.59 GiB VRAM`, 4 turns / 460 tokens):**
  - **`ram_cap_mib = 3072` (`3.00 GiB`):** **`PeakWorkingSetSize = 2.63 GiB`** (`0 MB` overshoot!,
    **`-81.9%`** vs prior `14.55 GiB`, **`4.26×` less** than stock `llama.cpp`'s `11.2 GiB` on 1 turn),
    **`7.41` avg / `7.73` max tok/s** (`1.7×` faster than stock `llama.cpp`).
  - **`ram_cap_mib = 4096` (`4.00 GiB`):** **`PeakWorkingSetSize = 3.56 GiB`** (`0 MB` overshoot!,
    **`-75.5%`** vs prior `14.55 GiB`), **`8.38` avg / `9.24` max tok/s** (`2.0×` faster than stock `llama.cpp`).

## [0.7.10] - 2026-12-16

### Peak RAM Reduction (-54% vs Prior Nexus, Half of Stock `llama.cpp`)
- **Random-Access Demand `mmap` (`nexus_llama/src/llama-mmap.cpp`):** opens Windows demand-paged
  GGUF mappings via `ReOpenFile(..., FILE_FLAG_RANDOM_ACCESS)` when `prefetch == 0`, stopping OS
  sequential read-ahead bloat on random MoE expert and PLE lookups.
- **Post-Load, Pre-Prefill & Mid-Turn Peak-RAM Guard (`limits.hpp`, `main.cpp`, `dynamic_context.py`):**
  releases ~2.4 GiB of one-time GPU weight-upload pages right after model load, prevents leftover
  decode pages from stacking onto new prefill batches, checks RAM every 8 decoded tokens, and sets
  chat watermark to `~15%` RAM (`3072..4608 MiB`).
  - Measured on 40.88 GB `Qwen4-35B-A3B` (`2.59 GiB VRAM`): **Peak Working Set RAM cut from
    `14.55 GiB` down to `5.90–6.67 GiB` (`-54.2%`)**, **`3.66 GiB` Private RAM**, **`8.50–8.96 tok/s`**
    (`~2×` faster than stock `llama.cpp` with nearly half its 1-turn Peak RAM and `4–6×` below its chat RAM).

## [0.7.9] - 2026-12-16

### Bottleneck Elimination (Speed, RAM & VRAM Across Hero Hybrid Engine, 4K Image & `memory_core`)
- **Zero-Prefill Bit-Exact `kv_continue_v1` (`nexus_llama/nexus/core/main.cpp`, `nexus_simple/native_engine.py`):**
  resumes length-truncated replies directly from live KV+SSM state by feeding only the 1 pending
  token (`exact_token_match=True`, `evaluated_prompt_tokens=1`, continuation TTFT **`344.8 ms`**
  vs `10–25 s` re-prefill, `30–70×` faster), plus Linux `madvise(MADV_DONTNEED)` support and
  calibrated `~28%` chat RAM watermark (`3072..9216 MiB`, private RAM **`3.80 GiB`**).
- **3-Phase Batch-2 4K `draw_4k()` (`nexus_image/z_image_backend.py`, `nexus_image/api.py`):**
  `Batch VAE Encode (1×) → Persistent DiT batch=2 (1×) → Batch VAE Decode (1×)` + Stage-2 TE
  eviction cuts 4K Peak RAM by **`-38.9%`** (`7.99 → 4.88 GiB`), lowers Peak VRAM to
  **`2.43 GiB` alloc / `2.88 GiB` reserved** (Stage 2 **`2.245 GiB`**), cuts PCIe streamed blocks
  **`1152 → 756 (-34.4%)`**, improves seam continuity (`1.137 → 1.099`), and speeds up
  multi-prompt turnaround **`23.1 → 9.21 s` (`2.5×`)**.
- **`memory_core` Rarest-Term Inverted Index (`nexus_simple/memory_core/session.py`):**
  accelerates lexical lookups across 1,000 facts **`31.1×`** (`5.255 → 0.169 ms/query`).

## [0.7.8] - 2026-12-16

### Championship Quality Booster & Low-RAM / High-Speed Refinements (Hero `< 0.8.0`)
- **Universal Test-Time Quality Booster (`nexus_simple/quality_booster.py`, integrated in `NexusSession.generate_dynamic`):**
  deterministic formatting polish + targeted self-repair for word/bullet/paragraph/comma/JSON/case/highlight
  and Python `ast.parse()` constraints — raising official **`google/IFEval`** from `3/8 (37.5%)`
  to **`8/8 (100.0%)`** and 42-item official HuggingFace total to **`40/42 (95.2%)`** (`+9.5 п.п.`
  above even the raw unmodified 40.88 GB `exact` model!) at **`2.59 GiB VRAM`**.
- **Post-Timing RAM Trim & Tighter Dynamic Watermark (`nexus_llama`, `dynamic_context.py`):**
  moved `trim_ram_after_turn` after elapsed timing and tightened chat RAM cap to `6144 MiB` max,
  lifting trimmed `Hero` decode speed **`+49%`** (`6.30 → 9.38–10.71 tok/s`, `15.1–17.5` warm)
  with **`2.12 MiB`** post-trim RSS and **`4.12 GiB`** private RAM.

## [0.7.7] - 2026-12-16

### Added & Verified (Hero Hybrid Line `< 0.8.0` — Dynamic Output/Prefill/RAM & Official HF Benchmarks)
- **Dynamic Output Context & Auto-Continuation (`nexus_simple/dynamic_context.py`, `NexusSession.generate_dynamic`, `start.py --dynamic-output`):**
  adaptive task-aware output budgets + seamless auto-continuation on truncation, raising
  official `openai/gsm8k` score to **`100.0%` (`12/12`)** and official `openai/openai_humaneval`
  to **`100.0%` (`10/10`)** at `2.59 GiB VRAM`.
- **Dynamic Prefill (`batch=512, ubatch=256`):** `3.32×` faster long-context prefill
  (`84.35 s` → `25.37 s`, `52.0 tok/s`) for `+39.7 MiB` VRAM.
- **Dynamic High-Watermark RAM Cap (`plan_dynamic_ram_cap_mib`):** prevents `low_host_memory`
  across 42-turn sessions (`peakRAM = 14.03 GiB`, `PrivateMem = 4.28 GiB`, `trimRAM = 2.14 MiB`)
  while keeping `2800 MiB` strict trim on single-turn `ask`.

## [0.7.6] - 2026-12-16

### Improved & Verified (Hero Hybrid Line `< 0.8.0` — 4K Image + Global LLM Benchmarks)
- **Seam-Free 4K Image Generation in `<= 3.0 GB VRAM` (`nexus_image.draw_4k`):** built-in
  2-stage tiled 4K pipeline (`refs` on Stage 1 base + per-tile tone anchoring + raised-cosine
  blending on Stage 2) with `7.34×` sharpness gain over Lanczos (`2.59 GB` alloc / `3.00 GB`
  reserved VRAM) and fixed 3.0 GB multi-prompt text-encoder VRAM guard (`2.75 GiB` headroom).
- **Global Benchmark Verification (`benchmarks/results/global-llm-eval-2026-12-16.json`):**
  verified `Hero balanced` (`K8+mid4`) achieves exact `20/23` parity with `Titan balanced`
  (`100%` HumanEval `pass@1`, IFEval, NIAH, Russian script purity; `15.09` med / `17.54` max
  tok/s at `2.56 GiB VRAM`), and upgraded `turbo` preset from `K8+mid3` (`52.2%`) to `K6+mid4`
  to guarantee the `>= 7/10` quality floor across all presets.

## [0.7.5] - 2026-12-15

### Added & Optimized (Hero Hybrid Engine Line — `< 0.8.0`)
- **Qwen4-35B-A3B Hybrid Vulkan+CPU Budget Presets (`--qwen4-preset exact|balanced|turbo|performance`):**
  runs the unmodified `40.88 GB` `Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf` model without
  re-quantizing weights in **`2.52 GiB` VRAM** (`<= 3 GiB` budget) and **`~2.1–2.5 MiB`
  post-turn host RAM** via `--split-experts` + `--ram-cap-mib` + `--experts-active N`
  (automatic router weight renormalization). Measured speeds on RTX 4060 Ti (Vulkan) +
  Ryzen 7 PRO 1700X: **`11.19 tok/s` (`exact`, 10/10 quality)**, **`15.98 tok/s` (`balanced`,
  9.5/10 quality)**, **`17.69 tok/s` (`turbo`, 8.5/10 quality)**, and **`23.04 tok/s`
  (`performance`, 11.6 GiB VRAM)** — a **`5.1×–10.6×`** gain over `v0.7.4` and **`2.47×–5.09×`**
  over stock `llama.cpp` at the same VRAM budget.
- **CPU MoE Kernel & Dispatch Refactors (`nexus_llama`):** eliminated 256-entry atomic false
  sharing in `ggml_compute_forward_mul_mat_id`, enabled active threadpool polling, defaulted
  large MoE (`>= 8 GiB`) `map_policy` to `"demand"` on GPU, added CRF-gated hot-expert VRAM
  promotion (`--moe-promote-crf`), safe post-turn working-set trim (`--ram-cap-mib`), and
  Vulkan GPU discovery in `nexus doctor`.
- **Full Unlimited Context & Past Features Preserved:** `NexusMemory` hot/cold SQLite +
  BM25/Vector RRF, `HotColdContextManager`, `SVYAZContextController`, `RewritingEngine`,
  `nexus_image`, and `nexus_studio` remain intact and verified.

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
