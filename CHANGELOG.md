# Changelog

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
