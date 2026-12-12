# nexus_simple

> [Native nexus-engine session, memory and measurement API](NATIVE_ENGINE.md)

> [Rewriting checks and CLI migration](REWRITE_CHECK.md). Earlier preset speeds are not validation of the current model.

**`nexus_simple`** is a lightweight, **local-LLM-first** O(1)-VRAM dynamic memory, hybrid retrieval, and giant-context processing library built for local inference engines (`llama.cpp` / `llama-server`, LM Studio, Ollama, vLLM, Qwen, Ternary Bonsai).

Nexus connects local models with persistent, searchable memory while keeping resource use practical.

- **Author:** `r3ze` (`r3ze.projects`)
- **Security & Advisories:** https://github.com/R3zeProjects/nexus/security/advisories/new
- **Version:** `0.7.0`
- **License:** Dual-licensed (`>= v0.3.1`: `PolyForm-Noncommercial-1.0.0` for personal/noncommercial open source OR paid Commercial License via `COMMERCIAL-LICENSE.md`; `<= v0.3.0`: MIT)

### What's new in 0.5.4 (500B–1T+ 3-Tier NVMe Streaming: VRAM + Pinned RAM + NVMe `.nxsb` Disk Overflow)

- **True 3-Tier NVMe Disk Overflow in `HybridResidentStreamer` & `MoEExpertCache` (`titan_120b.py`):** Layers and MoE experts exceeding `safe_ram_budget_gb` (`avail_ram - 4 GB`) are spilled once to 4KB-aligned `.nxsb` slabs (**0 bytes in RAM!**) and prefetched asynchronously via a background NVMe worker thread + CUDA double-buffer.
- **500B–1T+ Planner (`estimate_giant_model_plan`):** Models 3-tier VRAM + Pinned RAM + NVMe SSD streaming for 500B Dense, 671B DeepSeek-V3/R1 MoE, and 1T MoE while strictly enforcing `>= 4 GB RAM` and `>= 2 GB VRAM` free.

### What's new in 0.5.3 (Large-Model Safety Guardrails: Always >= 4 GB RAM & >= 2 GB VRAM Free)

- **Hardware Safety Floor (`get_safe_memory_budgets(reserve_vram_gb=2.0, reserve_ram_gb=4.0)`):** Native Win32 (`GlobalMemoryStatusEx`) / Linux (`/proc/meminfo`) + CUDA memory probing guarantees giant 35B–120B models never starve the OS or display driver.
- **Auto-Clamped `HybridResidentStreamer` & Reserve-Aware `auto_profile()`:** Clamps GPU-resident & pinned-RAM budgets to live safe headroom (`free_vram - 2.0 GB`, `avail_ram - 4.0 GB`) before streaming overflow layers.

### What's new in 0.5.2 (O(1)-VRAM Row-Chunked Compression & In-Place MSE/ALS Kernels)

- **10×–30× Lower Peak Compression VRAM (`_QUANT_CHUNK_ROWS = 2048`):** `_quantize_rows` and `PackedLinear.from_linear` chunk giant weight matrices (`MLP`, `lm_head`, `embed_tokens`) along rows without allocating a full FP32 copy or `clone()`, eliminating OOM spikes during quantization with bit-identical results.
- **In-Place MSE/ALS Search + `out_int32=True` + `uint8`/`int8` Best-Code Buffers:** Cuts temporary index memory by 8× and eliminates 3 full-size FP32 scratch tensors per alpha in `_mse_optimal_nf_quantize` and `_mse_optimal_int8_quantize`.
- **Single-Pass `weight_outlier_ratio` (`torch.linalg.vector_norm`):** Eliminates full `w.square()` temporary allocation during adaptive sensitivity checks.

### What's new in 0.5.1 (CUDA `F.embedding` LUT Speedup & KV Prefix Reuse)

- **30% Faster LUT Dequantization via `F.embedding`:** Replaced generic multi-dim `lut[idx]` (`aten::index`) with direct `F.embedding(idx, lut)` CUDA embedding kernels across all 5 LUT codecs (`ternary5`, `nf2`/`ternary`, `nf3`, `nf4` quad & byte).
- **Automatic `cache_prompt: True` in `LocalLLMClient`:** Enables multi-turn KV-cache prefix reuse on `llama-server` (5×–10× faster multi-turn prompt evaluation on `Qwen4-35B-A3B` and other local LLMs).

### What's new in 0.5.0 (Speed & VRAM Kernel Overhaul + Model-Aware Auto-Profiling)

- **Fused In-Place `addmm_` Salient-Channel Outlier Residual:** Eliminates extra `(B, T, out_features)` activation allocations and fuses FP16 outlier matmul+add into 1 cuBLAS `addmm_` kernel on every `:hq` layer.
- **Cached Double-Quant & FP8-Scaled Weight Scales + Early Scratch Release:** Eliminates per-call `scale.to().mul_()` allocations across `ultra`, `nano`, `eco`, `titan_120b`, and `titan_ternary5`, and frees intermediate BF16 dequant buffers before `torch._scaled_mm` executes to lower peak scratch VRAM.
- **Pre-Resolved Zero-Lookup `HybridResidentStreamer` Swaps + O(1) Cache Eviction:** Pre-binds module parameter/buffer pointers (5× less Python hook overhead) and clears transient `PackedLinear` GPU caches on post-hook release.
- **Free-VRAM-Aware `auto_profile()`:** Reads live `torch.cuda.mem_get_info()` free VRAM (respecting co-resident LLMs like `Qwen4-35B-A3B` or `Ternary-Bonsai-2-27B`) instead of static total VRAM.

### What was added in 0.4.0 (Titan 120B Engine & Universal Multi-Modal Accelerator)

- **Salient-Channel FP16 Outlier Protection (`outlier_cols` / `:hq` / `:oc16` / `:oc32`):** Extracts top-`K` heavy-outlier input columns into an exact FP16 sparse residual before NF2/Ternary/NF3/NF4 quantization — cutting low-bit MSE by **>65%** and restoring near-baseline cosine similarity (`>0.988` at 2-bit NF2, `>0.995` at 3-bit NF3) for `<0.8%` extra memory.
- **Universal Multi-Modal Neural Accelerator (`accelerate_neural_model`, `save_universal_slab`, `load_universal_slab`):** Compresses and streams ANY PyTorch neural model across LLM, Image DiT, Video DiT (`Wan2.1`/`LTX-Video`), Audio (`MusicGen`), Voice (`Bark`/`VITS`/`Whisper`), and 3D (`Shap-E`/`TripoSR`/`DPT`) while protecting norms, routers, embedders, and output heads.
- **2-bit NF2 & BitNet 1.58-bit Ternary L1 Quad-LUT (`titan_120b` / `titan_ternary`):** Packs 4 weights per byte (`2.125 bpw` with `double_quant`) with a 2 KB L1-cache-resident `(256, 4)` Quad-LUT — compressing a **120B dense model from `240 GB` → `~31.8 GB`** so it fits inside `16 GB VRAM + 32 GB RAM` with zero SSD thrashing.
- **3-Tier Hybrid Resident Streamer (`HybridResidentStreamer`):** Pins hot layers permanently in GPU VRAM while async double-buffering remaining layers from page-locked (`pin_memory()`) host RAM over a dedicated CUDA prefetch stream overlapped with GPU compute.
- **Sparse MoE LRU GPU Expert Cache (`MoEExpertCache`):** For 120B–141B Mixture-of-Experts models, keeps hot experts resident in GPU VRAM and streams only active top-k experts on cache miss (**10–20× less PCIe traffic**).
- **Lossless Multi-Token Speculative Decoding (`SpeculativeDecoder`):** Verifies `K` draft tokens in a single batched target forward pass with exact rejection sampling (**3–5× speedup** on bandwidth-bound 70B–120B dense models), plus `estimate_120b_plan()`.
- **Zero-autotune VRAM & speed fix (`cudnn_benchmark=False`) + independent `max_vram_gb`/`max_ram_gb` controls** carried forward from `0.3.0`.

- **Zero-autotune VRAM & speed fix (`cudnn_benchmark=False`):** Disables PyTorch cuDNN autotuning by default across all `ResourceProfile`s, eliminating 6–11 GB cuDNN scratch VRAM spikes and 4–5 s first-call stalls across `zero`, `fp8`, `max_speed`, `eco`, and `ultra`.
- **Independent VRAM & RAM budget controls:** `max_vram_gb` and `max_ram_gb` can be configured independently via `profile()`, `parse_spec()` (`vramXg`/`ramXg` DSL tokens, e.g. `"ultra:vram6g:ram4g"`), or `pack()`.
- **Compact Spec DSL & 32-bit bit-packed configs:** `parse_spec()` and `format_spec()` represent full compression/streaming profiles in ~15–25 bytes (e.g. `"nano"`, `"fp8:5s:fb0.3"`, `"3b:dq:stream:4g"`), and `pack_profile_bits()` encodes discrete profile flags into a single 4-byte `uint32`.
- **Fused FP8 Attention & SwiGLU + 1-check hot path:** `fuse_fp8_qkv()` (`FusedFP8QKVSlot`) and `fuse_fp8_swiglu()` (`FusedFP8SwiGLU`) fuse Q/K/V and SwiGLU projections into single Ada/Hopper FP8 E4M3 Tensor Core GEMMs (`torch._scaled_mm`). `PackedLinear.forward` uses a 1-check `_fast_path` dispatcher, single-multiply cached activation quantization, cached transposed FP8 weights, and compact `bf16/fp16` bias storage (−50% bias bytes).
- **Extensible codec registry & NF4/NF3 Quad-LUTs:** `register_codec(name, quant_fn, dequant_fn)` and `list_codecs()` plug in custom codecs without modifying the core runtime; 12-bit NF3 and 16-bit NF4 Quad-LUTs, ALS MSE scale refinement, `double_quant` scales, and `nano`/`stream_fp8` profiles enforce strict 4 GB VRAM and RAM ceilings.
- **Lazy packing API:** `pack()`, `profile()`, `auto_profile()`, `parse_spec()`, `format_spec()`, `pack_profile_bits()`, `register_codec()`, and `list_codecs()` are lazily exported from `nexus_simple` so PyTorch loads only when needed.
- The memory, retrieval, context, local inference, and distributed numeric-expert APIs remain available.

---

## Key Features

1. **Hybrid Memory Architecture (`FactStore` + `VectorMemoryIndex` + `EvidenceIndex`):**
   - **Deterministic FactStore (SQLite WAL + CAS Revisions):** Stores exact `(entity, relation, value)` records with revision tracking and zero hallucinations.
   - **Configurable Vector DB:** Supports `sqlite` (compact `float32` binary BLOBs — 3× smaller than JSON), `memory`, and `faiss`, accelerated with `numpy` cosine search and an LRU query embedding cache.
   - **Reciprocal Rank Fusion (RRF) + Chronology:** Combines dense semantic search with BM25 lexical matching and chronological ordering (`turn_N`) so updates/rewrites never get shadowed by stale facts.
2. **Pluggable Embedding Providers:**
   - `openai_http`: Any OpenAI-compatible `/v1/embeddings` server (LM Studio, Ollama, vLLM, OpenAI).
   - `sentence_transformers`: Local HuggingFace `SentenceTransformer` models.
   - `callable`: Custom user-provided embedding function.
   - `hash_offline`: Zero-dependency deterministic fallback embedder.
3. **Dynamic Token & Fact Adaptation:**
   - `ask_context_dynamic()` and `run_dynamic()` automatically scale `top_k`, `min_score`, and the memory token budget to fit the remaining context window of your LLM.
4. **Giant & Multi-Million-Character Query Support:**
   - Automatic sentence-aware chunking (`chunk_text`, `ingest_document`) and turn deduplication (`blake2b`).
   - **Hierarchical IDF Pre-Filter (`mode="prefilter"`):** Filters multi-million-character inputs (tested on **2.52M chars / ~630K tokens**) in milliseconds on CPU before calling the LLM.
   - **Recursive Tree Map-Reduce (`map_reduce_query`, `mode="map_reduce"`):** Multi-level global synthesis across arbitrarily large documents with optional parallel Map (`max_workers`).

---

## Installation

Clone the repository and import directly from the root, or install in editable mode:

```bash
git clone --branch nexus-simple --single-branch https://github.com/R3zeProjects/nexus.git nexus-simple
cd nexus-simple
pip install -e .
# Optional extras:
pip install -e ".[fast]"   # numpy acceleration
pip install -e ".[faiss]"  # faiss vector backend
pip install -e ".[st]"     # sentence-transformers embedder
```

---

## Quick Start (Local LLMs)

### 1. Direct Local LLM Usage (`lmstudio`, `llama_server`, `ollama`, `vllm`)

```python
from nexus_simple import NexusMemory

with NexusMemory(
    save_dir="./my_memory",
    namespace="session_1",
    local_backend="lmstudio",   # or "llama_server", "ollama", "vllm"
    llm_model="qwen3-8b",
    llm_ctx_tokens=2048,        # keeps local VRAM minimal with small context windows
    disable_thinking=True,      # prevents Qwen/Bonsai thinking-token bloat
    embed_provider="local_http", # or "hash_offline" for zero-dependency mode
    embed_model="text-embedding-nomic-embed-text-v1.5",
) as mem:
    mem.ingest_many([
        "Sensor Zorb transmits at 73 MHz.",
        "Sensor Zorb was retuned to 91 MHz.",
        "The access code of Unit-C9 is Z8Q2.",
    ])

    # Built-in local LLM query (retrieves dynamic context + calls local server)
    res = mem.ask("At what frequency does Sensor Zorb transmit?")
    print(res["answer"], res["prompt_tokens"], res["retrieve_ms"])

    # Stateful chat turn (retrieves context + answers + remembers turn)
    turn = mem.chat("Remember that Backup Reactor B is offline.")
```

### 2. Custom Embedder Function

```python
from nexus_simple import NexusMemory

with NexusMemory(
    vector_backend="sqlite",
    vector_db_path="vectors.db",
    embed_provider="callable",
    embed_callable=my_embed_fn,
    use_bpcn=False,
) as memory:
    memory.ingest("Reactor Alpha switched to active.")
    context = memory.ask_context_dynamic("What is the status of Reactor Alpha?")
```

### 3. Giant Queries & Recursive Tree Map-Reduce

```python
# Automatic routing: direct dynamic context, IDF pre-filter (>50K chars), or Tree Map-Reduce
result = mem.process_giant_query(
    giant_text,
    llm_call=my_llm_fn,
    max_prompt_chars=10000,
    mode="auto",  # 'auto' | 'prefilter' | 'map_reduce'
)
print(result["strategy"], result["answer"])
```

### 4. Memory Management

```python
mem.list_facts()              # List stored exact facts in FactStore
mem.forget_entity("Unit-C9")  # Remove an entity from FactStore, vector/BM25 indexes & dedup
mem.compact()                 # Reclaim RAM from tombstoned vector/evidence entries
mem.inspect_query("...")      # Inspect retrieval scores and mode
mem.stats()                   # Turns, dedup skipped, FactStore & vector counts
```

You can also use the built-in zero-dependency CLI (`nexus-simple` or `python -m nexus_simple.cli`):

```bash
nexus-simple --save-dir ./my_memory ingest --text "The access code of Unit-C9 is Z8Q2."
nexus-simple --save-dir ./my_memory ask-context "What is the access code of Unit-C9?"
nexus-simple --save-dir ./my_memory forget "Unit-C9"
nexus-simple --save-dir ./my_memory compact
```

---

## Historical 0.0.1-alpha result

These measurements describe the original alpha run and are kept as historical results, not as a general benchmark of every current configuration.

This alpha combines Nexus retrieval, the RNC-compressed BPCN core, and a local Qwen3-8B-Q4_K_M GGUF backend through `NexusEngine`.

- The 2-bit RNC BPCN core archive was **83,350 bytes**, a **28.94× smaller serialized artifact** than its dense FP32 tensor payload.
- With the RNC core enabled, Nexus retrieved the stored reactor record and Qwen returned: **“The exact code of the test reactor is AURORA-731, and its status is GREEN.”**
- This single end-to-end run used a 109-token prompt and generated 23 tokens. Retrieval took 3.83 ms and the model request took 1.77 s on an NVIDIA RTX 4060 Ti 16GB system.
- The 28.94× figure is only the RNC archive-to-tensor-payload ratio. The current loader restores dense FP32 tensors before BPCN execution, so this run does **not** demonstrate reduced runtime RAM or Qwen GPU memory.
- The project was developed by one person over two weeks. This is an alpha result from one factual retrieval scenario, not a broad quality benchmark.

See [ALPHA_RESULTS.md](ALPHA_RESULTS.md) for the recorded run and reproducibility details.

## Verified Benchmark Results (NVIDIA RTX 4060 Ti 16GB, Qwen3-8B-Q4_K_M)

- **25-Question Long-Session A/B Test:** `25/25 (100%)` accuracy with **24.8× fewer prompt tokens** (`4,694` vs `116,473` tokens) and **3.31× faster** cold prefill (`534 ms` vs `1,770 ms`).
- **25,993-Token Overflow Test (`-c 8192`):** Default `Qwen3-8B` failed with `HTTP 400 exceed_context_size_error`; `nexus_simple` achieved `8/8 (100%)` accuracy using `215.9` tokens/query (`14.1 ms` retrieval).
- **2.52M-Character (~630K Token) Query:** Processed in `7.88 s` using `3,177` LLM tokens (`198.6×` compression) with `3/3 (100%)` target extraction.
- **3 Dynamic Budget Runs (`N=7, 14, 21` at `2K/4K/8K` ctx):** `42/42 (100%)` accuracy.

---

## Project layout

- `nexus_simple/memory_core/` — Fact storage, sessions, and the Nexus memory controller.
- `nexus_simple/retrieval/` — Embeddings, vector storage, evidence search, and fusion.
- `nexus_simple/context/` — Budgeting, chunking, working memory, and tiered storage.
- `nexus_simple/runtimes/` — Local generation, packed layers, native adapters, and operations tools.
- `nexus_simple/distributed/` — Optional numeric expert runtime.
- `tests/`, `benchmarks/`, and `docs/` — Tests, measurements, and architecture documentation.

## RNC and WeightOpt integration

Install the provided RNC distribution separately with Python 3.11 or newer:

```bash
pip install -e /path/to/rnc-project
```

```python
from nexus_simple import compress_weights, restore_weights, inspect_weights, WeightOptClient, NexusMemory

metrics = compress_weights("matrices.npz", "model.rnc", bpw=5.12, mode="auto")
print(metrics, inspect_weights("model.rnc"))
restore_weights("model.rnc", "restored.npz")

client = WeightOptClient("model.woa", mode="packed", max_new_bytes=64)
with NexusMemory(save_dir="./memory", embed_provider="hash_offline") as mem:
    mem.ingest("Unit A is active.")
    print(mem.ask_weightopt("Unit A?", client))
```

RNC takes finite nonempty 2D matrices in NPZ and compresses them lossily. Options `families`, `covariance`, `seed`, `rows`, and `refine` are forwarded to the RNC planner. Output files must not exist. The original RNC and WeightOpt APIs remain available through their installed modules. WeightOpt supports its own byte-model archives and runs on CPU. Its model accepts at most 64 input bytes, so `ask_weightopt` limits the retrieved context and reports `context_truncated`. Questions must fit in 62 UTF-8 bytes. Generation uses greedy byte selection with a sliding 64-byte window. Model quality depends on the archive.

### Compressed BPCN core

With the RNC distribution installed, compress the effective loaded core (including its operator checkpoint) and use it in NexusMemory:

```python
from nexus_simple.bpcn.compressed import compress_core
from nexus_simple import NexusMemory

compress_core("core-rnc.zip", seed=11, bits=8)
with NexusMemory(save_dir="./memory", embed_provider="hash_offline",
                 bpcn_compressed_path="core-rnc.zip") as mem:
    mem.ingest("Unit A is active.")
    print(mem.ask_context_dynamic("Unit A?"))
```

The archive contains lossy RNC-quantized FP32 matrices and all remaining state tensors, so loading it does not require the original core checkpoints. It is expanded to ordinary PyTorch tensors in RAM. RNC must be installed for encoding and loading. WeightOpt supports a different model architecture and cannot encode this BPCN core.

## Unified Nexus engine

`NexusEngine` is the single entry point for Nexus memory and local generation. It can select the regular OpenAI-compatible local server or the included WeightOpt runtime, while the existing memory controller can use BPCN and an RNC-compressed BPCN core. The RNC v0.5 and WeightOpt 1.4 CPU modules are included under `nexus_simple/vendor`, so installing this repository does not require the separate research folders. Install the optional CPU dependencies with `pip install -e ".[research]"`.

```python
from nexus_simple import NexusEngine

with NexusEngine(
    save_dir="./memory",
    embed_provider="hash_offline",
    bpcn_compressed_path="./core-rnc.zip",
    weightopt_archive="./model.woa",
) as nexus:
    nexus.memory.ingest("Unit A is active.")
    print(nexus.ask("Unit A status?", model="weightopt"))
    # Use model="local" for the configured local HTTP model.
```

`NexusEngine.compress_core("core-rnc.zip")` builds the optional compressed BPCN checkpoint from the original included checkpoint. RNC is lossy and the core expands to normal PyTorch tensors while running. WeightOpt remains a separate supported model runtime because its fixed byte-Transformer architecture cannot encode BPCN weights. GitHub Actions runs the AI/API and library checks on Python 3.10–3.12, builds and tests the native runtime on Linux and Windows, and verifies the installable wheel. Any failed check fails the workflow.

## ACSOE 0.2.0 native GGUF runtime

Nexus includes the ACSOE C++23 CPU reference runtime under `native/acsoe`. It can process a supported dense Llama GGUF model with disk-backed K/V history and checkpoints. Build it with `ACSOEClient.build()`, then configure `NexusEngine(acsoe_model_path=..., acsoe_work_dir=...)` and call `ask(..., model="acsoe")`. Nexus retrieved context is prepended to the question; session statistics and checkpoint paths are returned with the answer. Calls resume from the preceding checkpoint in that client instance.

ACSOE is experimental and supports a restricted set of GGUF metadata and tensor formats. It does not provide GPU inference. Attention reads the full cached history, so compute grows with context length. Provide token IDs from the model's tokenizer for tokenization profiles outside its limited built-in SentencePiece mode. This runtime is separate from the local HTTP and WeightOpt adapters. CI builds the C++ backend and runs its native tests alongside Nexus integration tests.

## Resource verification and CI

See [resource engineering and verification](docs/PERFORMANCE.md) for the opt-in performance policies, reproducible A/B commands, resource metrics, and limitations. Active tests are under `tests/`; repeatable resource benchmarks are under `benchmarks/`. The public package import paths and historical research directories remain unchanged.

## Lexical resources

The controlled grammar, normalization rules, lexical safety filters and multilingual vocabulary are stored as declarative UTF-8 data in `nexus_simple/lexical_rules.json`. Runtime source code uses the same language-independent processing path. The default grammar and lookup behavior are unchanged.

## Modular configuration and distributed experts

The stable public API now assembles replaceable, per-instance backends. `NexusConfig` groups storage, retrieval, context, local LLM, BPCN, WeightOpt, ACSOE and distributed settings. `ComponentFactories` accepts independent implementations of the fact store, evidence index, embedding provider, vector index, context policy, chunker, rank fusion, long-query processor, text client and expert runtime. Existing keyword-based APIs remain supported.

The optional `nexus-other` v0.8 numeric expert subsystem is available through `pip install -e '.[distributed]'` and `python -m nexus_simple.distributed`. It supports local or explicit remote numeric prediction with TCP/TLS, version-checked replicas, bounded batching and byte pacing; it is **not** a distributed text LLM. It stays disabled unless configured and loads expert models only on demand.

See [modular architecture and backend contracts](docs/MODULAR_ARCHITECTURE.md), [distributed configuration](docs/DISTRIBUTED_RUNTIME.md), and [example settings](examples/nexus-config.json).

## Packed inference and resource profiles

The packed-layer runtime reduces stored linear and embedding weights with NF4, NF3, or INT8 quantization. Install a compatible PyTorch build before using this optional runtime. Choose a preset or override its fields:

```python
from nexus_simple import auto_profile, pack, profile

settings = profile("ultra")
packed_model = pack(model, profile_name="ultra")
hardware_settings = auto_profile()
print(settings.quant_scheme, settings.quant_bits, hardware_settings.name)
```

`auto_profile()` selects a preset from detected CUDA VRAM and system bus topology. The `nano` and `stream_fp8` profiles set explicit 4 GB VRAM/RAM ceilings. Profiles are configuration presets; actual speed and memory use depend on model, hardware, and backend. See `nexus_simple/runtimes/packed_layers.py` for available fields.

## Visual Extension (`nexus-image`)

The visual generation and continuity project is **`nexus-image`**, published on the repository's separate `nexus-image` branch. It provides the Z-Image-Turbo bridge, a staged procedural rendering pipeline, loadable region micro-experts, and continuity tools such as region editing, canvas extension, and series anchors. Clone the branch separately; its README documents installation and both APIs.
