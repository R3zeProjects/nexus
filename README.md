# Nexus AI · engine (`0.8.58`)

> **Engine candidate, not a release.** `nexus --version` reports the Python
> package version. Use a separate environment from Titan: both distributions
> are named `nexus_simple`. The standalone Linux worker is installed separately;
> verify its SHA-256, not just its independent `S24-dev` build string.
>
> S25 adds explicit [Qwen2CPU](titan_native/docs/S25-python.ru.md) and
> [literal text generation](titan_native/docs/S25-contract.ru.md) on the S24
> CPU profile. No automatic chat template, model download or fallback.
> Qwen4Exp supports [PLE row indexing](titan_native/docs/Qwen4Exp-ple-index.ru.md)
> and [selected Q5_1 reads](titan_native/docs/Qwen4Exp-ple-read.ru.md), plus
> [raw Q5_K projections](titan_native/docs/Qwen4Exp-ple-project.ru.md)
> with an explicit choice of arithmetic. The new
> [gate and grouped RMSNorm](titan_native/docs/Qwen4Exp-ple-gate.ru.md)
> require the hidden state of one position. The
> [causal PLE convolution](titan_native/docs/Qwen4Exp-ple-conv.ru.md)
> consumes the resulting normalized state with explicit nine-position history
> and returns an updated history. The
> [public PLE step](titan_native/docs/Qwen4Exp-ple-step.ru.md) now connects these
> operations with the residual addition. It requires the caller's hidden state
> for each position and returns a new explicit convolution history. This is
> not Qwen4Exp inference.
> [HC-init](titan_native/docs/Qwen4Exp-hc-init.ru.md) starts four F32
> residual streams before layer 0 from one explicit token ID. It reads
> one verified Q5_K row. It does not compute layer 0 or the hidden
> input for PLE at layer 1.
> No speed or model quality claim.
>
> **Earlier checkpoints (limitations below refer to those versions):**
>
> S24 adds **QWEN2_RAW_IDS_CPU**
> to the standalone Linux x86-64 worker. Specify
> `--qwen2-decode-ids FILE --ids CSV --steps N` for raw greedy predictions on the supported dense Qwen2
> profile. `--logits` includes the full final vocabulary score vector.
> No templates, text generation service, automatic EOS stops, GPU or Qwen4.
> No fallback or persistent state; use S23 and its supported commands to roll back.
> [S24 contract](titan_native/docs/S24-contract.ru.md) · [Examples](titan_native/README.md).
>
> S23 adds **QWEN2_BPE_LAYOUT_ONLY**
> to the independent Linux x86-64 worker. Use `--qwen2-layout FILE --positions P`
> to validate a supported Qwen2 dense schema and estimate fp32 working bytes.
> Add `--scan` to read each physical weight row and report diagnostic CRC32.
> The scan neither decodes activations nor generates text. No Qwen fallback.
> Use S22 and its supported commands to roll back. No persistent state.
> [S23 contract](titan_native/docs/S23-contract.ru.md) · [Examples](titan_native/README.md).
>
> S22 adds **QWEN2_BPE_ONLY**
> to the independent Linux x86-64 worker. Use `--qwen2-encode FILE` or
> `--qwen2-render FILE` with stdin, not the generation commands.
> Explicit GGUF qwen2/gpt2/pre=qwen2 profile. No implicit NFC, BOS/EOS
> insertion, weight reads or fallback. This is not Qwen inference.
> The existing CPU generator still needs the dense llama/SPM profile.
> Rollback: use S21 and its supported commands. No shared state.
> [S22 contract](titan_native/docs/S22-contract.ru.md) · [Examples](titan_native/README.md).
>
> S21 adds Q2_K matrix weights
> to the independent Linux x86-64 CPU decoder. **INSTALLED_CPU_Q4_0_Q4_1_Q5_0_Q5_1_Q8_0_Q4_K_Q6_K_Q5_K_Q3_K_Q2_K_MATRICES**:
> dense llama/SPM, K-block rows divisible by 256, float activations/KV.
> Tested on six 768-wide FFN down projections of TinyStories 15M: Q2_K
> and alternating Q2_K/Q6_K layers. The other 51 tensors stayed F32.
> Matched the independent expansion on both files, but the Q2_K-only down-projection
> variant differs from v0.7.4 on one of four short continuations.
> This does not certify general presets, model quality, GPU, or a speedup.
> No hidden fallback. For rollback use S20 with supported weights.
> [S21 contract](titan_native/docs/S21-contract.ru.md) · [Client checks](docs/TITAN-STANDALONE-CLIENT.ru.md).
>
> S20 adds Q3_K matrix weights
> to the independent Linux x86-64 CPU decoder. **INSTALLED_CPU_Q4_0_Q4_1_Q5_0_Q5_1_Q8_0_Q4_K_Q6_K_Q5_K_Q3_K_MATRICES**:
> dense llama/SPM, K-block rows divisible by 256, float activations/KV.
> Tested on six 768-wide FFN down projections of TinyStories 15M: Q3_K
> and alternating Q3_K/Q6_K layers. The other 51 tensors stayed F32.
> This does not certify general presets, model quality, GPU, or a speedup.
> No hidden fallback. For rollback use S19 with supported weights.
> [S20 contract](titan_native/docs/S20-contract.ru.md) · [Client checks](docs/TITAN-STANDALONE-CLIENT.ru.md).
>
> S19 adds Q5_K matrix weights
> to the independent Linux x86-64 CPU decoder. **INSTALLED_CPU_Q4_0_Q4_1_Q5_0_Q5_1_Q8_0_Q4_K_Q6_K_Q5_K_MATRICES**:
> dense llama/SPM, K-block rows divisible by 256, float activations/KV.
> Tested on six 768-wide FFN down projections of TinyStories 15M: Q5_K
> and alternating Q5_K/Q6_K layers. The other 51 tensors stayed F32.
> This does not certify general presets, model quality, GPU, or a speedup.
> No hidden fallback. For rollback use S18 with supported weights.
> [S19 contract](titan_native/docs/S19-contract.ru.md) · [Client checks](docs/TITAN-STANDALONE-CLIENT.ru.md).
>
> S18 adds Q6_K matrix weights
> to the independent Linux x86-64 CPU decoder. **INSTALLED_CPU_Q4_0_Q4_1_Q5_0_Q5_1_Q8_0_Q4_K_Q6_K_MATRICES**:
> dense llama/SPM, K-block rows divisible by 256, float activations/KV.
> Tested on six 768-wide FFN down projections of TinyStories 15M: Q6_K
> and alternating Q4_K/Q6_K layers. The other 51 tensors stayed F32.
> This does not certify general presets, model quality, GPU, or a speedup.
> No hidden fallback. For rollback use S17 with supported weights.
> [S18 contract](titan_native/docs/S18-contract.ru.md) · [Client checks](docs/TITAN-STANDALONE-CLIENT.ru.md).
>
> S17 adds Q4_K matrix weights
> to the standalone Linux x86-64 CPU decoder. **INSTALLED_CPU_Q4_0_Q4_1_Q5_0_Q5_1_Q8_0_Q4_K_MATRICES**:
> dense llama/SPM, rows divisible by 256 for Q4_K. Absent KV head count
> means full MHA, with strict tensor shape checks. Inference tested on
> six natural 768-wide projections of TinyStories 15M. This is not
> general Q4_K_M support: other K-quants, e.g. Q6_K, are not admitted.
> No implicit fallback or GPU. For rollback start S16 with supported
> weights and an explicit KV head count. See [S17](titan_native/docs/S17-contract.ru.md).
>
> S16 adds Q5_1 matrix weights to the
> standalone Linux x86-64 CPU decoder. **INSTALLED_CPU_Q4_0_Q4_1_Q5_0_Q5_1_Q8_0_MATRICES**:
> dense llama/SPM, an explicitly installed worker, float activations and KV.
> Q5_1 rows must be multiples of 32. Norms remain dense. Each block has
> both a step and an offset. This is not Q5_K. No GPU or implicit fallback.
> Quantized results can differ from the source F32 and other CPU paths.
> To roll back, start S15 with supported weights. See
> [S16](titan_native/docs/S16-contract.ru.md).
>
> S15 adds Q5_0 matrix weights to the
> standalone Linux x86-64 CPU decoder. **INSTALLED_CPU_Q4_0_Q4_1_Q5_0_Q8_0_MATRICES**:
> same dense llama/SPM profile, explicit worker, float activations and KV.
> Q5_0 row widths must be multiples of 32. Norms remain dense.
> This is not Q5_1 or Q5_K. No GPU or implicit fallback. Outputs can
> differ from another quantized execution path, even on identical weights.
> To roll back, start S14 with its supported weights. The worker installs
> separately. See [S15](titan_native/docs/S15-contract.ru.md).
>
> S14 adds Q4_1 matrix weights to the
> standalone Linux x86-64 CPU decoder. **INSTALLED_CPU_Q4_0_Q4_1_Q8_0_MATRICES**:
> same dense llama/SPM profile, explicit worker, float activations and KV.
> Q4_1 matrix rows must be multiples of 32. Norms remain dense. The step
> and offset are per block. No Q5, K-quants, GPU or automatic fallback.
> Quantized outputs can differ from F32. To roll back, start the S13
> worker with its supported weights. The worker installs separately.
> See [S14](titan_native/docs/S14-contract.ru.md).
>
> S13 adds Q4_0 matrix weights to the
> standalone Linux x86-64 CPU decoder. **INSTALLED_CPU_Q4_0_Q8_0_MATRICES**:
> keep the same supported dense llama/SPM profile, explicit worker, float
> activations and KV. Q4_0 rows must be multiples of 32. Norms stay dense.
> Quantized outputs may differ from original F32. No Q4_1, Q4_K, GPU or
> fallback. Rollback: use S12 with its supported weights in a new session.
> The worker installs separately. See [S13](titan_native/docs/S13-contract.ru.md).
>
> S12 adds Q8_0 matrix weights to the
> standalone Linux x86-64 CPU decoder. **INSTALLED_CPU_Q8_0_MATRICES**:
> use the new `nexus-titan` binary and the same `--complete PATH --steps N`
> or `TitanSession` interfaces. Only the supported dense llama/SPM profile;
> Q8_0 rows must be multiples of 32 elements, norms stay F32/F16/BF16.
> Float activations, no GPU, other quants, new architectures or fallback.
> Return to S11 with its own binary and dense weights. The wheel does not
> bundle the worker. See [S12](titan_native/docs/S12-contract.ru.md).
>
> S11 adds explicit single-turn chat
> to the standalone Linux CPU process. **INSTALLED_CPU_NAMED_CHAT**: run
> `nexus-titan --serve-v7 PATH` or open `TitanSession(..., chat_enabled=True)`
> from `nexus_simple.standalone` and call `generate("X", chat=True, system="Guide")`.
> Use only a supported dense model and vocabulary, with a literal built-in
> name in `tokenizer.chat_template`. No template execution, implicit role history,
> new model architecture, or fallback. Readiness describes the input format,
> not the model's response quality. Reopen without the option to return to v2–v6.
>
> S10 adds explicit, bounded, private
> answer reuse in the standalone Linux CPU process, separate from K/V.
> **INSTALLED_CPU_ANSWERS_PLAIN_TEXT**: use `nexus-titan --serve-v6 PATH --answer-bytes 8388608`
> or `TitanSession(..., prefix_reuse=True, answers=AnswerOptions(bytes=8 << 20))`
> from `nexus_simple.standalone`. Optional creation TTL: `--answer-ttl-ms`.
> One trusted session, one immutable model. Only a full token and output-limit
> match in the same namespace can replay. A namespace change clears all state;
> the name is not authentication. An exact hit returns saved text and IDs,
> with zero generator calls and no streamed token frames. No disk answer store.
> Close and reopen without answer settings to revert. Versions 1–5 have no answer cache.
>
> S9 adds compact private K/V checkpoints
> and a read-only integrity check on successful audit. See the
> [native guide](titan_native/README.md) and [Python client](docs/TITAN-STANDALONE-CLIENT.ru.md).
> **INSTALLED_CPU_DELTA_PLAIN_TEXT**: choose `nexus-titan --serve-v5 PATH`
> or pass both `prefix_reuse=True` and `checkpoints=CheckpointOptions(stride=2, codec="delta")`
> to `TitanSession` after importing both classes from `nexus_simple.standalone`.
> `session.audit_snapshots()` verifies retained prefixes, not answers or model quality.
> Success preserves the history, epoch and request count. The new format stores
> common rows once. Saving a different branch may evict useful earlier cuts.
> It can cost more computation and is not a general speedup.
>
> **INSTALLED_CPU_CHECKPOINT_PLAIN_TEXT** remains the explicit raw v4 choice:
> `--serve-v4 PATH` or `CheckpointOptions(stride=2)`. In v4 and v5 send the full
> prompt. `PrefixPolicy(restore_only=True)` selects a stored strict prefix instead
> of live rows, or starts cold on a miss. No saved answers, implicit chat or disk state.
> The snapshot cap (default 8 MiB) is additional to the session budget. Neither is a
> limit on process RSS. Cancellation, reset and request errors clear the journal.
> To revert, close the session and explicitly reopen with the earlier protocol.
>
> **INSTALLED_CPU_PREFIX_PLAIN_TEXT** remains available via `--serve-v3 PATH`
> or `prefix_reuse=True` alone. Only a narrow dense GGUF profile is verified.
> Use one process per trusted session.
>
> The unchanged default standalone protocol is available via the S6
> [Python client](docs/TITAN-STANDALONE-CLIENT.ru.md) for the
> [separately installed standalone worker](titan_native/README.md).
> **INSTALLED_PYTHON_STANDALONE_CLIENT**: Linux x86-64 CPU, Python 3.12,
> protocol `titan-session/2` on the pinned TinyStories 260K example.
> Install the wheel and the native binary separately. Neither the executable
> nor the model is bundled in the wheel. Use trusted absolute paths; pass an
> independent expected digest as `sha256=` to require a particular executable.
>
> ```python
> from nexus_simple.standalone import TitanSession
>
> with TitanSession(worker="/opt/titan/bin/nexus-titan",
>                   model="/models/stories260K.gguf") as client:
>     result = client.generate("Once", max_tokens=8)
>     print(result.output, result.token_ids)
> ```
>
> For streaming, pass `on_bytes=` to `generate`. Wait for success before
> committing the concatenated bytes. Use `client.cancel()` for cooperative
> cancellation. No automatic retry, download, engine search or fallback.
> The existing `NexusSession` and CLI defaults are unchanged.
>
> The following native commands run independently of the Python client.
> S5b streams text from the separately installed tool.
> Scope: **INSTALLED_CPU_STREAM_PLAIN_TEXT** on Linux x86-64. Run
> `nexus-titan --serve-v2 PATH` with the pinned TinyStories 260K example,
> wait for `ready`, then send one JSON object per line, e.g.
> `{"id":1,"prompt":"Once","max_tokens":8,"stream":true,"timeout_ms":120000}`.
> Concatenate the provisional `delta.bytes` arrays. Only `result` commits
> an answer. For cooperative cancellation add `--cancel-file PATH` at startup,
> create that marker, then remove it after the terminal event. The next
> request can reuse the open model, not previous chat history or KV.
> Only a narrow dense `llama` GGUF profile with compatible byte vocabulary
> is supported. Restart with `--serve-v1 PATH` for the non-streaming session.
> `--complete PATH --steps 8` still reads one UTF-8 prompt through EOF.
> `--decode-ids PATH --ids 1 --steps 8` still works without automatic BOS/EOS.
> `--inspect-gguf`, `--catalog-v1` and `--scan-weights` remain diagnostics;
> `--control-v1` and `--capabilities` describe control mode only.
> This binary uses no llama.cpp, ggml, Python or fallback engine. Install into
> a fresh prefix, not via the Python wheel or `start.py`. Stop it to revert.
> Default text worker selection, existing APIs and saved data are unchanged.
>
> F08 adds an opt-in hybrid CPU worker (`nexus-engine-titan`)
> alongside the existing `nexus-engine`. The original remains the default.
> Build both from this checkout on Linux x86-64 with GCC 13+ (C++23),
> CMake 3.20+ and OpenMP:
> `python3 start.py build --build-dir build-titan --isa sse42 --titan-cpu`.
> F09 supports explicit `sse42`, `avx`, `avx2` and `avx512` CPU profiles for
> this opt-in build. The build front end checks the requirements of every
> visible CPU before running tests. `--skip-tests` means build-only, not
> verified execution. Recheck CPU support before moving either binary.
> Automatic selection of existing release assets is unchanged.
>
> To select Titan, pass `--worker build-titan/bin/nexus-engine-titan` to
> `start.py doctor`, `ask` or `verify`, or `--engine build-titan/bin/nexus-engine-titan`
> to `nexus native`. To switch back, close the session and open a new one with
> `build-titan/bin/nexus-engine`. A missing explicit worker is an error, not
> a silent fallback. The Python `NexusSession` adapter supports both paths.
>
> The [build and smoke guide](nexus_llama/nexus/core/titan/README.md)
> covers selection, error recovery and rollback using tiny synthetic GGUF models.
> The [Windows x64 CPU results](docs/benchmarks/windows-x64.md) cover the
> existing hybrid worker, not S0. They do not establish GPU execution or
> standalone inference. The binary downloads below do not contain either
> new executable.
>
> F09 adds an [optional static C API provider](nexus_llama/nexus/titan/README.md)
> for Linux x86-64 CPU clients. Configure `nexus_llama/nexus` with
> `-DNEXUS_TITAN_C=ON`, then link `libnexus-titan.a` instead of `libnexus.a`.
> Relink with the original archive or use the previous executable to switch back.
> The default is unchanged. The alternate archive now provides its own
> standalone C key/value cache (FP32, scaled E4M3FN, BF16 and INT8). It
> does not replace llama's internal KV state, Windows or GPU allocations.
> Neither archive is bundled inside the Python wheel.
>
> F04 S04 adds `nexus_f04.archive.ColdArchive`, an opt-in SQLite archive for
> versioned documents and batch order. Retrying an identical batch returns its original
> receipt. Use `read_legacy` only on a closed, unchanging copy of a legacy database.
> This standalone API does not change `ingest_document` or migrate existing storage.
>
> F04 S03 adds `nexus_f04.batch` to map out-of-order
> replies back to their original parts, including caller-marked skips. Empty inputs keep their
> positions. Set `Profile(source=True)` for exact source offsets. This standalone API does
> not submit tasks, write to storage, or change `ingest_document`.
>
> F04 S02 adds `nexus_f04.documents`, an opt-in,
> in-memory API for versioned references and exact quotes. Identical text can retain separate
> owners and positions. Replay requires the complete ordered originals and a separately held
> seal. This does not change `ingest_document`, migrate a database, or grant access.
>
> F05 S02 adds `nexus_f05.lexical.LexicalAnalyzer`
> for sentence offsets, terms and frequencies. Choose `backend="fallback"` for no extra
> dependencies or `backend="snowball"` with NLTK. Check the profile before reusing prepared
> text. This opt-in API does not replace BM25 or change the default search path.
>
> F05 S01 adds optional reciprocal rank fusion (RRF).
> To combine vector and lexical results, pass `ComponentFactories(fusion=nexus_f05.Fusion())`
> as `components` to `NexusMemory` or `NexusEngine`. The default fusion policy is unchanged.
> The opt-in adapter expects canonical `turn_N` IDs unless you select `binding="compat"`.
>
> F04 S01 connects the bounded text splitter to `nexus_simple.chunk_text` and the default memory chunker. For exact source
> offsets and whitespace, use `nexus_f04.split_source`. Oversized calls raise
> `nexus_f04.QuotaError` rather than returning truncated text.
> The suite overview and binary download instructions below refer to the v0.7.4 baseline.
> For existing native binaries, specify `nexus download-engine --version v0.7.4` explicitly.

**Run 35B MoE LLMs in `<5 GB RAM`, 6B Diffusion in `<5 GB VRAM`, and an entire local multimodal studio on Linux & Windows consumer hardware — zero cloud keys, zero Docker, automatic CPU ISA selection (`AVX-512` / `AVX2` / `AVX` / `SSE4.2`).**

[![Version](https://img.shields.io/badge/engine-0.8.58-blue.svg)](pyproject.toml)
[![OS](https://img.shields.io/badge/platform-Linux%20%7C%20Windows-2ea44f.svg)](docs/USAGE-GUIDE.md)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/license-PolyForm--NC%20%7C%20Commercial-orange.svg)](COMMERCIAL-LICENSE.md)

Nexus unifies four components into a single `main` repository and a single `nexus` CLI:

| Module | What it does |
|---|---|
| **`nexus_simple`** | O(1)-VRAM persistent infinite memory (`NexusMemory` hot/cold SQLite + BM25/Vector RRF), `RewritingEngine`, Triton NF3/NF4→FP8 packed layers, and Python bridge to `nexus-engine`. |
| **`nexus_llama`** | Native C++ `nexus-engine` (Flow 2 protocol, Anchor scan-resistant MRU expert-window, Recovery split-SwiGLU, native `qwen4` pre-tokenizer). |
| **`nexus_image`** | `<5 GB VRAM` diffusion backend (`Z-Image-Turbo 6.15B`) with MappedSlab fast boot, universal QKV/SwiGLU fusing, and $C^1$ continuity masked editing. |
| **`nexus_studio`** | Local multimodal IDE & creative studio: Chat, autonomous Code + pytest self-repair, Image, $C^2$ Video, Music/SFX/Voice, and Image-to-3D (`.glb` via MiDaS). |

> **Full Usage Guides:** [docs/USAGE-GUIDE.md](docs/USAGE-GUIDE.md) (English — Linux & Windows) · [docs/USAGE-GUIDE-RU.md](docs/USAGE-GUIDE-RU.md) (Подробное руководство на русском)
> **Native Engine Docs (RU):** [START-RU.md](START-RU.md) · [NEXUS-ANCHOR-RU.md](NEXUS-ANCHOR-RU.md) · [NEXUS-RECOVERY-RU.md](NEXUS-RECOVERY-RU.md) · [CHANGELOG-RU.md](CHANGELOG-RU.md)

---

## Visual Showcase — All 8 Modes on One Local Prompt ("Cyber-Lighthouse")

Generated 100% locally on an **RTX 4060 Ti 16 GB + Ryzen 7 PRO 1700X (32 GiB RAM)** in a single end-to-end chain (`NexusMemory` → `Qwen4-35B-A3B` → `Z-Image-Turbo 6.15B eco` → $C^1$ Edit → $C^2$ Video → Audio/Voice → MiDaS 3D `.glb` → `Qwen3.5-9B` Python project):

| 1. Photo (`Z-Image-Turbo 6.15B`, `4.99 GB VRAM`, `30.5 s`) | 2. $C^1$ Masked Edit (`preserved=73.6%`, `18.6 s`) | 3. $C^2$ Video (`36 frames @ 12 fps`, `1.88 s`) |
|---|---|---|
| ![Cyber-Lighthouse Photo](docs/assets/showcase_photo.png) | ![Cyber-Lighthouse Masked Edit](docs/assets/showcase_edited.png) | ![Cyber-Lighthouse Video](docs/assets/showcase_video.webp) |

---

## Measured Benchmarks (RTX 4060 Ti 16 GB / Ryzen 7 PRO 1700X / Windows)

### Core Engine Speedups in `v0.7.1`

| Workload | Baseline / Previous | Nexus `v0.7.1` | Measured Gain |
|---|---|---|---|
| **Dense `Qwen3-8B` (1536 MiB window)** | LRU cyclic thrash (`0/4048` hits, `0%`) | Scan-resistant MRU (`968/4048` hits, `23.9%`) | **`+34.5%` decode tok/s**, bit-identical output |
| **38 GB `Qwen4-35B-A3B` MoE (CPU/Anchor)** | OOM / `low_host_memory` at `batch=64` | `compact` (`batch=16`, `3072 MiB` window) | **~4.88 GiB peak RAM**, stable full generation |
| **Triton NF4/NF3 PackedLinear vs BF16** | Unfused scalar dequant (`1.06–1.09×`) | Coalesced Triton NF4/NF3 → FP8 direct | **`1.48–1.52×` layer speed**, `max_diff = 0.0000` |
| **`Z-Image-Turbo 6.15B` (`eco`, `768×768`)** | Unfused NF4 + slow reload | Universal `qkv=34/34` + `swiglu=34/34` + Triton NF4→FP8 | **`2.0–2.6×` faster**, **`4.99 GB` VRAM peak** |

### Full 8-Mode End-to-End Verification (`8 / 8 PASS`)

| # | Mode | Model / Engine | Time | Verified Output |
|---|---|---|---|---|
| 1 | Infinite Memory | `NexusMemory` (hot/cold index) | `1.40 s` | `exact_mode='exact_fact'`, `cold_hits=1` |
| 2 | Native LLM + Rewrite | `nexus-engine.exe` + `Qwen4-35B-A3B-Q5_K_M` | `55.0 s` | Memory bypass (`generator_calls=0`) + scene prompt |
| 3 | Photo Generation | `Z-Image-Turbo 6.15B` (`eco`, Triton NF4→FP8) | `30.53 s` | `768×768`, `4.99 GB VRAM`, `qkv=34/34`, `swiglu=34/34` |
| 4 | Masked $C^1$ Edit | `nexus_image.edit` (`eco`) | `18.55 s` | `768×768`, `5.01 GB VRAM`, `preserved_ratio=0.7357` |
| 5 | Video Generation | `VideoStudioEngine` ($C^2$ dissolve) | `1.88 s` | `512×512`, `36 frames @ 12 fps` WebP (`768 KiB`) |
| 6 | Music, SFX & Voice | `AudioStudioEngine` + `VoiceStudioEngine` | `4.86 s` | Synthwave + thunder SFX + SAPI voiceover + SRT |
| 7 | Image-to-3D | `Model3DStudioEngine` + `dpt-hybrid-midas` | `17.83 s` | Valid binary glTF `.glb` (`4,418` triangles) |
| 8 | Autonomous Code | `Qwen3.5-9B-Q4_K_M` + `CodeEngine` | `83.61 s` | `15.8 t/s`, 3-file project + 1-turn self-repair, **`6/6 pytest`** |

---

## Quick Installation (Linux & Windows — Friendly Guided Setup)

### Windows 10 / 11 (Double-Click or 1 Command)

1. Download or clone the repo, then **double-click `Install-Nexus.bat`** (no terminal knowledge required — it checks Python, creates a clean `.venv`, lets you pick **Standard / Light / NVIDIA GPU**, verifies the engine via SHA-256, and creates double-click **`Start-Nexus-Studio.bat`** & **`Nexus-Doctor.bat`** shortcuts!).
2. Or via PowerShell:

```powershell
git clone https://github.com/R3zeProjects/nexus.git
cd nexus
.\install.ps1                    # interactive guided setup (Standard / Light / NVIDIA GPU)
.\install.ps1 -Preset standard -NonInteractive
```

### Linux — Ubuntu / Debian / Fedora / Arch (1 Command)

```bash
git clone https://github.com/R3zeProjects/nexus.git
cd nexus
chmod +x install.sh
./install.sh                     # interactive guided setup (Standard / Light / NVIDIA GPU)
./install.sh --preset standard --yes
```

#### Automatic CPU Instruction Set Selection (`v0.7.4` — Linux & Windows)

`install.sh`, `install.ps1`, and `nexus download-engine` probe your CPU via `/proc/cpuinfo` (Linux) or Win32 `IsProcessorFeaturePresent` (Windows), select a compatible prebuilt binary, verify `SHA256SUMS.txt`, and run a live `nexus-engine --list-devices` hardware check with automatic fallback down the ladder:

| Tier | Windows Asset | Linux x86_64 Asset | Fallback |
|---|---|---|---|
| **`avx512`** | `nexus-engine-win64-avx512.exe` | `nexus-engine-linux-x86_64-avx512` | `avx512 → avx2 → avx → sse42` |
| **`avx2`** | `nexus-engine-win64-avx2.exe` | `nexus-engine-linux-x86_64-avx2` | `avx2 → avx → sse42` |
| **`avx`** | `nexus-engine-win64-avx.exe` | `nexus-engine-linux-x86_64-avx` | `avx → sse42` |
| **`sse42`** | `nexus-engine-win64-sse42.exe` | `nexus-engine-linux-x86_64-sse42` | `sse42` |

> See [docs/USAGE-GUIDE.md](docs/USAGE-GUIDE.md) / [docs/USAGE-GUIDE-RU.md](docs/USAGE-GUIDE-RU.md) for complete step-by-step instructions across all modes, CUDA/Triton setup, and troubleshooting.

### Manual `pip` / Source Build

```bash
pip install -e .                           # zero-dependency core (NexusMemory + CLI)
pip install -e ".[all]"                    # + numpy, Pillow, scipy, psutil
pip install -e ".[faiss,st]"               # + FAISS & sentence-transformers
python start.py build --isa auto --jobs 8  # compile native nexus-engine for your CPU ISA
```

---

## 5-Line Quickstart

### Unified CLI (`nexus`)

```bash
nexus doctor                                                     # check GPU/VRAM, Triton, nexus-engine & optimal profile
nexus draw "obsidian lighthouse in a cyan storm" -o out.png      # <5 GB VRAM local photo generation
nexus edit out.png "make the amber beacon twice as bright" --region 0.3,0.2,0.7,0.6 -o edited.png
nexus native --model Qwen4-35B-A3B.gguf --window-mib 3072 "Explain MRU caching"  # strict CPU
nexus studio                                                     # launch multimodal IDE & studio UI
```

The native CPU command reads the GGUF metadata first. The window limits mapped views of expert weights for MoE or dense weights otherwise; it is **not** an RSS cap. Use 0 to disable the window. Scalar reference execution is allowed on CPUs without the fused kernel; both modes keep F32 dot inputs and KV. Image generation needs the [diffusion dependencies and local model](docs/USAGE-GUIDE.md).

### Python API

```python
from nexus_simple import NexusMemory, NativeConfig, NexusSession
import nexus_image

with NexusMemory(save_dir="./mem", embed_provider="hash_offline", literal_fact_reply=True) as mem:
    mem.ingest("remember Lighthouse|color|amber-cyan")
    print(mem.ask("lookup Lighthouse|color")["answer"])  # -> amber-cyan

info = nexus_image.draw("obsidian lighthouse at midnight", output="lighthouse.png",
                        profile="eco", size=(768, 768), model_dir="/path/to/Z-Image-Turbo")
```

---

## Installed release checks

The release workflow runs the installed CLI outside the checkout. It checks memory persistence, image API contracts (simulated backend), and native decoding with a synthetic one-layer GGUF. The manifest reports **build-only** for AVX-512 when the runner cannot confirm all required features, including Windows. Windows auto selection uses at most AVX2 until the required AVX-512 subsets can be established. Build-only is not an inference result.

## Verification & Quality Gates

- **345 / 345** `pytest` tests in `tests/` (`nexus_simple` + native + Qwen4 suite)
- **20 / 20** C++ `ctest` tests in `nexus_llama/` (including `test-expert-admission` MRU invariant)
- **289+** `nexus_image` tests (`tests_image/`) and **20 / 20** `nexus_studio` tests (`tests_studio/`)
- Zero-dependency minimal wheel verified (`scripts/check_import_boundaries.py`, `scripts/check_stability_coverage.py`, `scripts/release_check.py`)

---

## License & Security

- **License:** Dual-licensed (`>= v0.3.1`): **`PolyForm-Noncommercial-1.0.0`** for personal/research/noncommercial open source, OR a **Commercial License** via [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) (`<= v0.3.0`: MIT).
- **Security:** See [SECURITY.md](SECURITY.md) · **API Stability Tiers:** [docs/STABILITY.md](docs/STABILITY.md) · **Changelog:** [CHANGELOG.md](CHANGELOG.md)
