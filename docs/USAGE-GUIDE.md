# Nexus AI v0.7.4 — Complete Usage Guide (Linux & Windows)

> **Русская версия:** [docs/USAGE-GUIDE-RU.md](USAGE-GUIDE-RU.md)

This guide covers end-to-end setup, automatic CPU instruction-set selection, hardware profile tuning, and copy-paste recipes for every mode in **Nexus AI `v0.7.3`** across **Windows 10/11** and **Linux (Ubuntu 22.04+/Debian 12+/Fedora/Arch)**.

---

## Table of Contents

1. [Hardware Requirements & Profile Matrix](#1-hardware-requirements--profile-matrix)
2. [Installation on Windows & Linux](#2-installation-on-windows--linux)
3. [Automatic CPU ISA Dispatch (`AVX-512 / AVX2 / AVX / SSE4.2`)](#3-automatic-cpu-isa-dispatch-avx-512--avx2--avx--sse42)
4. [Mode 1 — Infinite Memory (`NexusMemory`)](#4-mode-1--infinite-memory-nexusmemory)
5. [Mode 2 — Native LLM Engine (`Qwen4-35B` MoE & `Qwen3-8B` MRU)](#5-mode-2--native-llm-engine-qwen4-35b-moe--qwen3-8b-mru)
6. [Mode 3 — Low-VRAM Text & Prompt Rewriting (`RewritingEngine`)](#6-mode-3--low-vram-text--prompt-rewriting-rewritingengine)
7. [Mode 4 — Photo Generation (`Z-Image-Turbo 6.15B` + Triton NF4→FP8)](#7-mode-4--photo-generation-z-image-turbo-615b--triton-nf4fp8)
8. [Mode 5 — $C^1$ Continuity Masked Image Editing](#8-mode-5--c1-continuity-masked-image-editing)
9. [Mode 6 — Video, Audio, Voice & Image-to-3D Studio](#9-mode-6--video-audio-voice--image-to-3d-studio)
10. [Mode 7 — Autonomous Code Project Generation & Self-Repair](#10-mode-7--autonomous-code-project-generation--self-repair)
11. [Troubleshooting & FAQ](#11-troubleshooting--faq)

---

## 1. Hardware Requirements & Profile Matrix

| Use Case | Minimum | Recommended | Profile / Flag |
|---|---|---|---|
| **Core `NexusMemory` + CLI** | Any x86-64/ARM64 CPU, 2 GB RAM | 8 GB+ RAM | Zero dependencies (`pip install -e .`) |
| **Native 8B Dense GGUF (`Qwen3-8B`)** | 8 GB RAM, SSE4.2+ CPU | 16 GB RAM, AVX2 / AVX-512 | `--dense-policy anchor --dense-window-mib 1536` |
| **Native 35B MoE GGUF (`Qwen4-35B-A3B`)** | 12 GB RAM, AVX2+ CPU | 32 GB RAM, AVX2 / AVX-512 | `compact` (`batch=16`, `expert_window_mib=3072`, ~4.9 GB RSS) |
| **Photo Generation (`Z-Image-Turbo 6.15B`)** | 4–6 GB CUDA VRAM | 8–16 GB CUDA VRAM + Triton | `nano` (<4 GB), `ultra` (~4.3 GB), `eco` (~5.0 GB), `max_speed` (>18 GB) |
| **Full Multimodal Studio (Video/Audio/3D/Code)** | 16 GB RAM, 8 GB VRAM | 32 GB RAM, 12–16 GB VRAM | `nexus studio` + `eco` image profile |

Run `nexus doctor` at any time to inspect your exact hardware, CPU ISA flags, GPU VRAM, Triton status, and recommended profiles.

---

## 2. Installation on Windows & Linux

### Windows 10 / 11 (Double-Click or PowerShell)

**Easiest way (no terminal needed):** Double-click **`Install-Nexus.bat`** in the repository folder. It checks Python 3.10+ (offering automatic install if missing), creates an isolated `.venv`, lets you choose **Standard / Light / NVIDIA GPU**, downloads and SHA-256 verifies `nexus-engine.exe`, and creates double-click **`Start-Nexus-Studio.bat`** & **`Nexus-Doctor.bat`** shortcuts.

Or run via PowerShell:

```powershell
git clone https://github.com/R3zeProjects/nexus.git
cd nexus
.\install.ps1                    # interactive guided setup
# Non-interactive NVIDIA GPU setup:
.\install.ps1 -Preset gpu -NonInteractive
```

### Linux (Ubuntu 22.04+, Debian 12+, Fedora, Arch)

```bash
git clone https://github.com/R3zeProjects/nexus.git
cd nexus
chmod +x install.sh
./install.sh                     # interactive guided setup (auto-creates .venv)
# Non-interactive NVIDIA GPU setup:
./install.sh --preset gpu --yes
```

### Minimal / Zero-Dependency Core Only (No NumPy, No Torch)

```bash
pip install -e .
nexus doctor
```

### Building `nexus-engine` From Source (Optional)

You only need this if you modify C++ code in `nexus_llama/` or run on ARM64/macOS:

- **Windows:** Install Visual Studio Build Tools (C++ desktop workload) + Ninja + CMake, then run:
  ```powershell
  python start.py build --isa auto --jobs 8
  ```
- **Linux:** Install `build-essential cmake ninja-build` (`sudo apt install -y build-essential cmake ninja-build`), then run:
  ```bash
  python3 start.py build --isa auto --jobs "$(nproc)"
  ```

---

## 3. Automatic CPU ISA Dispatch (`AVX-512 / AVX2 / AVX / SSE4.2`)

Starting in `v0.7.2` (Windows) and `v0.7.3` (Linux + Windows), Nexus automatically detects your CPU's instruction set:

- **Windows:** Win32 `kernel32.IsProcessorFeaturePresent`
- **Linux:** `/proc/cpuinfo` flags (`avx512f+cd+bw+dq+vl`, `avx2+fma+f16c`, `avx`, `sse4_2`)
- **macOS:** `sysctl machdep.cpu.*`

| Tier | Windows Asset | Linux x86_64 Asset | Fallback Order |
|---|---|---|---|
| `avx512` | `nexus-engine-win64-avx512.exe` | `nexus-engine-linux-x86_64-avx512` | `avx512 → avx2 → avx → sse42` |
| `avx2` | `nexus-engine-win64-avx2.exe` | `nexus-engine-linux-x86_64-avx2` | `avx2 → avx → sse42` |
| `avx` | `nexus-engine-win64-avx.exe` | `nexus-engine-linux-x86_64-avx` | `avx → sse42` |
| `sse42` | `nexus-engine-win64-sse42.exe` | `nexus-engine-linux-x86_64-sse42` | `sse42` |

**What is checked:** with verification enabled the installer stops on missing or mismatched SHA-256. After verification, `--list-devices` only checks startup and device discovery. It does not exercise all SIMD kernels. Windows auto selection stops at AVX2 until all AVX-512 subsets can be established. In the manifest, `build-only` means compilation without a runtime test on that runner.

```bash
# Inspect detected CPU flags & selected tier
python -m nexus_simple.cpu_isa --json

# Download or refresh the optimal prebuilt binary manually
nexus download-engine --version v0.7.3

# Force a specific tier (with automatic fallback if incompatible)
nexus download-engine --version v0.7.3 --isa sse42
```

---

## 4. Mode 1 — Infinite Memory (`NexusMemory`)

`NexusMemory` combines hot RAM working memory, cold SQLite storage, exact fact lookup, and BM25 + Vector RRF hybrid search in O(1) VRAM.

### CLI

```bash
nexus memory --save-dir ./my_mem ingest --text "remember Reactor|coolant|helium-3"
nexus memory --save-dir ./my_mem ingest --file ./spec.txt
nexus memory --save-dir ./my_mem ask-context "What coolant does Reactor use?"
nexus memory --save-dir ./my_mem stats
nexus memory --save-dir ./my_mem forget Reactor
nexus memory --save-dir ./my_mem compact
```

### Python

```python
from nexus_simple import NexusMemory

with NexusMemory(
    save_dir="./my_mem",
    namespace="project_alpha",
    embed_provider="hash_offline",  # or "sentence_transformers" with `.[st]`
    literal_fact_reply=True,
) as mem:
    mem.ingest("remember CyberLighthouse|beacon|amber-cyan")
    mem.ingest("The lighthouse stands on obsidian basalt cliffs facing the North Sea.")

    ans = mem.ask("lookup CyberLighthouse|beacon")
    print(ans["answer"])  # -> amber-cyan

    ctx = mem.ask_context("Where is the lighthouse located?", top_k=3)
    print(ctx.mode, ctx.prompt_context)
```

---

## 5. Mode 2 — Native LLM Engine (`Qwen4-35B` MoE & `Qwen3-8B` MRU)

`nexus-engine` runs original GGUF models with F32 activations/KV and bounded RAM windows (including `qwen4` pre-tokenizer support).

### Quick One-Shot CLI

```bash
nexus native --model /path/to/Qwen3-8B-Q4_K_M.gguf --window-mib 1536 "Explain MRU caching in 3 bullets."
```

The `--window-mib` limit is for mapped weight views, not total RAM. GGUF metadata selects an expert window for MoE or a dense window otherwise. Set 0 to disable it. Strict CPU mode accepts the slower `reference` fallback without the `fused` SIMD kernel, with the same F32 inputs and KV. This path does not use a GPU.

### Interactive Session (`start.py`)

```bash
# 38 GB Qwen4-35B-A3B MoE in ~4.9 GB peak RAM:
python start.py chat \
  --model /path/to/Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf \
  --profile compact \
  --expert-window-mib 3072 \
  --threads 8

# Dense 8B with Anchor scan-resistant MRU window (+34.5% decode vs LRU):
python start.py ask \
  --model /path/to/Qwen3-8B-Q4_K_M.gguf \
  --profile balanced \
  --dense-policy anchor \
  --dense-window-mib 1536 \
  --prompt "Write a concise summary of orbital mechanics."
```

### Python (`NativeConfig` + `NexusSession`)

```python
from nexus_simple import NativeConfig, NexusSession

cfg = NativeConfig.for_model(
    "bin/nexus-engine.exe",  # or "bin/nexus-engine" on Linux
    "/path/to/Qwen4-35B-A3B-Q5_K_M.gguf",
    weight_only="fused",
    context=512,
    batch=16,
    ubatch=16,
    expert_window_mib=3072,
    threads=8,
)
with NexusSession(cfg) as session:
    reply = session.generate("Describe a basalt lighthouse in a storm.", chat=True, max_tokens=128)
    print(reply["output"])
```

---

## 6. Mode 3 — Low-VRAM Text & Prompt Rewriting (`RewritingEngine`)

Connects to any local OpenAI-compatible server (`llama-server`, Ollama, LM Studio) with bounded concurrency, `finish_reason` truncation guards, and `NexusMemory` bypass.

```python
import asyncio
from nexus_simple import LocalLLMConfig, RewritingEngine, RewritingEngineConfig

async def main():
    llm_cfg = LocalLLMConfig(base_url="http://127.0.0.1:8080/v1", model="local-model")
    cfg = RewritingEngineConfig(style="professional", max_tokens=256)
    with RewritingEngine(llm_config=llm_cfg, config=cfg) as engine:
        res = await engine.rewrite("make this sentence sound crisp and clear")
        print(res.rewritten, res.finish_reason)

asyncio.run(main())
```

---

## 7. Mode 4 — Photo Generation (`Z-Image-Turbo 6.15B` + Triton NF4→FP8)

On first run for a profile, Nexus quantizes the transformer into a 4 KB-aligned `.nxsb` MappedSlab cache. Every subsequent launch loads from slab, fuses `34/34` QKV and `34/34` SwiGLU layers, and uses direct Triton NF4→FP8 kernels (~`4.99 GB VRAM` in `eco`).

### CLI

```bash
nexus draw "obsidian basalt lighthouse on stormy cliffs, molten amber and cyan beacon" \
  --profile eco --width 768 --height 768 --seed 42 -o lighthouse.png
```

### Python

```python
import nexus_image
from nexus_image.z_image_backend import clear_heavy_zimage_sessions

res = nexus_image.draw(
    "obsidian basalt lighthouse on stormy cliffs, volumetric fog, 8k photorealistic",
    model_dir="/path/to/Z-Image-Turbo",  # default on Windows: G:\mdels\Z-Image-Turbo
    profile="eco",                        # nano | ultra | eco | max_speed
    output="lighthouse.png",
    size=(768, 768),
    seed=42,
)

# Optional: free GPU VRAM cleanly before switching profiles or starting another model
clear_heavy_zimage_sessions()
```

---

## 8. Mode 5 — $C^1$ Continuity Masked Image Editing

Modifies only the target region while preserving ~70–85% of original background pixels without regenerating the scene from scratch.

```bash
nexus edit lighthouse.png "intensify the amber-cyan beacon beam cutting through storm clouds" \
  --profile eco --strength 0.65 --region 0.3,0.2,0.7,0.6 -o lighthouse_edited.png
```

```python
import nexus_image

edited = nexus_image.edit(
    "lighthouse.png",
    "intensify the amber-cyan beacon beam cutting through storm clouds",
    output="lighthouse_edited.png",
    model_dir="/path/to/Z-Image-Turbo",
    area=(0.3, 0.2, 0.7, 0.6),
    profile="eco",
    strength=0.65,
)
```

---

## 9. Mode 6 — Video, Audio, Voice & Image-to-3D Studio

### Launch Full Web UI Studio

```bash
nexus studio
# Opens the local multimodal IDE & Creative Studio (Chat, Code, Image, Video, Audio, Voice, 3D)
```

### Python Studio Engines (Headless Pipeline)

```python
from pathlib import Path
from nexus_studio.config import StudioConfig
from nexus_studio.engines.asset_store import AssetStore
from nexus_studio.engines.video_engine import VideoStudioEngine
from nexus_studio.engines.audio_engine import AudioStudioEngine
from nexus_studio.engines.model3d_engine import Model3DStudioEngine

cfg = StudioConfig(workspace_dir=Path("./studio_out"))
store = AssetStore(cfg.workspace_dir / "assets")

# Video: C2 dissolve between two AI keyframes
vid = VideoStudioEngine(cfg, store)
vid_res = vid.generate_dissolve(["lighthouse.png", "lighthouse_edited.png"], fps=12, total_frames=36)

# Audio: dark synthwave + storm SFX
aud = AudioStudioEngine(cfg, store)
music = aud.generate_music(prompt="dark oceanic storm synthwave", duration_s=8.0)
sfx = aud.generate_sfx(prompt="rolling ocean thunder", duration_s=4.0)

# Image-to-3D: real depth map via local dpt-hybrid-midas -> binary glTF (.glb)
m3d = Model3DStudioEngine(cfg, store)
mesh = m3d.image_to_3d("lighthouse.png", depth_model_dir="/path/to/dpt-hybrid-midas")
```

---

## 10. Mode 7 — Autonomous Code Project Generation & Self-Repair

`CodeEngine` generates multi-file projects via your local OpenAI-compatible LLM (`llama-server` with e.g. `Qwen3.5-9B-Q4_K_M`), runs `pytest`, and automatically repairs failing tests before returning.

```bash
# Start any local OpenAI-compatible server (e.g. llama-server on port 8080)
llama-server -m Qwen3.5-9B-Q4_K_M.gguf --port 8080 -ngl 99

# Then launch Nexus Studio Code Mode
nexus code
```

---

## 11. Troubleshooting & FAQ

- **`nexus doctor` shows `Triton NF4: not installed`**:
  - Windows: `pip install triton-windows` inside your CUDA venv.
  - Linux: `pip install triton` inside your CUDA venv.
- **`nexus-engine` exits with `low_host_memory` on 35B MoE**:
  - Use `--profile compact` (`batch=16, ubatch=16`) and `--expert-window-mib 2048` or `3072`.
- **Windows GPU slows down when switching between `max_speed` and `eco`**:
  - Always call `clear_heavy_zimage_sessions()` between profiles, and keep `eco` (`<5 GB VRAM`) when games or browsers occupy part of your GPU.
- **Linux `Permission denied` on `bin/nexus-engine`**:
  - Run `chmod +x bin/nexus-engine` (handled automatically by `install.sh` and `nexus download-engine`).
- **Linux missing `libgomp.so.1`**:
  - Install OpenMP runtime: `sudo apt install -y libgomp1` (Debian/Ubuntu) or `sudo dnf install -y libgomp` (Fedora).
- **Reset corrupted `.nxsb` slab cache**:
  - Delete `~/.cache/nexus_image_slabs/` (Linux) or `%USERPROFILE%\.cache\nexus_image_slabs\` (Windows) and re-run once.
