# Nexus Code (`nexus-studio`)

**Version 0.5.4** · **MIT License (100% Free for Commercial Use)** · Python 3.10+ · English UI

**Nexus Code** (`nexus-studio`) is a complete, zero-bloat, VS Code-inspired **Universal AI IDE & Multimodal Creative Studio** powered by **`nexus-simple v0.5.4`** and **`nexus-image v0.5.4`**. Nexus libraries strictly reduce VRAM, RAM, and SSD requirements of real neural models while preserving near-baseline quality and natural transitions across 3D, Video, Audio, Voice, Image, and Code.

---

## What's new in 0.5.4 (500B–1T+ MoE 3-Tier NVMe Streaming)

- **🚀 500B–1T+ MoE Auto-Discovery & Safe NVMe `mmap` Streaming (`models.py`):** Automatically recognizes giant 480B–1T MoE models (`DeepSeek-V3/R1 671B`, `Kimi-K2 1T`, `Qwen3-480B`, `500B+`) and launches them in safe 3-tier `--cpu-moe --mmap --fit-device-limit` mode while strictly keeping `>= 4 GB RAM` and `>= 2 GB VRAM` free.

## What's new in 0.5.3 (Large-Model Safety Guardrails: >= 4 GB RAM & >= 2 GB VRAM Free)

- **🛡 Strict 2 GB VRAM / 4 GB RAM Reserve for 35B–120B Models (`models.py`, `image_engine.py`, `neural_bridge.py`):** Upgrades MoE `performance` mode to `--fit-target 2048` (always keeping `>= 2.0 GB` VRAM free for Windows/DWM and co-resident tools) and uses mmap streaming so giant models (`Qwen4-35B-A3B`, etc.) never exhaust the `4.0 GB` system RAM safety floor.
- **🎯 Reserve-Aware Auto Spec Selection:** `ImageStudioEngine` and `resolve_studio_spec()` respect the 2 GB VRAM reserve when auto-selecting `fp8` / `ultra` / `nano`.

## What's new in 0.5.2 (O(1)-VRAM Compression & Dynamic CPU Topology)

- **⚡ Powered by `nexus-simple v0.5.2` & `nexus-image v0.5.2`:** Inherits 10×–30× lower peak quantization VRAM (`_QUANT_CHUNK_ROWS = 2048`, in-place MSE/ALS kernels) and GPU-accelerated adaptive sensitivity for instant, OOM-free neural model compression across all Studio modalities.
- **🖥 Dynamic Physical CPU Core Detection (`detect_cpu_topology`):** Native Win32 (`GetLogicalProcessorInformationEx`), Linux `sysfs`/`/proc/cpuinfo`, and macOS `sysctl` topology detection automatically pins MoE decode/batch threads (`-t` / `-tb`) to the host CPU's exact physical cores.

## What's new in 0.5.1 (Qwen4-35B-A3B MoE Speed & VRAM Tuning)

- **⚡ Physical-Core CPU Thread Pinning (`-t` / `-tb`) for CPU-Offloaded MoE:** Automatically pins decode threads to physical CPU cores (preventing SMT L3/DDR4 thrashing on Ryzen/Intel CPUs) while scaling batch threads for fast prompt eval.
- **🚀 Fast Boot, Single-Slot KV & Prefix Reuse (`--no-warmup -np 1 --cache-reuse 256`):** Eliminates startup warmup stalls (`-2..4s` boot), prevents multi-slot KV-cache VRAM waste, and reuses KV prefix across chat turns.
- **🎯 Tighter GPU Packing (`--fit-target 384`) & Thinking Budget Control (`thinking="auto"|"low"|"off"`):** Packs 1–2 extra MoE layers into GPU VRAM in `performance` mode and caps hidden `<think>` tokens (`--reasoning-budget 256` in `economy`, `0` when `thinking="off"`) for instant first visible tokens on `Qwen4-35B-A3B`.

## What's new in 0.5.0 (Model-Aware Speed & VRAM Reduction)

- **🧠 MoE & Hybrid VRAM+RAM LLM Auto-Discovery & Launch Modes (`models.py`, `server.py`):** Automatically discovers HuggingFace cache `.gguf` snapshots (including `Qwen4-35B-A3B` 38 GB MoE + sibling `mmproj`) and evaluates hybrid VRAM+RAM fit. Adds `mode` (`auto` / `performance` / `economy` / `balanced`) to `/api/models/llm/start`: `economy` runs 38 GB MoE in `~2.2 GB` VRAM (`--cpu-moe --fit on --fit-device-limit 3584 -ctk q4_0 -ctv q4_0`), `performance` uses full hybrid `--fit on -ctk q8_0 -ctv q8_0`, and fitting dense/ternary models (`Ternary-Bonsai-2-27B`, `Qwen3-8B`) use Q8_0 KV cache (50% lower KV VRAM, zero quality loss).
- **🎯 Live Free-VRAM Co-Residency (`image_engine.py`, `neural_bridge.py`):** `spec="auto"` and `resolve_studio_spec()` inspect live `torch.cuda.mem_get_info()` free VRAM so Image, Video, Audio, Voice, and 3D models never OOM alongside a resident LLM.
- **♻️ Single-Resident Image Pipeline Eviction (`image_engine.py`):** Evicts previous `NexusImage` and `_SESSION_CACHE` entries *before* constructing a new pipeline (`-3.2..6.2 GB` peak VRAM on spec switches).

## What's new in 0.4.0 (Universal Neural Bridge & Natural Transitions)

- **⚡ Universal Multi-Modal Neural Bridge (`neural_bridge.py`):** Every loaded local neural model across **Video** (`Wan2.1`/`LTX-Video`/`CogVideoX`), **Audio/Music** (`MusicGen`/`ACE-Step`), **Voice** (`Bark`/`VITS`/`Whisper`), and **3D** (`Shap-E`/`DPT-MiDaS`) is automatically compressed and VRAM-governed via `nexus_simple.accelerate_neural_model` with salient-channel FP16 outlier protection (`:hq`).
- **🎵 Neural Music & Equal-Power Crossfade Stitching (`audio_engine.py`):** Native `MusicGen` neural music generation (`generation_mode="neural_music"` default, strict `HTTP 409 model_required` gating), constant-power raised-cosine transitions ($\cos^2 + \sin^2 \equiv 1$), `/api/audio/stitch` sequential track stitcher, and soft-knee `-0.7 dBTP` studio mastering limiter.
- **🎙 Natural Human Voiceover & Asymmetric Lookahead Ducking (`voice_engine.py`):** Replaces dead-digital zero pauses with `-64 dBFS` pink-filtered studio room tone, stitches speech segments with 24 ms equal-power raised-cosine transitions, and uses asymmetric `16 ms / 220 ms` lookahead sidechain ducking on background music.
- **🎬 Smooth Temporal Cosine Video Dissolves & Quintic Motion (`video_engine.py`):** Multi-shot neural/storyboard $C^1$ raised-cosine optical dissolves (`temporal_cosine_dissolve`), $C^2$ quintic smootherstep camera trajectories ($6u^5 - 15u^4 + 10u^3$), and automatic MP4 audio muxing with smooth fade-out.
- **🧊 Volume-Preserving Taubin 3D Fairing & Seamless Triplanar UVs (`model3d_engine.py`):** Replaces shrinkage-prone Laplacian smoothing with volume-preserving Taubin $\lambda/\mu$ fairing (`_taubin_smooth`) and smooth power-4 normal-weighted triplanar UV blending ($w = |n|^4 / \sum |n|^4$).

## Previous Release Highlights (0.2.0 – 0.3.0)

- **💬 Chat:** 5 built-in expert personas (Architect, Code Engineer, Prompt Director, QA, General) + 1-click `.md` transcript export + cross-modal handoff.
- **</> Code:** Python AST & multi-language **Symbol Outline** (`ƒ`), jump-to-line, Plan (`PLAN.md`), Test Runner, Lint, Git, and Build/Deploy scaffolding.
- **🎨 Image:** **2x Batch Seed Variations**, **2x Upscaler**, zero-drift mask compositing, and auto VRAM budgets.
- **🎬 Video:** **Audio/Voiceover Track Binding** on video clips + multi-keyframe storyboards.
- **🎵 Audio & 🎙 Voice:** **2-Track Audio Mixer** with seamless **Loop Crossfade** alongside Neural Voiceover (pauses, breath, SRT), 14-preset Voice Changer + mic recorder, and Whisper STT.
- **🧊 3D:** **Geometry Validator** (bounds, surface area, degenerate/non-manifold/watertight check) + **Auto-LOD Generator** (`LOD0` / `LOD1` / `LOD2` `.glb`) alongside Remesh, UV Texturing, PBR Baking, and DPT Image→3D.
- **🧩 Assets:** 1-click **Export Project Bundle (`.zip` + SHA-256 `manifest.json` + lineage)** and live `JOBS & QUALITY` drawer.

- **Platform Core (`platform_core.py`):** Immutable `PolicySnapshot` with canonical SHA-256 `policy_hash` and `B_effective = min(...)` cap intersection, `ResourceGovernor` preflight admission control, canonical **Job State Machine** (`/api/v1/jobs`, `/api/v1/jobs/{id}`, cancel), and structured `QualityReport` hard gates.
- **SHA-256 Content-Addressed Assets & Lineage (`asset_store.py`):** Every artifact stores a verified SHA-256 `content_hash`, MIME type, and `parent_ids` provenance graph (`/api/assets/verify`, `/api/assets/lineage`).
- **Deterministic Zero-Drift Mask Compositing & Auto VRAM Budgets:** Masked edits strictly enforce `I_out = M * I_edit + (1 - M) * I_orig` (`mask_leakage == 0.0` hard gate), and `max_vram_gb`/`max_ram_gb` default to `auto` so `max_speed`/`fp8` run at full GPU speed while `nano` stays under `4 GB`.
- **Jobs & Quality Panel:** Live `JOBS & QUALITY` tab in the VS Code bottom panel (`Ctrl+J`).

- **3D Remesh, UV Texturing & PBR Map Baking (`🧊 3D`):**
  - **Remesh:** Subdivide (1→4 midpoint split), Voxel Retopo (spatial vertex clustering), and Laplacian Smooth.
  - **UV Texturing:** Triplanar Box / Spherical / Planar auto-UV unwrap, 6 procedural PBR styles (*Sci-Fi Panel, Brushed Metal, Stone, Wood, Cyber Grid, Crystal*) or Image Studio asset binding, embedded directly inside binary **`.glb` (glTF 2.0)**.
  - **PBR Map Baking:** Bakes **Normal**, **Ambient Occlusion (AO)**, **Height / Displacement**, and **Roughness** maps in UV space (`256px` / `512px` / `1024px` PNGs).
- **Engineering Workflow Tools (`</> Code`):** Built-in **📋 Plan (`PLAN.md`)**, **🧪 Automated Test Runner** (`unittest` / `npm test`), **🔎 Python Syntax Lint**, and **🚀 Build & Deploy** (wheel build, `Dockerfile` & GitHub Actions CI scaffolding, `git push`, custom deploy command).
- **Local + Cloud Model Routing (`📦 Models` & `⚙ Settings`):** Switch each modality (`LLM`, `Image`, `TTS`, `STT`, `Depth`) independently between **Local**, **Cloud API** (OpenAI-compatible), or **Auto** fallback, plus 2× Lanczos-Unsharp **Image Upscaler**.
- **100% English UI & Codebase.**

- **`nexus-simple` + `nexus-image` default backends:** Chat streams via `nexus_simple.runtimes.local_llm.LocalLLMClient` + `NexusMemory`; Image generation, inpaint, and multi-shot video keyframes default directly to `nexus-image` (`Z-Image-Turbo`).
- **Local Model Registry & Tool Gating (`📦 Models`):** Scans local model roots (`LM Studio`, `G:\mdels`, HuggingFace cache), checks VRAM/RAM hardware fit, blocks tools when a required model is missing (`HTTP 409 model_required`), includes 1-click **▶ Start Local LLM** (`lms` CLI), and downloads missing open models directly from HuggingFace Hub.
- **🎙 Voice Studio (`Ctrl+5`):**
  - **Neural Voiceover:** script markup (`[pause 500ms]`, `[pause 1.2s]`, `[breath]`, `[speed 1.15]`, `[pitch +2]`, `[volume -3]`, multi-speaker `Speaker: text`), automatic punctuation pauses, background music bed with sidechain ducking, local VITS/Piper neural voices, and timed `.srt` subtitles.
  - **Voice Changer DSP:** in-browser microphone WAV recorder + upload + 14 DSP presets (*Robot, Radio, Telephone, Monster, Chipmunk, Female-ish, Male-ish, Child, Giant, Whisper, Cave Echo, Megaphone, Alien, Demon*) + custom pitch/formant/reverb/drive/echo/dry-wet sliders.
  - **Speech-to-Text (Whisper):** local Whisper transcription + `.srt` export.
- **🖼 Image → 3D Depth Relief:** Uses local `Intel DPT-Hybrid MiDaS` depth estimation to convert any image into an interactive 3D relief mesh exported to `.glb` + `.obj`.

---

## Studio Modes & Tools

| Mode | Shortcut | Core Tools & Capabilities |
|---|---|---|
| **💬 Chat** | `Ctrl+1` | Multi-thread SSE streaming chat with any free OpenAI-compatible provider (**LM Studio, Ollama, llama.cpp, vLLM, OpenRouter, Groq**), persistent **`nexus-simple` NexusMemory** facts, and 1-click prompt handoff to Image/3D. |
| **</> Code** | `Ctrl+2` | VS Code-style File Explorer (create/read/write/delete), multi-tab editor with line numbers & `Ctrl+S` save, full-text project search, Git status/diff/commit, integrated PowerShell/Bash terminal (`Ctrl+J`), and right-side **Nexus Copilot** (`Ctrl+Alt+B`) with Explain / Refactor / Write Tests actions. |
| **🎨 Image** | `Ctrl+3` | Native **`nexus-image` v0.3.0** (Z-Image-Turbo) bridge with compact `spec` (`nano`, `ultra`, `fp8`, `max_speed`), independent `max_vram_gb` & `max_ram_gb` sliders, interactive **Inpaint Mask Canvas**, reference uploads, film grades, live PIL brightness/contrast/saturation/sharpness filters, plus instant CPU procedural preview. |
| **🎬 Video** | `Ctrl+4` | Image-to-Video & Text-to-Video storyboard engine: multi-keyframe selection, cinematic camera motions (`zoom_in`, `zoom_out`, `pan_left`, `pan_right`, `dolly_tilt`, `orbit_pulse`), lower-third caption overlay, configurable FPS/duration, and export to Animated WebP, GIF, or MP4 (`ffmpeg`). |
| **🎵 Audio** | `Ctrl+5` | Multi-track stereo **Music Synthesizer** (Cyberpunk, Lo-Fi, Cinematic, Ambient, Synthwave; custom Key & BPM), 8 procedural **SFX presets**, offline Windows SAPI **Text-to-Speech**, live WebAudio waveform canvas, and a **WAV DSP Editor** (trim, speed/pitch, gain dB, fade, reverse, warm lowpass). |
| **🧊 3D** | `Ctrl+6` | Prompt & parametric **3D Mesh Generator** (Spaceship, Crystal, Castle Tower, Tree, Torus Knot, Terrain, Vase, Robot Head, Planet) with Twist, Surface Noise, Scale & PBR Metallic/Roughness controls, an interactive 60 FPS **Orbit 3D Viewport** (wireframe/shaded), and valid **`.glb` (glTF 2.0)** + **`.obj`** export. |
| **🧩 Assets & ⚙ Settings** | `Ctrl+,` | Unified cross-modal Asset Library, 1-click free commercial provider presets, live GPU VRAM / RAM / SSD telemetry, and `.nxsb` SSD slab cache inspector & pruner. |

---

## Quick Start

Double-click `launch_nexus_code.bat` on Windows, or run from terminal:

```bash
cd nexus-studio
python -m nexus_studio --workspace /path/to/your/project
```

By default, Nexus Code opens in a clean native frameless desktop app window (via Edge/Chrome `--app` mode) at `http://127.0.0.1:8765`. Use `--no-browser` for headless/server mode.

### Running Tests

```bash
python -m unittest discover -s tests -v
```
