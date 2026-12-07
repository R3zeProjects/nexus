# Nexus Code (`nexus-studio`)

**Version 0.2.0** · **MIT License (100% Free for Commercial Use)** · Python 3.10+ · English UI

**Nexus Code** (`nexus-studio`) is a complete, zero-bloat, VS Code-inspired **Universal AI IDE & Multimodal Creative Studio** powered by **`nexus-simple v0.4.0`** and **`nexus-image v0.3.0`** with seamless **Local + Cloud** routing across all 9 studio modes.

---

## What's new in 0.2.0 (Total Studio Overhaul)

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
