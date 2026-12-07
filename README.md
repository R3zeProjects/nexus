# Nexus Code (`nexus-studio`)

**Version 0.1.0** · **MIT License (100% Free for Commercial Use)** · Python 3.10+

**Nexus Code** (`nexus-studio`) is a standalone, zero-bloat, VS Code-inspired **Universal AI IDE & Multimodal Creative Studio** that unifies local/cloud LLM chat, coding, image generation & inpainting, video storyboarding, audio/music/voice synthesis, and 3D model creation in a single desktop-ready application.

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
