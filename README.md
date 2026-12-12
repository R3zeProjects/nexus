# nexus-image

> [Rewriting and image acceptance tests](REWRITE_CHECK.md). Procedural CPU and Z-Image CUDA are separate checks.

**Version 0.5.4** · MIT · Python 3.10+

`nexus-image` is the visual generation and editing project in the Nexus ecosystem. It reduces VRAM, RAM, and SSD requirements of heavy diffusion models (such as local Z-Image-Turbo 6.15B) while preserving near-baseline visual quality, natural color/lighting continuity, and $C^1$-smooth raised-cosine region transitions (`spec="nano"`, `spec="fp8:5s"`, `spec="ultra:hq"`).

## What's new in 0.5.3 (2 GB VRAM / 4 GB RAM Safety Floor)

- **Reserve-Aware Text Encoder Staging:** Keeps `>= 2.0 GB` VRAM free even while staging the 2.1 GB Qwen3-4B prompt encoder onto CUDA (`free_vram >= 4.2 GB` threshold, otherwise CPU).
- **Powered by `nexus-simple v0.5.3`:** Inherits automatic 2 GB VRAM / 4 GB RAM hardware safety guardrails for large models.

## What's new in 0.5.2 (GPU-Accelerated Sensitivity & O(1)-VRAM Slab Quantization)

- **20× Faster Adaptive Sensitivity (`heavy_bridge.py`):** Moves layers onto `q_dev` (CUDA) *before* running `weight_outlier_ratio`, eliminating slow CPU BF16→FP32 outlier scans during cold `.nxsb` slab builds.
- **Periodic CUDA Cache Trim & `nexus-simple v0.5.2` Row-Chunked Compression:** Keeps peak slab-build VRAM strictly bounded even on 35B–120B backbones.

## What's new in 0.5.1 (True VAE Offload Fix & Pad-Free Prompt Encoding)

- **True On-Demand `vae_offload` in `get_pipeline()`:** Fixed `get_pipeline()` eagerly moving the VAE back onto CUDA when `vae_offload=True`, unlocking the full **`-350 MB` peak VRAM** reduction in `ultra`, `nano`, `eco`, and `extreme`.
- **Pad-Free Causal Prompt Encoding (`padding=False`):** Eliminates 90%+ dummy pad tokens in Qwen3-4B prompt encoding (`padding_side == "right"`), delivering **5×–10× faster prompt forward pass** and **~800 MB lower activation VRAM** with identical embeddings.
- **Full `fuse_fp8_qkv` Parity & `nexus-simple v0.5.1` `F.embedding` LUT Kernels:** Faster dequantization on every NF3/NF4/NF2/Ternary layer.

## What's new in 0.5.0 (Lower Peak VRAM & Faster Overlapped Streaming)

- **True On-Demand `vae_offload`:** Profiles with `vae_offload=True` (`ultra`, `nano`, `eco`, `extreme`) keep the VAE on CPU during DiT denoising and stage it to CUDA strictly for `encode()` / `decode()`, saving **`~180–350 MB` peak VRAM**.
- **Full Step-Boundary PCIe Prefetch Overlap (`nano` / `stream_fp8`):** Overlaps block `0` prefetch of step `t+1` with block `N-1` compute of step `t` and block `1` prefetch with block `0` compute, eliminating inter-step PCIe stalls.
- **Zero-Leak Single-Resident Session Eviction:** Switching `spec` (e.g. `fp8` → `ultra` → `nano`) cleanly evicts the previous GPU session + frees VRAM before loading the new profile, and resets CUDA memory fractions when leaving `nano`.
- **Inherits `nexus-simple v0.5.0` Fused `addmm_` Outlier Kernels & Cached Double-Quant Scales:** Faster per-step DiT execution across all quantized profiles.

## What was added in 0.4.0

- **Salient-Channel FP16 Outlier-Protected `.nxsb` Slabs (`outlier_cols` / `:hq`):** Supports `nexus-simple` v0.4.0 `PackedLinear` FP16 outlier residual buffers (`outlier_idx`, `outlier_w`) in `.nxsb` slabs while maintaining 100% backwards compatibility with existing v2 `.nxsb` caches.
- **2-bit (`nf2` / `ternary`), 3-bit (`nf3`), 4-bit (`nf4`), and 8-bit (`fp8` / `int8`) Bridge Support:** `quantize_module_to_device` now supports the full 2/3/4/8-bit codec spectrum with automatic salient-channel protection.
- **$C^1$-Smooth Raised-Cosine Region & Inpaint Transitions (`raised_cosine_feather_np`):** Eliminates piecewise-linear Mach-band edges on rectangular, elliptical, and semantic masked edits ($w(t) = \frac{1}{2}(1 - \cos(\pi t))$) while preserving exact `0.0` pixel drift outside the outer mask boundary.

## What was added in 0.3.0

- **Persistent 4-bit Qwen3 `.nxsb` text-encoder slab (`2.63 GB` on SSD):** First run quantizes and caches Qwen3 as an NF4+DQ `.nxsb` slab (`2.63 GB` vs `~8.0 GB` BF16). Every subsequent cold prompt hydrates directly via `init_empty_weights()` + zero-copy `MappedSlab`, cutting cold prompt encoding from `~34 s` → **`~6.5 s`** and peak cold-prompt RAM Working Set from `~9.0 GB` → **`2.67 GB`** (`3.45 GB` in `nano`, strictly `< 4 GB`).
- **Zero-autotune VRAM elimination (`cudnn_benchmark=False`):** Cuts peak VRAM in `ultra` from `14.55 GB` → **`4.81 GB`** (**3× lower**), `fp8`/`max_speed` to **`7.88 GB`**, and `nano` down to **`1.25 GB`** peak VRAM (`0.53 GB` allocated).
- **Independent `max_vram_gb` & `max_ram_gb` controls + SSD cache management:** Set independent memory caps via `NexusImage(max_vram_gb=..., max_ram_gb=...)` or DSL (`spec="ultra:vram6g:ram4g"`), and inspect or reclaim `.nxsb` slabs with `NexusImage.cache_stats()` and `NexusImage.prune_cache(keep_latest=...)`.
- **5.8× smaller SSD runtime footprint:** Combined `nano`/`ultra` transformer (`3.09 GB`) + Qwen3 text encoder (`2.63 GB`) slabs total **`5.72 GB`** on SSD vs `~33 GB` original weights.
- **Fused FP8 QKV & SwiGLU + TaylorSeer FBCache + extensible hooks:** Automatic 34-block FP8 QKV & SwiGLU fusion, 1st-order TaylorSeer first-block residual caching, `register_post_hook()`, `register_mode()`, `ReferenceBank`, and dual-scale micro-detail enhancement.

## Verified Z-Image-Turbo Cold-Prompt Benchmarks (`6.15B` / ~33 GB on disk, `RTX 4060 Ti 16GB`, `768×768`, `mode="photo"`)

Every row below is a **brand-new cold prompt** (fresh Qwen3 prompt encoding + diffusion + VAE decode):

| Spec / Mode | Gen Time | Cold Prompt Enc | Full Cold Wall | VRAM (`alloc / peak`) | RAM (`WS / peak WS`) | SSD Slabs (`DiT + TE`) |
|---|---:|---:|---:|---:|---:|---:|
| `spec="nano"` (9 steps, `≤4 GB`) | **18.91 s** | **6.55 s** | **35.85 s** | **0.53 / 1.25 GB** | **3.39 / 3.45 GB** | **5.72 GB** (`3.09 + 2.63`) |
| `spec="ultra"` (9 steps, 3-bit) | **11.56 s** | **6.41 s** | **34.49 s** | **3.28 / 4.81 GB** | **0.63 / 2.67 GB** | **5.72 GB** (`3.09 + 2.63`) |
| `spec="fp8"` (9 steps, Ada FP8) | **10.01 s** | **6.79 s** | **39.55 s** | **6.36 / 7.88 GB** | **0.63 / 2.67 GB** | **8.79 GB** (`6.16 + 2.63`) |
| `spec="max_speed"` (5 steps) | **6.53 s** | **7.57 s** | **37.92 s** | **6.36 / 7.88 GB** | **0.63 / 2.67 GB** | **8.79 GB** (`6.16 + 2.63`) |

*(Warm repeat runs with cached prompt & fused FP8 kernels run at `4.54 s` for `max_speed` and `7.05 s` for `fp8`.)*

## Z-Image-Turbo generation and editing

The lightweight API loads a local Z-Image-Turbo model, uses a named resource profile, and can condition generation on a base image and one or more references. Local edits can use a mask or normalized bounding box and preserve surrounding context.

```python
from nexus_image import NexusImage

image = NexusImage(
    spec="nano",                # compact v0.2.2 spec: "nano" (<=4GB), "fp8", "fp8:5s", or "auto"
    mode="photo",
    model_dir="./models/Z-Image-Turbo",
)

result = image.draw(
    "A red fox in a snowy pine forest at dusk",
    "./out/fox.png",
    size=(768, 768),
    refs="./references/",
    seed=42,
    detail_enhance=0.2,
    grade="photoreal_film",
    optics=True,
)

edited = image.edit(
    "./out/fox.png",
    "Add a small brass lantern hanging from the nearest branch",
    "./out/fox_lantern.png",
    area=(0.10, 0.08, 0.48, 0.55),
    refs=["./references/lantern.png"],
    mode="detail_swap",
)
```

`draw()` and `edit()` return a result dictionary with output paths and run metadata. Model files are loaded from `model_dir`; install a PyTorch build compatible with your accelerator for GPU inference.

## Profiles and modes

Resource profiles configure quantization, slab chunking, offload behavior, and default steps. Available presets include `zero`, `fp8`, `nano`, `stream_fp8`, `mixed`, `eco`, `turbo`, `max_speed`, `ultra`, and `extreme`; `auto` chooses a preset from detected hardware. The low-memory profiles cap VRAM and RAM at 4 GB. You can override profile settings when constructing `NexusImage`.

Task modes set prompt and edit defaults: `photo`, `portrait`, `cinema`, `anime`, `concept`, `product`, `sketch`, `detail_swap`, `relight`, `style_transfer`, and `upscale_refine`, in addition to `default`. Use `register_mode(name, prompt_suffix, ...)` to add a custom mode.

Reference images may be supplied as a single path, a folder, a sequence of paths, or image objects. Edit regions can be specified with a mask or a normalized `(left, top, right, bottom)` area.

`NexusImage.hardware()` reports GPU/RAM/bus topology and the active profile. `NexusImage.models(root)` scans a local model directory, and `NexusImage.history()` lists recent generation/edit lineage stored in the memory-backed cache.

## Procedural pipeline and continuity tools

The extension API remains available for staged silhouette → shadows → paint rendering, style grading, micro-experts, scene rigs, and continuity operations. It supports region edits, canvas extension, image refinement, and series anchors stored through `NexusMemory`.

```python
from nexus_simple import NexusMemory
from nexus_image import attach_nexus_image

with NexusMemory(save_dir="./memory", embed_provider="hash_offline", use_bpcn=False) as memory:
    visual = attach_nexus_image(memory)
    base = visual.generate_image(
        "Barn owl perched on a winter branch at night",
        output_dir="./out",
        stem="owl",
        style="cinematic_oil",
        save_phases=True,
        use_llm=False,
    )
    edited = visual.edit_region(
        anchor_id="active",
        prompt="A glowing lantern on the left",
        bbox=(0.04, 0.35, 0.30, 0.72),
        output_dir="./out",
        stem="owl_with_lantern",
    )
```

The procedural extension and the Z-Image-Turbo API are separate workflows. The extension API provides its built-in renderer; the `NexusImage` facade runs the local model bridge.

## Install from this repository

The repository keeps the two projects on separate branches. Clone each branch into its own directory when using both:

```bash
git clone --branch nexus-simple --single-branch https://github.com/R3zeProjects/nexus.git nexus-simple
git clone --branch nexus-image --single-branch https://github.com/R3zeProjects/nexus.git nexus-image

python -m pip install -e ./nexus-simple
python -m pip install -e "./nexus-image[torch]"
```

Install a PyTorch build that matches your CUDA or other supported accelerator. Download or configure the Z-Image-Turbo model separately and pass its directory as `model_dir`.

## CLI

The extension CLI provides inspection and procedural rendering commands:

```bash
python -m nexus_image rigs
python -m nexus_image experts
python -m nexus_image styles
python -m nexus_image image "Northern lights over a snowy pine lake" --style cinematic_oil --phases
python -m nexus_image edit ./out/owl.png --bbox 0.05 0.35 0.30 0.75 --prompt "lantern" --out ./out/edit.png
python -m nexus_image extend ./out/owl.png --direction right --expand-ratio 0.5 --out ./out/panorama.png
```

For the model-backed API, use `NexusImage.draw()` and `NexusImage.edit()` from Python.
