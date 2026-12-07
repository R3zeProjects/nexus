# nexus-image

**Version 0.2.2** · MIT · Python 3.10+

`nexus-image` is the visual generation and editing project in the Nexus repository. It connects a local Z-Image-Turbo model to reference images, image-editing context, and compact resource specs (`spec="nano"`, `spec="fp8:5s"`). The package combines a zero-copy `.nxsb` model bridge with a procedural visual pipeline and optional `nexus-simple` memory integration.

## What's new in 0.2.2

- **Compact `spec=` API:** `NexusImage`, `draw()`, and `edit()` accept compact DSL specs like `spec="nano"`, `spec="fp8:5s"`, or `spec="3b:dq:stream:4g"` (fully backwards-compatible with `profile=` and overrides).
- **Fused FP8 QKV & SwiGLU + TaylorSeer FBCache:** automatically fuses all 34 attention QKV projections (`fuse_fp8_qkv`) and 34 SwiGLU blocks (`fuse_fp8_swiglu`) into single Ada/Hopper FP8 Tensor Core GEMMs alongside 1st-order TaylorSeer first-block residual caching.
- **Zero-copy `.nxsb` v2 slabs & RAM compression across all modes:** compact `.meta.json` v2 metadata, zero-copy slab streaming (`copy=False`, `prefetch=False`), and periodic 512 MB working-set trimming cut private RAM in `fp8`/`max_speed` by **7.8×** (`12.22 GB → 1.56 GB`, peak Working Set `1.70 GB`) while `nano` runs strictly inside `≤ 4 GB` VRAM and `≤ 4 GB` RAM (`0.53 GB` alloc / `2.14 GB` peak VRAM, `1.43 GB` private RAM).
- **Extensible post-processing hooks:** `register_post_hook(name, fn)` plugs custom post-filters into `draw()` / `edit()` without modifying core pipelines.
- **Quantized slabs & finishing:** NF4/NF3 Quad-LUTs, `double_quant` scales, ALS MSE scale refinement, outlier-aware sensitivity, 12 task modes (`register_mode()`), `ReferenceBank` (paths/folders/arrays), `Qwen3` 4-bit VRAM guard, and dual-scale edge-preserving micro-detail enhancement.

## Verified Z-Image-Turbo Benchmarks (`6.15B` / ~33 GB on disk, `RTX 4060 Ti`, `768×768`, `mode="photo"`)

| Spec / Mode | Gen Time (`gen_ms`) | Step Speed | VRAM (`alloc / peak`) | RAM (`private / peak WS`) | Sharpness |
|---|---:|---:|---:|---:|---:|
| `spec="nano"` (9 steps, `≤4 GB`) | **12.87 s** | 0.81 it/s | **0.53 / 2.14 GB** | **1.43 / 3.49 GB** | 0.01381 |
| `spec="fp8"` (9 steps, warm) | **7.05 s** | **1.56 it/s** | 6.36 / 7.88 GB | **1.56 / 1.70 GB** | 0.01242 |
| `spec="max_speed"` (5 steps) | **4.54 s** | **1.55 it/s** | 6.36 / 7.88 GB | **1.56 / 1.70 GB** | 0.01340 |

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
