# nexus-image

**Version 0.1.11** · MIT · Python 3.10+

`nexus-image` is the visual generation and editing project in the Nexus repository. It connects a local Z-Image-Turbo model to reference images, image-editing context, and configurable resource profiles. The package combines a model bridge with a procedural visual pipeline and optional `nexus-simple` memory integration.

## What's new in 0.1.11

- **Low-memory model streaming:** asynchronous double-buffered block loading and zero-copy `MappedSlab` memory mapping reduce full-model residency. `nano` and `stream_fp8` presets enforce 4 GB VRAM and RAM budgets.
- **FP8 E4M3 acceleration:** supported GPUs can use FP8 slabs, fused SwiGLU blocks, and cached block activations.
- **FBCache and TaylorSeer:** cache first-block residuals to skip repeated deep DiT work and extrapolate cached trajectories between steps.
- **Quantized slabs:** NF4/NF3, double-quantized scales, MSE scale refinement, and outlier-aware sensitivity remain available alongside FP8.
- **Attention and VAE memory paths:** TF32/BF16 fast math, memory-efficient attention, and configurable VAE tiling/slicing reduce pressure during inference.
- **Twelve task modes** for image generation and edits: `default`, `photo`, `portrait`, `cinema`, `anime`, `concept`, `product`, `sketch`, `detail_swap`, `relight`, `style_transfer`, and `upscale_refine`.
- **ReferenceBank** accepts reference images from paths, folders, arrays, and image objects to guide generation and edits.
- **Qwen3 VRAM guard:** when CUDA memory is shared with the diffusion model, the bridge can load Qwen3 using 4-bit NF4 quantization.
- **Automatic hardware profile:** `profile="auto"` selects a resource preset from available hardware; `hardware()` reports detected topology and the active profile.
- **Image finishing controls:** `detail_enhance`, `grade`, and `optics` add micro-detail, color grading, camera optics, and depth of field. Local edits support feathered masks.
- **VRAM controls:** configure VAE tiling/slicing and MSE-optimized quantization scales for larger models or constrained devices.
- **Model and lineage tools:** scan local model folders with `models()` and inspect recent generated/edited outputs with `history()`.
- **Custom task modes:** register reusable prompt, mask, strength, step, and reference-blend presets with `register_mode()`.
- **Convenience API:** `NexusImage`, `draw()`, and `edit()` expose generation and localized editing without setting up the larger extension pipeline.

## Z-Image-Turbo generation and editing

The lightweight API loads a local Z-Image-Turbo model, uses a named resource profile, and can condition generation on a base image and one or more references. Local edits can use a mask or normalized bounding box and preserve surrounding context.

```python
from nexus_image import NexusImage

image = NexusImage(
    profile="auto",             # hardware-aware profile; use "ultra" to force NF3
    mode="photo",
    model_dir="./models/Z-Image-Turbo",
    mse_scale_opt=True,
    vae_tiling=True,
    vae_slicing=True,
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
