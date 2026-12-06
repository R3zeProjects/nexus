# nexus-image

**Version 0.1.2** · MIT · Python 3.10+

`nexus-image` is the visual generation and editing project in the Nexus repository. It extends the SVYAZ idea of connecting models with useful context while keeping resource use configurable. The package combines a local Z-Image-Turbo bridge with a procedural visual pipeline and optional `nexus-simple` memory integration.

## What's new in 0.1.2

- **NF4 and NF3 model slabs** for quantized diffusion inference, with resource presets for memory and speed trade-offs.
- **Twelve task modes** for image generation and edits: `default`, `photo`, `portrait`, `cinema`, `anime`, `concept`, `product`, `sketch`, `detail_swap`, `relight`, `style_transfer`, and `upscale_refine`.
- **ReferenceBank** accepts reference images from paths, folders, arrays, and image objects to guide generation and edits.
- **Qwen3 VRAM guard:** when CUDA memory is shared with the diffusion model, the bridge can load Qwen3 using 4-bit NF4 quantization.
- **Convenience API:** `NexusImage`, `draw()`, and `edit()` expose generation and localized editing without setting up the larger extension pipeline.

## Z-Image-Turbo generation and editing

The lightweight API loads a local Z-Image-Turbo model, uses a named resource profile, and can condition generation on a base image and one or more references. Local edits can use a mask or normalized bounding box and preserve surrounding context.

```python
from nexus_image import NexusImage

image = NexusImage(
    profile="ultra",            # NF3 profile for a smaller model footprint
    mode="photo",
    model_dir="./models/Z-Image-Turbo",
)

result = image.draw(
    "A red fox in a snowy pine forest at dusk",
    "./out/fox.png",
    size=(768, 768),
    refs="./references/",
    seed=42,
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

Resource profiles configure quantization, slab chunking, offload behavior, and default steps. Available presets are `zero`, `mixed`, `eco`, `turbo`, `max_speed`, `ultra`, and `extreme`. You can override profile settings when constructing `NexusImage`.

Task modes set prompt and edit defaults: `photo`, `portrait`, `cinema`, `anime`, `concept`, `product`, `sketch`, `detail_swap`, `relight`, `style_transfer`, and `upscale_refine`, in addition to `default`.

Reference images may be supplied as a single path, a folder, a sequence of paths, or image objects. Edit regions can be specified with a mask or a normalized `(left, top, right, bottom)` area.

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
