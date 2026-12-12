# Rewriting, memory and image checks

Use the matching redesigned nexus-simple. The procedural path requires NumPy and
Pillow only. Start a local llama-server with --alias local-model, then run:

    python verify_pipeline.py --endpoint http://127.0.0.1:8080

Two real LLM calls drive a procedural render and an edit. The test reopens both
PNGs and rejects any changed RGB pixel outside the selected 64x64 region or zero
edits inside it. Images use a temporary directory. This is not a diffusion test.

ImageRewritingPipeline accepts a caller-owned text engine. Use render(request,
renderer, "out.png", ...) with an explicit NexusImage facade or the procedural
extension returned by attach_nexus_image(memory). A local edit needs base_image
and exactly one of area or mask. Pass the original dimensions to the heavy
renderer: its lock is relative to the resized RGB base. Required tags and visual
style use a prompt budget rather than silently truncating the subject.

For a separate GPU check, first stop large LLM processes. Use a local
Z-Image-Turbo Diffusers folder, Torch with CUDA, compatible Diffusers with ZImage
and ZImageInpaint pipelines, Transformers, Accelerate, psutil and nvidia-smi.

    python verify_zimage.py --model-dir PATH_TO_Z_IMAGE_TURBO --output NEW_DIRECTORY

No automatic download or procedural fallback. This writes base.png, edit.png and
image-check.json on success. A zero exit checks that a real edit took place,
the exterior is unchanged, and the sampled 2/4 GiB VRAM/RAM reserves held.
Inspect appearance and content manually. The CUDA allocator fraction is
process-wide; use a dedicated process. max_ram_gb is a planning input, not a
hard operating-system limit. Telemetry may miss short peaks. No performance
or quality claim is supported until the optional local GPU test is run.
