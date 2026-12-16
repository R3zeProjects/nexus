"""Ultra-simple high-level API for NexusImage (default: zero-regym) with task modes & multi-reference support.

Examples:
    from nexus_image import NexusImage, draw, edit, IMAGE_MODES

    # 1. One-line generation (default: zero-regym)
    draw("Fluffy orange tabby cat on a windowsill", "cat.png")

    # 2. Task-specific modes + compression profiles ("zero", "mixed", "eco", "ultra", "extreme", "max-speed")
    draw("Black cat in neon rain", "cat_cinema.png", mode="cinema", profile="ultra")

    # 3. Base reference image + array OR folder of reference images
    draw("Cat in new style", "out.png", base_ref="cat.png", refs=["ref1.png", "ref2.png"], mode="style_transfer")
    draw("Cat relit", "out2.png", base_ref="cat.png", refs=r"C:\\refs_folder", mode="relight")

    # 4. Single-detail edit (100% locked outside area + automatic NexusMemory context recall + optional refs)
    edit("cat.png", "emerald green velvet bow", "cat_green.png", area=(0.28, 0.40, 0.68, 0.72), refs=["velvet_ref.png"])
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .heavy_bridge import DEFAULT_SLAB_CACHE_DIR, NexusPromptEmbedCache, resolve_resource_profile
from .model_profiler import scan_model_zoo
from .z_image_backend import (
    DEFAULT_Z_IMAGE_DIR,
    generate_with_z_image_turbo,
    refine_tiles_with_z_image_turbo,
)


@dataclass(frozen=True)
class ImageModePreset:
    name: str
    prompt_suffix: str
    default_strength: float = 0.65
    default_steps: int | None = None
    mask_shape: str = "ellipse"
    ref_blend: float = 0.22
    default_detail_enhance: float = 0.0


IMAGE_MODES: dict[str, ImageModePreset] = {
    "default": ImageModePreset("default", ""),
    "photo": ImageModePreset("photo", "photorealistic, natural lighting, crisp 85mm lens optics, fine micro-detail", default_detail_enhance=0.18),
    "portrait": ImageModePreset("portrait", "studio portrait photography, shallow depth of field, sharp eyes, natural skin and fur texture", default_detail_enhance=0.14),
    "cinema": ImageModePreset("cinema", "cinematic 35mm film still, dramatic rim lighting, rich shadows, anamorphic depth", default_detail_enhance=0.16),
    "anime": ImageModePreset("anime", "high-detail anime illustration, crisp clean linework, vibrant cel shading, expressive lighting", default_detail_enhance=0.12),
    "concept": ImageModePreset("concept", "masterpiece digital concept art, painterly brushwork, atmospheric perspective, epic composition", default_detail_enhance=0.12),
    "product": ImageModePreset("product", "commercial studio product photography, clean softbox lighting, crisp reflections, ultra-sharp focus", default_detail_enhance=0.20),
    "sketch": ImageModePreset("sketch", "clean architectural ink and graphite sketch, crisp line drawing, subtle cross-hatching", default_steps=5, default_detail_enhance=0.15),
    "detail_swap": ImageModePreset("detail_swap", "seamless natural integration matching original lighting and perspective", default_strength=0.80, mask_shape="ellipse", ref_blend=0.28),
    "relight": ImageModePreset("relight", "consistent subject geometry with transformed atmospheric lighting and color grading", default_strength=0.48, ref_blend=0.35),
    "style_transfer": ImageModePreset("style_transfer", "preserving composition and subject while adopting reference artistic medium and palette", default_strength=0.58, ref_blend=0.35),
    "upscale_refine": ImageModePreset("upscale_refine", "ultra-crisp high-frequency micro-detail, sharp texture refinement, zero artifacts", default_strength=0.32, default_steps=9, ref_blend=0.15, default_detail_enhance=0.26),
}


def resolve_image_mode(mode: str | None = None) -> ImageModePreset:
    key = (mode or "default").strip().lower().replace("-", "_").replace(" ", "_")
    if key not in IMAGE_MODES:
        raise ValueError(f"Unknown image mode {mode!r}; expected one of {sorted(IMAGE_MODES)}")
    return IMAGE_MODES[key]


def register_mode(
    name: str,
    prompt_suffix: str,
    *,
    default_strength: float = 0.65,
    default_steps: int | None = None,
    mask_shape: str = "ellipse",
    ref_blend: float = 0.22,
) -> ImageModePreset:
    """Register a custom task mode preset for ``NexusImage``, ``draw``, and ``edit``."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    preset = ImageModePreset(
        name=key,
        prompt_suffix=str(prompt_suffix),
        default_strength=float(default_strength),
        default_steps=default_steps,
        mask_shape=str(mask_shape),
        ref_blend=float(ref_blend),
    )
    IMAGE_MODES[key] = preset
    return preset


def _tile_positions(total: int, tile: int, min_overlap: int = 96) -> list[int]:
    if total <= tile:
        return [0]
    stride = max(1, tile - min_overlap)
    n_tiles = max(2, int((total - tile + stride - 1) // stride) + 1)
    step = (total - tile) / float(n_tiles - 1)
    pos = [int(round(i * step)) for i in range(n_tiles)]
    pos[-1] = total - tile
    return pos


def _raised_cosine_tile_weight(h: int, w: int, feather: int = 96):
    import numpy as np

    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    fy = min(feather, h // 3)
    fx = min(feather, w // 3)
    if fy > 1:
        ramp_y = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fy, dtype=np.float32)))
        wy[:fy] = ramp_y
        wy[-fy:] = ramp_y[::-1]
    if fx > 1:
        ramp_x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fx, dtype=np.float32)))
        wx[:fx] = ramp_x
        wx[-fx:] = ramp_x[::-1]
    return np.outer(wy, wx)[..., None]


def _anchor_tile_tone(refined_f32, base_f32, strength: float = 0.65):
    """Align per-tile mean/std gently to the upscaled Stage-1 base to prevent exposure seams."""
    import numpy as np

    if strength <= 0.0:
        return refined_f32
    ref_mean = refined_f32.mean(axis=(0, 1), keepdims=True)
    ref_std = refined_f32.std(axis=(0, 1), keepdims=True) + 1e-4
    base_mean = base_f32.mean(axis=(0, 1), keepdims=True)
    base_std = base_f32.std(axis=(0, 1), keepdims=True) + 1e-4
    scale = np.clip(base_std / ref_std, 0.78, 1.28)
    matched = (refined_f32 - ref_mean) * scale + base_mean
    return np.clip(refined_f32 * (1.0 - strength) + matched * strength, 0.0, 1.0)


def _parse_size(size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, (tuple, list)):
        return int(size[0]), int(size[1])
    s = int(size)
    return s, s


class NexusImage:
    """Minimal, ergonomic facade over NexusImage + NexusSimple heavy diffusion acceleration."""

    def __init__(
        self,
        profile: str = "zero",
        *,
        spec: str | None = None,
        mode: str = "default",
        max_vram_gb: float | None = None,
        max_ram_gb: float | None = None,
        model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
        cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR,
        use_slab_cache: bool = True,
        **overrides: Any,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.cache_dir = Path(cache_dir)
        self.use_slab_cache = bool(use_slab_cache)
        self.mode_name = str(mode)
        self.overrides = dict(overrides)
        if max_vram_gb is not None:
            self.overrides["max_vram_gb"] = float(max_vram_gb)
        if max_ram_gb is not None:
            self.overrides["max_ram_gb"] = float(max_ram_gb)
        eff_spec = spec if spec is not None else profile
        if str(eff_spec).strip().lower() == "auto":
            from nexus_simple.runtimes.packed_layers import auto_profile

            self.config = auto_profile(**self.overrides)
            self.profile_name = self.config.name
        else:
            self.config = resolve_resource_profile(eff_spec, **self.overrides)
            self.profile_name = str(eff_spec)
        self.mode_preset = resolve_image_mode(mode)

    def hardware(self) -> dict[str, Any]:
        """Inspect local GPU/RAM/bus topology via ``nexus_simple.detect_bus_topology`` and active profile."""
        from nexus_simple.runtimes.bus_io import detect_bus_topology

        return {
            "topology": detect_bus_topology(),
            "active_profile": self.config.name,
            "quant_mode": self.config.quant_mode,
            "quant_bits": self.config.quant_bits,
            "group_size": self.config.group_size,
        }

    def models(self, root: str | Path = r"G:\mdels") -> dict[str, Any]:
        """Scan local model zoo (diffusion models, VAEs, LoRAs, depth models) via ``model_profiler``."""
        return scan_model_zoo(root)

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent generation and edit lineage stored in ``NexusMemory``."""
        cache = NexusPromptEmbedCache(self.cache_dir)
        try:
            return cache.list_generations(limit=limit)
        finally:
            cache.close()

    def cache_stats(self) -> dict[str, Any]:
        """Return SSD disk usage statistics for cached ``.nxsb`` weight slabs."""
        from .heavy_bridge import slab_cache_stats

        return slab_cache_stats(self.cache_dir)

    def prune_cache(self, keep_latest: int = 2) -> dict[str, Any]:
        """Reclaim SSD space by pruning older unused ``.nxsb`` slabs."""
        from .heavy_bridge import prune_slab_cache

        return prune_slab_cache(self.cache_dir, keep_latest=keep_latest)

    def use(self, profile: str | None = None, *, mode: str | None = None, **overrides: Any) -> "NexusImage":
        """Switch resource profile (``zero``|``mixed``|``eco``|``ultra``|``extreme``|``max-speed``) or task mode."""
        if profile is not None:
            self.profile_name = str(profile)
        if overrides:
            self.overrides.update(overrides)
        self.config = resolve_resource_profile(self.profile_name, **self.overrides)
        if mode is not None:
            self.mode_name = str(mode)
            self.mode_preset = resolve_image_mode(mode)
        return self

    def draw(
        self,
        prompt: str,
        output: str | Path,
        *,
        mode: str | None = None,
        base_ref: str | Path | Any | None = None,
        refs: str | Path | Sequence[str | Path | Any] | None = None,
        strength: float | None = None,
        ref_blend: float | None = None,
        size: int | tuple[int, int] = 768,
        steps: int | None = None,
        seed: int = 42,
        detail_enhance: float | None = None,
        grade: str | None = None,
        optics: bool = False,
        guidance_scale: float = 0.0,
    ) -> dict[str, Any]:
        """Generate an image from text (optionally guided by ``base_ref``, ``refs``, and native post-processing)."""
        w, h = _parse_size(size)
        preset = resolve_image_mode(mode) if mode is not None else self.mode_preset
        full_prompt = f"{prompt}, {preset.prompt_suffix}" if preset.prompt_suffix else prompt
        eff_steps = (
            int(steps)
            if steps is not None
            else (int(preset.default_steps) if preset.default_steps is not None else int(self.config.default_steps))
        )
        eff_strength = float(strength) if strength is not None else float(preset.default_strength)
        eff_blend = float(ref_blend) if ref_blend is not None else float(preset.ref_blend)
        eff_detail = float(detail_enhance) if detail_enhance is not None else float(preset.default_detail_enhance)
        return generate_with_z_image_turbo(
            full_prompt,
            model_dir=self.model_dir,
            output_path=output,
            width=w,
            height=h,
            steps=eff_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            base_image=base_ref,
            references=refs,
            ref_blend=eff_blend,
            detail_enhance=eff_detail,
            grade=grade,
            optics=optics,
            strength=eff_strength,
            profile=self.profile_name,
            quant_bits=self.overrides.get("quant_bits"),
            quant_mode=self.overrides.get("quant_mode"),
            group_size=self.overrides.get("group_size"),
            io_chunk_bytes=self.overrides.get("io_chunk_bytes"),
            min_numel=self.overrides.get("min_numel"),
            mse_scale_opt=self.overrides.get("mse_scale_opt"),
            vae_offload=self.overrides.get("vae_offload"),
            vae_tiling=self.overrides.get("vae_tiling"),
            vae_slicing=self.overrides.get("vae_slicing"),
            allow_tf32=self.overrides.get("allow_tf32"),
            max_vram_gb=self.overrides.get("max_vram_gb"),
            max_ram_gb=self.overrides.get("max_ram_gb"),
            cache_dir=self.cache_dir,
            use_slab_cache=self.use_slab_cache,
        )

    def draw_4k(
        self,
        prompt: str,
        output: str | Path,
        *,
        mode: str | None = None,
        refs: str | Path | Sequence[str | Path | Any] | None = None,
        tile_prompt: str | None = None,
        target_size: tuple[int, int] = (3840, 2160),
        base_size: tuple[int, int] | None = None,
        tile_size: int = 768,
        min_overlap: int = 112,
        tile_strength: float = 0.30,
        tone_anchor: float = 0.70,
        steps: int | None = None,
        seed: int = 42,
        detail_enhance: float = 0.14,
        grade: str | None = None,
        optics: bool = False,
        guidance_scale: float = 0.0,
    ) -> dict[str, Any]:
        """Seam-free 2-stage tiled 4K generation inside O(1) VRAM (works at <= 3.0 GB VRAM)."""
        import tempfile
        import time
        import numpy as np
        from PIL import Image
        from .generative_diffusion import apply_detail_micro_enhance_np

        target_w, target_h = int(target_size[0]), int(target_size[1])
        if min(target_w, target_h) < 512:
            raise ValueError("target_size must be at least 512px per side")
        if base_size is None:
            scale = min(1.0, (525000.0 / float(target_w * target_h)) ** 0.5)
            bw = max(512, int(round((target_w * scale) / 32.0)) * 32)
            bh = max(512, int(round((target_h * scale) / 32.0)) * 32)
            base_size = (bw, bh)
        else:
            base_size = (int(base_size[0]), int(base_size[1]))

        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        t_all = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="nexus-4k-") as td:
            td_path = Path(td)
            base_path = td_path / "base.png"
            t_s1 = time.perf_counter()
            s1_meta = self.draw(
                prompt,
                base_path,
                mode=mode,
                refs=refs,
                size=base_size,
                steps=steps,
                seed=seed,
                detail_enhance=0.0,
                grade=None,
                optics=False,
                guidance_scale=guidance_scale,
            )
            stage1_s = time.perf_counter() - t_s1

            t_s2 = time.perf_counter()
            base_up = Image.open(base_path).convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
            xs = _tile_positions(target_w, tile_size, min_overlap=min_overlap)
            ys = _tile_positions(target_h, tile_size, min_overlap=min_overlap)
            acc = np.zeros((target_h, target_w, 3), dtype=np.float32)
            wacc = np.zeros((target_h, target_w, 1), dtype=np.float32)
            feather = max(48, min_overlap)
            weight = _raised_cosine_tile_weight(tile_size, tile_size, feather=feather)

            refine_prompt = tile_prompt if tile_prompt is not None else prompt
            preset = resolve_image_mode(mode) if mode is not None else self.mode_preset
            full_refine_prompt = f"{refine_prompt}, {preset.prompt_suffix}" if preset.prompt_suffix else refine_prompt
            eff_steps = (
                int(steps)
                if steps is not None
                else (int(preset.default_steps) if preset.default_steps is not None else int(self.config.default_steps))
            )
            coords: list[tuple[int, int]] = [(x, y) for y in ys for x in xs]
            crops: list[Any] = [base_up.crop((x, y, x + tile_size, y + tile_size)) for x, y in coords]
            refined_imgs, tile_meta = refine_tiles_with_z_image_turbo(
                full_refine_prompt,
                crops,
                model_dir=self.model_dir,
                tile_size=tile_size,
                steps=eff_steps,
                guidance_scale=guidance_scale,
                seed=int(seed),
                strength=float(tile_strength),
                profile=self.profile_name,
                quant_bits=self.overrides.get("quant_bits"),
                quant_mode=self.overrides.get("quant_mode"),
                group_size=self.overrides.get("group_size"),
                io_chunk_bytes=self.overrides.get("io_chunk_bytes"),
                min_numel=self.overrides.get("min_numel"),
                mse_scale_opt=self.overrides.get("mse_scale_opt"),
                vae_offload=self.overrides.get("vae_offload"),
                vae_tiling=self.overrides.get("vae_tiling"),
                vae_slicing=self.overrides.get("vae_slicing"),
                allow_tf32=self.overrides.get("allow_tf32"),
                max_vram_gb=self.overrides.get("max_vram_gb"),
                max_ram_gb=self.overrides.get("max_ram_gb"),
                cache_dir=self.cache_dir,
                use_slab_cache=self.use_slab_cache,
            )
            for (x, y), crop_im, refined_im in zip(coords, crops, refined_imgs):
                crop_f32 = np.asarray(crop_im, dtype=np.float32) / 255.0
                refined_f32 = np.asarray(refined_im.convert("RGB"), dtype=np.float32) / 255.0
                refined_f32 = _anchor_tile_tone(refined_f32, crop_f32, strength=float(tone_anchor))
                acc[y : y + tile_size, x : x + tile_size] += refined_f32 * weight
                wacc[y : y + tile_size, x : x + tile_size] += weight

            merged = np.clip(acc / np.maximum(wacc, 1e-6), 0.0, 1.0)
            if detail_enhance > 0.0:
                merged = apply_detail_micro_enhance_np(merged, strength=float(detail_enhance))
            if grade:
                from .style_engine import apply_style_grading_np

                merged = apply_style_grading_np(merged, grade)
            if optics:
                from .photoreal import apply_photoreal_camera_optics

                merged = apply_photoreal_camera_optics(merged)
            final_im = Image.fromarray((np.clip(merged, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")
            final_im.save(out_path, compress_level=3)
            stage2_s = time.perf_counter() - t_s2

        return {
            "output_path": str(out_path),
            "size": (target_w, target_h),
            "base_size": base_size,
            "tile_size": tile_size,
            "tiles": len(xs) * len(ys),
            "grid": (len(xs), len(ys)),
            "stage1_s": round(stage1_s, 2),
            "stage2_s": round(stage2_s, 2),
            "total_s": round(time.perf_counter() - t_all, 2),
            "profile": self.profile_name,
            "stage1_meta": s1_meta,
            "stage2_meta": tile_meta,
        }

    def edit(
        self,
        image: str | Path | Any,
        prompt: str,
        output: str | Path,
        *,
        area: Sequence[float] | None = None,
        mask: str | Path | Any | None = None,
        refs: str | Path | Sequence[str | Path | Any] | None = None,
        mode: str | None = None,
        mask_shape: str | None = None,
        feather_ratio: float = 0.22,
        preserve_context: bool = True,
        strength: float | None = None,
        ref_blend: float | None = None,
        size: int | tuple[int, int] = 768,
        steps: int | None = None,
        seed: int = 77,
        detail_enhance: float = 0.0,
        grade: str | None = None,
        optics: bool = False,
        guidance_scale: float = 0.0,
    ) -> dict[str, Any]:
        """Apply a single localized edit inside ``area`` or ``mask``, preserving context & locking outside pixels."""
        w, h = _parse_size(size)
        preset = resolve_image_mode(mode or "detail_swap")
        eff_steps = (
            int(steps)
            if steps is not None
            else (int(preset.default_steps) if preset.default_steps is not None else int(self.config.default_steps))
        )
        eff_strength = float(strength) if strength is not None else float(preset.default_strength)
        eff_mask_shape = str(mask_shape) if mask_shape is not None else preset.mask_shape
        eff_blend = float(ref_blend) if ref_blend is not None else float(preset.ref_blend)
        return generate_with_z_image_turbo(
            prompt,
            model_dir=self.model_dir,
            output_path=output,
            width=w,
            height=h,
            steps=eff_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            base_image=image,
            references=refs,
            ref_blend=eff_blend,
            mask_image=mask,
            bbox=area,
            mask_shape=eff_mask_shape,
            feather_ratio=feather_ratio,
            preserve_context=preserve_context,
            detail_enhance=detail_enhance,
            grade=grade,
            optics=optics,
            strength=eff_strength,
            profile=self.profile_name,
            quant_bits=self.overrides.get("quant_bits"),
            quant_mode=self.overrides.get("quant_mode"),
            group_size=self.overrides.get("group_size"),
            io_chunk_bytes=self.overrides.get("io_chunk_bytes"),
            min_numel=self.overrides.get("min_numel"),
            mse_scale_opt=self.overrides.get("mse_scale_opt"),
            vae_offload=self.overrides.get("vae_offload"),
            vae_tiling=self.overrides.get("vae_tiling"),
            vae_slicing=self.overrides.get("vae_slicing"),
            allow_tf32=self.overrides.get("allow_tf32"),
            max_vram_gb=self.overrides.get("max_vram_gb"),
            max_ram_gb=self.overrides.get("max_ram_gb"),
            cache_dir=self.cache_dir,
            use_slab_cache=self.use_slab_cache,
        )


def draw(
    prompt: str,
    output: str | Path,
    *,
    profile: str = "zero",
    spec: str | None = None,
    mode: str = "default",
    base_ref: str | Path | Any | None = None,
    refs: str | Path | Sequence[str | Path | Any] | None = None,
    strength: float | None = None,
    size: int | tuple[int, int] = 768,
    steps: int | None = None,
    seed: int = 42,
    detail_enhance: float | None = None,
    grade: str | None = None,
    optics: bool = False,
    max_vram_gb: float | None = None,
    max_ram_gb: float | None = None,
    model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
    cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR,
    **overrides: Any,
) -> dict[str, Any]:
    """One-line image generation with v0.2.3 compact ``spec`` DSL, configurable VRAM/RAM limits, and task modes."""
    return NexusImage(
        profile,
        spec=spec,
        mode=mode,
        max_vram_gb=max_vram_gb,
        max_ram_gb=max_ram_gb,
        model_dir=model_dir,
        cache_dir=cache_dir,
        **overrides,
    ).draw(
        prompt,
        output,
        base_ref=base_ref,
        refs=refs,
        strength=strength,
        size=size,
        steps=steps,
        seed=seed,
        detail_enhance=detail_enhance,
        grade=grade,
        optics=optics,
    )


def draw_4k(
    prompt: str,
    output: str | Path,
    *,
    profile: str = "nano",
    spec: str | None = None,
    mode: str = "photo",
    refs: str | Path | Sequence[str | Path | Any] | None = None,
    tile_prompt: str | None = None,
    target_size: tuple[int, int] = (3840, 2160),
    base_size: tuple[int, int] | None = None,
    tile_size: int = 768,
    min_overlap: int = 112,
    tile_strength: float = 0.30,
    tone_anchor: float = 0.70,
    steps: int | None = None,
    seed: int = 42,
    detail_enhance: float = 0.14,
    grade: str | None = None,
    optics: bool = False,
    max_vram_gb: float | None = 3.0,
    max_ram_gb: float | None = 3.0,
    model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
    cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR,
    **overrides: Any,
) -> dict[str, Any]:
    """One-line seam-free 4K generation in <= 3 GB VRAM (2-stage base + tone-anchored tiled refinement)."""
    return NexusImage(
        profile,
        spec=spec,
        mode=mode,
        max_vram_gb=max_vram_gb,
        max_ram_gb=max_ram_gb,
        model_dir=model_dir,
        cache_dir=cache_dir,
        **overrides,
    ).draw_4k(
        prompt,
        output,
        refs=refs,
        tile_prompt=tile_prompt,
        target_size=target_size,
        base_size=base_size,
        tile_size=tile_size,
        min_overlap=min_overlap,
        tile_strength=tile_strength,
        tone_anchor=tone_anchor,
        steps=steps,
        seed=seed,
        detail_enhance=detail_enhance,
        grade=grade,
        optics=optics,
    )


def edit(
    image: str | Path | Any,
    prompt: str,
    output: str | Path,
    *,
    area: Sequence[float] | None = None,
    mask: str | Path | Any | None = None,
    refs: str | Path | Sequence[str | Path | Any] | None = None,
    mode: str = "detail_swap",
    mask_shape: str | None = None,
    feather_ratio: float = 0.22,
    preserve_context: bool = True,
    strength: float | None = None,
    profile: str = "zero",
    size: int | tuple[int, int] = 768,
    steps: int | None = None,
    seed: int = 77,
    detail_enhance: float = 0.0,
    grade: str | None = None,
    optics: bool = False,
    model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
    cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR,
    **overrides: Any,
) -> dict[str, Any]:
    """One-line single-change masked edit with automatic context recall, optional refs, and 100% locked outside pixels."""
    return NexusImage(profile, model_dir=model_dir, cache_dir=cache_dir, **overrides).edit(
        image,
        prompt,
        output,
        area=area,
        mask=mask,
        refs=refs,
        mode=mode,
        mask_shape=mask_shape,
        feather_ratio=feather_ratio,
        preserve_context=preserve_context,
        strength=strength,
        size=size,
        steps=steps,
        seed=seed,
        detail_enhance=detail_enhance,
        grade=grade,
        optics=optics,
    )
