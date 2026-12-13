"""Global StyleEngine: unifies region-specialized Micro-Expert outputs under cohesive artistic/photoreal styles."""
from __future__ import annotations

from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from nexus_simple.media.math_core import TensorCanvas, clamp

from .generative_diffusion import sample_cascaded_diffusion
from .neural_prior import SpectralTexturePrior
from .photoreal import apply_photoreal_camera_optics

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "photoreal_film": {
        "contrast": 1.04,
        "saturation": 1.05,
        "shadow_tint": (0.96, 0.98, 1.05),
        "highlight_tint": (1.03, 1.01, 0.97),
        "bloom": 0.24,
        "chroma": 0.0009,
        "grain": 0.0032,
        "diffusion_steps": 12,
        "diffusion_strength": 0.72,
    },
    "cinematic_oil": {
        "contrast": 1.12,
        "saturation": 1.14,
        "shadow_tint": (0.92, 0.95, 1.08),
        "highlight_tint": (1.06, 1.01, 0.92),
        "bloom": 0.30,
        "chroma": 0.0011,
        "grain": 0.0040,
        "diffusion_steps": 14,
        "diffusion_strength": 0.80,
    },
    "cyber_neon": {
        "contrast": 1.16,
        "saturation": 1.24,
        "shadow_tint": (0.88, 0.92, 1.12),
        "highlight_tint": (1.04, 0.98, 1.08),
        "bloom": 0.36,
        "chroma": 0.0014,
        "grain": 0.0025,
        "diffusion_steps": 12,
        "diffusion_strength": 0.76,
    },
    "storybook_gouache": {
        "contrast": 1.06,
        "saturation": 1.16,
        "shadow_tint": (0.95, 0.95, 1.06),
        "highlight_tint": (1.04, 1.02, 0.96),
        "bloom": 0.22,
        "chroma": 0.0005,
        "grain": 0.0045,
        "diffusion_steps": 10,
        "diffusion_strength": 0.68,
    },
    "anime_cel": {
        "contrast": 1.14,
        "saturation": 1.22,
        "shadow_tint": (0.92, 0.95, 1.07),
        "highlight_tint": (1.04, 1.02, 0.98),
        "bloom": 0.26,
        "chroma": 0.0004,
        "grain": 0.0012,
        "diffusion_steps": 8,
        "diffusion_strength": 0.52,
    },
    "noir_ink": {
        "contrast": 1.22,
        "saturation": 0.18,
        "shadow_tint": (0.92, 0.94, 0.98),
        "highlight_tint": (1.04, 1.02, 0.98),
        "bloom": 0.20,
        "chroma": 0.0004,
        "grain": 0.0055,
        "diffusion_steps": 10,
        "diffusion_strength": 0.65,
    },
}


def resolve_style_name(spec: dict[str, Any]) -> str:
    """Resolve user-requested or environment-aligned artistic style preset."""
    diff_cfg = spec.get("diffusion") if isinstance(spec.get("diffusion"), dict) else {}
    explicit = str(spec.get("style") or diff_cfg.get("style") or "").strip().lower()
    if explicit in STYLE_PRESETS:
        return explicit
    if explicit in ("painterly", "oil"):
        return "cinematic_oil"
    if explicit in ("fur", "photo", "photoreal"):
        return "photoreal_film"
    env = str((spec.get("environment") or {}).get("preset", "") if isinstance(spec.get("environment"), dict) else (spec.get("environment") or "")).lower()
    if env in ("cyber_city", "night_neon"):
        return "cyber_neon"
    if env in ("sunset", "winter_snow", "forest_day"):
        return "cinematic_oil"
    return "photoreal_film"


def apply_style_grading_np(canvas: TensorCanvas, style_name: str, *, shadow_value_map=None) -> str:
    """Apply split-toned contrast, saturation, and shadow/highlight palette grading in linear canvas space."""
    resolved = style_name if style_name in STYLE_PRESETS else "photoreal_film"
    if _np is None:
        return resolved
    cfg = STYLE_PRESETS[resolved]
    rgb = canvas._arr[..., :3].astype(_np.float32)

    # Luminance-preserving saturation
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    sat = float(cfg["saturation"])
    rgb = lum[..., None] + (rgb - lum[..., None]) * sat

    # Split-tone shadow vs highlight color harmony anchored to Phase-2 shadow value map when available
    val = shadow_value_map if shadow_value_map is not None else lum
    t_hi = _np.clip((val - 0.30) / 0.55, 0.0, 1.0)[..., None]
    sh_t = _np.array(cfg["shadow_tint"], dtype=_np.float32).reshape(1, 1, 3)
    hi_t = _np.array(cfg["highlight_tint"], dtype=_np.float32).reshape(1, 1, 3)
    rgb = rgb * (sh_t * (1.0 - t_hi) + hi_t * t_hi)

    # Gentle S-curve contrast around perceptual midpoint
    contrast = float(cfg["contrast"])
    rgb = _np.clip((rgb - 0.48) * contrast + 0.48, 0.0, 1.0)
    canvas._arr[..., :3] = rgb
    return resolved


def run_style_synthesis(
    canvas: TensorCanvas,
    *,
    spec: dict[str, Any],
    contour_mask,
    depth_norm,
    normals,
    rough_map,
    shadow_value_map,
    eye_lock_mask=None,
    spectral_prior: SpectralTexturePrior | None = None,
    env_cfg: dict[str, Any] | None = None,
    trajectory_dir=None,
    trajectory_stem: str = "diff",
    seed: int = 42,
) -> tuple[TensorCanvas, dict[str, Any]]:
    """Stage 3c: Unified Stylization Pass (Style Color Grading -> Heun Cascaded Diffusion -> Camera Optics)."""
    style_name = resolve_style_name(spec)
    cfg = STYLE_PRESETS[style_name]
    diff_cfg = spec.get("diffusion") if isinstance(spec.get("diffusion"), dict) else {}
    quality = str(spec.get("render_quality", "generative")).strip().lower()
    photo_mode = quality != "pro"
    generative_mode = quality in ("generative", "ddim", "diffusion")

    apply_style_grading_np(canvas, style_name, shadow_value_map=shadow_value_map)

    diff_meta: dict[str, Any] = {"sampler": "style_grade_only", "style": style_name, "steps_executed": 0, "trajectory_paths": []}
    speed_profile = str(spec.get("speed_profile") or diff_cfg.get("speed_profile") or "balanced").strip().lower()
    flow_shift = float(spec.get("flow_shift", diff_cfg.get("flow_shift", 3.0)))
    detail_boost = float(spec.get("detail_boost", diff_cfg.get("detail_boost", 0.24 if speed_profile == "turbo" else 0.0)))
    if bool(diff_cfg.get("enabled", True)) and (generative_mode or str(diff_cfg.get("mode", "")).lower() == "cascaded_ddim"):
        default_steps = 4 if speed_profile == "turbo" else cfg["diffusion_steps"]
        steps = int(diff_cfg.get("ddim_steps", diff_cfg.get("steps", default_steps)))
        strength = float(diff_cfg.get("noise_strength", cfg["diffusion_strength"]))
        default_sampler = "flow_turbo" if speed_profile == "turbo" else "heun"
        canvas, diff_meta = sample_cascaded_diffusion(
            canvas,
            contour_mask=contour_mask,
            depth_map=depth_norm,
            normals=normals,
            rough_map=rough_map,
            steps=steps,
            cfg_scale=float(diff_cfg.get("cfg_scale", 4.5)),
            noise_strength=strength,
            sampler=str(diff_cfg.get("sampler", default_sampler)),
            speed_profile=speed_profile,
            flow_shift=flow_shift,
            detail_boost=detail_boost,
            spectral_prior=spectral_prior,
            eye_lock_mask=eye_lock_mask,
            seed=seed,
            save_trajectory_dir=trajectory_dir,
            trajectory_stem=trajectory_stem,
        )
        diff_meta["style"] = style_name

    if photo_mode:
        env_preset = str((spec.get("environment") or {}).get("preset", "studio") if isinstance(spec.get("environment"), dict) else (spec.get("environment") or "studio")).lower()
        default_haze = 0.03 if env_preset == "studio" else (0.06 if env_preset in ("space", "cosmos") else 0.14)
        haze_col = str((env_cfg or {}).get("horizon_hex") or (env_cfg or {}).get("sky_bot") or ("#16203d" if env_preset in ("night_neon", "cyber_city", "cosmos", "space") else "#9ab4d6"))
        apply_photoreal_camera_optics(
            canvas,
            depth_norm,
            focal_z=float(spec.get("focal_z", 0.65)),
            dof_strength=float(spec.get("dof_strength", 0.24)),
            bloom_strength=float(spec.get("bloom_strength", cfg["bloom"])),
            grain_amount=float(spec.get("grain_amount", cfg["grain"])),
            haze_strength=float(spec.get("haze_strength", default_haze)),
            haze_color=str(spec.get("haze_color", haze_col)),
            chroma_strength=float(spec.get("chroma_strength", cfg["chroma"])),
            eye_lock_mask=eye_lock_mask,
            seed=seed,
        )
    return canvas, diff_meta
