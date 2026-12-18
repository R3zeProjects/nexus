"""Visual Continuity & External-Model Addon Engine (`nexus_image.continuity`).

Eliminates full-image re-rolling by providing:
1) `edit_image_region`: Masked local inpaint/edit freezing 100% of pixels outside the target edit ROI.
2) `extend_canvas_seamless`: Seamless outpainting (left/right/up/down) extrapolating horizon, spectral texture & lighting while locking original pixels byte-for-byte.
3) `refine_external_image`: Addon adapter evaluating any external generator's PNG (SD/Flux/Qwen/etc.), extracting pseudo-depth & semantic regions, applying PyTorch/.rnc MicroRegionExperts per region, and unifying style.
4) `SceneAnchor`: Persistent NexusMemory anchor snapshot for consistent series & incremental character/scene evolution.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

try:
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover
    _PILImage = None

from nexus_simple.media.math_core import TensorCanvas, clamp, encode_png

from .regions import box_alpha, composite, cosine, mask_plane, smooth
from .ai_composer import detect_prefabs_from_prompt, expand_ai_scene_spec
from .generative_diffusion import apply_detail_micro_enhance_np
from .micro_experts import MicroExpertRegistry, MicroRegionExpert, VALID_REGIONS
from .neural_prior import SpectralTexturePrior
from .photoreal import fbm_value_np
from .render_pro import render_frame_pro
from .style_engine import apply_style_grading_np, resolve_style_name


@dataclass(slots=True)
class SceneAnchor:
    """Persistent frame identity snapshot stored in NexusMemory for continuation & partial edits."""

    anchor_id: str = "active"
    image_path: str = ""
    width: int = 512
    height: int = 512
    seed: int = 42
    rig: str | None = None
    rig_params: dict[str, Any] = field(default_factory=dict)
    environment: str = "studio"
    style: str = "photoreal_film"
    spec: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "SceneAnchor":
        d = json.loads(raw)
        return cls(
            anchor_id=str(d.get("anchor_id", "active")),
            image_path=str(d.get("image_path", "")),
            width=int(d.get("width", 512)),
            height=int(d.get("height", 512)),
            seed=int(d.get("seed", 42)),
            rig=d.get("rig"),
            rig_params=dict(d.get("rig_params") or {}),
            environment=str(d.get("environment", "studio")),
            style=str(d.get("style", "photoreal_film")),
            spec=dict(d.get("spec") or {}),
        )


def save_anchor_to_memory(memory: Any | None, anchor: SceneAnchor) -> bool:
    """Persist SceneAnchor inside NexusMemory FactStore + Cold Archive."""
    if memory is None:
        return False
    try:
        ctrl = getattr(memory, "ctrl", None)
        if ctrl is not None:
            ctrl.svyaz.store.put(
                "nexus_image_anchor",
                anchor.anchor_id,
                anchor.to_json(),
                namespace=ctrl.config.namespace,
            )
            return True
    except Exception:
        pass
    return False


def load_anchor_from_memory(memory: Any | None, anchor_id: str = "active") -> SceneAnchor | None:
    if memory is None:
        return None
    try:
        ctrl = getattr(memory, "ctrl", None)
        if ctrl is not None:
            fact = ctrl.svyaz.store.get("nexus_image_anchor", anchor_id, namespace=ctrl.config.namespace)
            if fact and fact.value:
                return SceneAnchor.from_json(fact.value)
    except Exception:
        pass
    return None


def load_rgb_image(source: str | Path | TensorCanvas | Any):
    """Load any PNG/JPG file path, TensorCanvas, or NumPy array into float32 (H, W, 3) in [0..1]."""
    if _np is None:
        raise RuntimeError("numpy is required for continuity image tensor operations")
    if isinstance(source, TensorCanvas):
        return _np.clip(source._arr[..., :3].astype(_np.float32), 0.0, 1.0)
    if isinstance(source, (str, Path)):
        if _PILImage is None:
            raise RuntimeError("Pillow (PIL) is required to decode image paths")
        with _PILImage.open(str(source)) as im:
            rgb_im = im.convert("RGB")
            return (_np.asarray(rgb_im, dtype=_np.float32) / 255.0).clip(0.0, 1.0)
    arr = _np.asarray(source, dtype=_np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3+) image tensor, got {arr.shape}")
    if float(arr.max()) > 1.5:
        arr = arr / 255.0
    return _np.clip(arr[..., :3], 0.0, 1.0)


def _save_rgb_png(rgb, path: str | Path) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = rgb.shape[:2]
    rgba = _np.concatenate(
        [_np.clip(rgb, 0.0, 1.0), _np.ones((h, w, 1), dtype=_np.float32)],
        axis=-1,
    )
    raw = (_np.clip(rgba * 255.0 + 0.5, 0, 255)).astype(_np.uint8).tobytes()
    out.write_bytes(encode_png(raw, w, h))
    return str(out)


def raised_cosine_feather_np(t):
    """Map linear normalized ramp t in [0..1] to C^1-smooth raised-cosine weight 0.5*(1 - cos(pi*t))."""
    return cosine(t)


def _smooth_mask(mask_2d, passes: int = 3):
    return smooth(mask_2d, passes)


def estimate_scene_lighting(rgb) -> dict[str, Any]:
    """Estimate dominant key light direction, ambient brightness & color warmth from any image."""
    h, w = rgb.shape[:2]
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    mean_lum = float(_np.mean(lum))
    yy, xx = _np.mgrid[0:h, 0:w].astype(_np.float32)
    hi_w = _np.maximum(0.0, lum - _np.percentile(lum, 75)) ** 2
    s_w = float(_np.sum(hi_w))
    if s_w > 1e-4:
        hx = float(_np.sum(xx * hi_w) / s_w) / max(1.0, float(w - 1)) - 0.5
        hy = float(_np.sum(yy * hi_w) / s_w) / max(1.0, float(h - 1)) - 0.5
    else:
        hx, hy = -0.35, -0.45
    lx = clamp(hx * 1.4, -0.8, 0.8)
    ly = clamp(hy * 1.4 - 0.35, -0.9, 0.4)
    norm = math.sqrt(lx * lx + ly * ly + 0.36)
    avg_col = [round(float(_np.mean(rgb[..., ch])), 3) for ch in range(3)]
    return {
        "light_dir": (round(lx / norm, 3), round(ly / norm, 3), round(0.60 / norm, 3)),
        "ambient": round(clamp(0.24 + mean_lum * 0.55, 0.24, 0.58), 3),
        "mean_color": avg_col,
    }


def estimate_pseudo_depth_and_regions(rgb) -> tuple[Any, Any, dict[str, Any]]:
    """Infer pseudo-depth, surface normals, and semantic region masks from any external RGB image."""
    h, w = rgb.shape[:2]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    gx = _np.zeros_like(lum)
    gy = _np.zeros_like(lum)
    if w >= 3 and h >= 3:
        gx[:, 1:-1] = (lum[:, 2:] - lum[:, :-2]) * 0.5
        gy[1:-1, :] = (lum[2:, :] - lum[:-2, :]) * 0.5
    edge = _np.hypot(gx, gy)

    ny = _np.linspace(0.0, 1.0, h, dtype=_np.float32)[:, None] * _np.ones((1, w), dtype=_np.float32)
    # Perspective ground/sky baseline + foreground edge salience
    pseudo_depth = _np.clip(ny * 0.48 + _smooth_mask(_np.clip(edge * 2.5, 0.0, 1.0), passes=4) * 0.52, 0.0, 1.0)
    dz_dx = _np.zeros_like(pseudo_depth)
    dz_dy = _np.zeros_like(pseudo_depth)
    if w >= 3 and h >= 3:
        dz_dx[:, 1:-1] = (pseudo_depth[:, 2:] - pseudo_depth[:, :-2]) * 0.5
        dz_dy[1:-1, :] = (pseudo_depth[2:, :] - pseudo_depth[:-2, :]) * 0.5
    inv_l = 1.0 / _np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 0.08)
    normals = _np.stack((-dz_dx * inv_l, -dz_dy * inv_l, inv_l * 0.28), axis=-1).astype(_np.float32)

    smooth_area = 1.0 - _np.clip(_smooth_mask(edge * 4.0, passes=2), 0.0, 1.0)
    sky_mask = _smooth_mask(_np.clip((0.68 - ny) / 0.25, 0.0, 1.0) * smooth_area, passes=2)

    # Water: lower zone dominated by blue/cyan or horizontal wave bands
    blue_dom = _np.clip((b - _np.maximum(r, g) * 0.92) * 3.2, 0.0, 1.0)
    horiz_ripple = _np.clip((_np.abs(gy) - _np.abs(gx) * 1.15) * 4.5, 0.0, 1.0)
    water_mask = _smooth_mask(_np.clip((ny - 0.52) / 0.16, 0.0, 1.0) * _np.maximum(blue_dom, horiz_ripple), passes=2)

    # Foliage: chlorophyll green dominance
    foliage_raw = _np.clip((g - _np.maximum(r, b) * 0.96) * 4.0, 0.0, 1.0)
    foliage_mask = _smooth_mask(foliage_raw, passes=2)

    # Architecture: strong axis-aligned Sobel edges & boxy structures
    ortho_edge = _np.clip(_np.abs(_np.abs(gx) - _np.abs(gy)) * 4.0, 0.0, 1.0)
    arch_mask = _smooth_mask(ortho_edge * (1.0 - sky_mask * 0.7), passes=3)

    # Ground/rock: remaining lower terrain not claimed by water/foliage
    ground_mask = _np.clip((ny - 0.65) / 0.18, 0.0, 1.0) * _np.clip(1.0 - water_mask - foliage_mask * 0.6, 0.0, 1.0)

    # Central textured focus mask (plumage/fur/hero surface)
    nx = _np.linspace(-1.0, 1.0, w, dtype=_np.float32)[None, :]
    center_w = _np.exp(-((nx * 1.55) ** 2 + ((ny - 0.5) * 2.0) ** 2))
    plumage_mask = _np.clip(center_w * _np.clip(edge * 3.5 + 0.15, 0.0, 1.0) * (1.0 - sky_mask) * (1.0 - water_mask), 0.0, 1.0)

    return pseudo_depth, normals, {
        "sky": sky_mask,
        "water": water_mask,
        "foliage": foliage_mask,
        "architecture": arch_mask,
        "ground_rock": ground_mask,
        "plumage_fur": plumage_mask,
    }


def _resolve_edit_mask(
    h: int,
    w: int,
    *,
    mask=None,
    bbox: Sequence[float] | None = None,
    region: str | None = None,
    detected_regions: dict[str, Any] | None = None,
    patch_layers: Sequence[dict[str, Any]] | None = None,
) -> tuple[Any, int]:
    """Build hard outer support mask + blurred feather strictly contained inside outer support."""
    if mask is not None:
        if bbox is not None:
            raise ValueError("choose mask or bbox")
        m = mask_plane(mask, (w, h))
        # Keep soft masks proportional; never extend support with a blur.
        alpha = _np.minimum(m, cosine(smooth(m, passes=4)))
        return alpha, int(_np.count_nonzero(alpha))

    if bbox is not None:
        alpha = box_alpha(h, w, bbox)
        return alpha, int(_np.count_nonzero(alpha))

    if region and detected_regions and region.lower() in detected_regions:
        rm = _np.clip(detected_regions[region.lower()], 0.0, 1.0)
        outer = rm > 0.06
        alpha = raised_cosine_feather_np(_smooth_mask(rm, passes=3)) * outer
        return alpha, int(_np.sum(outer))

    # Derive mask from patch_layers coordinates if provided
    if patch_layers:
        from nexus_simple.media.image_gen import _element_bbox_and_points
        from .transforms import expand_layer_for_stage1, solve_rig_hierarchy

        solved, _ = solve_rig_hierarchy(list(patch_layers), w, h, coord_mode="normalized", sort_by_z=True)
        union_m = _np.zeros((h, w), dtype=_np.float32)
        for lyr in solved:
            st1 = expand_layer_for_stage1(lyr, w, h)
            bx, _, _ = _element_bbox_and_points(st1)
            pad = max(10, int(min(w, h) * 0.04))
            x0, y0 = max(0, int(bx[0]) - pad), max(0, int(bx[1]) - pad)
            x1, y1 = min(w, int(bx[2]) + pad), min(h, int(bx[3]) + pad)
            union_m[y0:y1, x0:x1] = 1.0
        if float(union_m.max()) > 0.0:
            outer = union_m > 0.0
            feather = _smooth_mask(union_m, passes=4) * outer
            return _np.where(union_m > 0.5, _np.maximum(0.85, feather), feather), int(_np.sum(outer))

    # Default local center box edit if nothing explicit specified
    return _resolve_edit_mask(h, w, bbox=(0.25, 0.25, 0.75, 0.75))


def _detail_rgb(source):
    """Decode aligned inputs to finite RGB with an explicit range for each dtype."""
    if isinstance(source, (str, Path)):
        try:
            return load_rgb_image(Path(source).expanduser())
        except _PILImage.DecompressionBombError as exc:
            raise ValueError(f"image is too large: {exc}") from exc
    if isinstance(source, TensorCanvas):
        source = source._arr
    if isinstance(source, _PILImage.Image):
        source = _np.asarray(source.convert("RGB"))
    raw = _np.asarray(source)
    if raw.ndim != 3 or not raw.size or raw.shape[2] not in (3, 4):
        raise ValueError("expected a nonempty H×W×3 (RGB) or H×W×4 (RGBA) image")
    kind = raw.dtype.kind
    if kind not in "uif":
        raise ValueError("expected an RGB integer or floating point array")
    upper = 1 if kind == "f" else 255
    rgb = raw[..., :3]
    if not _np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > upper:
        raise ValueError(f"RGB samples must be finite and in [0,{upper}]")
    return rgb.astype(_np.float32) / upper


def _detail_alpha(source, size):
    """In this opt-in mode byte value 1 always means 1/255, never 100%."""
    if isinstance(source, (str, Path)):
        try:
            with _PILImage.open(Path(source).expanduser()) as image:
                return _detail_alpha(image, size)
        except _PILImage.DecompressionBombError as exc:
            raise ValueError(f"mask is too large: {exc}") from exc
    if isinstance(source, _PILImage.Image):
        source = _np.asarray(source.convert("L"))
    raw = _np.asarray(source)
    kind = raw.dtype.kind
    if kind in "ui":
        if not raw.size or raw.min() < 0 or raw.max() > 255:
            raise ValueError("integer mask samples must be in [0,255]")
        raw = raw.astype(_np.float32) / 255.0
    elif kind not in "bf" or (raw.size and (raw.min() < 0 or raw.max() > 1)):
        raise ValueError("float mask samples must be in [0,1]")
    return mask_plane(raw, size)


def _write_detail_png(rgb, output_path, inputs, overwrite: bool) -> str:
    out = Path(output_path).expanduser()
    if out.suffix.casefold() != ".png":
        raise ValueError("use a lossless .png output")
    input_files = tuple(Path(p).expanduser() for p in inputs if isinstance(p, (str, Path)))

    def check_destination() -> None:
        if out.is_symlink():
            raise ValueError("output must not be a symlink or an input file")
        if out.exists():
            if not out.is_file() or any(out.samefile(path) for path in input_files):
                raise ValueError("output must be a regular file, not an input file")
            if not overwrite:
                raise FileExistsError(f"{out} exists; choose a different output or explicitly overwrite")

    check_destination()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".nexus-detail-") as directory:
        staged = Path(directory) / "detail.png"
        _save_rgb_png(rgb, staged)
        if overwrite:
            check_destination()
            os.replace(staged, out)
        else:
            # Atomically create the output without replacing a concurrent writer's file.
            os.link(staged, out)
    return str(out)


def _changed_rgb8_pixels(base, out, active) -> int:
    """Count actual differences at the same precision as _save_rgb_png."""
    before = (base[active] * 255.0 + 0.5).astype(_np.uint8)
    after = (out[active] * 255.0 + 0.5).astype(_np.uint8)
    return int(_np.count_nonzero(_np.any(before != after, axis=1)))


def _replace_detail(source, replacement, mask, bbox, output_path, overwrite: bool):
    """Composite an aligned replacement without inference, grading or a second feather."""
    if (mask is None) == (bbox is None):
        raise ValueError("choose exactly one mask or bbox for local replacement")
    base = _detail_rgb(source)
    h, w = base.shape[:2]
    alpha = _detail_alpha(mask, (w, h)) if mask is not None else box_alpha(h, w, bbox)
    active = alpha > 0
    count = int(_np.count_nonzero(active))
    if not count:
        raise ValueError("empty edit mask")
    out = composite(base, _detail_rgb(replacement), alpha)

    changed = _changed_rgb8_pixels(base, out, active)
    if not changed:
        raise ValueError("replacement did not change any selected RGB pixel")
    saved = (
        _write_detail_png(out, output_path, (source, replacement, mask), overwrite)
        if output_path is not None else ""
    )
    return {
        "kind": "edit_region",
        "width": w,
        "height": h,
        "edited_pixels": count,
        "changed_pixels": changed,
        "locked_pixels": h * w - count,
        "locked_preservation_ratio": round((h * w - count) / (h * w), 4),
        "style": None,
        "micro_experts": [],
        "image_path": saved,
        "rgb": out if output_path is None else None,
    }


def _seeded_cpu_edit(source, mask, bbox, region, output_path, overwrite: bool, cpu_expert_seed: int):
    if (mask is None) == (bbox is None):
        raise ValueError("choose exactly one mask or bbox for a seeded CPU edit")
    target = "plumage_fur" if region is None else str(region).strip().lower()
    if target not in VALID_REGIONS:
        raise ValueError(f"unknown built-in region expert: {target}; choose {', '.join(VALID_REGIONS)}")
    base = _detail_rgb(source)
    h, w = base.shape[:2]
    plane = _detail_alpha(mask, (w, h)) if mask is not None else None
    alpha, edited = _resolve_edit_mask(h, w, mask=plane, bbox=bbox)
    if not edited:
        raise ValueError("empty edit mask")

    expert = MicroRegionExpert(region=target, source="builtin_seeded_v1", _cpu_expert_seed=cpu_expert_seed)
    depth, normals, _ = estimate_pseudo_depth_and_regions(base)
    adjusted = expert.apply_to_region(base, region_mask=alpha, depth_norm=depth, normals=normals)
    out = composite(base, adjusted, alpha)
    changed = _changed_rgb8_pixels(base, out, alpha > 0)
    if not changed:
        raise ValueError("seeded CPU edit did not change any selected RGB pixel")
    saved = _write_detail_png(out, output_path, (source, mask), overwrite) if output_path is not None else ""
    return {
        "kind": "edit_region",
        "width": w,
        "height": h,
        "edited_pixels": edited,
        "changed_pixels": changed,
        "locked_pixels": h * w - edited,
        "locked_preservation_ratio": round((h * w - edited) / (h * w), 4),
        "style": None,
        "micro_experts": [{"region": target, "source": expert.source, "backend": expert.backend}],
        "cpu_expert_seed": int(cpu_expert_seed),
        "image_path": saved,
        "rgb": out if output_path is None else None,
    }


def edit_image_region(
    base_image: str | Path | TensorCanvas | Any,
    *,
    prompt: str = "",
    output_path: str | Path | None = None,
    mask=None,
    bbox: Sequence[float] | None = None,
    region: str | None = None,
    patch_layers: Sequence[dict[str, Any]] | None = None,
    patch_prefabs: Sequence[dict[str, Any]] | None = None,
    style: str | None = None,
    memory: Any | None = None,
    expert_registry: MicroExpertRegistry | None = None,
    seed: int = 42,
    replacement: Any | None = None,
    overwrite: bool = False,
    cpu_expert_seed: int | None = None,
) -> dict[str, Any]:
    """Edit a selected region; an explicit cpu_expert_seed fixes the built-in NumPy expert."""
    if cpu_expert_seed is not None:
        if (
            replacement is not None or prompt or patch_layers or patch_prefabs or style
            or memory is not None or expert_registry is not None or seed != 42
        ):
            raise ValueError("seeded CPU edit cannot use replacement, generated edits, external experts or legacy seed")
        return _seeded_cpu_edit(base_image, mask, bbox, region, output_path, overwrite, cpu_expert_seed)
    if replacement is not None:
        if (
            prompt or region or patch_layers or patch_prefabs or style
            or memory is not None or expert_registry is not None
        ):
            raise ValueError("an aligned replacement cannot be combined with generated edits")
        return _replace_detail(base_image, replacement, mask, bbox, output_path, overwrite)
    if overwrite:
        raise ValueError("overwrite applies only to explicit replacement")
    base_rgb = load_rgb_image(base_image)
    h, w = base_rgb.shape[:2]
    pseudo_depth, normals, det_regions = estimate_pseudo_depth_and_regions(base_rgb)
    lighting_est = estimate_scene_lighting(base_rgb)

    resolved_prefabs = list(patch_prefabs or ())
    if not resolved_prefabs and not patch_layers and prompt:
        resolved_prefabs = detect_prefabs_from_prompt(prompt)
        if resolved_prefabs and bbox is not None and len(bbox) == 4:
            bx0, by0, bx1, by1 = [float(v) for v in bbox]
            if max(abs(bx0), abs(by0), abs(bx1), abs(by1)) > 1.05:
                bx0, bx1 = bx0 / max(1.0, float(w)), bx1 / max(1.0, float(w))
                by0, by1 = by0 / max(1.0, float(h)), by1 / max(1.0, float(h))
            bcx, bcy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
            bscale = max(0.35, min(1.25, min(abs(bx1 - bx0), abs(by1 - by0)) * 2.2))
            resolved_prefabs = [{**p, "x": bcx, "y": bcy, "scale": bscale} for p in resolved_prefabs]

    expanded_patch_layers = list(patch_layers or ())
    if resolved_prefabs:
        exp_spec = expand_ai_scene_spec({"prefabs": resolved_prefabs, "environment": "studio"}, width=w, height=h)
        expanded_patch_layers.extend(exp_spec["layers"])

    # Determine edit region mask (pixels outside `edit_alpha > 0` remain 100% locked!)
    edit_alpha, edit_px = _resolve_edit_mask(
        h,
        w,
        mask=mask,
        bbox=bbox,
        region=region,
        detected_regions=det_regions,
        patch_layers=expanded_patch_layers,
    )

    patch_rgb = base_rgb.copy()
    applied_experts: list[dict[str, str]] = []
    registry = expert_registry or MicroExpertRegistry(memory=memory)

    if expanded_patch_layers:
        # Render ONLY patch elements with scene-matched lighting over the locked base backdrop!
        patch_spec = {
            "width": w,
            "height": h,
            "coord_mode": "normalized" if not patch_layers else "normalized",
            "background": "#000000",
            "render_quality": "photo",
            "speed_profile": "turbo",
            "use_micro_experts": False,
            "layers": expanded_patch_layers,
            "diffusion": {
                "enabled": True,
                "light_dir": lighting_est["light_dir"],
                "ambient": lighting_est["ambient"],
                "sampler": "flow_turbo",
                "steps": 4,
                "strength": 0.14,
                "seed": seed,
            },
        }
        rendered_canvas, _, _, p_depth, _, _ = render_frame_pro(patch_spec, memory=memory, expert_registry=registry)
        # Keep patch only where patch objects rendered OR inside requested mask
        patch_fg = _np.clip((p_depth if p_depth is not None else _np.zeros((h, w))) * 8.0, 0.0, 1.0)
        raw_p = rendered_canvas._arr[..., :3].astype(_np.float32)
        if float(patch_fg.max()) > 0.05:
            patch_rgb = base_rgb * (1.0 - patch_fg[..., None]) + raw_p * patch_fg[..., None]
        else:
            patch_rgb = raw_p

    # Apply target region MicroRegionExpert cleanly inside the edited ROI
    target_reg = (region or ("plumage_fur" if not resolved_prefabs else "architecture")).lower()
    if target_reg in det_regions or edit_px > 0:
        expert = registry.get_expert(target_reg)
        patch_rgb = expert.apply_to_region(
            patch_rgb,
            region_mask=edit_alpha,
            depth_norm=pseudo_depth,
            normals=normals,
        )
        applied_experts.append({"region": target_reg, "source": expert.source, "backend": expert.backend})

    # Optional unified style grading applied ONLY to the edited patch before compositing
    applied_style = style or resolve_style_name({"style": style})
    if style:
        tc = TensorCanvas(w, h)
        tc._arr[..., :3] = patch_rgb
        apply_style_grading_np(tc, style)
        patch_rgb = tc._arr[..., :3]

    # Exact pixel-locked composition: untouched region stays identical byte-for-byte!
    out_rgb = composite(base_rgb, patch_rgb, edit_alpha)
    edit_px = int(_np.count_nonzero(edit_alpha))

    saved_path = _save_rgb_png(out_rgb, output_path) if output_path is not None else ""
    return {
        "kind": "edit_region",
        "width": w,
        "height": h,
        "edited_pixels": edit_px,
        "locked_pixels": int((h * w) - edit_px),
        "locked_preservation_ratio": round(float(((h * w) - edit_px) / max(1, h * w)), 4),
        "style": applied_style,
        "micro_experts": applied_experts,
        "image_path": saved_path,
        "rgb": out_rgb if output_path is None else None,
    }


def extend_canvas_seamless(
    base_image: str | Path | TensorCanvas | Any,
    *,
    direction: str = "right",
    expand_ratio: float = 0.5,
    expand_px: int | None = None,
    prompt: str = "",
    output_path: str | Path | None = None,
    style: str | None = None,
    memory: Any | None = None,
    expert_registry: MicroExpertRegistry | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Seamlessly continue an existing image (ours or external) in `direction` without modifying original pixels."""
    base_rgb = load_rgb_image(base_image)
    h, w = base_rgb.shape[:2]
    dir_low = (direction or "right").strip().lower()
    if dir_low not in ("right", "left", "up", "down"):
        raise ValueError(f"Unsupported direction: {direction!r}")

    if dir_low in ("right", "left"):
        add_px = max(32, int(expand_px if expand_px is not None else round(w * clamp(expand_ratio, 0.15, 1.5))))
        new_w, new_h = w + add_px, h
        ox, oy = (0, 0) if dir_low == "right" else (add_px, 0)
    else:
        add_px = max(32, int(expand_px if expand_px is not None else round(h * clamp(expand_ratio, 0.15, 1.5))))
        new_w, new_h = w, h + add_px
        ox, oy = (0, 0) if dir_low == "down" else (0, add_px)

    out_rgb = _np.zeros((new_h, new_w, 3), dtype=_np.float32)
    out_rgb[oy : oy + h, ox : ox + w] = base_rgb
    locked_mask = _np.zeros((new_h, new_w), dtype=bool)
    locked_mask[oy : oy + h, ox : ox + w] = True

    # Learn spectral texture prior directly from the original boundary strip!
    strip_w = min(28, max(8, w // 10 if dir_low in ("right", "left") else h // 10))
    if dir_low == "right":
        edge_strip = base_rgb[:, w - strip_w : w]
        border_line = _np.mean(base_rgb[:, max(0, w - 6) : w], axis=1)  # (h, 3)
        dist = _np.maximum(0.0, _np.arange(new_w, dtype=_np.float32)[None, :] - float(w - 1)) / max(1.0, float(add_px))
        base_fill = border_line[:, None, :] * _np.ones((1, new_w, 1), dtype=_np.float32)
    elif dir_low == "left":
        edge_strip = base_rgb[:, 0:strip_w]
        border_line = _np.mean(base_rgb[:, 0:min(w, 6)], axis=1)
        dist = _np.maximum(0.0, float(ox) - _np.arange(new_w, dtype=_np.float32)[None, :]) / max(1.0, float(add_px))
        base_fill = border_line[:, None, :] * _np.ones((1, new_w, 1), dtype=_np.float32)
    elif dir_low == "down":
        edge_strip = base_rgb[h - strip_w : h, :]
        border_line = _np.mean(base_rgb[max(0, h - 6) : h, :], axis=0)  # (w, 3)
        dist = _np.maximum(0.0, _np.arange(new_h, dtype=_np.float32)[:, None] - float(h - 1)) / max(1.0, float(add_px))
        base_fill = border_line[None, :, :] * _np.ones((new_h, 1, 1), dtype=_np.float32)
    else:  # up
        edge_strip = base_rgb[0:strip_w, :]
        border_line = _np.mean(base_rgb[0:min(h, 6), :], axis=0)
        dist = _np.maximum(0.0, float(oy) - _np.arange(new_h, dtype=_np.float32)[:, None]) / max(1.0, float(add_px))
        base_fill = border_line[None, :, :] * _np.ones((new_h, 1, 1), dtype=_np.float32)

    prior = SpectralTexturePrior.fit_from_image(edge_strip, kind="continuity")
    spec_noise = prior.synthesize(new_w, new_h, seed=seed + 17, amplitude=0.045)
    fbm_tex = fbm_value_np(new_w, new_h, seed=seed + 31, base_cell=max(12.0, min(new_w, new_h) * 0.06), octaves=3)

    # Smooth distance ramp (0 exact at boundary -> 1 deep inside extended zone) preventing any seam discontinuity!
    ramp = _np.clip(dist * 1.6, 0.0, 1.0)[..., None]
    ext_rgb = _np.clip(base_fill + (spec_noise + fbm_tex[..., None] * 0.045) * ramp, 0.0, 1.0)
    out_rgb[~locked_mask] = ext_rgb[~locked_mask]

    # Optional new props requested in prompt placed strictly inside the newly extended canvas quadrant!
    applied_experts: list[dict[str, str]] = []
    if prompt:
        prefabs = detect_prefabs_from_prompt(prompt)
        if prefabs:
            lighting_est = estimate_scene_lighting(base_rgb)
            # Re-anchor prefabs strictly inside extended half
            tx_c = 0.84 if dir_low == "right" else (0.16 if dir_low == "left" else 0.50)
            ty_c = 0.82 if dir_low == "down" else (0.22 if dir_low == "up" else 0.62)
            placed = [{**p, "x": tx_c, "y": ty_c} for p in prefabs[:2]]
            patch_spec = {
                "width": new_w,
                "height": new_h,
                "coord_mode": "normalized",
                "background": "#000000",
                "render_quality": "photo",
                "use_micro_experts": True,
                "layers": expand_ai_scene_spec({"prefabs": placed}, width=new_w, height=new_h)["layers"],
                "diffusion": {"enabled": True, "light_dir": lighting_est["light_dir"], "ambient": lighting_est["ambient"], "steps": 4, "strength": 0.14, "seed": seed},
            }
            reg = expert_registry or MicroExpertRegistry(memory=memory)
            p_can, _, _, p_dep, _, _ = render_frame_pro(patch_spec, memory=memory, expert_registry=reg)
            p_alpha = _np.clip((p_dep if p_dep is not None else _np.zeros((new_h, new_w))) * 8.0, 0.0, 1.0) * ramp[..., 0]
            out_rgb = _np.clip(out_rgb * (1.0 - p_alpha[..., None]) + p_can._arr[..., :3] * p_alpha[..., None], 0.0, 1.0)

    # Apply regional micro-experts strictly across the newly generated half
    p_depth, p_norm, det_reg = estimate_pseudo_depth_and_regions(out_rgb)
    reg = expert_registry or MicroExpertRegistry(memory=memory)
    new_only_regions = {k: v * (~locked_mask).astype(_np.float32) * ramp[..., 0] for k, v in det_reg.items()}
    out_rgb, applied_experts = reg.apply_active_regions(out_rgb, new_only_regions, depth_norm=p_depth, normals=p_norm)

    if style:
        tc = TensorCanvas(new_w, new_h)
        tc._arr[..., :3] = out_rgb
        apply_style_grading_np(tc, style)
        out_rgb[~locked_mask] = tc._arr[..., :3][~locked_mask]

    # Exact byte-for-byte freeze of original image region!
    out_rgb[oy : oy + h, ox : ox + w] = base_rgb
    saved_path = _save_rgb_png(out_rgb, output_path) if output_path is not None else ""
    return {
        "kind": "extend_canvas",
        "direction": dir_low,
        "original_size": (w, h),
        "new_size": (new_w, new_h),
        "micro_experts": applied_experts,
        "image_path": saved_path,
        "rgb": out_rgb if output_path is None else None,
    }


def refine_external_image(
    external_image: str | Path | TensorCanvas | Any,
    *,
    target_regions: Sequence[str] | None = None,
    style: str | None = None,
    style_blend: float = 0.55,
    output_path: str | Path | None = None,
    memory: Any | None = None,
    expert_registry: MicroExpertRegistry | None = None,
) -> dict[str, Any]:
    """Model-addon pipeline: upgrade specific semantic regions & apply unified style onto ANY external model render."""
    base_rgb = load_rgb_image(external_image)
    h, w = base_rgb.shape[:2]
    p_depth, p_norm, det_reg = estimate_pseudo_depth_and_regions(base_rgb)

    active = {k: v for k, v in det_reg.items() if target_regions is None or k in set(target_regions)}
    reg = expert_registry or MicroExpertRegistry(memory=memory)
    refined, applied_experts = reg.apply_active_regions(base_rgb, active, depth_norm=p_depth, normals=p_norm)

    applied_style = style or "photoreal_film"
    if style and style_blend > 1e-4:
        tc = TensorCanvas(w, h)
        tc._arr[..., :3] = refined
        applied_style = apply_style_grading_np(tc, style)
        b = clamp(float(style_blend), 0.0, 1.0)
        refined = _np.clip(refined * (1.0 - b) + tc._arr[..., :3] * b, 0.0, 1.0)

    # Preserve untouched regions verbatim when `target_regions` is explicitly filtered
    if target_regions is not None and active:
        union_m = _np.zeros((h, w), dtype=_np.float32)
        for m in active.values():
            union_m = _np.maximum(union_m, m)
        locked = union_m <= 0.03
        refined[locked] = base_rgb[locked]

    saved_path = _save_rgb_png(refined, output_path) if output_path is not None else ""
    return {
        "kind": "external_addon_refine",
        "width": w,
        "height": h,
        "target_regions": list(active.keys()),
        "style": applied_style,
        "micro_experts": applied_experts,
        "image_path": saved_path,
        "rgb": refined if output_path is None else None,
    }


def _collect_descendant_ids(layers: Sequence[dict[str, Any]], root_ids: set[str]) -> set[str]:
    affected = set(root_ids)
    changed = True
    while changed:
        changed = False
        for lyr in layers:
            if not isinstance(lyr, dict):
                continue
            lid = str(lyr.get("id") or "")
            pid = str(lyr.get("parent") or "")
            if pid and pid in affected and lid and lid not in affected:
                affected.add(lid)
                changed = True
    return affected


def _apply_layer_deltas_to_spec(
    base_spec: dict[str, Any],
    layer_deltas: dict[str, dict[str, Any]] | None = None,
    rig_param_deltas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec = deepcopy(base_spec)
    if rig_param_deltas:
        params = dict(spec.get("rig_params") or {})
        params.update(rig_param_deltas)
        spec["rig_params"] = params
        if spec.get("rig"):
            from .rigs import RigLibrary
            w, h = int(spec.get("width", 480)), int(spec.get("height", 480))
            spec = RigLibrary.instantiate(str(spec["rig"]), width=w, height=h, params=params)
            for k in ("environment", "style", "speed_profile", "render_quality", "detail_boost", "flow_shift"):
                if k in base_spec:
                    spec[k] = deepcopy(base_spec[k])

    if layer_deltas:
        for lyr in (spec.get("layers") or ()):
            if not isinstance(lyr, dict):
                continue
            lid = str(lyr.get("id") or "")
            if lid in layer_deltas:
                patch = layer_deltas[lid]
                for pk, pv in patch.items():
                    if pk == "transform" and isinstance(pv, dict):
                        tr = dict(lyr.get("transform") or {})
                        tr.update(pv)
                        lyr["transform"] = tr
                    else:
                        lyr[pk] = deepcopy(pv)
    return spec


def _compute_delta_bbox_px(
    base_spec: dict[str, Any],
    var_spec: dict[str, Any],
    changed_ids: set[str],
    w: int,
    h: int,
) -> tuple[int, int, int, int] | None:
    from nexus_simple.media.image_gen import _element_bbox_and_points
    from .transforms import expand_layer_for_stage1, solve_rig_hierarchy

    cmode = str(base_spec.get("coord_mode", "pixel"))
    all_boxes: list[list[float]] = []
    for sp in (base_spec, var_spec):
        raw_layers = [l for l in (sp.get("layers") or ()) if isinstance(l, dict)]
        if not raw_layers:
            continue
        solved, _ = solve_rig_hierarchy(raw_layers, w, h, coord_mode=cmode, sort_by_z=True)
        for lyr in solved:
            if str(lyr.get("id") or "") in changed_ids:
                bx, _, _ = _element_bbox_and_points(expand_layer_for_stage1(lyr, w, h))
                all_boxes.append(bx)
    if not all_boxes:
        return None
    pad = max(8, int(round(min(w, h) * 0.04)))
    x0 = max(0, int(min(b[0] for b in all_boxes)) - pad)
    y0 = max(0, int(min(b[1] for b in all_boxes)) - pad)
    x1 = min(w, int(max(b[2] for b in all_boxes)) + pad)
    y1 = min(h, int(max(b[3] for b in all_boxes)) + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def generate_variant_frame(
    base_source: str | Path | TensorCanvas | SceneAnchor | dict[str, Any] | Any,
    *,
    base_rgb: Any | None = None,
    layer_deltas: dict[str, dict[str, Any]] | None = None,
    rig_param_deltas: dict[str, Any] | None = None,
    prompt: str = "",
    bbox: Sequence[float] | None = None,
    mask=None,
    region: str | None = None,
    patch_layers: Sequence[dict[str, Any]] | None = None,
    patch_prefabs: Sequence[dict[str, Any]] | None = None,
    change_strength: float = 1.0,
    detail_boost: float = 0.25,
    speed_profile: str = "turbo",
    style: str | None = None,
    output_path: str | Path | None = None,
    memory: Any | None = None,
    expert_registry: MicroExpertRegistry | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a new frame with ONLY ONE localized change while locking all untouched pixels byte-for-byte.

    Supports both:
      - Pixel/Image mode (`base_source` is PNG path, TensorCanvas, ndarray, or SceneAnchor)
      - Parametric spec mode (`base_source` is a scene dict + `layer_deltas` / `rig_param_deltas`)
    """
    t0 = time.perf_counter()
    anchor_in = base_source if isinstance(base_source, SceneAnchor) else None
    if isinstance(base_source, dict):
        b_spec = deepcopy(base_source)
        w = int(b_spec.get("width", 480))
        h = int(b_spec.get("height", 480))
        if base_rgb is None:
            init_spec = {**b_spec, "speed_profile": speed_profile}
            b_can, _, _, _, _, _ = render_frame_pro(init_spec, memory=memory, expert_registry=expert_registry)
            ref_rgb = b_can._arr[..., :3].astype(_np.float32)
        else:
            ref_rgb = load_rgb_image(base_rgb)
            h, w = ref_rgb.shape[:2]

        v_spec = _apply_layer_deltas_to_spec(b_spec, layer_deltas=layer_deltas, rig_param_deltas=rig_param_deltas)
        v_spec["width"], v_spec["height"] = w, h
        v_spec.setdefault("speed_profile", speed_profile)
        v_can, _, _, _, _, v_meta = render_frame_pro(v_spec, memory=memory, expert_registry=expert_registry)
        cand_rgb = v_can._arr[..., :3].astype(_np.float32)

        roi_bbox = tuple(bbox) if bbox is not None else None
        if roi_bbox is None and mask is None:
            roots = set((layer_deltas or {}).keys())
            if rig_param_deltas:
                # Focus on rig parts most commonly adjusted when no layer_deltas specified
                roots.update(
                    str(l.get("id") or "")
                    for l in (b_spec.get("layers") or ())
                    if isinstance(l, dict) and l.get("id")
                )
            affected = _collect_descendant_ids(b_spec.get("layers") or (), roots)
            if affected:
                roi_bbox = _compute_delta_bbox_px(b_spec, v_spec, affected, w, h)

        edit_alpha, edit_px = _resolve_edit_mask(h, w, mask=mask, bbox=roi_bbox, region=region, patch_layers=patch_layers)
        if detail_boost > 1e-4:
            cand_rgb = apply_detail_micro_enhance_np(cand_rgb, strength=detail_boost)
        blend = clamp(float(change_strength), 0.0, 1.0)
        eff_alpha = _np.clip(edit_alpha * blend, 0.0, 1.0)
        a3 = eff_alpha[..., None]
        out_rgb = _np.clip(ref_rgb * (1.0 - a3) + cand_rgb * a3, 0.0, 1.0)
        locked = eff_alpha <= 1e-6
        out_rgb[locked] = ref_rgb[locked]
        max_outside_diff = float(_np.max(_np.abs(out_rgb[locked] - ref_rgb[locked]))) if bool(_np.any(locked)) else 0.0
        changed_px = int(_np.sum(~locked))
        locked_px = int(_np.sum(locked))
        saved_path = _save_rgb_png(out_rgb, output_path) if output_path is not None else ""
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "kind": "variant_frame",
            "mode": "parametric_delta",
            "width": w,
            "height": h,
            "speed_profile": speed_profile,
            "bbox": roi_bbox,
            "changed_pixels": changed_px,
            "locked_pixels": locked_px,
            "changed_ratio": round(changed_px / max(1, w * h), 4),
            "preserved_ratio": round(locked_px / max(1, w * h), 4),
            "max_outside_diff": max_outside_diff,
            "wall_ms": wall_ms,
            "micro_experts": v_meta.get("micro_experts", []),
            "image_path": saved_path,
            "rgb": out_rgb if output_path is None else None,
            "spec": v_spec,
        }

    img_input = anchor_in.image_path if anchor_in is not None else base_source
    ref_rgb = load_rgb_image(img_input)
    h, w = ref_rgb.shape[:2]
    res = edit_image_region(
        ref_rgb,
        prompt=prompt,
        output_path=None,
        mask=mask,
        bbox=bbox,
        region=region,
        patch_layers=patch_layers,
        patch_prefabs=patch_prefabs,
        style=style,
        memory=memory,
        expert_registry=expert_registry,
        seed=seed,
    )
    cand_rgb = res["rgb"]
    if detail_boost > 1e-4:
        # Apply crispness strictly inside edited support while keeping locked pixels identical
        enhanced = apply_detail_micro_enhance_np(cand_rgb, strength=detail_boost)
        diff_mask = _np.max(_np.abs(cand_rgb - ref_rgb), axis=-1) > 1e-6
        cand_rgb = _np.where(diff_mask[..., None], enhanced, ref_rgb)

    blend = clamp(float(change_strength), 0.0, 1.0)
    out_rgb = _np.clip(ref_rgb * (1.0 - blend) + cand_rgb * blend, 0.0, 1.0)
    outside_diff_arr = _np.abs(cand_rgb - ref_rgb)
    # Exact lock guard matching `edit_image_region` support
    edit_alpha, _ = _resolve_edit_mask(
        h, w, mask=mask, bbox=bbox, region=region, patch_layers=patch_layers
    ) if (mask is not None or bbox is not None or patch_layers) else (None, 0)
    if edit_alpha is not None:
        locked = edit_alpha <= 1e-6
        out_rgb[locked] = ref_rgb[locked]
        changed_px = int(_np.sum(~locked))
        locked_px = int(_np.sum(locked))
        max_outside_diff = float(_np.max(_np.abs(out_rgb[locked] - ref_rgb[locked]))) if bool(_np.any(locked)) else 0.0
    else:
        changed_px = int(res["edited_pixels"])
        locked_px = int(res["locked_pixels"])
        locked = _np.max(outside_diff_arr, axis=-1) <= 1e-6
        out_rgb[locked] = ref_rgb[locked]
        max_outside_diff = float(_np.max(_np.abs(out_rgb[locked] - ref_rgb[locked]))) if bool(_np.any(locked)) else 0.0

    saved_path = _save_rgb_png(out_rgb, output_path) if output_path is not None else ""
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "kind": "variant_frame",
        "mode": "image_roi_delta",
        "width": w,
        "height": h,
        "speed_profile": speed_profile,
        "changed_pixels": changed_px,
        "locked_pixels": locked_px,
        "changed_ratio": round(changed_px / max(1, w * h), 4),
        "preserved_ratio": round(locked_px / max(1, w * h), 4),
        "max_outside_diff": max_outside_diff,
        "wall_ms": wall_ms,
        "style": res["style"],
        "micro_experts": res["micro_experts"],
        "image_path": saved_path,
        "rgb": out_rgb if output_path is None else None,
    }


def generate_micro_delta_series(
    base_source: str | Path | TensorCanvas | dict[str, Any] | Any,
    variants: Sequence[dict[str, Any]],
    *,
    output_dir: str | Path | None = None,
    stem_prefix: str = "variant",
    speed_profile: str = "turbo",
    detail_boost: float = 0.25,
    memory: Any | None = None,
    expert_registry: MicroExpertRegistry | None = None,
) -> list[dict[str, Any]]:
    """Generate a consistent multi-frame variant series from one shared base frame with tiny local changes."""
    base_rgb = None
    if isinstance(base_source, dict):
        b_spec = {**base_source, "speed_profile": speed_profile}
        b_can, _, _, _, _, _ = render_frame_pro(b_spec, memory=memory, expert_registry=expert_registry)
        base_rgb = b_can._arr[..., :3].astype(_np.float32)

    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for idx, v_cfg in enumerate(variants, 1):
        out_p = (out_dir / f"{stem_prefix}_{idx:02d}.png") if out_dir is not None else None
        res = generate_variant_frame(
            base_source,
            base_rgb=base_rgb,
            layer_deltas=v_cfg.get("layer_deltas"),
            rig_param_deltas=v_cfg.get("rig_param_deltas"),
            prompt=str(v_cfg.get("prompt") or ""),
            bbox=v_cfg.get("bbox"),
            mask=v_cfg.get("mask"),
            region=v_cfg.get("region"),
            patch_layers=v_cfg.get("patch_layers"),
            patch_prefabs=v_cfg.get("patch_prefabs"),
            change_strength=float(v_cfg.get("change_strength", 1.0)),
            detail_boost=float(v_cfg.get("detail_boost", detail_boost)),
            speed_profile=speed_profile,
            style=v_cfg.get("style"),
            output_path=out_p,
            memory=memory,
            expert_registry=expert_registry,
            seed=int(v_cfg.get("seed", 42 + idx)),
        )
        if memory is not None:
            anc = SceneAnchor(
                anchor_id=f"{stem_prefix}_{idx:02d}",
                image_path=res.get("image_path") or "",
                width=res["width"],
                height=res["height"],
                seed=int(v_cfg.get("seed", 42 + idx)),
                style=str(res.get("style") or "photoreal_film"),
            )
            save_anchor_to_memory(memory, anc)
        results.append(res)
    return results
