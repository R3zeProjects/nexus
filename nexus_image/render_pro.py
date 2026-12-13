"""Stage orchestrator composing hierarchy solving, critic, CSG/lathe/blob modeling, materials & optics."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from nexus_simple.media.diffusion import encode_depth_png, smin_poly
from nexus_simple.media.image_gen import ImageGenerator, _element_bbox_and_points, execute_layer
from nexus_simple.media.math_core import TensorCanvas, encode_png, parse_color

from .contracts import CriticReport, LayerRole, MaterialSpec, SceneBuffers
from .critic import ContourCritic
from .generative_diffusion import sample_cascaded_diffusion
from .lighting import apply_pbr_and_soft_shadows, apply_water_reflections_np, compute_shadow_value_map, diffuse_edge_locked_np
from .materials import apply_procedural_materials_np
from .micro_experts import MicroExpertRegistry
from .modeling import (
    build_environment_backdrop,
    csg_intersect,
    csg_subtract,
    render_aurora_sky_np,
    render_galaxy_nebula_np,
)
from .neural_prior import SpectralTexturePrior
from .photoreal import (
    apply_photoreal_fur_coat_and_kajiya,
    compute_fur_flow_field,
    fbm_value_np,
    render_photoreal_eye_np,
)
from .sdf import sdf_primitive_2d_np
from .style_engine import run_style_synthesis
from .transforms import expand_layer_for_stage1, is_backdrop_layer, resolve_layer_role, solve_rig_hierarchy

_SDF_RASTER_OPS = frozenset({
    "lathe", "blob", "crescent", "superellipse", "squircle", "torus", "ring", "cone", "frustum", "arch", "portal",
})
_PROC_MAT_KINDS = frozenset({"wood", "stone", "metal", "ceramic", "glass", "water", "fabric", "foliage", "cloud", "feather", "snow", "emissive"})


def _init_scene_buffers(w: int, h: int) -> SceneBuffers:
    return SceneBuffers(
        depth_raw=_np.zeros((h, w), dtype=_np.float32),
        fg_alpha=_np.zeros((h, w), dtype=_np.float32),
        fur_mask=_np.zeros((h, w), dtype=_np.float32),
        roughness=_np.full((h, w), 0.72, dtype=_np.float32),
        specular=_np.full((h, w), 0.08, dtype=_np.float32),
        gloss_power=_np.full((h, w), 14.0, dtype=_np.float32),
        sss=_np.full((h, w), 0.12, dtype=_np.float32),
        emissive_color=_np.zeros((h, w, 3), dtype=_np.float32),
        emissive_mask=_np.zeros((h, w), dtype=_np.float32),
        head_xy=(w * 0.5, h * 0.37),
        torso_xy=(w * 0.5, h * 0.65),
    )


def _region_for_material(kind: str) -> str:
    k = str(kind or "matte").strip().lower()
    if k in ("fur", "hair", "feather"):
        return "plumage_fur"
    if k == "water":
        return "water"
    if k == "foliage":
        return "foliage"
    if k in ("stone", "rock", "wood", "bark", "snow"):
        return "ground_rock"
    return "architecture"


def _record_material(
    buf: SceneBuffers,
    fg_mask,
    mat: MaterialSpec,
    alpha_mask,
    depth_layer,
    *,
    col_rgba: tuple[float, float, float, float] | None = None,
    allow_fur: bool = True,
) -> None:
    buf.fg_alpha = _np.maximum(buf.fg_alpha, alpha_mask)
    buf.depth_raw = _np.maximum(buf.depth_raw, depth_layer * alpha_mask)
    if allow_fur and mat.kind in ("fur", "hair"):
        buf.fur_mask = _np.maximum(buf.fur_mask, alpha_mask)
    if mat.kind in _PROC_MAT_KINDS:
        prev = buf.material_masks.get(mat.kind)
        buf.material_masks[mat.kind] = alpha_mask if prev is None else _np.maximum(prev, alpha_mask)
    reg = _region_for_material(mat.kind)
    prev_reg = buf.region_masks.get(reg)
    buf.region_masks[reg] = alpha_mask if prev_reg is None else _np.maximum(prev_reg, alpha_mask)
    if mat.kind == "emissive" and col_rgba is not None:
        buf.emissive_mask = _np.maximum(buf.emissive_mask, alpha_mask)
        for ch in range(3):
            buf.emissive_color[..., ch] = _np.where(alpha_mask > 0.05, col_rgba[ch], buf.emissive_color[..., ch])
    elif mat.kind not in ("glass", "water", "cloud"):
        occ = _np.clip(alpha_mask * 1.15, 0.0, 1.0)
        buf.emissive_mask = buf.emissive_mask * (1.0 - occ)
    buf.roughness = _np.where(fg_mask, mat.roughness, buf.roughness)
    buf.specular = _np.where(fg_mask, mat.specular, buf.specular)
    buf.gloss_power = _np.where(fg_mask, mat.gloss_power, buf.gloss_power)
    buf.sss = _np.where(fg_mask, mat.sss, buf.sss)


def _save_gray_phase_png(path: Path, gray_2d, w: int, h: int, *, invert: bool = False) -> str:
    arr = _np.clip(_np.asarray(gray_2d, dtype=_np.float32), 0.0, 1.0)
    if invert:
        arr = 1.0 - arr
    rgb = _np.repeat(arr[..., None], 3, axis=-1)
    rgba = (_np.concatenate([rgb, _np.ones((h, w, 1), dtype=_np.float32)], axis=-1) * 255.0 + 0.5).clip(0, 255).astype(_np.uint8).tobytes()
    path.write_bytes(encode_png(rgba, w, h))
    return str(path)


def _partition_scene_chunks(layers: Sequence[dict[str, Any]], w: int, h: int, photo_mode: bool, buf: SceneBuffers):
    bg_layers: list[dict[str, Any]] = []
    group_lists: dict[str, list[dict[str, Any]]] = {}
    seen_groups: set[str] = set()
    ordered_chunks: list[tuple[str, Any]] = []

    for lyr in layers:
        if not isinstance(lyr, dict):
            continue
        lid_low = str(lyr.get("id") or "").strip().lower()
        if lid_low in ("head", "torso"):
            _, ctr, _ = _element_bbox_and_points(lyr)
            if lid_low == "head":
                buf.head_xy = (float(ctr[0]), float(ctr[1]))
            else:
                buf.torso_xy = (float(ctr[0]), float(ctr[1]))

        role = resolve_layer_role(lyr, w, h)
        if role == LayerRole.BACKDROP or is_backdrop_layer(lyr, w, h):
            bg_layers.append(lyr)
            continue
        if photo_mode and role == LayerRole.EYE_IRIS and lid_low in ("eye_l", "eye_r"):
            buf.eye_layers[lid_low] = lyr
            continue
        if photo_mode and role == LayerRole.EYE_PUPIL and lid_low in ("pupil_l", "pupil_r"):
            buf.pupil_layers[lid_low] = lyr
            continue
        if photo_mode and role == LayerRole.EYE_GLINT:
            continue

        if lyr.get("group"):
            g = str(lyr["group"])
            group_lists.setdefault(g, []).append(lyr)
            if g not in seen_groups:
                seen_groups.add(g)
                ordered_chunks.append(("group", g))
        else:
            ordered_chunks.append(("single", lyr))

    return bg_layers, group_lists, ordered_chunks


def _render_backdrop_pass(
    canvas: TensorCanvas,
    bg_layers: Sequence[dict[str, Any]],
    environment: str | dict[str, Any] | None,
    photo_mode: bool,
    seed: int,
) -> dict[str, Any]:
    if environment is not None:
        return build_environment_backdrop(canvas, environment, seed=seed)
    if photo_mode and bg_layers:
        top_hex, floor_hex = "#ede4d8", "#d8cab8"
        for bgl in bg_layers:
            bid = str(bgl.get("id") or "").strip().lower()
            if bid in ("backdrop", "sky", "bg", "background"):
                top_hex = str(bgl.get("start_color") or bgl.get("fill") or top_hex)
            if bid in ("floor", "ground"):
                floor_hex = str(bgl.get("fill") or bgl.get("end_color") or floor_hex)
        return build_environment_backdrop(canvas, {"preset": "studio", "top_hex": top_hex, "floor_hex": floor_hex}, seed=seed)
    for bg_l in bg_layers:
        execute_layer(canvas, bg_l, contour_only=False)
    return {}


def _render_metaball_group(
    canvas: TensorCanvas,
    members: Sequence[dict[str, Any]],
    buf: SceneBuffers,
    *,
    photo_mode: bool,
    fur_advect_noise,
    fur_strand_break,
) -> None:
    w, h = canvas.width, canvas.height
    xx, yy = canvas._xx, canvas._yy
    k_blend = float(members[0].get("smooth_k", max(5.0, min(w, h) * 0.045)))
    d_fused = None
    z_fused = _np.zeros((h, w), dtype=_np.float32)
    col_num = _np.zeros((h, w, 3), dtype=_np.float32)
    w_den = _np.full((h, w), 1e-6, dtype=_np.float32)
    mat_top = MaterialSpec.resolve(members[0].get("material", "fur"))
    col_top = (1.0, 1.0, 1.0, 1.0)
    z_vals = [float(m.get("z", 10.0) or 10.0) for m in members]
    z_min = min(z_vals) if z_vals else 10.0

    for m_lyr in members:
        d_i, z_i, _, col_i, mat_i = sdf_primitive_2d_np(xx, yy, m_lyr, w, h)
        if d_i is None or col_i[3] <= 0.03:
            continue
        csg_op = str(m_lyr.get("csg") or "union").strip().lower()
        k_i = float(m_lyr.get("smooth_k", k_blend))
        if csg_op == "subtract" and d_fused is not None:
            d_fused = csg_subtract(d_fused, d_i, k=max(0.0, k_i * 0.35))
            continue
        if csg_op == "intersect" and d_fused is not None:
            d_fused = csg_intersect(d_fused, d_i, k=max(0.0, k_i * 0.35))
            continue

        role = resolve_layer_role(m_lyr, w, h)
        if role != LayerRole.MARKING:
            d_fused = d_i if d_fused is None else smin_poly(d_fused, d_i, max(2.0, k_i))
            z_fused = _np.maximum(z_fused, z_i)
            mat_top = mat_i
            col_top = col_i

        zv = float(m_lyr.get("z", 10.0) or 10.0)
        if role == LayerRole.MARKING and fur_strand_break is not None:
            w_i = _np.clip(0.5 - (d_i + fur_strand_break * 4.2) * 0.25, 0.0, 1.0) * 6.5 * float(col_i[3])
        else:
            bridge_w = _np.exp(-_np.maximum(0.0, d_i) / max(2.5, k_i * 0.45))
            inner_boost = 1.0 + 3.0 * _np.clip((-d_i) / max(3.0, k_i * 0.5), 0.0, 1.0)
            w_i = bridge_w * inner_boost * (1.0 + 0.22 * max(0.0, zv - z_min)) * float(col_i[3])

        for ch in range(3):
            col_num[..., ch] += w_i * col_i[ch]
        w_den += w_i

    if d_fused is None:
        return

    rgb_group = _np.clip(col_num / w_den[..., None], 0.0, 1.0)
    d_eff = d_fused - fur_advect_noise * float(mat_top.advect_edge) * (1.8 if photo_mode else 1.0) if (mat_top.advect_edge > 0.0 and fur_advect_noise is not None) else d_fused
    alpha_mask = _np.clip(0.5 - d_eff * 0.78, 0.0, 1.0)
    z_safe = _np.maximum(z_fused, _np.where(alpha_mask > 0.01, max(1.0, z_min), 0.0))

    canvas._arr[..., :3] = canvas._arr[..., :3] * (1.0 - alpha_mask[..., None]) + rgb_group * alpha_mask[..., None]
    _record_material(buf, alpha_mask > 0.02, mat_top, alpha_mask, z_safe, col_rgba=col_top)


def _render_single_layer(
    canvas: TensorCanvas,
    s_lyr: dict[str, Any],
    buf: SceneBuffers,
    *,
    photo_mode: bool,
    fur_strand_break=None,
) -> None:
    w, h = canvas.width, canvas.height
    xx, yy = canvas._xx, canvas._yy
    sop = str(s_lyr.get("op") or s_lyr.get("type") or "").strip().lower()
    role = resolve_layer_role(s_lyr, w, h)
    slid = str(s_lyr.get("id") or "").strip().lower()

    if photo_mode and (role == LayerRole.WHISKER or ("mouth" in slid and sop == "bezier")):
        d_i, _, _, col_i, _ = sdf_primitive_2d_np(xx, yy, s_lyr, w, h)
        if d_i is not None:
            alpha_w = _np.clip(0.5 - d_i * 0.95, 0.0, 1.0) * (0.78 if role == LayerRole.WHISKER else 0.92) * float(col_i[3])
            for ch in range(3):
                canvas._arr[..., ch] = canvas._arr[..., ch] * (1.0 - alpha_w) + col_i[ch] * alpha_w
            if role == LayerRole.WHISKER:
                p0 = s_lyr.get("p0", [0, 0])
                fol_m = _np.clip(0.5 - (_np.hypot(xx - float(p0[0]), yy - float(p0[1])) - max(1.0, min(w, h) * 0.004)), 0.0, 1.0) * 0.35
                canvas._arr[..., :3] *= (1.0 - fol_m[..., None])
        return

    if photo_mode and role == LayerRole.INNER_EAR:
        d_i, z_i, _, col_i, mat_i = sdf_primitive_2d_np(xx, yy, s_lyr, w, h)
        if d_i is not None and col_i[3] > 0.03:
            # Feather inner-ear margins organically with surrounding ear tufts so it embeds anatomically
            f_break = fur_strand_break * 2.6 if fur_strand_break is not None else 0.0
            rim_soft = _np.clip((-d_i + f_break) / max(3.5, min(w, h) * 0.014), 0.0, 1.0)
            core_soft = _np.clip(0.5 - (d_i - f_break * 0.45) * 0.48, 0.0, 1.0) * rim_soft * 0.88 * float(col_i[3])
            for ch in range(3):
                canvas._arr[..., ch] = canvas._arr[..., ch] * (1.0 - core_soft) + col_i[ch] * core_soft
            _record_material(buf, core_soft > 0.08, mat_i, core_soft, z_i, col_rgba=col_i, allow_fur=False)
            return

    mat_hint = MaterialSpec.resolve(s_lyr.get("material", "matte"))
    use_sdf_raster = photo_mode and (
        sop in _SDF_RASTER_OPS
        or float(s_lyr.get("sculpt_amp", 0.0) or 0.0) > 0.0
        or mat_hint.kind in ("cloud", "glass", "water", "stone", "wood", "emissive", "metal", "ceramic")
    )
    if use_sdf_raster:
        d_i, z_i, _, col_i, mat_i = sdf_primitive_2d_np(xx, yy, s_lyr, w, h)
        if d_i is not None and col_i[3] > 0.03:
            edge_soft = 0.25 if mat_i.kind == "cloud" else 0.85
            opacity = (0.72 if mat_i.kind in ("glass", "water") else 1.0) * float(col_i[3])
            mask = _np.clip(0.5 - d_i * edge_soft, 0.0, 1.0) * opacity
            for ch in range(3):
                canvas._arr[..., ch] = canvas._arr[..., ch] * (1.0 - mask) + col_i[ch] * mask
            _record_material(buf, mask > 0.08, mat_i, mask, z_i, col_rgba=col_i, allow_fur=(role != LayerRole.INNER_EAR))
            return

    execute_layer(canvas, s_lyr, contour_only=False)
    is_hairline = sop in ("line", "bezier") and float(s_lyr.get("width", s_lyr.get("stroke_width", 2.0))) <= 3.5
    if not is_hairline:
        d_i, z_i, _, col_i, mat_i = sdf_primitive_2d_np(xx, yy, s_lyr, w, h)
        if d_i is not None and col_i[3] > 0.03:
            mask = _np.clip(0.5 - d_i * 0.85, 0.0, 1.0) * float(col_i[3])
            _record_material(buf, mask > 0.1, mat_i, mask, z_i, col_rgba=col_i, allow_fur=(role != LayerRole.INNER_EAR))


def _infer_spectral_prior_kind(spec: dict[str, Any]) -> str:
    rig = str(spec.get("rig") or "").lower()
    env = str((spec.get("environment") or {}).get("preset", "") if isinstance(spec.get("environment"), dict) else (spec.get("environment") or "")).lower()
    if rig == "owl_perched":
        return "feather"
    if rig in ("cat_sitting", "fox_sitting"):
        return "fur"
    if env == "cosmos":
        return "galaxy"
    if env == "cyber_city":
        return "city"
    if env == "winter_snow":
        return "snow"
    if any(str(l.get("id") or "").lower().startswith("aurora") for l in (spec.get("layers") or ()) if isinstance(l, dict)):
        return "aurora"
    return "generic"


def render_frame_pro(
    spec: dict[str, Any],
    *,
    critic: ContourCritic | None = None,
    trajectory_dir: str | Path | None = None,
    trajectory_stem: str = "diff",
    memory: Any | None = None,
    spectral_prior: SpectralTexturePrior | None = None,
    expert_registry: MicroExpertRegistry | None = None,
) -> tuple[TensorCanvas, TensorCanvas, dict[str, Any], Any, CriticReport, dict[str, Any]]:
    """Execute 3-Phase Artistic Pipeline:
    Phase 1: Silhouette & Constructive Depth / Semantic Region Masks
    Phase 2: Monochrome Shadows & Volumetric Lighting (Grisaille)
    Phase 3: Color Paint -> Lazy Region Neural Micro-Experts -> Global Style Synthesis.
    """
    t_render0 = time.perf_counter()
    w, h = int(spec.get("width", 480)), int(spec.get("height", 480))
    quality = str(spec.get("render_quality", "generative")).strip().lower()
    speed_profile = str(spec.get("speed_profile") or "balanced").strip().lower()
    is_turbo = speed_profile == "turbo"
    photo_mode = quality != "pro"
    generative_mode = quality in ("generative", "ddim", "diffusion")
    raw_layers = list(spec.get("layers") or spec.get("elements") or spec.get("objects") or ())

    solved_layers, _ = solve_rig_hierarchy(
        raw_layers, w, h, coord_mode=str(spec.get("coord_mode", "pixel")),
        camera=spec.get("camera") if isinstance(spec.get("camera"), dict) else None, sort_by_z=True,
    )
    repaired_layers, critic_report = (critic or ContourCritic()).analyze_and_repair(solved_layers, w, h, auto_repair=True)

    contour_layers = [
        expand_layer_for_stage1(l, w, h)
        for l in repaired_layers
        if parse_color(l.get("fill") or l.get("color") or "#ffffff")[3] > 0.03
    ]
    contour_spec = {**spec, "coord_mode": "pixel", "layers": contour_layers}
    contour_canvas, dataset = ImageGenerator().extract_contours(contour_spec)
    contour_mask = _np.clip((1.0 - contour_canvas._arr[..., :3].mean(axis=-1)) * 1.45, 0.0, 1.0) if _np is not None else None

    diff_cfg = spec.get("diffusion") if isinstance(spec.get("diffusion"), dict) else {}
    seed = int(diff_cfg.get("seed", 42))
    diff_meta: dict[str, Any] = {"sampler": "edge_locked_pde", "steps_executed": 0, "trajectory_paths": []}

    final_canvas = TensorCanvas(w, h, bg="#ffffff")
    if parse_color(spec.get("background", "#ffffff")) != (1.0, 1.0, 1.0, 1.0):
        final_canvas.draw_rect(0, 0, w, h, fill=spec["background"])

    if _np is None:
        for lyr in contour_spec["layers"]:
            execute_layer(final_canvas, lyr, contour_only=False)
        return final_canvas, contour_canvas, dataset, None, critic_report, diff_meta

    # =========================================================================
    # PHASE 1: SILHOUETTE, DEPTH, CONSTRUCTIVE MASKS & SEMANTIC REGIONS
    # =========================================================================
    buf = _init_scene_buffers(w, h)
    bg_layers, group_lists, ordered_chunks = _partition_scene_chunks(repaired_layers, w, h, photo_mode, buf)
    env_cfg = _render_backdrop_pass(final_canvas, bg_layers, spec.get("environment"), photo_mode, seed)
    if photo_mode:
        layer_ids_low = " ".join(str(l.get("id") or "").lower() for l in repaired_layers if isinstance(l, dict))
        if "aurora" in layer_ids_low:
            render_aurora_sky_np(final_canvas, seed=seed, horizon_ratio=float(env_cfg.get("horizon_ratio", 0.72)))
        if "galaxy" in layer_ids_low or str(spec.get("environment") or "").lower() == "cosmos":
            render_galaxy_nebula_np(final_canvas, seed=seed)
    light_dir = diff_cfg.get("light_dir") or env_cfg.get("light_dir", (-0.45, -0.65, 0.60))
    ambient = float(diff_cfg.get("ambient", env_cfg.get("ambient", 0.42)))

    fur_advect_noise = fur_strand_break = None
    if photo_mode:
        fx, fy = compute_fur_flow_field(w, h, buf.head_xy, buf.torso_xy, xx=final_canvas._xx, yy=final_canvas._yy)
        tuft = fbm_value_np(w, h, seed=seed + 19, base_cell=max(5.0, min(w, h) * 0.024), octaves=2 if is_turbo else 3, xx=final_canvas._xx, yy=final_canvas._yy)
        fine = fbm_value_np(w, h, seed=seed + 53, base_cell=max(2.5, min(w, h) * 0.009), octaves=1 if is_turbo else 2, xx=final_canvas._xx, yy=final_canvas._yy)
        fur_advect_noise = 0.55 * tuft + 0.45 * fine
        fur_strand_break = 0.6 * fbm_value_np(w, h, seed=seed + 71, base_cell=max(3.0, min(w, h) * 0.012), octaves=1 if is_turbo else 2, xx=final_canvas._xx, yy=final_canvas._yy) + 0.4 * _np.sin((final_canvas._xx * fx + final_canvas._yy * fy) * 0.45)

    for kind, payload in ordered_chunks:
        if kind == "group":
            _render_metaball_group(final_canvas, group_lists[payload], buf, photo_mode=photo_mode, fur_advect_noise=fur_advect_noise, fur_strand_break=fur_strand_break)
        else:
            _render_single_layer(final_canvas, payload, buf, photo_mode=photo_mode, fur_strand_break=fur_strand_break)

    # Sky mask covers background sky pixels not claimed by foreground objects
    horizon_px = float(env_cfg.get("horizon_ratio", 0.72)) * h
    sky_zone = _np.clip((horizon_px - final_canvas._yy) / max(8.0, h * 0.10), 0.0, 1.0)
    buf.region_masks["sky"] = _np.clip((1.0 - buf.fg_alpha) * sky_zone, 0.0, 1.0)

    phase_paths: dict[str, str] = {}
    t_dir = Path(trajectory_dir) if trajectory_dir is not None else None
    if t_dir is not None:
        t_dir.mkdir(parents=True, exist_ok=True)
        sil_img = _np.clip(0.92 - buf.fg_alpha * 0.72 - (contour_mask * 0.25 if contour_mask is not None else 0.0), 0.0, 1.0)
        phase_paths["phase1_silhouette"] = _save_gray_phase_png(t_dir / f"{trajectory_stem}_phase1_silhouette.png", sil_img, w, h)

    # =========================================================================
    # PHASE 2: MONOCHROME SHADOWS & VOLUMETRIC GRISAILLE VALUE PASS
    # =========================================================================
    sh_samples = 2 if is_turbo else (5 if photo_mode else 1)
    phase2_data = compute_shadow_value_map(
        w, h, buf, light_dir=light_dir, ambient=ambient,
        ao_strength=float(diff_cfg.get("ao_strength", 0.30)), soft_samples=sh_samples,
    )
    if t_dir is not None and phase2_data[0] is not None:
        phase_paths["phase2_shadows"] = _save_gray_phase_png(t_dir / f"{trajectory_stem}_phase2_shadows.png", phase2_data[0], w, h)

    # =========================================================================
    # PHASE 3: COLOR PAINT -> LOADABLE REGION MICRO-EXPERTS -> GLOBAL STYLE
    # =========================================================================
    if photo_mode:
        apply_procedural_materials_np(final_canvas, buf, seed=seed)

    depth_norm, normals = apply_pbr_and_soft_shadows(
        final_canvas, buf, light_dir=light_dir, ambient=ambient,
        ao_strength=float(diff_cfg.get("ao_strength", 0.30)), soft_samples=sh_samples,
        precomputed=phase2_data,
    )

    if photo_mode:
        apply_water_reflections_np(final_canvas, buf, seed=seed, reflect_strength=0.65)

    if photo_mode and float(buf.fur_mask.max()) > 0.05:
        apply_photoreal_fur_coat_and_kajiya(
            final_canvas, buf.fur_mask, depth_norm, normals, head_xy=buf.head_xy, torso_xy=buf.torso_xy, light_dir=light_dir, seed=seed
        )
    eye_lock_mask = None
    if photo_mode:
        for side in ("l", "r"):
            el = buf.eye_layers.get(f"eye_{side}")
            if el is not None:
                em = render_photoreal_eye_np(final_canvas, el, buf.pupil_layers.get(f"pupil_{side}"), light_dir=light_dir, seed=seed)
                if em is not None:
                    eye_lock_mask = em if eye_lock_mask is None else _np.maximum(eye_lock_mask, em)

    # Phase 3b: On-demand loaded Region Neural Micro-Experts (each isolated strictly to its own region mask!)
    applied_experts: list[dict[str, str]] = []
    if photo_mode and bool(spec.get("use_micro_experts", True)):
        registry = expert_registry or MicroExpertRegistry(memory=memory)
        reg_masks = dict(buf.region_masks)
        if eye_lock_mask is not None and "plumage_fur" in reg_masks:
            reg_masks["plumage_fur"] = reg_masks["plumage_fur"] * (1.0 - _np.clip(eye_lock_mask, 0.0, 1.0))
        painted_rgb, applied_experts = registry.apply_active_regions(
            final_canvas._arr[..., :3].astype(_np.float32),
            reg_masks,
            depth_norm=depth_norm,
            normals=normals,
            roughness=buf.roughness,
        )
        final_canvas._arr[..., :3] = painted_rgb

    # Phase 3c: Our Global Style Engine (Color Style Grading + Heun Diffusion + Camera Optics)
    if bool(diff_cfg.get("enabled", True)) and not (generative_mode or str(diff_cfg.get("mode", "")).lower() == "cascaded_ddim"):
        diffuse_edge_locked_np(
            final_canvas, contour_mask=contour_mask, depth_map=depth_norm,
            steps=int(diff_cfg.get("steps", 6 if photo_mode else 10)),
            strength=float(diff_cfg.get("strength", 0.18 if photo_mode else 0.28)),
        )

    prior_kind = str(diff_cfg.get("prior_kind") or _infer_spectral_prior_kind(spec))
    active_prior = spectral_prior or SpectralTexturePrior.load_from_memory(memory, prior_kind)
    final_canvas, diff_meta = run_style_synthesis(
        final_canvas,
        spec=spec,
        contour_mask=contour_mask,
        depth_norm=depth_norm,
        normals=normals,
        rough_map=buf.roughness,
        shadow_value_map=buf.value_map,
        eye_lock_mask=eye_lock_mask,
        spectral_prior=active_prior,
        env_cfg=env_cfg,
        trajectory_dir=trajectory_dir,
        trajectory_stem=trajectory_stem,
        seed=seed,
    )
    diff_meta["micro_experts"] = applied_experts
    diff_meta["wall_ms"] = round((time.perf_counter() - t_render0) * 1000.0, 2)
    if phase_paths:
        diff_meta["phase_paths"] = phase_paths

    return final_canvas, contour_canvas, dataset, depth_norm, critic_report, diff_meta


def render_image_pro(
    spec: dict[str, Any],
    *,
    output_dir: str | Path,
    stem: str = "image_pro",
    critic: ContourCritic | None = None,
    save_trajectory: bool = False,
    memory: Any | None = None,
    spectral_prior: SpectralTexturePrior | None = None,
    expert_registry: MicroExpertRegistry | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = int(spec.get("width", 480)), int(spec.get("height", 480))

    final_canvas, contour_canvas, dataset, depth_norm, report, diff_meta = render_frame_pro(
        spec,
        critic=critic,
        trajectory_dir=out_dir if (save_trajectory or spec.get("save_phases")) else None,
        trajectory_stem=stem,
        memory=memory,
        spectral_prior=spectral_prior,
        expert_registry=expert_registry,
    )
    if memory is not None and _np is not None and report.score >= 0.88:
        prior_kind = _infer_spectral_prior_kind(spec)
        diff_cfg = spec.get("diffusion") if isinstance(spec.get("diffusion"), dict) else {}
        if bool(diff_cfg.get("learn_prior", True)):
            learned = SpectralTexturePrior.fit_from_image(final_canvas._arr[..., :3], kind=prior_kind)
            learned.save_to_memory(memory)

    img_path = out_dir / f"{stem}.png"
    contour_img_path = out_dir / f"{stem}_contours.png"
    contour_json_path = out_dir / f"{stem}_contours.json"
    img_path.write_bytes(encode_png(final_canvas.to_rgba_bytes(), w, h))
    contour_img_path.write_bytes(encode_png(contour_canvas.to_rgba_bytes(), w, h))
    contour_json_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

    depth_path = None
    if depth_norm is not None:
        d_file = out_dir / f"{stem}_depth.png"
        d_file.write_bytes(encode_depth_png(depth_norm, w, h))
        depth_path = str(d_file)

    return {
        "kind": "image_pro",
        "width": w,
        "height": h,
        "rig": spec.get("rig"),
        "environment": spec.get("environment"),
        "render_quality": str(spec.get("render_quality", "generative")),
        "ops_executed": dataset["element_count"],
        "critic_score": report.score,
        "critic_repairs": report.repaired_count,
        "critic_issues": [iss.message for iss in report.issues],
        "lighting_3d": True,
        "diffusion_applied": bool((spec.get("diffusion") or {}).get("enabled", True)),
        "diffusion": diff_meta,
        "image_path": str(img_path),
        "contour_image_path": str(contour_img_path),
        "depth_map_path": depth_path,
        "contour_dataset_path": str(contour_json_path),
        "contour_dataset": dataset,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
