"""Studio PBR lighting, multi-sample soft area ray-marched shadows, and edge-locked bilateral refinement."""
from __future__ import annotations

import math
from typing import Any, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from nexus_simple.media.math_core import TensorCanvas, clamp

from .contracts import SceneBuffers


def _ray_march_soft_shadow(
    global_depth,
    w: int,
    h: int,
    lx: float,
    ly: float,
    lz: float,
    max_d: float,
    soft_samples: int,
):
    shadow_occ = _np.zeros((h, w), dtype=_np.float32)
    step_scale = max(1.5, min(w, h) * 0.0085)
    taps = ((0.0, 0.0), (-0.28, -0.18), (0.28, 0.18), (-0.18, 0.28), (0.18, -0.28))[: max(1, int(soft_samples))]
    for jx, jy in taps:
        tap_occ = _np.zeros((h, w), dtype=_np.float32)
        jlx, jly = lx + jx, ly + jy
        for step_idx in range(1, 9):
            ox, oy = int(round(jlx * step_idx * step_scale)), int(round(jly * step_idx * step_scale))
            sampled = _np.roll(_np.roll(global_depth, oy, axis=0), ox, axis=1)
            ray_h = global_depth + lz * step_idx * step_scale * 1.45
            diff_h = _np.clip((sampled - ray_h) / max(4.0, max_d * 0.16), 0.0, 1.0)
            tap_occ = _np.maximum(tap_occ, diff_h * (1.0 - 0.07 * step_idx))
        shadow_occ += tap_occ / float(len(taps))
    return shadow_occ


def compute_shadow_value_map(
    w: int,
    h: int,
    buffers: SceneBuffers,
    *,
    light_dir: Sequence[float] = (-0.45, -0.65, 0.60),
    ambient: float = 0.42,
    ao_strength: float = 0.30,
    soft_samples: int = 5,
) -> tuple[Any | None, Any | None, Any | None, Any | None, Any | None, Any | None, Any | None]:
    """Phase 2 (Grisaille / Shadows): compute monochrome shading, soft shadows, AO, rim & specular prior to colorization."""
    if _np is None or buffers.depth_raw is None:
        return None, None, None, None, None, None, None
    global_depth = buffers.depth_raw
    max_d = float(global_depth.max())
    if max_d <= 1e-4:
        return None, None, None, None, None, global_depth, None

    z_norm = global_depth / max(1.0, max_d)
    dz_dx = _np.zeros_like(global_depth)
    dz_dy = _np.zeros_like(global_depth)
    if w >= 3 and h >= 3:
        dz_dx[:, 1:-1] = (global_depth[:, 2:] - global_depth[:, :-2]) * 0.5
        dz_dy[1:-1, :] = (global_depth[2:, :] - global_depth[:-2, :]) * 0.5

    inv_len = 1.0 / _np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
    nx, ny, nz = -dz_dx * inv_len, -dz_dy * inv_len, inv_len

    lx, ly, lz = float(light_dir[0]), float(light_dir[1]), float(light_dir[2])
    l_len = math.sqrt(lx * lx + ly * ly + lz * lz) or 1.0
    lx, ly, lz = lx / l_len, ly / l_len, lz / l_len

    hx, hy, hz = lx, ly, lz + 1.0
    h_len = math.sqrt(hx * hx + hy * hy + hz * hz) or 1.0
    hx, hy, hz = hx / h_len, hy / h_len, hz / h_len

    ndotl = _np.clip((nx * lx + ny * ly + nz * lz) * 0.65 + 0.35, 0.0, 1.0)
    ndoth = _np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)

    ao = 1.0 - float(ao_strength) * _np.clip(_np.hypot(dz_dx, dz_dy) * 0.075, 0.0, 1.0)
    spec_lobe = buffers.specular * _np.power(ndoth, buffers.gloss_power) * 0.72
    shadow_occ = _ray_march_soft_shadow(global_depth, w, h, lx, ly, lz, max_d, soft_samples)

    obj_mask = _np.clip(buffers.fg_alpha, 0.0, 1.0)
    shade = float(ambient) + (1.0 - float(ambient)) * ndotl * ao * (1.0 - 0.34 * shadow_occ)
    warm_bounce = _np.clip(ny, 0.0, 1.0) * 0.06
    rim_weight = buffers.sss * _np.power(_np.clip(1.0 - nz, 0.0, 1.0), 2.3) * 0.42

    # Grisaille value map [0..1] visualizing pure monochrome light & shadows before painting colors
    bg_val = _np.clip(0.28 * (1.0 - 0.28 * shadow_occ), 0.0, 1.0)
    fg_val = _np.clip(0.58 * shade + rim_weight * 0.48 + spec_lobe * 0.85 + warm_bounce * 0.5, 0.0, 1.0)
    value_map = bg_val * (1.0 - obj_mask) + fg_val * obj_mask
    buffers.value_map = value_map
    return value_map, shade, spec_lobe, rim_weight, shadow_occ, z_norm, _np.stack((nx, ny, nz), axis=-1)


def apply_pbr_and_soft_shadows(
    canvas: TensorCanvas,
    buffers: SceneBuffers,
    *,
    light_dir: Sequence[float] = (-0.45, -0.65, 0.60),
    ambient: float = 0.42,
    ao_strength: float = 0.30,
    soft_samples: int = 5,
    precomputed: tuple[Any, ...] | None = None,
) -> tuple[Any | None, Any | None]:
    """Phase 3a (Paint over Shadows): bind albedo paint colors with precomputed Phase-2 shadow/lighting fields."""
    if _np is None or buffers.depth_raw is None:
        return None, None
    w, h = canvas.width, canvas.height
    if precomputed is None:
        precomputed = compute_shadow_value_map(
            w, h, buffers, light_dir=light_dir, ambient=ambient, ao_strength=ao_strength, soft_samples=soft_samples
        )
    value_map, shade, spec_lobe, rim_weight, shadow_occ, z_norm, normals = precomputed
    if shade is None:
        return z_norm, None

    obj_mask = _np.clip(buffers.fg_alpha, 0.0, 1.0)
    ny = normals[..., 1]
    warm_bounce = _np.clip(ny, 0.0, 1.0) * 0.06
    arr = canvas._arr
    bounce_rgb = (1.0, 0.96, 0.72)
    sss_bias = (0.35, 0.25, 0.15)
    em_m = _np.clip(buffers.emissive_mask, 0.0, 1.0) if buffers.emissive_mask is not None else None

    for ch in range(3):
        albedo = arr[..., ch]
        sss_tinted = rim_weight * (0.65 * albedo + sss_bias[ch])
        lit_fg = _np.clip(albedo * shade + sss_tinted + spec_lobe + warm_bounce * bounce_rgb[ch], 0.0, 1.0)
        lit_bg = _np.clip(albedo * (1.0 - 0.28 * shadow_occ), 0.0, 1.0)
        combined = lit_bg * (1.0 - obj_mask) + lit_fg * obj_mask
        if em_m is not None:
            # Emissives stay self-luminous without key-shadow darkening
            combined = combined * (1.0 - em_m * 0.92) + albedo * (em_m * 0.96)
        arr[..., ch] = _np.clip(combined, 0.0, 1.0)

    # Real spatial radiance spill (colored light bleeding onto adjacent snow, walls & foreground)
    if em_m is not None and buffers.emissive_color is not None and float(em_m.max()) > 0.05 and w >= 12 and h >= 12:
        spill = buffers.emissive_color * em_m[..., None]
        for _ in range(8):
            tmp = (_np.roll(spill, -2, axis=1) + _np.roll(spill, 2, axis=1)) * 0.16 + (_np.roll(spill, -1, axis=1) + _np.roll(spill, 1, axis=1)) * 0.20 + spill * 0.28
            spill = (_np.roll(tmp, -2, axis=0) + _np.roll(tmp, 2, axis=0)) * 0.16 + (_np.roll(tmp, -1, axis=0) + _np.roll(tmp, 1, axis=0)) * 0.20 + tmp * 0.28
        arr[..., :3] = _np.clip(arr[..., :3] + spill * (0.48 * (1.0 - em_m[..., None] * 0.65)), 0.0, 1.0)

    return z_norm, normals


def apply_water_reflections_np(
    canvas: TensorCanvas,
    buffers: SceneBuffers,
    *,
    seed: int = 42,
    reflect_strength: float = 0.62,
) -> None:
    """Reflect sky, auroras, neon buildings & cottage glow onto water/wet-street masks with Fresnel wave ripple."""
    if _np is None:
        return
    water_m = buffers.material_masks.get("water")
    if water_m is None or float(water_m.max()) <= 0.05:
        return
    h, w = canvas.height, canvas.width
    ys_water = _np.where(water_m > 0.25)[0]
    if len(ys_water) == 0:
        return
    shore_y = float(_np.percentile(ys_water, 3))
    yy, xx = canvas._yy, canvas._xx
    dist_y = _np.maximum(0.0, yy - shore_y)

    # Smooth horizontal capillary wave distortion
    wave1 = _np.sin(dist_y * 0.42 + xx * 0.045 + seed) * (1.2 + 0.018 * dist_y)
    wave2 = _np.cos(dist_y * 0.95 - xx * 0.07 + seed * 1.7) * 0.8
    src_y = _np.clip((shore_y - dist_y * 0.92 + wave2).astype(_np.int32), 0, max(0, int(shore_y) - 1 if int(shore_y) > 1 else h - 1))
    src_x = _np.clip((xx + wave1).astype(_np.int32), 0, w - 1)

    rgb = canvas._arr[..., :3]
    refl = rgb[src_y, src_x]
    # Vertical gentle soft blur along reflection streaks
    refl = 0.50 * refl + 0.25 * _np.roll(refl, 1, axis=0) + 0.25 * _np.roll(refl, -1, axis=0)
    shimmer = 0.85 + 0.15 * _np.sin(dist_y * 0.55 + xx * 0.08)
    fresnel = _np.clip(0.32 + 0.60 * (dist_y / max(12.0, float(h) - shore_y)), 0.25, 0.82) * float(reflect_strength)
    wm = _np.clip(water_m, 0.0, 1.0)[..., None]
    water_mix = _np.clip(rgb * (1.0 - fresnel[..., None]) + refl * shimmer[..., None] * fresnel[..., None], 0.0, 1.0)
    canvas._arr[..., :3] = rgb * (1.0 - wm) + water_mix * wm


def diffuse_edge_locked_np(
    canvas: TensorCanvas,
    *,
    contour_mask,
    depth_map,
    steps: int = 8,
    strength: float = 0.22,
) -> TensorCanvas:
    """Edge-locked bilateral reverse denoising refinement preserving fur strands, irises, and whiskers."""
    if _np is None:
        return canvas
    amt = clamp(float(strength), 0.0, 0.95)
    n_steps = max(1, min(24, int(steps)))
    if amt <= 1e-4:
        return canvas

    w, h = canvas.width, canvas.height
    arr = canvas._arr
    cur = arr[..., :3].copy()

    barrier = _np.zeros((h, w), dtype=_np.float32)
    if contour_mask is not None:
        barrier = _np.maximum(barrier, _np.clip(contour_mask, 0.0, 1.0))
    if depth_map is not None and w >= 3 and h >= 3:
        zg = _np.zeros((h, w), dtype=_np.float32)
        zg[1:-1, 1:-1] = _np.hypot(depth_map[1:-1, 2:] - depth_map[1:-1, :-2], depth_map[2:, 1:-1] - depth_map[:-2, 1:-1])
        barrier = _np.maximum(barrier, _np.clip(zg * 4.5, 0.0, 0.94))

    edge_open = _np.clip(1.0 - barrier * 0.94, 0.04, 1.0)[..., None]
    sigma_c2 = 0.018 + 0.024 * amt
    lr = clamp(0.14 + 0.18 * amt, 0.08, 0.32)

    if w >= 3 and h >= 3:
        for s_idx in range(n_steps):
            acc = cur.copy()
            w_sum = _np.ones((h, w, 1), dtype=_np.float32)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nbr = _np.roll(_np.roll(cur, dy, axis=0), dx, axis=1)
                diff = cur - nbr
                wij = _np.exp(-_np.sum(diff * diff, axis=-1, keepdims=True) / sigma_c2) * edge_open
                if depth_map is not None:
                    zn = _np.roll(_np.roll(depth_map, dy, axis=0), dx, axis=1)
                    wij = wij * _np.exp(-((depth_map - zn) ** 2)[..., None] / 0.020)
                acc += wij * nbr
                w_sum += wij
            cur = cur + lr * ((acc / w_sum) - cur) * (1.0 - 0.15 * s_idx / max(1, n_steps))

    arr[..., :3] = _np.clip(cur, 0.0, 1.0)
    return canvas
