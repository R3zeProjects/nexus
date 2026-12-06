"""Photorealistic studio optics, anatomical hair-flow synthesis, ocular shading, ACES filmic tone-mapping & DoF."""
from __future__ import annotations

import math
from typing import Any, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from nexus_simple.media.math_core import TensorCanvas, clamp, parse_color


def _grid_xy(w: int, h: int, xx=None, yy=None):
    if xx is not None and yy is not None:
        return xx, yy
    g_y, g_x = _np.mgrid[0:h, 0:w].astype(_np.float32)
    return g_x, g_y


def fbm_value_np(w: int, h: int, seed: int = 42, base_cell: float = 48.0, octaves: int = 4, *, xx=None, yy=None):
    """Fast vectorized multi-octave smooth value noise normalized ~[-1..1], reusing caller XY grids when provided."""
    rng = _np.random.default_rng(int(seed))
    gx_arr, gy_arr = _grid_xy(w, h, xx, yy)
    out = _np.zeros((h, w), dtype=_np.float32)
    amp, norm = 0.52, 0.0
    for idx in range(octaves):
        cell = max(2.5, float(base_cell) * (0.5 ** idx))
        gw, gh = max(4, int(math.ceil(w / cell)) + 2), max(4, int(math.ceil(h / cell)) + 2)
        grid = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(_np.float32)
        gx, gy = _np.clip(gx_arr / cell, 0.0, gw - 1.001), _np.clip(gy_arr / cell, 0.0, gh - 1.001)
        x0, y0 = gx.astype(_np.int32), gy.astype(_np.int32)
        fx, fy = gx - x0, gy - y0
        ux, uy = fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy)
        c00, c10, c01, c11 = grid[y0, x0], grid[y0, x0 + 1], grid[y0 + 1, x0], grid[y0 + 1, x0 + 1]
        out += ((c00 * (1.0 - ux) + c10 * ux) * (1.0 - uy) + (c01 * (1.0 - ux) + c11 * ux) * uy) * amp
        norm += amp
        amp *= 0.5
    return out / max(1e-5, norm)


def _oriented_fiber_noise_np(
    w: int, h: int, fx, fy, seed: int, spacing_px: float = 2.0, length_px: float = 16.0, *, xx=None, yy=None
):
    gx, gy = _grid_xy(w, h, xx, yy)
    curl = fbm_value_np(w, h, seed=seed + 7, base_cell=max(10.0, length_px * 1.4), octaves=2, xx=gx, yy=gy)
    u = gx * fx + gy * fy
    v = -gx * fy + gy * fx + curl * (spacing_px * 1.8)
    s1 = _np.sin(v * (2.0 * math.pi / max(1.2, spacing_px)) + _np.sin(u * (2.0 * math.pi / max(4.0, length_px)) + curl * 3.2) * 1.3)
    s2 = _np.cos(v * (2.0 * math.pi / max(1.0, spacing_px * 1.45)) - u * (1.4 * math.pi / max(5.0, length_px * 0.8)) + seed)
    fine = fbm_value_np(w, h, seed=seed + 23, base_cell=max(2.5, spacing_px * 1.6), octaves=2, xx=gx, yy=gy)
    clumps = fbm_value_np(w, h, seed=seed + 91, base_cell=max(8.0, length_px * 0.75), octaves=3, xx=gx, yy=gy)
    return _np.clip(0.32 * s1 + 0.20 * s2 + 0.23 * fine + 0.35 * clumps, -1.0, 1.0)


def build_studio_cyclorama_backdrop(
    canvas: TensorCanvas,
    *,
    top_hex: str = "#ede4d8",
    floor_hex: str = "#d8cab8",
    bokeh_tint: str = "#fff7e6",
    horizon_ratio: float = 0.68,
    seed: int = 42,
) -> None:
    """Render photographic studio cyclorama cove, spotlight vignette, tabletop grain, and circular DoF bokeh."""
    if _np is None:
        return
    w, h = canvas.width, canvas.height
    xx, yy = canvas._xx, canvas._yy
    top_c, fl_c, bk_c = parse_color(top_hex)[:3], parse_color(floor_hex)[:3], parse_color(bokeh_tint)[:3]

    ny = yy / max(1.0, float(h - 1))
    nx = (xx / max(1.0, float(w - 1))) - 0.5
    wt = _np.clip((ny - (horizon_ratio - 0.14)) / 0.24, 0.0, 1.0)
    wall_smooth = wt * wt * (3.0 - 2.0 * wt)

    rgb = _np.zeros((h, w, 3), dtype=_np.float32)
    for ch in range(3):
        rgb[..., ch] = top_c[ch] * (1.0 - wall_smooth) + fl_c[ch] * wall_smooth

    spot = _np.exp(-(((xx - w * 0.46) / (w * 0.55)) ** 2 + ((yy - h * 0.42) / (h * 0.52)) ** 2) * 1.15)
    vignette = 1.0 - 0.24 * _np.clip((nx * 1.6) ** 2 + ((ny - 0.48) * 1.45) ** 2, 0.0, 1.0)
    rgb *= (0.76 + 0.32 * spot[..., None]) * vignette[..., None]

    macro_tex = fbm_value_np(w, h, seed=seed + 3, base_cell=max(16.0, min(w, h) * 0.09), octaves=3, xx=xx, yy=yy)
    table_grain = _np.sin(ny * 120.0 + macro_tex * 4.5) * 0.5 + macro_tex * 0.5
    rgb += (macro_tex[..., None] * 0.018 * (1.0 - wall_smooth[..., None])) + (table_grain[..., None] * 0.014 * wall_smooth[..., None])

    rng = _np.random.default_rng(int(seed) + 101)
    sky_mask = 1.0 - wall_smooth
    for _ in range(12):
        bx, by = float(rng.uniform(0.08 * w, 0.92 * w)), float(rng.uniform(0.06 * h, (horizon_ratio - 0.05) * h))
        br, b_int = float(rng.uniform(0.035 * min(w, h), 0.11 * min(w, h))), float(rng.uniform(0.04, 0.11))
        d_b = _np.hypot(xx - bx, yy - by) / max(1.0, br)
        disc = _np.clip(1.0 - _np.maximum(0.0, d_b - 0.82) / 0.25, 0.0, 1.0) * _np.clip(0.82 + 0.30 * (d_b ** 2), 0.0, 1.15)
        for ch in range(3):
            rgb[..., ch] += disc * sky_mask * b_int * bk_c[ch]

    canvas._arr[..., :3] = _np.clip(rgb, 0.0, 1.0)


def compute_fur_flow_field(w: int, h: int, head_xy: Sequence[float], torso_xy: Sequence[float], *, xx=None, yy=None):
    """Build continuous anatomical hair-growth vector field (radial outward from muzzle/face -> downward body)."""
    gx, gy = _grid_xy(w, h, xx, yy)
    hx, hy = float(head_xy[0]), float(head_xy[1])
    tx, ty = float(torso_xy[0]), float(torso_xy[1])

    dx_h, dy_h = gx - hx, gy - hy
    mag_h = _np.hypot(dx_h, dy_h) + 1e-4
    dx_b = (gx - tx) * 0.45
    dy_b = _np.full_like(gy, max(20.0, h * 0.18))
    mag_b = _np.hypot(dx_b, dy_b) + 1e-4

    neck_y = hy + (ty - hy) * 0.42
    bt = _np.clip((gy - (neck_y - h * 0.08)) / max(10.0, h * 0.16), 0.0, 1.0)
    blend = bt * bt * (3.0 - 2.0 * bt)

    fx = (dx_h / mag_h) * (1.0 - blend) + (dx_b / mag_b) * blend
    fy = (dy_h / mag_h) * (1.0 - blend) + (dy_b / mag_b) * blend
    mag = _np.hypot(fx, fy) + 1e-5
    return fx / mag, fy / mag


def apply_photoreal_fur_coat_and_kajiya(
    canvas: TensorCanvas,
    fur_mask,
    depth_norm,
    normals,
    *,
    head_xy: Sequence[float],
    torso_xy: Sequence[float],
    light_dir: Sequence[float] = (-0.45, -0.65, 0.60),
    seed: int = 42,
) -> None:
    """Synthesize directional guard-hairs, undercoat warmth, and anisotropic Kajiya-Kay hair sheen."""
    if _np is None or fur_mask is None:
        return
    w, h = canvas.width, canvas.height
    fx, fy = compute_fur_flow_field(w, h, head_xy, torso_xy, xx=canvas._xx, yy=canvas._yy)
    scale_px = clamp(min(w, h) / 480.0, 0.45, 2.5)
    fibers = _oriented_fiber_noise_np(w, h, fx, fy, seed=seed, spacing_px=2.1 * scale_px, length_px=19.0 * scale_px, xx=canvas._xx, yy=canvas._yy)

    arr = canvas._arr
    rgb = arr[..., :3]
    fm = _np.clip(fur_mask, 0.0, 1.0)[..., None]

    warm_shift = _np.array([0.045, 0.025, -0.010], dtype=_np.float32)[None, None, :]
    coat_mod = rgb * (1.0 + fibers[..., None] * 0.22) + _np.maximum(0.0, fibers[..., None]) * warm_shift

    lx, ly, lz = float(light_dir[0]), float(light_dir[1]), float(light_dir[2])
    hx, hy, hz = lx, ly, lz + 1.0
    hl = math.sqrt(hx * hx + hy * hy + hz * hz) or 1.0
    tdoth = fx * (hx / hl) + fy * (hy / hl)
    kajiya = _np.power(_np.sqrt(_np.maximum(0.0, 1.0 - _np.clip(tdoth * tdoth, 0.0, 1.0))), 10.0)
    sheen_mask = _np.clip(0.5 + 0.5 * fibers, 0.1, 1.0) * (depth_norm if depth_norm is not None else 1.0)
    fur_sheen = (kajiya * sheen_mask * 0.16)[..., None]

    arr[..., :3] = _np.clip(rgb * (1.0 - fm) + (coat_mod + fur_sheen) * fm, 0.0, 1.0)


def render_photoreal_eye_np(
    canvas: TensorCanvas,
    eye_layer: dict[str, Any],
    pupil_layer: dict[str, Any] | None = None,
    *,
    light_dir: Sequence[float] = (-0.45, -0.65, 0.60),
    seed: int = 42,
) -> Any:
    """Render recessed eye socket AO, radial fibrous iris, limbal ring, deep pupil & dual studio catchlights."""
    if _np is None:
        return None
    w, h = canvas.width, canvas.height
    xx, yy = canvas._xx, canvas._yy
    cx, cy = float(eye_layer.get("cx", w * 0.5)), float(eye_layer.get("cy", h * 0.5))
    rx, ry = max(2.0, float(eye_layer.get("rx", 16.0))), max(2.0, float(eye_layer.get("ry", 14.0)))
    angle = math.radians(float((eye_layer.get("transform") or {}).get("rotate_deg", 0.0)))
    ca, sa = math.cos(-angle), math.sin(-angle)
    dx, dy = xx - cx, yy - cy
    lx, ly = dx * ca - dy * sa, dx * sa + dy * ca

    r_ell = _np.hypot(lx / rx, ly / ry)
    eye_mask = _np.clip((1.02 - r_ell) * min(rx, ry) * 0.65, 0.0, 1.0)
    liner = _np.clip((1.22 - r_ell) / 0.20, 0.0, 1.0) * (1.0 - _np.clip((1.01 - r_ell) / 0.08, 0.0, 1.0))

    arr = canvas._arr
    arr[..., :3] *= (1.0 - 0.55 * liner[..., None])

    iris_col = parse_color(eye_layer.get("fill") or "#2fa36b")[:3]
    theta = _np.arctan2(ly, lx)
    radial = 0.55 * _np.sin(theta * 24.0 + r_ell * 5.0 + seed) + 0.45 * _np.cos(theta * 38.0 - seed)
    limbal = _np.clip((r_ell - 0.78) / 0.22, 0.0, 1.0)
    iris_lum = (0.78 + 0.24 * radial + 0.16 * (1.0 - _np.clip(r_ell * 1.2, 0.0, 1.0))) * (1.0 - 0.65 * limbal)
    lid_shadow = 0.52 + 0.48 * _np.clip((ly / ry + 0.65) / 1.15, 0.0, 1.0)

    iris_rgb = _np.zeros((h, w, 3), dtype=_np.float32)
    for ch in range(3):
        iris_rgb[..., ch] = _np.clip(iris_col[ch] * iris_lum * lid_shadow, 0.0, 1.0)

    prx, pry = float((pupil_layer or {}).get("rx", rx * 0.36)), float((pupil_layer or {}).get("ry", ry * 0.76))
    pup_mask = _np.clip((1.03 - _np.hypot(lx / max(1.0, prx), ly / max(1.0, pry))) * min(prx, pry) * 0.7, 0.0, 1.0)
    iris_rgb *= (1.0 - pup_mask[..., None] * 0.94)

    d_glint1 = _np.hypot((xx - (cx - rx * 0.30)) / max(1.5, rx * 0.22), (yy - (cy - ry * 0.32)) / max(1.2, ry * 0.18))
    d_glint2 = _np.hypot(xx - (cx + rx * 0.26), yy - (cy + ry * 0.24)) / max(1.0, min(rx, ry) * 0.11)
    glint = _np.clip(_np.clip((1.05 - d_glint1) * 2.2, 0.0, 1.0) + _np.clip((1.05 - d_glint2) * 2.2, 0.0, 1.0) * 0.65, 0.0, 1.0)[..., None]

    caustic = _np.clip(1.0 - _np.hypot(lx / (rx * 0.72), (ly - ry * 0.38) / (ry * 0.45)), 0.0, 1.0) * (1.0 - pup_mask) * 0.22
    iris_rgb = _np.clip((iris_rgb + caustic[..., None]) * (1.0 - glint) + glint * 1.15, 0.0, 1.15)
    arr[..., :3] = arr[..., :3] * (1.0 - eye_mask[..., None]) + iris_rgb * eye_mask[..., None]
    return eye_mask


def apply_aerial_depth_haze(
    rgb,
    depth_norm,
    *,
    haze_color: str | tuple[float, float, float] = "#9ab4d6",
    strength: float = 0.22,
    w: int = 0,
    h: int = 0,
):
    """Apply physically-inspired aerial depth fog/mist blending far terrain & shadows smoothly into atmosphere."""
    if _np is None or depth_norm is None or strength <= 1e-4:
        return rgb
    hc = parse_color(haze_color)[:3] if isinstance(haze_color, str) else haze_color
    h_arr = _np.asarray(hc, dtype=_np.float32).reshape(1, 1, 3)
    hh, ww = rgb.shape[:2]
    ny = _np.linspace(0.0, 1.0, hh, dtype=_np.float32)[:, None]
    # Preserve sky zenith (depth_norm == 0 near top) and foreground focal plane (depth_norm >= 0.45),
    # while wrapping mid/far horizon bands (0.04 < depth_norm < 0.55) in atmospheric mist.
    mid_far = _np.clip((0.55 - depth_norm) / 0.55, 0.0, 1.0) * _np.clip(depth_norm * 8.0, 0.0, 1.0)
    horizon_band = _np.exp(-((ny - 0.58) / 0.24) ** 2) * (1.0 - _np.clip(depth_norm * 1.4, 0.0, 1.0)) * 0.45
    fog = _np.clip(_np.maximum(mid_far, horizon_band) * float(strength), 0.0, 0.65)[..., None]
    return rgb * (1.0 - fog) + h_arr * fog


def apply_chromatic_aberration(rgb, strength: float = 0.0028):
    """Apply subtle radial optical lens dispersion (R scaled slightly out, B inward), keeping center razor sharp."""
    if _np is None or strength <= 1e-5:
        return rgb
    h, w = rgb.shape[:2]
    if w < 16 or h < 16:
        return rgb
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    yy, xx = _np.mgrid[0:h, 0:w].astype(_np.float32)
    dx, dy = (xx - cx) / max(1.0, cx), (yy - cy) / max(1.0, cy)
    r2 = dx * dx + dy * dy
    edge_w = _np.clip(r2 * 1.15, 0.0, 1.25)

    def _sample_shifted(chan, factor: float):
        sx = _np.clip(xx - dx * edge_w * (factor * w), 0.0, w - 1.001)
        sy = _np.clip(yy - dy * edge_w * (factor * h), 0.0, h - 1.001)
        x0, y0 = sx.astype(_np.int32), sy.astype(_np.int32)
        fx, fy = sx - x0, sy - y0
        c00, c10 = chan[y0, x0], chan[y0, x0 + 1]
        c01, c11 = chan[y0 + 1, x0], chan[y0 + 1, x0 + 1]
        return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy

    out = rgb.copy()
    out[..., 0] = _sample_shifted(rgb[..., 0], float(strength))
    out[..., 2] = _sample_shifted(rgb[..., 2], -float(strength))
    return out


def apply_photoreal_camera_optics(
    canvas: TensorCanvas,
    depth_norm,
    *,
    focal_z: float = 0.65,
    dof_strength: float = 0.24,
    bloom_strength: float = 0.26,
    grain_amount: float = 0.0035,
    haze_strength: float = 0.12,
    haze_color: str | tuple[float, float, float] = "#9ab4d6",
    chroma_strength: float = 0.0010,
    eye_lock_mask=None,
    seed: int = 42,
) -> TensorCanvas:
    """Apply clean aerial depth haze, gentle background DoF bokeh, specular bloom, subtle optical chroma fringe & ACES curve."""
    if _np is None:
        return canvas
    w, h = canvas.width, canvas.height
    rgb = canvas._arr[..., :3].copy()
    eye_ref = rgb.copy() if eye_lock_mask is not None else None

    rgb = apply_aerial_depth_haze(rgb, depth_norm, haze_color=haze_color, strength=haze_strength, w=w, h=h)

    if depth_norm is not None and dof_strength > 1e-3 and w >= 8 and h >= 8:
        blur_base = rgb.copy()
        for _ in range(2):
            tmp = (_np.roll(blur_base, -2, axis=1) + _np.roll(blur_base, 2, axis=1)) * 0.12 + (_np.roll(blur_base, -1, axis=1) + _np.roll(blur_base, 1, axis=1)) * 0.22 + blur_base * 0.32
            blur_base = (_np.roll(tmp, -2, axis=0) + _np.roll(tmp, 2, axis=0)) * 0.12 + (_np.roll(tmp, -1, axis=0) + _np.roll(tmp, 1, axis=0)) * 0.22 + tmp * 0.32
        # Only soften distant backdrop & extreme close-out-of-focus edges; keep subject & architecture sharp!
        fg_coc = _np.clip((_np.abs(depth_norm - focal_z) - 0.35) * 0.9 * float(dof_strength), 0.0, 0.35)
        bg_coc = _np.clip((0.10 - depth_norm) / 0.10, 0.0, 1.0) * 0.25 * float(dof_strength)
        coc = _np.maximum(fg_coc, bg_coc)[..., None]
        rgb = rgb * (1.0 - coc) + blur_base * coc

    if bloom_strength > 1e-3 and w >= 8 and h >= 8:
        lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        hi = _np.clip((lum - 0.78) * 3.2, 0.0, 1.0)[..., None] * rgb
        for _ in range(3):
            hi = 0.25 * (_np.roll(hi, -1, axis=0) + _np.roll(hi, 1, axis=0) + _np.roll(hi, -1, axis=1) + _np.roll(hi, 1, axis=1))
        rgb = rgb + hi * float(bloom_strength)

    if chroma_strength > 1e-5:
        rgb = apply_chromatic_aberration(rgb, strength=chroma_strength)

    if eye_lock_mask is not None and eye_ref is not None:
        el = _np.clip(eye_lock_mask, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - el) + eye_ref * el

    x = _np.maximum(0.0, rgb * 1.07)
    aces = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    rgb = _np.clip(0.32 * _np.clip(rgb, 0.0, 1.0) + 0.68 * aces, 0.0, 1.0)

    if grain_amount > 1e-4:
        rng = _np.random.default_rng(int(seed) + 777)
        rgb = _np.clip(rgb + rng.normal(0.0, float(grain_amount), size=(h, w, 1)).astype(_np.float32), 0.0, 1.0)

    canvas._arr[..., :3] = rgb
    return canvas
