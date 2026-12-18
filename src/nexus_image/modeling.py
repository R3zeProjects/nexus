"""3D CSG operations, Lathe surfaces of revolution, Noise-sculpted blobs, and Environment Designers."""
from __future__ import annotations

import math
from typing import Any, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from nexus_simple.media.math_core import TensorCanvas, parse_color

from .photoreal import build_studio_cyclorama_backdrop, fbm_value_np


def csg_subtract(d_base, d_cut, k: float = 0.0):
    """Smooth or crisp CSG difference A \\ B: max(d_A, -d_B) (or polynomial smooth subtraction)."""
    if k <= 1e-4:
        return _np.maximum(d_base, -d_cut)
    h = _np.clip(0.5 - 0.5 * (d_base + d_cut) / k, 0.0, 1.0)
    return (d_base * (1.0 - h) + (-d_cut) * h) + k * h * (1.0 - h)


def csg_intersect(d_a, d_b, k: float = 0.0):
    """Smooth or crisp CSG intersection A ∩ B."""
    if k <= 1e-4:
        return _np.maximum(d_a, d_b)
    h = _np.clip(0.5 - 0.5 * (d_b - d_a) / k, 0.0, 1.0)
    return (d_b * (1.0 - h) + d_a * h) + k * h * (1.0 - h)


def sdf_lathe_profile_np(
    lx,
    ly,
    *,
    cx: float,
    cy: float,
    h_box: float,
    radii: Sequence[float],
    w: int,
    h: int,
    scale_f: float = 1.0,
):
    """Evaluate exact 2D projected silhouette SDF of a 3D surface of revolution (mug, vase, bottle, lamp)."""
    prof = [max(1.0, float(r)) for r in (radii or [24.0, 28.0, 22.0])]
    if len(prof) < 2:
        prof = prof * 2
    y_top = cy - h_box * 0.5
    y_bot = cy + h_box * 0.5
    t_v = _np.clip((ly - y_top) / max(1.0, h_box), 0.0, 1.0)
    idx_f = t_v * (len(prof) - 1)
    i0 = _np.clip(idx_f.astype(_np.int32), 0, len(prof) - 2)
    frac = idx_f - i0
    prof_arr = _np.asarray(prof, dtype=_np.float32)
    half_w = prof_arr[i0] * (1.0 - frac) + prof_arr[i0 + 1] * frac

    dx = _np.abs(lx - cx) - half_w
    dy = _np.maximum(y_top - ly, ly - y_bot)
    d = (_np.hypot(_np.maximum(dx, 0.0), _np.maximum(dy, 0.0)) + _np.minimum(_np.maximum(dx, dy), 0.0)) * scale_f
    r_ref = max(2.0, float(max(prof)))
    return d, r_ref, min(r_ref * 0.85, h_box * 0.45)


def sdf_blob_np(
    lx,
    ly,
    *,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    w: int,
    h: int,
    seed: int = 17,
    sculpt_amp: float = 10.0,
    sculpt_cell: float = 28.0,
    scale_f: float = 1.0,
):
    """Evaluate organic multi-octave FBM noise-sculpted 3D SDF (rocks, clouds, bushes, foliage)."""
    r_ref = max(2.0, min(rx, ry))
    d_ell = (_np.hypot((lx - cx) / max(1.0, rx), (ly - cy) / max(1.0, ry)) - 1.0) * r_ref * scale_f
    disp = fbm_value_np(w, h, seed=int(seed), base_cell=max(4.0, float(sculpt_cell)), octaves=3)
    d = d_ell - disp * float(sculpt_amp)
    return d, r_ref, r_ref * 0.82


ENVIRONMENT_PRESETS: dict[str, dict[str, Any]] = {
    "studio": {
        "kind": "cyclorama",
        "top_hex": "#ede4d8",
        "floor_hex": "#d8cab8",
        "bokeh_tint": "#fff7e6",
        "light_dir": (-0.45, -0.65, 0.60),
        "ambient": 0.42,
        "horizon_ratio": 0.68,
    },
    "dark_luxury": {
        "kind": "cyclorama",
        "top_hex": "#181d26",
        "floor_hex": "#0c0f15",
        "bokeh_tint": "#ffd28a",
        "light_dir": (-0.35, -0.75, 0.56),
        "ambient": 0.28,
        "horizon_ratio": 0.70,
    },
    "sunset": {
        "kind": "outdoor",
        "sky_top": "#2d3561",
        "sky_mid": "#c05c7e",
        "sky_low": "#f3826f",
        "floor_hex": "#3b2c35",
        "sun_xy": (0.76, 0.28),
        "sun_color": "#ffe19c",
        "hills": True,
        "hill_color": "#442c42",
        "bokeh_tint": "#ffd080",
        "light_dir": (0.55, -0.55, 0.62),
        "ambient": 0.38,
        "horizon_ratio": 0.68,
    },
    "night_neon": {
        "kind": "outdoor",
        "sky_top": "#050914",
        "sky_mid": "#0e1733",
        "sky_low": "#1c2246",
        "floor_hex": "#0c1220",
        "horizon_hex": "#16203d",
        "sun_xy": None,
        "sun_color": "#dbeafe",
        "hills": True,
        "hill_color": "#111a2e",
        "stars": 130,
        "bokeh_tint": "#38bdf8",
        "bokeh_tint2": "#a855f7",
        "bokeh_count": 0,
        "light_dir": (-0.50, -0.60, 0.62),
        "ambient": 0.36,
        "horizon_ratio": 0.72,
    },
    "forest_day": {
        "kind": "outdoor",
        "sky_top": "#89c4f4",
        "sky_mid": "#cbe8ff",
        "sky_low": "#eef8ff",
        "floor_hex": "#5e8747",
        "sun_xy": (0.80, 0.18),
        "sun_color": "#fff4bf",
        "hills": True,
        "hill_color": "#4f754a",
        "bokeh_tint": "#e8ffd6",
        "light_dir": (0.45, -0.70, 0.55),
        "ambient": 0.45,
        "horizon_ratio": 0.70,
    },
    "winter_snow": {
        "kind": "outdoor",
        "sky_top": "#355070",
        "sky_mid": "#6d8aa8",
        "sky_low": "#cbd7e6",
        "floor_hex": "#dde6f0",
        "horizon_hex": "#cbd7e6",
        "sun_xy": (0.75, 0.22),
        "sun_color": "#f8fafc",
        "hills": True,
        "hill_color": "#879cb4",
        "bokeh_tint": "#e0f2fe",
        "light_dir": (0.42, -0.62, 0.65),
        "ambient": 0.48,
        "horizon_ratio": 0.70,
    },
    "cyber_city": {
        "kind": "outdoor",
        "sky_top": "#040612",
        "sky_mid": "#0c122b",
        "sky_low": "#221642",
        "floor_hex": "#080b14",
        "horizon_hex": "#251c4d",
        "sun_xy": None,
        "sun_color": "#c7d2fe",
        "hills": False,
        "stars": 110,
        "bokeh_tint": "#22d3ee",
        "bokeh_tint2": "#f472b6",
        "bokeh_count": 0,
        "light_dir": (-0.42, -0.58, 0.69),
        "ambient": 0.34,
        "horizon_ratio": 0.74,
    },
    "cosmos": {
        "kind": "outdoor",
        "sky_top": "#02030a",
        "sky_mid": "#080d22",
        "sky_low": "#120c29",
        "floor_hex": "#02030a",
        "horizon_hex": "#120c29",
        "sun_xy": None,
        "sun_color": "#fde68a",
        "hills": False,
        "stars": 260,
        "bokeh_tint": "#a855f7",
        "bokeh_tint2": "#38bdf8",
        "bokeh_count": 0,
        "light_dir": (-0.35, -0.48, 0.80),
        "ambient": 0.38,
        "horizon_ratio": 0.98,
    },
}


def build_environment_backdrop(canvas: TensorCanvas, env_spec: str | dict[str, Any], *, seed: int = 42) -> dict[str, Any]:
    """Build cohesive atmospheric environment (sky gradient, mountains, sun/moon glow, floor, bokeh) & return light info."""
    if isinstance(env_spec, dict):
        preset_name = str(env_spec.get("preset") or env_spec.get("style") or "studio").strip().lower()
        cfg = {**ENVIRONMENT_PRESETS.get(preset_name, ENVIRONMENT_PRESETS["studio"]), **env_spec}
    else:
        preset_name = str(env_spec or "studio").strip().lower()
        cfg = dict(ENVIRONMENT_PRESETS.get(preset_name, ENVIRONMENT_PRESETS["studio"]))

    if _np is None or cfg.get("kind") == "cyclorama":
        build_studio_cyclorama_backdrop(
            canvas,
            top_hex=str(cfg.get("top_hex", "#ede4d8")),
            floor_hex=str(cfg.get("floor_hex", "#d8cab8")),
            bokeh_tint=str(cfg.get("bokeh_tint", "#fff7e6")),
            horizon_ratio=float(cfg.get("horizon_ratio", 0.68)),
            seed=seed,
        )
        return cfg

    w, h = canvas.width, canvas.height
    xx, yy = canvas._xx, canvas._yy
    hor = float(cfg.get("horizon_ratio", 0.68))
    ny = yy / max(1.0, float(h - 1))

    # Multi-stop atmospheric sky gradient
    c_top = parse_color(cfg.get("sky_top", "#2d3561"))[:3]
    c_mid = parse_color(cfg.get("sky_mid", "#c05c7e"))[:3]
    c_low = parse_color(cfg.get("sky_low", "#f3826f"))[:3]
    c_flr = parse_color(cfg.get("floor_hex", "#3b2c35"))[:3]

    t_sky = _np.clip(ny / max(0.2, hor), 0.0, 1.0)
    rgb = _np.zeros((h, w, 3), dtype=_np.float32)
    t_hi = _np.clip(t_sky * 2.0, 0.0, 1.0)
    t_lo = _np.clip((t_sky - 0.5) * 2.0, 0.0, 1.0)
    for ch in range(3):
        upper = c_top[ch] * (1.0 - t_hi) + c_mid[ch] * t_hi
        sky_c = upper * (1.0 - t_lo) + c_low[ch] * t_lo
        wt = _np.clip((ny - (hor - 0.05)) / 0.12, 0.0, 1.0)
        wt = wt * wt * (3.0 - 2.0 * wt)
        rgb[..., ch] = sky_c * (1.0 - wt) + c_flr[ch] * wt

    # Distant atmospheric hills/mountains
    if cfg.get("hills", False):
        c_hill = parse_color(cfg.get("hill_color", "#442c42"))[:3]
        nx = xx / max(1.0, float(w - 1))
        ridge_y = hor - 0.10 - 0.055 * _np.sin(nx * 5.2 + seed) - 0.028 * _np.cos(nx * 13.0)
        hill_m = _np.clip((ny - ridge_y) * h * 0.4, 0.0, 1.0) * _np.clip((hor + 0.04 - ny) * h * 0.25, 0.0, 1.0)
        for ch in range(3):
            rgb[..., ch] = rgb[..., ch] * (1.0 - hill_m) + (0.72 * c_hill[ch] + 0.28 * c_low[ch]) * hill_m

    # Luminous celestial disc / studio glow halo
    sun_xy = cfg.get("sun_xy")
    if sun_xy:
        sx, sy = float(sun_xy[0]) * w, float(sun_xy[1]) * h
        c_sun = parse_color(cfg.get("sun_color", "#ffe19c"))[:3]
        r_sun = max(6.0, min(w, h) * 0.065)
        dist = _np.hypot(xx - sx, yy - sy)
        disc = _np.clip((r_sun + 1.5 - dist) * 0.7, 0.0, 1.0)
        halo = _np.exp(-((dist / (r_sun * 3.8)) ** 2)) * 0.42
        for ch in range(3):
            rgb[..., ch] = _np.clip(rgb[..., ch] + halo * c_sun[ch] + disc * (c_sun[ch] * 1.15 - rgb[..., ch]), 0.0, 1.1)

    # Crisp twinkling starfield for cosmic / twilight-night presets
    n_stars = int(cfg.get("stars", 90 if preset_name == "night_neon" else 0))
    if n_stars > 0:
        srng = _np.random.default_rng(int(seed) + 503)
        for _ in range(n_stars):
            sx, sy = float(srng.uniform(0.02 * w, 0.98 * w)), float(srng.uniform(0.02 * h, hor * 0.92 * h))
            sr = float(srng.uniform(0.7, 1.9))
            sb = float(srng.uniform(0.45, 1.05))
            d_s = _np.hypot(xx - sx, yy - sy)
            star_m = _np.exp(-((d_s / max(0.6, sr)) ** 2) * 1.8) * sb
            rgb = _np.clip(rgb + star_m[..., None], 0.0, 1.1)

    # Dual-tint ambient bokeh highlights (skipped in star/night landscapes unless explicitly wanted)
    n_bokeh = int(cfg.get("bokeh_count", 8))
    if n_bokeh > 0:
        rng = _np.random.default_rng(int(seed) + 211)
        bk1 = parse_color(cfg.get("bokeh_tint", "#ffd080"))[:3]
        bk2 = parse_color(cfg.get("bokeh_tint2", cfg.get("bokeh_tint", "#ffd080")))[:3]
        for b_idx in range(n_bokeh):
            bx, by = float(rng.uniform(0.06 * w, 0.94 * w)), float(rng.uniform(0.08 * h, hor * h))
            br, b_int = float(rng.uniform(0.025 * min(w, h), 0.085 * min(w, h))), float(rng.uniform(0.04, 0.11))
            d_b = _np.hypot(xx - bx, yy - by) / max(1.0, br)
            d_m = _np.clip(1.0 - _np.maximum(0.0, d_b - 0.82) / 0.25, 0.0, 1.0)
            col_b = bk1 if (b_idx % 2 == 0) else bk2
            for ch in range(3):
                rgb[..., ch] = _np.clip(rgb[..., ch] + d_m * b_int * col_b[ch], 0.0, 1.0)

    # Ground micro-texture
    fl_noise = fbm_value_np(w, h, seed=seed + 37, base_cell=max(8.0, min(w, h) * 0.05), octaves=3, xx=xx, yy=yy)
    fl_mask = _np.clip((ny - hor) / 0.12, 0.0, 1.0)[..., None]
    rgb = _np.clip(rgb + fl_noise[..., None] * 0.025 * fl_mask, 0.0, 1.0)

    canvas._arr[..., :3] = _np.clip(rgb, 0.0, 1.0)
    return cfg


def render_aurora_sky_np(canvas: TensorCanvas, *, seed: int = 42, horizon_ratio: float = 0.72) -> None:
    """Volumetric pixel shader rendering shimmering vertical Northern Lights curtains across upper sky."""
    if _np is None:
        return
    w, h = canvas.width, canvas.height
    xx, yy = canvas._xx, canvas._yy
    nx = xx / max(1.0, float(w - 1))
    ny = yy / max(1.0, float(h - 1))

    # Vertically stretched curtain striations + gentle sweeping ribbon arc
    warp = fbm_value_np(w, h, seed=seed + 11, base_cell=max(10.0, w * 0.07), octaves=3, xx=xx * 1.4, yy=yy * 0.16)
    rays = fbm_value_np(w, h, seed=seed + 29, base_cell=max(4.0, w * 0.018), octaves=3, xx=xx * 3.8, yy=yy * 0.14)
    sky_mask = _np.clip((horizon_ratio - ny) / 0.16, 0.0, 1.0)

    rgb = canvas._arr[..., :3]
    for base_y, amp_y, freq_x, phase, col_bot, col_top in (
        (0.28, 0.075, 5.2, 0.4, _np.array([0.12, 0.96, 0.62], dtype=_np.float32), _np.array([0.52, 0.24, 0.92], dtype=_np.float32)),
        (0.20, 0.060, 4.1, 1.8, _np.array([0.14, 0.85, 0.90], dtype=_np.float32), _np.array([0.65, 0.22, 0.88], dtype=_np.float32)),
    ):
        curve = base_y + amp_y * _np.sin(nx * freq_x + phase + warp * 1.8)
        dy_up = curve - ny  # positive above the bright bottom ribbon edge
        in_curtain = _np.where(dy_up >= 0.0, _np.exp(-dy_up * 7.8), _np.exp(dy_up * 42.0))
        ray_mod = _np.clip(0.55 + 0.55 * rays, 0.12, 1.25)
        horiz_fade = _np.maximum(0.0, _np.sin(_np.clip(nx, 0.0, 1.0) * math.pi)) ** 0.45
        intensity = in_curtain * ray_mod * horiz_fade * sky_mask * 0.72
        grad_t = _np.clip(dy_up / 0.22, 0.0, 1.0)[..., None]
        band_col = col_bot.reshape(1, 1, 3) * (1.0 - grad_t) + col_top.reshape(1, 1, 3) * grad_t
        rgb = _np.clip(rgb + band_col * intensity[..., None], 0.0, 1.0)
    canvas._arr[..., :3] = rgb


def render_galaxy_nebula_np(canvas: TensorCanvas, *, seed: int = 42, center_xy: tuple[float, float] = (0.46, 0.44)) -> None:
    """Volumetric pixel shader rendering spiral galaxy arms, warm galactic core, colorful cosmic dust & 4-point stars."""
    if _np is None:
        return
    w, h = canvas.width, canvas.height
    xx, yy = canvas._xx, canvas._yy
    cx, cy = float(center_xy[0]) * w, float(center_xy[1]) * h
    ang = math.radians(-24.0)
    dx = (xx - cx) / max(1.0, min(w, h) * 0.48)
    dy = (yy - cy) / max(1.0, min(w, h) * 0.48)
    rx = dx * math.cos(ang) - dy * math.sin(ang)
    ry = (dx * math.sin(ang) + dy * math.cos(ang)) * 1.68  # oblique disk tilt
    r = _np.hypot(rx, ry) + 1e-4
    theta = _np.arctan2(ry, rx)

    turb = fbm_value_np(w, h, seed=seed + 41, base_cell=max(10.0, min(w, h) * 0.09), octaves=4, xx=xx, yy=yy)
    fine_dust = fbm_value_np(w, h, seed=seed + 67, base_cell=max(4.0, min(w, h) * 0.03), octaves=3, xx=xx, yy=yy)

    spiral = 0.5 + 0.5 * _np.cos(2.0 * (theta - 3.3 * _np.log(r + 0.08)) + turb * 2.4)
    disk = _np.exp(-r * 1.95) * (0.22 + 0.78 * (spiral ** 1.6)) * _np.clip(0.70 + 0.45 * fine_dust, 0.15, 1.25)
    core = _np.exp(-(r * r) * 18.0) * 0.72
    outer_nebula = _np.exp(-r * 1.15) * _np.clip(0.32 + 0.55 * turb, 0.0, 0.85) * 0.42

    col_core = _np.array([1.00, 0.88, 0.65], dtype=_np.float32).reshape(1, 1, 3)
    col_arm = _np.array([0.25, 0.66, 1.00], dtype=_np.float32).reshape(1, 1, 3)
    col_dust = _np.array([0.78, 0.24, 0.86], dtype=_np.float32).reshape(1, 1, 3)

    glow = core[..., None] * col_core + disk[..., None] * col_arm * 0.82 + outer_nebula[..., None] * col_dust * 0.72
    rgb = _np.clip(canvas._arr[..., :3] + glow, 0.0, 1.0)

    # Bright hero stars with 4-point diffraction spikes
    srng = _np.random.default_rng(int(seed) + 911)
    for _ in range(14):
        sx, sy = float(srng.uniform(0.06 * w, 0.94 * w)), float(srng.uniform(0.06 * h, 0.92 * h))
        rad = float(srng.uniform(4.0, 9.5))
        dist = _np.hypot(xx - sx, yy - sy)
        star_core = _np.exp(-((dist / (rad * 0.28)) ** 2)) * 0.95
        cross_h = _np.exp(-_np.abs(yy - sy) * 1.3) * _np.exp(-_np.abs(xx - sx) / rad) * 0.55
        cross_v = _np.exp(-_np.abs(xx - sx) * 1.3) * _np.exp(-_np.abs(yy - sy) / rad) * 0.55
        tint = _np.array(srng.choice([[1.0, 0.95, 0.85], [0.78, 0.90, 1.0], [1.0, 0.82, 0.95]]), dtype=_np.float32).reshape(1, 1, 3)
        rgb = _np.clip(rgb + (star_core + cross_h + cross_v)[..., None] * tint, 0.0, 1.0)

    canvas._arr[..., :3] = rgb
