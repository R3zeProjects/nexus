"""Procedural PBR texture & micro-surface synthesizers for arbitrary scene materials."""
from __future__ import annotations

import math
from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from nexus_simple.media.math_core import TensorCanvas

from .contracts import SceneBuffers
from .photoreal import fbm_value_np


def _wood_grain_pattern(xx, yy, w: int, h: int, seed: int):
    noise = fbm_value_np(w, h, seed=seed + 5, base_cell=max(8.0, min(w, h) * 0.08), octaves=3, xx=xx, yy=yy)
    rings = _np.sin((xx * 0.09 + yy * 0.025 + noise * 3.8) * 1.8)
    fine_pores = fbm_value_np(w, h, seed=seed + 11, base_cell=3.5, octaves=2, xx=xx, yy=yy)
    return _np.clip(0.65 * rings + 0.35 * fine_pores, -1.0, 1.0)


def _stone_cracks_pattern(xx, yy, w: int, h: int, seed: int):
    macro = fbm_value_np(w, h, seed=seed + 13, base_cell=max(10.0, min(w, h) * 0.07), octaves=3, xx=xx, yy=yy)
    micro = fbm_value_np(w, h, seed=seed + 29, base_cell=3.2, octaves=2, xx=xx, yy=yy)
    # Absolute ridged value noise mimics natural rock fracture seams!
    ridges = 1.0 - 2.0 * _np.abs(macro)
    return _np.clip(0.55 * ridges + 0.45 * micro, -1.0, 1.0)


def _brushed_metal_pattern(xx, yy, w: int, h: int, seed: int):
    # Fine horizontal/anisotropic lathe brushing streaks
    streaks = fbm_value_np(w, h, seed=seed + 41, base_cell=max(2.5, min(w, h) * 0.008), octaves=2, xx=xx * 0.25, yy=yy * 2.2)
    return _np.clip(streaks, -1.0, 1.0)


def _fabric_weave_pattern(xx, yy, w: int, h: int, seed: int):
    freq = 2.0 * math.pi / max(3.0, min(w, h) * 0.012)
    weave = 0.5 * _np.sin(xx * freq) + 0.5 * _np.sin(yy * freq)
    fuzz = fbm_value_np(w, h, seed=seed + 59, base_cell=4.0, octaves=2, xx=xx, yy=yy)
    return _np.clip(0.60 * weave + 0.40 * fuzz, -1.0, 1.0)


def _foliage_cluster_pattern(xx, yy, w: int, h: int, seed: int):
    clusters = fbm_value_np(w, h, seed=seed + 67, base_cell=max(6.0, min(w, h) * 0.03), octaves=3, xx=xx, yy=yy)
    leaves = fbm_value_np(w, h, seed=seed + 79, base_cell=max(2.5, min(w, h) * 0.011), octaves=2, xx=xx, yy=yy)
    return _np.clip(0.55 * clusters + 0.45 * leaves, -1.0, 1.0)


def _cloud_wisp_pattern(xx, yy, w: int, h: int, seed: int):
    return fbm_value_np(w, h, seed=seed + 83, base_cell=max(12.0, min(w, h) * 0.065), octaves=4, xx=xx, yy=yy)


def _feather_plumage_pattern(xx, yy, w: int, h: int, seed: int):
    # Organic overlapping soft owl plumage chevron scallops & subtle vertical quill shafts
    scale = max(6.0, min(w, h) * 0.036)
    warp = fbm_value_np(w, h, seed=seed + 91, base_cell=scale * 1.4, octaves=2, xx=xx, yy=yy)
    chev = _np.sin((yy + _np.abs(xx - w * 0.5) * 0.35 + warp * scale * 0.5) * (math.pi / scale))
    fine = fbm_value_np(w, h, seed=seed + 97, base_cell=max(3.0, scale * 0.4), octaves=2, xx=xx * 0.7, yy=yy * 1.3)
    return _np.clip(0.45 * chev + 0.55 * fine, -1.0, 1.0)


def _snow_sparkle_pattern(xx, yy, w: int, h: int, seed: int):
    drift = fbm_value_np(w, h, seed=seed + 109, base_cell=max(9.0, min(w, h) * 0.05), octaves=3, xx=xx, yy=yy)
    glint = _np.clip(fbm_value_np(w, h, seed=seed + 131, base_cell=2.6, octaves=1, xx=xx, yy=yy) - 0.55, 0.0, 1.0) * 1.4
    return _np.clip(0.55 * drift + 0.45 * glint, -1.0, 1.0)


def apply_procedural_materials_np(canvas: TensorCanvas, buf: SceneBuffers, *, seed: int = 42) -> None:
    """Apply rich procedural surface texture modulation & emissive light spill across SceneBuffers materials."""
    if _np is None or not buf.material_masks:
        return
    w, h = canvas.width, canvas.height
    xx, yy = canvas._xx, canvas._yy
    rgb = canvas._arr[..., :3]

    handlers = {
        "wood": (_wood_grain_pattern, 0.14),
        "stone": (_stone_cracks_pattern, 0.14),
        "metal": (_brushed_metal_pattern, 0.08),
        "fabric": (_fabric_weave_pattern, 0.09),
        "foliage": (_foliage_cluster_pattern, 0.20),
        "cloud": (_cloud_wisp_pattern, 0.18),
        "ceramic": (_brushed_metal_pattern, 0.04),
        "feather": (_feather_plumage_pattern, 0.13),
        "snow": (_snow_sparkle_pattern, 0.12),
    }

    for mat_kind, (fn, amp) in handlers.items():
        mask = buf.material_masks.get(mat_kind)
        if mask is None or float(mask.max()) <= 0.02:
            continue
        pat = fn(xx, yy, w, h, seed)
        m = _np.clip(mask, 0.0, 1.0)[..., None]
        mod = _np.clip(rgb * (1.0 + pat[..., None] * amp), 0.0, 1.0)
        rgb = rgb * (1.0 - m) + mod * m

    # Glass / Water caustic highlight depth & Fresnel edge brightness
    for trans_kind in ("water", "glass"):
        t_mask = buf.material_masks.get(trans_kind)
        if t_mask is not None and float(t_mask.max()) > 0.02:
            ripples = fbm_value_np(w, h, seed=seed + 97, base_cell=max(6.0, min(w, h) * 0.025), octaves=2, xx=xx * 0.6, yy=yy * 1.4)
            tm = _np.clip(t_mask, 0.0, 1.0)[..., None]
            rgb = _np.clip(rgb + _np.maximum(0.0, ripples[..., None]) * 0.10 * tm, 0.0, 1.0)

    # Emissive glow spill & neon core radiance
    if buf.emissive_mask is not None and float(buf.emissive_mask.max()) > 0.02:
        em_col = buf.emissive_color if buf.emissive_color is not None else rgb
        glow = _np.clip(buf.emissive_mask, 0.0, 1.0)[..., None] * em_col
        spill = glow.copy()
        for _ in range(5):
            spill = 0.25 * (_np.roll(spill, -2, axis=0) + _np.roll(spill, 2, axis=0) + _np.roll(spill, -2, axis=1) + _np.roll(spill, 2, axis=1))
        rgb = _np.clip(rgb + spill * 0.45 + glow * 0.28, 0.0, 1.0)

    canvas._arr[..., :3] = rgb
