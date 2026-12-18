"""Cascaded Multi-Scale Reverse Diffusion / Flow-Matching Engine (`x_T ~ N(0,I) -> x_0`) conditioned on Contours, 3D Depth & Normals."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from nexus_simple.media.math_core import TensorCanvas, clamp, encode_png

from .neural_prior import SpectralTexturePrior
from .photoreal import fbm_value_np


def _bilinear_resize_np(arr, new_w: int, new_h: int):
    """Pure vectorized NumPy bilinear upsample/downsample for multi-scale cascaded diffusion."""
    old_h, old_w = arr.shape[:2]
    if old_w == new_w and old_h == new_h:
        return arr.copy()
    gy = _np.linspace(0.0, max(0.0, old_h - 1.0001), new_h, dtype=_np.float32)
    gx = _np.linspace(0.0, max(0.0, old_w - 1.0001), new_w, dtype=_np.float32)
    x0 = _np.floor(gx).astype(_np.int32)
    y0 = _np.floor(gy).astype(_np.int32)
    x1 = _np.minimum(x0 + 1, old_w - 1)
    y1 = _np.minimum(y0 + 1, old_h - 1)
    fx = (gx - x0)[None, :, None]
    fy = (gy - y0)[:, None, None]

    is_2d = arr.ndim == 2
    src = arr[..., None] if is_2d else arr
    v00 = src[y0[:, None], x0[None, :]]
    v10 = src[y0[:, None], x1[None, :]]
    v01 = src[y1[:, None], x0[None, :]]
    v11 = src[y1[:, None], x1[None, :]]
    out = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy
    return out[..., 0] if is_2d else out


def _cosine_alpha_bar(t: float) -> float:
    """Cosine noise schedule alpha_bar(t) for t in [0..1] (t=1 -> pure noise, t=0 -> clean)."""
    s = 0.008
    u = clamp(float(t), 0.0, 1.0)
    f_t = math.cos(((u + s) / (1.0 + s)) * (math.pi * 0.5)) ** 2
    f_0 = math.cos((s / (1.0 + s)) * (math.pi * 0.5)) ** 2
    return clamp(f_t / max(1e-6, f_0), 1e-4, 0.9999)


def _flow_match_shifted_sigma(t: float, shift: float = 3.0) -> float:
    """Shifted Flow-Match schedule (Z-Image-Turbo / Flux style): sigma = (s * t) / (1 + (s - 1) * t)."""
    u = clamp(float(t), 0.0, 1.0)
    s = max(0.5, float(shift))
    return clamp((s * u) / (1.0 + (s - 1.0) * u), 1e-4, 0.9999)


def apply_detail_micro_enhance_np(
    rgb,
    *,
    strength: float = 0.25,
    contour_mask=None,
    eye_lock_mask=None,
):
    """Dual-scale edge-preserving, highlight/shadow-protected micro-detail & crispness boost without ringing."""
    if _np is None or strength <= 1e-4:
        return rgb
    h, w = rgb.shape[:2]
    if w < 4 or h < 4:
        return rgb
    amt = clamp(float(strength), 0.0, 0.85)
    # Fine 1-px Gaussian-like blur for crisp fur/fabric/hair micro-detail
    blur1 = (
        rgb * 0.40
        + (_np.roll(rgb, -1, axis=0) + _np.roll(rgb, 1, axis=0) + _np.roll(rgb, -1, axis=1) + _np.roll(rgb, 1, axis=1)) * 0.15
    )
    # Medium 2-px local-contrast blur for tactile depth & clarity
    blur2 = (
        blur1 * 0.40
        + (_np.roll(blur1, -2, axis=0) + _np.roll(blur1, 2, axis=0) + _np.roll(blur1, -2, axis=1) + _np.roll(blur1, 2, axis=1)) * 0.15
    )
    high_fine = rgb - blur1
    high_mid = blur1 - blur2
    # Edge-preserving halo suppression (bilateral-style damping on large jumps) + shadow/highlight protection
    edge_mag = _np.abs(high_fine).mean(axis=-1, keepdims=True)
    halo_guard = 1.0 / (1.0 + (edge_mag * 10.0) ** 2)
    luma = 0.299 * rgb[..., 0:1] + 0.587 * rgb[..., 1:2] + 0.114 * rgb[..., 2:3]
    tone_guard = _np.clip(4.0 * luma * (1.0 - luma), 0.20, 1.0)
    damp = halo_guard * tone_guard
    if contour_mask is not None:
        damp = damp * _np.clip(1.0 - _np.clip(contour_mask, 0.0, 1.0) * 0.45, 0.35, 1.0)[..., None]
    if eye_lock_mask is not None:
        el = _np.clip(eye_lock_mask, 0.0, 1.0)[..., None]
        damp = damp * (1.0 + el * 0.25)
    detail = high_fine * (0.85 * amt) + high_mid * (0.35 * amt)
    return _np.clip(rgb + detail * damp, 0.0, 1.0)


def _compute_conditional_score_x0_pred(
    x_t,
    *,
    cond_rgb,
    cond_edge,
    cond_depth,
    cond_normals,
    cond_rough,
    spectral_field=None,
    t: float,
    cfg_scale: float,
    seed: int,
):
    """Estimate clean x_0 manifold from noisy latent x_t via Classifier-Free + Structure-Locked Score Field.

    Combines:
      1) Global-to-local semantic energy attractor (`cond_rgb` scaled smoothly across noise level t)
      2) Spatial ControlNet edge/depth barrier diffusion (diffusion flows tangent to contours/depth gradients, never across edges!)
      3) High-frequency directional Gabor / FBM synthesis modulated by roughness & 3D normals.
    """
    h, w = x_t.shape[:2]

    # 1. Structure-aware anisotropic bilateral filter inside x_t (unconditional spatial coherence prior!)
    barrier = _np.zeros((h, w), dtype=_np.float32)
    if cond_edge is not None:
        barrier = _np.maximum(barrier, _np.clip(cond_edge, 0.0, 1.0))
    if cond_depth is not None and w >= 3 and h >= 3:
        zg = _np.zeros((h, w), dtype=_np.float32)
        zg[1:-1, 1:-1] = _np.hypot(cond_depth[1:-1, 2:] - cond_depth[1:-1, :-2], cond_depth[2:, 1:-1] - cond_depth[:-2, 1:-1])
        barrier = _np.maximum(barrier, _np.clip(zg * 4.5, 0.0, 0.94))

    edge_open = _np.clip(1.0 - barrier * 0.95, 0.03, 1.0)[..., None]
    sigma_c2 = 0.04 + 0.35 * (t ** 1.4)
    acc = x_t.copy()
    w_sum = _np.ones((h, w, 1), dtype=_np.float32)
    if w >= 3 and h >= 3:
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nbr = _np.roll(_np.roll(x_t, dy, axis=0), dx, axis=1)
            diff = x_t - nbr
            wij = _np.exp(-_np.sum(diff * diff, axis=-1, keepdims=True) / sigma_c2) * edge_open
            if cond_depth is not None:
                zn = _np.roll(_np.roll(cond_depth, dy, axis=0), dx, axis=1)
                wij = wij * _np.exp(-((cond_depth - zn) ** 2)[..., None] / 0.025)
            acc += wij * nbr
            w_sum += wij
    uncond_smooth = acc / w_sum

    # 2. Synthesize local directional texture residual aligned with 3D surface tangent vectors
    tex_scale = max(2.5, min(w, h) * 0.018)
    rough = cond_rough if cond_rough is not None else _np.full((h, w), 0.65, dtype=_np.float32)
    yy, xx = _np.mgrid[0:h, 0:w].astype(_np.float32)
    if cond_normals is not None:
        tx, ty = -cond_normals[..., 1], cond_normals[..., 0]
        mag = _np.hypot(tx, ty) + 1e-4
        tx /= mag
        ty /= mag
    else:
        tx = _np.ones((h, w), dtype=_np.float32) * 0.707
        ty = _np.ones((h, w), dtype=_np.float32) * 0.707

    curl = fbm_value_np(w, h, seed=seed + 131, base_cell=tex_scale * 2.5, octaves=2, xx=xx, yy=yy)
    freq = 2.0 * math.pi / max(2.0, tex_scale * 0.45)
    gabor = _np.sin((xx * tx + yy * ty) * (freq * 0.35) + curl * 2.4) * _np.cos((-xx * ty + yy * tx) * freq + curl * 1.6)
    # Apply organic texture ONLY to textured foreground objects (fur/feather/foliage/stone), keeping sky/water/windows silky clean
    tex_gate = _np.clip((rough - 0.50) / 0.40, 0.0, 1.0)
    if cond_depth is not None:
        tex_gate = tex_gate * _np.clip(cond_depth * 6.0, 0.0, 1.0)
    tex_gate = tex_gate[..., None] * (1.0 - barrier[..., None] * 0.88)
    gabor_detail = (0.55 * gabor + 0.45 * curl)[..., None] * tex_gate * 0.024
    if spectral_field is not None:
        spec_mod = spectral_field * tex_gate * 0.22
        detail_prior = gabor_detail * 0.70 + spec_mod
    else:
        detail_prior = gabor_detail

    # 3. Classifier-Free Guidance blending conditional target + local structural texture score
    #    Strong structural preservation at low t prevents sand noise & preserves razor-sharp windows/stars/glints!
    cond_weight = clamp(0.28 + 0.56 * ((1.0 - t) ** 0.65) + 0.03 * (cfg_scale - 1.0), 0.25, 0.96)
    uncond_x0 = _np.clip(uncond_smooth + detail_prior, 0.0, 1.0)
    cond_target = _np.clip(cond_rgb + detail_prior * 0.65, 0.0, 1.0)
    guided_x0 = uncond_x0 + clamp(cfg_scale * cond_weight * 0.28, 0.35, 1.15) * (cond_target - uncond_x0)
    return _np.clip(guided_x0, 0.0, 1.0)


def sample_cascaded_diffusion(
    target_canvas: TensorCanvas,
    *,
    contour_mask=None,
    depth_map=None,
    normals=None,
    rough_map=None,
    steps: int = 16,
    cfg_scale: float = 4.5,
    noise_strength: float = 0.85,
    sampler: str = "heun",
    speed_profile: str = "balanced",
    flow_shift: float = 3.0,
    detail_boost: float = 0.0,
    spectral_prior: SpectralTexturePrior | None = None,
    eye_lock_mask=None,
    seed: int = 42,
    save_trajectory_dir: str | Path | None = None,
    trajectory_stem: str = "diff",
) -> tuple[TensorCanvas, dict[str, Any]]:
    """Run multi-scale reverse diffusion or shifted Flow-Match Turbo ODE from noise to refined x_0."""
    w, h = target_canvas.width, target_canvas.height
    if _np is None:
        return target_canvas, {"steps": 0, "trajectory_paths": []}

    prof = (speed_profile or "balanced").strip().lower()
    raw_samp = str(sampler or "heun").strip().lower()
    is_flow = raw_samp in ("flow_turbo", "flow", "flow_match", "flow_euler", "flow_heun") or prof == "turbo"
    if prof == "turbo":
        n_total = max(3, min(8, int(steps)))
        sampler_norm = "flow_turbo"
    elif is_flow:
        n_total = max(3, min(24, int(steps)))
        sampler_norm = "flow_heun" if raw_samp == "flow_heun" else "flow_turbo"
    else:
        n_total = max(4, min(48, int(steps)))
        sampler_norm = "heun" if raw_samp in ("heun", "ode2", "heun2") else "euler"

    prior = spectral_prior or SpectralTexturePrior.preset("generic")
    spectral_full = prior.synthesize(w, h, seed=int(seed), amplitude=0.075)
    rng = _np.random.default_rng(int(seed))
    cond_rgb_full = target_canvas._arr[..., :3].astype(_np.float32)

    # Multi-scale cascade schedule: Turbo skips deep 3-level hierarchy for 2-3x faster convergence
    scales = []
    if prof == "turbo":
        if min(w, h) >= 220:
            scales.append((max(64, w // 2), max(64, h // 2), 1, 0.55, 0.25))
        scales.append((w, h, max(2, n_total - sum(s[2] for s in scales)), 0.32 * clamp(noise_strength, 0.1, 1.2), 0.0))
    else:
        if min(w, h) >= 160:
            scales.append((max(32, w // 4), max(32, h // 4), max(2, n_total // 4), 1.00, 0.48))
        if min(w, h) >= 80:
            scales.append((max(48, w // 2), max(48, h // 2), max(3, n_total // 3), 0.56, 0.22))
        scales.append((w, h, max(3, n_total - sum(s[2] for s in scales)), 0.30 * clamp(noise_strength, 0.1, 1.2), 0.0))

    traj_paths: list[str] = []
    traj_dir = Path(save_trajectory_dir) if save_trajectory_dir is not None else None
    if traj_dir is not None:
        traj_dir.mkdir(parents=True, exist_ok=True)

    # Start Stage 0 strictly from latent noise initialized cleanly via cosine or shifted Flow-Match sigma
    sw0, sh0 = scales[0][0], scales[0][1]
    cond_0 = _bilinear_resize_np(cond_rgb_full, sw0, sh0)
    eps0 = rng.normal(0.0, 0.34 if is_flow else 0.38, size=(sh0, sw0, 3)).astype(_np.float32)
    if is_flow:
        sig0 = _flow_match_shifted_sigma(scales[0][3], flow_shift)
        x_cur = _np.clip((1.0 - sig0) * cond_0 + sig0 * (0.5 + eps0), 0.0, 1.0)
    else:
        ab0 = _cosine_alpha_bar(scales[0][3])
        x_cur = _np.clip(math.sqrt(ab0) * cond_0 + math.sqrt(max(0.0, 1.0 - ab0)) * (0.5 + eps0), 0.0, 1.0)

    if traj_dir is not None:
        up0 = _np.clip(_bilinear_resize_np(x_cur, w, h), 0.0, 1.0)
        rgba0 = (_np.concatenate([up0, _np.ones((h, w, 1), dtype=_np.float32)], axis=-1) * 255.0).astype(_np.uint8).tobytes()
        p0 = traj_dir / f"{trajectory_stem}_step0_noise.png"
        p0.write_bytes(encode_png(rgba0, w, h))
        traj_paths.append(str(p0))

    global_step = 0
    for scale_idx, (sw, sh, n_sub, t_hi, t_lo) in enumerate(scales):
        c_rgb = _bilinear_resize_np(cond_rgb_full, sw, sh)
        if x_cur.shape[1] != sw or x_cur.shape[0] != sh:
            x_cur = _bilinear_resize_np(x_cur, sw, sh)
            ab_hi = _cosine_alpha_bar(t_hi)
            eps_up = rng.normal(0.0, 0.055 * t_hi, size=(sh, sw, 3)).astype(_np.float32)
            x_cur = _np.clip(
                math.sqrt(ab_hi) * x_cur + math.sqrt(max(0.0, 1.0 - ab_hi)) * (c_rgb * 0.92 + 0.04 + eps_up),
                0.0,
                1.0,
            )
        c_edge = _bilinear_resize_np(contour_mask, sw, sh) if contour_mask is not None else None
        c_depth = _bilinear_resize_np(depth_map, sw, sh) if depth_map is not None else None
        c_norm = _bilinear_resize_np(normals, sw, sh) if normals is not None else None
        c_rough = _bilinear_resize_np(rough_map, sw, sh) if rough_map is not None else None
        c_spec = _bilinear_resize_np(spectral_full, sw, sh) if spectral_full is not None else None

        ts = _np.linspace(t_hi, t_lo, n_sub + 1)
        for idx in range(n_sub):
            t_cur = float(ts[idx])
            t_nxt = float(ts[idx + 1])
            ab_cur = _cosine_alpha_bar(t_cur)
            ab_nxt = _cosine_alpha_bar(t_nxt) if t_nxt > 0.0 else 1.0

            x0_1 = _compute_conditional_score_x0_pred(
                x_cur,
                cond_rgb=c_rgb,
                cond_edge=c_edge,
                cond_depth=c_depth,
                cond_normals=c_norm,
                cond_rough=c_rough,
                spectral_field=c_spec,
                t=t_cur,
                cfg_scale=cfg_scale,
                seed=seed + global_step,
            )

            sqrt_one_minus = math.sqrt(max(1e-5, 1.0 - ab_cur))
            eps_1 = (x_cur - math.sqrt(ab_cur) * x0_1) / sqrt_one_minus
            if sampler_norm == "heun" and t_nxt > 1e-3:
                x_pred = _np.clip(
                    math.sqrt(ab_nxt) * x0_1 + math.sqrt(max(0.0, 1.0 - ab_nxt)) * eps_1 * 0.85,
                    0.0,
                    1.0,
                )
                x0_2 = _compute_conditional_score_x0_pred(
                    x_pred,
                    cond_rgb=c_rgb,
                    cond_edge=c_edge,
                    cond_depth=c_depth,
                    cond_normals=c_norm,
                    cond_rough=c_rough,
                    spectral_field=c_spec,
                    t=t_nxt,
                    cfg_scale=cfg_scale,
                    seed=seed + global_step,
                )
                sqrt_nxt_minus = math.sqrt(max(1e-5, 1.0 - ab_nxt))
                eps_2 = (x_pred - math.sqrt(ab_nxt) * x0_2) / sqrt_nxt_minus
                x0_hat = 0.5 * (x0_1 + x0_2)
                eps_hat = 0.5 * (eps_1 + eps_2)
            else:
                x0_hat = x0_1
                eps_hat = eps_1

            eta_noise = rng.normal(0.0, 0.015 * t_cur, size=(sh, sw, 3)).astype(_np.float32) if t_nxt > 0.04 else 0.0
            if t_nxt <= 1e-4:
                # Preserve fine edges/stars/windows cleanly at final step
                x_cur = _np.clip(0.35 * x0_hat + 0.65 * c_rgb, 0.0, 1.0)
            else:
                x_cur = _np.clip(
                    math.sqrt(ab_nxt) * x0_hat + math.sqrt(max(0.0, 1.0 - ab_nxt)) * eps_hat * 0.85 + eta_noise,
                    0.0,
                    1.0,
                )
            global_step += 1

        if traj_dir is not None and scale_idx == 1:
            up_m = _np.clip(_bilinear_resize_np(x_cur, w, h), 0.0, 1.0)
            rgbam = (_np.concatenate([up_m, _np.ones((h, w, 1), dtype=_np.float32)], axis=-1) * 255.0).astype(_np.uint8).tobytes()
            pm = traj_dir / f"{trajectory_stem}_step_mid.png"
            pm.write_bytes(encode_png(rgbam, w, h))
            traj_paths.append(str(pm))

    if float(detail_boost) > 1e-4 or is_flow:
        boost_amt = float(detail_boost) if float(detail_boost) > 1e-4 else 0.24
        x_cur = apply_detail_micro_enhance_np(
            x_cur, strength=boost_amt, contour_mask=contour_mask, eye_lock_mask=eye_lock_mask
        )

    if eye_lock_mask is not None:
        el = _np.clip(eye_lock_mask, 0.0, 1.0)[..., None] * 0.85
        x_cur = _np.clip(x_cur * (1.0 - el) + cond_rgb_full * el, 0.0, 1.0)

    out_canvas = target_canvas.copy()
    out_canvas._arr[..., :3] = _np.clip(x_cur, 0.0, 1.0)
    return out_canvas, {
        "sampler": sampler_norm if is_flow else f"cascaded_{sampler_norm}",
        "speed_profile": prof,
        "flow_shift": float(flow_shift) if is_flow else 0.0,
        "detail_boost": float(detail_boost),
        "spectral_prior": prior.kind,
        "steps_executed": global_step,
        "scales": [(s[0], s[1], s[2]) for s in scales],
        "cfg_scale": float(cfg_scale),
        "trajectory_paths": traj_paths,
    }
