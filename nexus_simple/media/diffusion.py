"""Commercial-safe 2D/3D matrix transforms, 3D smooth connectivity SDF fields, and depth/contour-guided diffusion."""
from __future__ import annotations

import math
from typing import Any, Sequence

from .math_core import (
    TensorCanvas,
    clamp,
    fbm2d,
    parse_color,
)

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


def mat3_trs(tx: float = 0.0, ty: float = 0.0, angle_deg: float = 0.0, sx: float = 1.0, sy: float = 1.0, cx: float = 0.0, cy: float = 0.0) -> list[list[float]]:
    """Build 3x3 homogeneous affine transformation matrix centered around `(cx, cy)`."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    sx = sx if abs(sx) > 1e-6 else 1e-6
    sy = sy if abs(sy) > 1e-6 else 1e-6
    # Inverse transform matrix mapping target pixel coords back to local shape space
    # M_fwd = T(cx+tx, cy+ty) * R(angle) * S(sx, sy) * T(-cx, -cy)
    # Compute explicit forward and invert analytically (or via Cramer/2x2 inverse)
    a = ca * sx
    b = -sa * sy
    c = sa * sx
    d = ca * sy
    m02 = (cx + tx) - (a * cx + b * cy)
    m12 = (cy + ty) - (c * cx + d * cy)
    return [[a, b, m02], [c, d, m12], [0.0, 0.0, 1.0]]


def invert_mat3_affine(m: Sequence[Sequence[float]]) -> list[list[float]]:
    """Invert a 2D homogeneous 3x3 affine matrix analytically."""
    a, b, tx = float(m[0][0]), float(m[0][1]), float(m[0][2])
    c, d, ty = float(m[1][0]), float(m[1][1]), float(m[1][2])
    det = a * d - b * c
    if abs(det) <= 1e-9:
        return [[1.0, 0.0, -tx], [0.0, 1.0, -ty], [0.0, 0.0, 1.0]]
    inv_det = 1.0 / det
    ia, ib = d * inv_det, -b * inv_det
    ic, id_ = -c * inv_det, a * inv_det
    itx = -(ia * tx + ib * ty)
    ity = -(ic * tx + id_ * ty)
    return [[ia, ib, itx], [ic, id_, ity], [0.0, 0.0, 1.0]]


def smin_poly(d1, d2, k: float):
    """Polynomial smooth minimum (`Inigo Quilez` standard smooth-min math) for 3D organic connectivity."""
    if k <= 1e-6:
        return _np.minimum(d1, d2) if _np is not None else min(d1, d2)
    if _np is not None:
        h = _np.clip(0.5 + 0.5 * (d2 - d1) / float(k), 0.0, 1.0)
        return (d2 * (1.0 - h) + d1 * h) - float(k) * h * (1.0 - h)
    h = clamp(0.5 + 0.5 * (d2 - d1) / float(k))
    return (d2 * (1.0 - h) + d1 * h) - k * h * (1.0 - h)


_BACKDROP_IDS = frozenset({"bg", "background", "backdrop", "sky", "ground", "floor", "frame", "border", "wall", "canvas"})


def _compute_part_sdf_and_depth_np(
    xx,
    yy,
    op_spec: dict[str, Any],
    w: int,
    h: int,
) -> tuple[Any, Any, Any, tuple[float, float, float, float]]:
    """Evaluate 2D SDF + local 3D depth dome height via matrix inverse transform in vectorized NumPy."""
    op = str(op_spec.get("op") or op_spec.get("type") or "").strip().lower()
    lid = str(op_spec.get("id") or op_spec.get("label") or "").strip().lower()
    if lid in _BACKDROP_IDS or op == "gradient":
        return None, None, None, (0.0, 0.0, 0.0, 0.0)

    poly_pts: list[tuple[float, float]] = []
    # Canonical center for pivot transforms
    if op == "circle":
        cx = float(op_spec.get("cx", op_spec.get("x", w * 0.5)))
        cy = float(op_spec.get("cy", op_spec.get("y", h * 0.5)))
        r = max(1.0, float(op_spec.get("r", min(op_spec.get("w", 40), op_spec.get("h", 40)) * 0.5 if ("w" in op_spec and "r" not in op_spec) else 24.0)))
    elif op == "ellipse":
        cx = float(op_spec.get("cx", float(op_spec.get("x", 0)) + float(op_spec.get("w", 60)) * 0.5 if "x" in op_spec and "w" in op_spec else w * 0.5))
        cy = float(op_spec.get("cy", float(op_spec.get("y", 0)) + float(op_spec.get("h", 40)) * 0.5 if "y" in op_spec and "h" in op_spec else h * 0.5))
        r = max(float(op_spec.get("rx", float(op_spec.get("w", 60)) * 0.5)), float(op_spec.get("ry", float(op_spec.get("h", 40)) * 0.5)))
    elif op in ("rect", "rounded_rect"):
        rw, rh = float(op_spec.get("w", 40)), float(op_spec.get("h", 40))
        if rw * rh >= 0.52 * float(w * h):
            return None, None, None, (0.0, 0.0, 0.0, 0.0)
        cx, cy = float(op_spec.get("x", 0)) + rw * 0.5, float(op_spec.get("y", 0)) + rh * 0.5
        r = max(rw, rh) * 0.5
    elif op in ("polygon", "triangle"):
        raw_pts = op_spec.get("points") or []
        poly_pts = [(float(p[0]), float(p[1])) for p in raw_pts if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(poly_pts) < 3 or len(poly_pts) > 24:
            return None, None, None, (0.0, 0.0, 0.0, 0.0)
        xs = [p[0] for p in poly_pts]
        ys = [p[1] for p in poly_pts]
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        if bw * bh >= 0.55 * float(w * h):
            return None, None, None, (0.0, 0.0, 0.0, 0.0)
        cx = sum(xs) / len(poly_pts)
        cy = sum(ys) / len(poly_pts)
        r = max(4.0, max(bw, bh) * 0.5)
    else:
        return None, None, None, (0.0, 0.0, 0.0, 0.0)

    tr = op_spec.get("transform") or {}
    angle = float(tr.get("rotate_deg", op_spec.get("rotate_deg", 0.0)))
    sx = float(tr.get("scale_x", tr.get("scale", op_spec.get("scale", 1.0))))
    sy = float(tr.get("scale_y", tr.get("scale", op_spec.get("scale", 1.0))))
    tx = float(tr.get("tx", 0.0))
    ty = float(tr.get("ty", 0.0))
    pcx = float(tr.get("cx", op_spec.get("pivot_x", cx)))
    pcy = float(tr.get("cy", op_spec.get("pivot_y", cy)))

    lx = xx + 0.5
    ly = yy + 0.5
    if angle != 0.0 or sx != 1.0 or sy != 1.0 or tx != 0.0 or ty != 0.0:
        inv = invert_mat3_affine(mat3_trs(tx, ty, angle, sx, sy, pcx, pcy))
        nx = inv[0][0] * lx + inv[0][1] * ly + inv[0][2]
        ny = inv[1][0] * lx + inv[1][1] * ly + inv[1][2]
        lx, ly = nx, ny

    scale_factor = max(0.25, min(abs(sx), abs(sy)))
    if op == "circle":
        d = (_np.hypot(lx - cx, ly - cy) - r) * scale_factor
        max_h = float(op_spec.get("depth_radius", r * 0.85))
    elif op == "ellipse":
        rx = max(1.0, float(op_spec.get("rx", float(op_spec.get("w", 60)) * 0.5)))
        ry = max(1.0, float(op_spec.get("ry", float(op_spec.get("h", 40)) * 0.5)))
        s_ell = min(rx, ry)
        d = (_np.hypot((lx - cx) / rx, (ly - cy) / ry) - 1.0) * s_ell * scale_factor
        max_h = float(op_spec.get("depth_radius", s_ell * 0.85))
    elif op in ("polygon", "triangle"):
        n_v = len(poly_pts)
        d2 = _np.full((h, w), 1e12, dtype=_np.float32)
        inside = _np.zeros((h, w), dtype=bool)
        for i in range(n_v):
            vx, vy = poly_pts[i]
            wx0, wy0 = poly_pts[i - 1]
            ex, ey = wx0 - vx, wy0 - vy
            wx, wy = lx - vx, ly - vy
            denom = ex * ex + ey * ey
            t_seg = _np.clip((wx * ex + wy * ey) / (denom if denom > 1e-6 else 1.0), 0.0, 1.0)
            bx, by = wx - ex * t_seg, wy - ey * t_seg
            d2 = _np.minimum(d2, bx * bx + by * by)
            c1 = ly >= vy
            c2 = ly < wy0
            c3 = ex * wy > ey * wx
            flip = (c1 & c2 & c3) | ((~c1) & (~c2) & (~c3))
            inside ^= flip
        d = _np.sqrt(d2) * _np.where(inside, -1.0, 1.0) * scale_factor
        max_h = float(op_spec.get("depth_radius", r * 0.55))
    else:
        rw, rh = max(1.0, float(op_spec.get("w", 40))), max(1.0, float(op_spec.get("h", 40)))
        rad = clamp(float(op_spec.get("radius", op_spec.get("rx", 6.0 if op == "rounded_rect" else 0.0))), 0.0, min(rw, rh) * 0.5)
        bx, by = rw * 0.5 - rad, rh * 0.5 - rad
        qx = _np.abs(lx - cx) - bx
        qy = _np.abs(ly - cy) - by
        d = (_np.hypot(_np.maximum(qx, 0.0), _np.maximum(qy, 0.0)) + _np.minimum(_np.maximum(qx, qy), 0.0) - rad) * scale_factor
        max_h = float(op_spec.get("depth_radius", min(rw, rh) * 0.45))

    z_base = float(op_spec.get("z", 10.0))
    # Volumetric height profile: smooth hemisphere / dome from negative SDF distance into center
    inside_r = _np.maximum(0.0, -d)
    norm_r = _np.clip(inside_r / max(1.0, r * 0.75), 0.0, 1.0)
    z_map = _np.where(d < 0.5, z_base + max_h * _np.sqrt(_np.maximum(0.0, 1.0 - (1.0 - norm_r) ** 2)), 0.0)
    col = parse_color(op_spec.get("fill") or op_spec.get("color") or "#ffffff")
    return d, z_map, op_spec.get("group"), col


def apply_3d_lighting_and_groups(
    canvas: TensorCanvas,
    layers: Sequence[dict[str, Any]],
    *,
    light_dir: Sequence[float] = (-0.45, -0.65, 0.60),
    ambient: float = 0.42,
    ao_strength: float = 0.28,
) -> tuple[Any | None, Any | None]:
    """Compute 3D smooth-connected SDF groups, depth heightmap, normals, Phong + AO shading onto canvas."""
    if _np is None:
        return None, None
    w, h = canvas.width, canvas.height
    xx, yy = canvas._xx, canvas._yy

    # Group connected 3D components (`group` field) using smooth-min SDF fusion!
    groups: dict[str, dict[str, Any]] = {}
    ungrouped_depths: list[Any] = []
    global_depth = _np.zeros((h, w), dtype=_np.float32)

    for layer in layers:
        if not isinstance(layer, dict):
            continue
        grp = layer.get("group")
        d, z_map, _, col = _compute_part_sdf_and_depth_np(xx, yy, layer, w, h)
        if d is None or col[3] <= 0.05:
            continue
        if grp:
            k_blend = float(layer.get("smooth_k", max(4.0, min(w, h) * 0.045)))
            g_str = str(grp)
            if g_str not in groups:
                groups[g_str] = {"d": d, "z": z_map, "k": k_blend}
            else:
                prev_d = groups[g_str]["d"]
                groups[g_str]["d"] = smin_poly(prev_d, d, k_blend)
                groups[g_str]["z"] = _np.maximum(groups[g_str]["z"], z_map)
        else:
            ungrouped_depths.append(z_map)

    for gdata in groups.values():
        mask = _np.clip(0.5 - gdata["d"], 0.0, 1.0)
        global_depth = _np.maximum(global_depth, gdata["z"] * mask)
    for zm in ungrouped_depths:
        global_depth = _np.maximum(global_depth, zm)

    if float(global_depth.max()) <= 1e-4:
        return global_depth, None

    # Normalize depth & derive 3D surface normals (nx, ny, nz) via central differences
    z_norm = global_depth / max(1.0, float(global_depth.max()))
    dz_dx = _np.zeros_like(global_depth)
    dz_dy = _np.zeros_like(global_depth)
    if w >= 3 and h >= 3:
        dz_dx[:, 1:-1] = (global_depth[:, 2:] - global_depth[:, :-2]) * 0.5
        dz_dy[1:-1, :] = (global_depth[2:, :] - global_depth[:-2, :]) * 0.5

    inv_len = 1.0 / _np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
    nx = -dz_dx * inv_len
    ny = -dz_dy * inv_len
    nz = inv_len

    lx, ly, lz = float(light_dir[0]), float(light_dir[1]), float(light_dir[2])
    l_norm = math.sqrt(lx * lx + ly * ly + lz * lz) or 1.0
    lx, ly, lz = lx / l_norm, ly / l_norm, lz / l_norm

    ndotl = _np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    # Soft rim / Fresnel highlight near grazing 3D edges
    rim = _np.power(_np.clip(1.0 - nz, 0.0, 1.0), 2.2) * 0.22
    # Local 3D cavity / ambient occlusion from depth gradient & silhouette transition
    ao = 1.0 - float(ao_strength) * _np.clip(_np.hypot(dz_dx, dz_dy) * 0.08, 0.0, 1.0)

    obj_mask = _np.clip(global_depth * 0.5, 0.0, 1.0)
    shade = float(ambient) + (1.0 - float(ambient)) * ndotl * ao

    # Cast soft ground shadow under 3D silhouettes (offset along opposite light direction)
    sx_off = int(round(-lx * max(3.0, w * 0.025)))
    sy_off = int(round(-ly * max(3.0, h * 0.025)))
    shadow_src = _np.roll(_np.roll(obj_mask, sy_off, axis=0), sx_off, axis=1)
    cast_shadow = _np.clip(shadow_src - obj_mask, 0.0, 1.0) * 0.24

    arr = canvas._arr
    for ch in range(3):
        lit = _np.clip(arr[..., ch] * shade + rim * 0.85, 0.0, 1.0)
        shaded = arr[..., ch] * (1.0 - obj_mask) + lit * obj_mask
        arr[..., ch] = _np.clip(shaded * (1.0 - cast_shadow), 0.0, 1.0)

    normals = _np.stack((nx, ny, nz), axis=-1)
    return z_norm, normals


def diffuse_tensor(
    canvas: TensorCanvas,
    *,
    contour_mask=None,
    depth_map=None,
    normals=None,
    steps: int = 8,
    strength: float = 0.28,
    style: str = "painterly",  # 'painterly' | 'fur' | 'smooth' | 'grain'
    seed: int = 11,
) -> TensorCanvas:
    """Canvas-aware, 3D-depth & contour-coupled reverse diffusion / anisotropic denoising pass."""
    n_steps = max(1, min(32, int(steps)))
    amt = clamp(float(strength), 0.0, 0.95)
    if amt <= 1e-4:
        return canvas

    w, h = canvas.width, canvas.height
    # Scale procedural detail frequency mathematically with canvas pixel dimensions
    freq_scale = clamp(min(w, h) / 256.0, 0.25, 4.0)
    if _np is None:
        return canvas

    arr = canvas._arr
    rgb = arr[..., :3].copy()

    # Build edge-lock barrier `[0..1]` from contour_mask + 3D depth discontinuities so diffusion never bleeds across edges
    barrier = _np.zeros((h, w), dtype=_np.float32)
    if contour_mask is not None:
        barrier = _np.maximum(barrier, _np.clip(contour_mask, 0.0, 1.0))
    if depth_map is not None and w >= 3 and h >= 3:
        z_grad = _np.zeros((h, w), dtype=_np.float32)
        z_grad[1:-1, 1:-1] = _np.hypot(
            depth_map[1:-1, 2:] - depth_map[1:-1, :-2],
            depth_map[2:, 1:-1] - depth_map[:-2, 1:-1],
        )
        barrier = _np.maximum(barrier, _np.clip(z_grad * 4.5, 0.0, 0.92))

    # Synthesize multi-scale anisotropic noise/texture field guided by 3D tangent vectors (`(-ny, nx)`)
    yy, xx = canvas._yy, canvas._xx
    tx = _np.ones((h, w), dtype=_np.float32)
    ty = _np.zeros((h, w), dtype=_np.float32)
    if normals is not None:
        tx = -normals[..., 1]
        ty = normals[..., 0]
        mag = _np.hypot(tx, ty) + 1e-5
        tx /= mag
        ty /= mag

    # Vectorized hash-free trigonometric multi-octave directional noise field scaled by canvas size
    st = (style or "painterly").strip().lower()
    if st in ("fur", "painterly"):
        stretch_u = (xx * tx + yy * ty) * (0.09 / max(0.35, freq_scale))
        stretch_v = (-xx * ty + yy * tx) * (0.36 / max(0.35, freq_scale))
        noise = (
            0.55 * _np.sin(stretch_u * 2.1 + _np.cos(stretch_v * 1.4 + seed) * 2.2)
            + 0.30 * _np.sin(stretch_v * 3.7 + seed * 1.7)
            + 0.15 * _np.cos((xx + yy) * (0.45 / max(0.35, freq_scale)) + seed)
        )
        noise = noise.astype(_np.float32)
    elif st == "grain":
        rng = _np.random.default_rng(int(seed))
        noise = rng.normal(0.0, 0.5, size=(h, w)).astype(_np.float32)
    else:
        noise = _np.zeros((h, w), dtype=_np.float32)

    if st != "smooth":
        fg_weight = 1.0 if depth_map is None else (0.18 + 0.82 * _np.clip(depth_map * 2.5, 0.0, 1.0))[..., None]
        tex_delta = noise[..., None] * (0.08 * amt) * fg_weight * (1.0 - 0.65 * barrier[..., None])
        x_t = _np.clip(rgb + tex_delta, 0.0, 1.0)
    else:
        x_t = rgb

    # Depth-guided & bilateral PDE reverse denoising iterations
    # Couple pixel p with its 4 neighbors weighted by color similarity, 3D depth closeness, and contour openness
    edge_open = _np.clip(1.0 - barrier * 0.92, 0.05, 1.0)
    sigma_c2 = 0.035 + 0.04 * amt
    sigma_z2 = 0.025
    step_lr = clamp(0.18 + 0.25 * amt, 0.10, 0.42)

    cur = x_t
    if w >= 3 and h >= 3:
        for step_idx in range(n_steps):
            acc = cur.copy()
            w_sum = _np.ones((h, w, 1), dtype=_np.float32)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nbr = _np.roll(_np.roll(cur, dy, axis=0), dx, axis=1)
                diff = cur - nbr
                c_dist2 = _np.sum(diff * diff, axis=-1, keepdims=True)
                w_ij = _np.exp(-c_dist2 / sigma_c2) * edge_open[..., None]
                if depth_map is not None:
                    z_nbr = _np.roll(_np.roll(depth_map, dy, axis=0), dx, axis=1)
                    z_diff2 = (depth_map - z_nbr) ** 2
                    w_ij = w_ij * _np.exp(-z_diff2[..., None] / sigma_z2)
                acc += w_ij * nbr
                w_sum += w_ij
            denoised = acc / w_sum
            # Score guidance toward sharp micro-details anchored in structural contours
            cur = cur + step_lr * (denoised - cur) * (1.0 - 0.15 * step_idx / max(1, n_steps))

    arr[..., :3] = _np.clip(cur, 0.0, 1.0)
    return canvas


def encode_depth_png(depth_map, width: int, height: int) -> bytes:
    """Encode a normalized `[0..1]` 3D depth heightmap into grayscale+alpha PNG bytes."""
    from .math_core import encode_png

    if _np is not None and depth_map is not None:
        z = _np.clip(depth_map, 0.0, 1.0)
        rgba = _np.zeros((height, width, 4), dtype=_np.uint8)
        v = _np.clip(z * 255.0 + 0.5, 0, 255).astype(_np.uint8)
        rgba[..., 0] = v
        rgba[..., 1] = v
        rgba[..., 2] = v
        rgba[..., 3] = 255
        return encode_png(rgba.tobytes(), width, height)
    blank = TensorCanvas(width, height, bg="#000000")
    return encode_png(blank.to_rgba_bytes(), width, height)
