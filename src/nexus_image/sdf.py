"""Vectorized NumPy Euclidean 2D SDF kernels with uniform handler dispatch for all primitives."""
from __future__ import annotations

from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from nexus_simple.media.math_core import clamp, cubic_bezier_points, parse_color, star_polygon_points

from .contracts import MaterialSpec
from .modeling import csg_subtract, sdf_blob_np, sdf_lathe_profile_np
from .photoreal import fbm_value_np
from .transforms import is_backdrop_layer, layer_pivot, mat3_from_mat4_2d, mat4_trs_euler


def _sdf_circle(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    r_ref = max(1.0, float(layer.get("r", 20.0)))
    d = (_np.hypot(lx - cx, ly - cy) - r_ref) * scale_f
    return d, r_ref, float(layer.get("depth_radius", r_ref * 0.85))


def _sdf_ellipse(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    rx = max(1.0, float(layer.get("rx", float(layer.get("w", 60)) * 0.5)))
    ry = max(1.0, float(layer.get("ry", float(layer.get("h", 40)) * 0.5)))
    r_ref = min(rx, ry)
    d = (_np.hypot((lx - cx) / rx, (ly - cy) / ry) - 1.0) * r_ref * scale_f
    return d, r_ref, float(layer.get("depth_radius", r_ref * 0.85))


def _sdf_box(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    op = str(layer.get("op") or layer.get("type") or "").strip().lower()
    rw, rh = max(1.0, float(layer.get("w", 40))), max(1.0, float(layer.get("h", 40)))
    rad = clamp(float(layer.get("radius", layer.get("rx", 6.0 if op == "rounded_rect" else 0.0))), 0.0, min(rw, rh) * 0.5)
    bx, by = rw * 0.5 - rad, rh * 0.5 - rad
    qx, qy = _np.abs(lx - cx) - bx, _np.abs(ly - cy) - by
    d = (_np.hypot(_np.maximum(qx, 0.0), _np.maximum(qy, 0.0)) + _np.minimum(_np.maximum(qx, qy), 0.0) - rad) * scale_f
    r_ref = min(rw, rh) * 0.5
    return d, r_ref, float(layer.get("depth_radius", r_ref * 0.55))


def _sdf_polygon(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    op = str(layer.get("op") or layer.get("type") or "").strip().lower()
    if op == "star":
        pts = star_polygon_points(
            cx, cy, float(layer.get("outer_r", 24)), float(layer.get("inner_r", 11)),
            int(layer.get("points", 5)), float(layer.get("angle_deg", -90.0)),
        )
    else:
        raw_pts = layer.get("points") or []
        pts = [(float(p[0]), float(p[1])) for p in raw_pts if isinstance(p, (list, tuple)) and len(p) >= 2]
    if len(pts) < 3 or len(pts) > 32:
        return None, 1.0, 1.0

    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    r_ref = max(4.0, min(max(xs) - min(xs), max(ys) - min(ys)) * 0.5)
    d2 = _np.full((h, w), 1e12, dtype=_np.float32)
    inside = _np.zeros((h, w), dtype=bool)
    for i in range(len(pts)):
        vx, vy = pts[i]
        wx0, wy0 = pts[i - 1]
        ex, ey = wx0 - vx, wy0 - vy
        wx, wy = lx - vx, ly - vy
        denom = ex * ex + ey * ey
        t_seg = _np.clip((wx * ex + wy * ey) / (denom if denom > 1e-6 else 1.0), 0.0, 1.0)
        bx, by = wx - ex * t_seg, wy - ey * t_seg
        d2 = _np.minimum(d2, bx * bx + by * by)
        c1, c2, c3 = ly >= vy, ly < wy0, ex * wy > ey * wx
        inside ^= (c1 & c2 & c3) | ((~c1) & (~c2) & (~c3))
    d = _np.sqrt(d2) * _np.where(inside, -1.0, 1.0) * scale_f
    return d, r_ref, float(layer.get("depth_radius", r_ref * 0.6))


def _sdf_capsule_path(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    op = str(layer.get("op") or layer.get("type") or "").strip().lower()
    rad0 = max(0.35, float(layer.get("width", layer.get("stroke_width", 2.0))) * 0.5)
    rad1 = max(0.25, float(layer.get("width_end", rad0 * 2.0)) * 0.5)
    if op == "line":
        segs = [((float(layer.get("x1", 0)), float(layer.get("y1", 0))), (float(layer.get("x2", 10)), float(layer.get("y2", 10))))]
    else:
        bpts = cubic_bezier_points(
            layer.get("p0", [0, 0]), layer.get("p1", [w * 0.25, h * 0.25]),
            layer.get("p2", [w * 0.75, h * 0.25]), layer.get("p3", [w, h * 0.5]),
            steps=int(layer.get("steps", 18)),
        )
        segs = list(zip(bpts[:-1], bpts[1:]))
    n_segs = max(1, len(segs))
    d = _np.full((h, w), 1e12, dtype=_np.float32)
    for s_idx, (p_a, p_b) in enumerate(segs):
        ex, ey = p_b[0] - p_a[0], p_b[1] - p_a[1]
        wx, wy = lx - p_a[0], ly - p_a[1]
        denom = ex * ex + ey * ey
        t_seg = _np.clip((wx * ex + wy * ey) / (denom if denom > 1e-6 else 1.0), 0.0, 1.0)
        bx, by = wx - ex * t_seg, wy - ey * t_seg
        dist_seg = _np.sqrt(bx * bx + by * by)
        rad_u = rad0 + (rad1 - rad0) * ((s_idx + t_seg) / n_segs)
        d = _np.minimum(d, dist_seg - rad_u)
    r_ref = max(rad0, rad1)
    return d, r_ref, float(layer.get("depth_radius", r_ref * 1.15))


def _sdf_lathe(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    return sdf_lathe_profile_np(
        lx, ly, cx=cx, cy=cy, h_box=float(layer.get("h", 80.0)),
        radii=layer.get("radii") or [24.0, 28.0, 22.0], w=w, h=h, scale_f=scale_f,
    )


def _sdf_blob(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    rx = float(layer.get("rx", float(layer.get("w", 64)) * 0.5))
    ry = float(layer.get("ry", float(layer.get("h", 48)) * 0.5))
    return sdf_blob_np(
        lx, ly, cx=cx, cy=cy, rx=rx, ry=ry, w=w, h=h,
        seed=int(layer.get("seed", 17)),
        sculpt_amp=float(layer.get("sculpt_amp", max(3.0, min(rx, ry) * 0.22))),
        sculpt_cell=float(layer.get("sculpt_cell", max(8.0, min(rx, ry) * 0.55))),
        scale_f=scale_f,
    )


def _sdf_crescent(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    r0 = max(2.0, float(layer.get("r", 24.0)))
    dx = float(layer.get("cut_dx", r0 * 0.45))
    dy = float(layer.get("cut_dy", -r0 * 0.15))
    r1 = max(2.0, float(layer.get("cut_r", r0 * 0.85)))
    d0 = (_np.hypot(lx - cx, ly - cy) - r0) * scale_f
    d1 = (_np.hypot(lx - (cx + dx), ly - (cy + dy)) - r1) * scale_f
    return csg_subtract(d0, d1, k=1.2), r0, r0 * 0.7


def _sdf_superellipse(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    rx = max(2.0, float(layer.get("rx", float(layer.get("w", 64)) * 0.5)))
    ry = max(2.0, float(layer.get("ry", float(layer.get("h", 64)) * 0.5)))
    p = clamp(float(layer.get("exp", 3.2)), 1.2, 8.0)
    ux = _np.abs(lx - cx) / rx
    uy = _np.abs(ly - cy) / ry
    u = _np.power(_np.power(_np.maximum(ux, 1e-6), p) + _np.power(_np.maximum(uy, 1e-6), p), 1.0 / p)
    r_ref = min(rx, ry)
    d = (u - 1.0) * r_ref * scale_f
    return d, r_ref, float(layer.get("depth_radius", r_ref * 0.78))


def _sdf_torus(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    major_r = max(4.0, float(layer.get("major_r", layer.get("r", 34.0))))
    minor_r = max(1.5, float(layer.get("minor_r", layer.get("tube_r", major_r * 0.28))))
    aspect_y = clamp(float(layer.get("tilt_aspect", 1.0)), 0.16, 1.0)
    q = _np.hypot(lx - cx, (ly - cy) / aspect_y) - major_r
    d = (_np.abs(q) - minor_r) * scale_f * (0.65 + 0.35 * aspect_y)
    clip_half = str(layer.get("clip_half") or "").strip().lower()
    if clip_half == "top":
        d = _np.maximum(d, (ly - cy) * scale_f)
    elif clip_half == "bottom":
        d = _np.maximum(d, (cy - ly) * scale_f)
    elif clip_half == "front_arc":
        # Seamless front bridge across planet disc only (side ring arcs stay intact in full 360-deg back layer)
        arc_x = float(layer.get("planet_r", major_r * 0.52)) * 1.05
        d = _np.maximum(d, _np.maximum(cy - ly, _np.abs(lx - cx) - arc_x) * scale_f)
    return d, minor_r, float(layer.get("depth_radius", minor_r * 1.15))


def _sdf_cone(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    top_r = max(0.5, float(layer.get("top_r", 2.0)))
    bot_r = max(2.0, float(layer.get("bot_r", layer.get("r", float(layer.get("w", 56)) * 0.5))))
    ch = max(4.0, float(layer.get("h", 68.0)))
    y_top, y_bot = cy - ch * 0.5, cy + ch * 0.5
    t_y = _np.clip((ly - y_top) / max(1.0, ch), 0.0, 1.0)
    r_y = top_r + (bot_r - top_r) * t_y
    dx = _np.abs(lx - cx) - r_y
    dy = _np.maximum(y_top - ly, ly - y_bot)
    d = (_np.hypot(_np.maximum(dx, 0.0), _np.maximum(dy, 0.0)) + _np.minimum(_np.maximum(dx, dy), 0.0)) * scale_f
    r_ref = max(top_r, bot_r)
    return d, r_ref, float(layer.get("depth_radius", min(r_ref * 0.85, ch * 0.45)))


def _sdf_arch(lx, ly, layer: dict[str, Any], cx: float, cy: float, w: int, h: int, scale_f: float):
    rx = max(4.0, float(layer.get("rx", float(layer.get("w", 56)) * 0.5)))
    ah = max(8.0, float(layer.get("h", 76.0)))
    leg_top = cy - ah * 0.5 + rx
    leg_bot = cy + ah * 0.5
    dx_r = _np.abs(lx - cx) - rx
    dy_r = _np.maximum(leg_top - ly, ly - leg_bot)
    d_rect = _np.hypot(_np.maximum(dx_r, 0.0), _np.maximum(dy_r, 0.0)) + _np.minimum(_np.maximum(dx_r, dy_r), 0.0)
    d_dome = _np.hypot(lx - cx, ly - leg_top) - rx
    d_outer = _np.minimum(d_rect, d_dome) * scale_f
    if bool(layer.get("hollow", False)):
        thick = clamp(float(layer.get("thick", rx * 0.34)), 2.0, rx * 0.85)
        irx = max(1.5, rx - thick)
        dx_i = _np.abs(lx - cx) - irx
        dy_i = _np.maximum(leg_top - ly, ly - (leg_bot + 2.0))
        d_ir = _np.hypot(_np.maximum(dx_i, 0.0), _np.maximum(dy_i, 0.0)) + _np.minimum(_np.maximum(dx_i, dy_i), 0.0)
        d_id = _np.hypot(lx - cx, ly - leg_top) - irx
        d_outer = csg_subtract(d_outer, _np.minimum(d_ir, d_id) * scale_f, k=1.2)
    return d_outer, rx, float(layer.get("depth_radius", rx * 0.65))


_SDF_DISPATCH = {
    "circle": _sdf_circle,
    "ellipse": _sdf_ellipse,
    "rect": _sdf_box,
    "rounded_rect": _sdf_box,
    "polygon": _sdf_polygon,
    "triangle": _sdf_polygon,
    "star": _sdf_polygon,
    "line": _sdf_capsule_path,
    "bezier": _sdf_capsule_path,
    "lathe": _sdf_lathe,
    "blob": _sdf_blob,
    "crescent": _sdf_crescent,
    "superellipse": _sdf_superellipse,
    "squircle": _sdf_superellipse,
    "torus": _sdf_torus,
    "ring": _sdf_torus,
    "cone": _sdf_cone,
    "frustum": _sdf_cone,
    "arch": _sdf_arch,
    "portal": _sdf_arch,
}


def sdf_primitive_2d_np(
    xx,
    yy,
    layer: dict[str, Any],
    w: int,
    h: int,
    *,
    include_backdrops: bool = False,
) -> tuple[Any, Any, Any, tuple[float, float, float, float], MaterialSpec]:
    """Evaluate exact 2D Euclidean SDF, 3D dome heightmap, group, RGBA color, and MaterialSpec."""
    if _np is None:
        return None, None, None, (0.0, 0.0, 0.0, 0.0), MaterialSpec()
    op = str(layer.get("op") or layer.get("type") or "").strip().lower()
    handler = _SDF_DISPATCH.get(op)
    if handler is None:
        return None, None, None, (0.0, 0.0, 0.0, 0.0), MaterialSpec()
    if not include_backdrops and is_backdrop_layer(layer, w, h):
        return None, None, None, (0.0, 0.0, 0.0, 0.0), MaterialSpec()

    mat = MaterialSpec.resolve(layer.get("material", "fur" if layer.get("group") else "matte"))
    col = parse_color(layer.get("fill") or layer.get("color") or "#ffffff")
    if col[3] <= 0.03:
        return None, None, None, col, mat

    tr = layer.get("transform") or {}
    angle = float(tr.get("rotate_deg", layer.get("rotate_deg", 0.0)))
    sx = float(tr.get("scale_x", tr.get("scale", 1.0)))
    sy = float(tr.get("scale_y", tr.get("scale", 1.0)))
    tx, ty = float(tr.get("tx", 0.0)), float(tr.get("ty", 0.0))

    lx, ly = xx + 0.5, yy + 0.5
    cx, cy, _ = layer_pivot(layer, w, h)
    if angle != 0.0 or sx != 1.0 or sy != 1.0 or tx != 0.0 or ty != 0.0:
        _, inv = mat3_from_mat4_2d(mat4_trs_euler(tx=tx, ty=ty, rz_deg=angle, sx=sx, sy=sy, pivot=(float(tr.get("cx", cx)), float(tr.get("cy", cy)), 0.0)))
        lx, ly = inv[0][0] * lx + inv[0][1] * ly + inv[0][2], inv[1][0] * lx + inv[1][1] * ly + inv[1][2]

    scale_f = max(0.25, min(abs(sx), abs(sy)))
    d, r_ref, max_h = handler(lx, ly, layer, cx, cy, w, h, scale_f)
    if d is None:
        return None, None, None, col, mat
    sculpt = float(layer.get("sculpt_amp", 0.0) or 0.0)
    if sculpt > 0.0 and str(layer.get("op") or "").lower() != "blob":
        d = d - fbm_value_np(w, h, seed=int(layer.get("seed", 29)), base_cell=max(6.0, r_ref * 0.45), octaves=2) * sculpt

    z_base = float(layer.get("z", 10.0) or 10.0)
    inside_r = _np.maximum(0.0, -d)
    if op in ("lathe", "cone", "frustum"):
        # True 3D cylindrical / conical surface-of-revolution curvature instead of flat X-diamond bevels
        if op == "lathe":
            r_row = r_ref
        else:
            top_r = max(0.5, float(layer.get("top_r", 2.0)))
            bot_r = max(2.0, float(layer.get("bot_r", layer.get("r", float(layer.get("w", 56)) * 0.5))))
            ch = max(4.0, float(layer.get("h", 68.0)))
            t_y = _np.clip((ly - (cy - ch * 0.5)) / max(1.0, ch), 0.0, 1.0)
            r_row = _np.maximum(2.0, top_r + (bot_r - top_r) * t_y)
        cyl_t = _np.sqrt(_np.maximum(0.0, 1.0 - _np.clip((lx - cx) / _np.maximum(2.0, r_row), -1.0, 1.0) ** 2))
        rim_t = _np.clip(inside_r / 6.0, 0.0, 1.0)
        z_map = _np.where(d < 0.8, _np.maximum(0.5, z_base + max_h * cyl_t * (0.25 + 0.75 * rim_t)), 0.0)
    elif op in ("torus", "ring"):
        tube_t = _np.clip(inside_r / max(1.5, r_ref), 0.0, 1.0)
        z_map = _np.where(d < 0.8, _np.maximum(0.5, z_base + max_h * _np.sqrt(_np.maximum(0.0, 1.0 - (1.0 - tube_t) ** 2))), 0.0)
    elif op in ("rect", "rounded_rect", "polygon", "triangle", "arch", "portal") and not layer.get("group"):
        # Architectural beveled chamfer plateau (clean walls, roofs & planks without inflated pyramid diagonals)
        chamfer = _np.clip(inside_r / max(2.0, min(10.0, r_ref * 0.22)), 0.0, 1.0)
        z_map = _np.where(d < 0.8, _np.maximum(0.5, z_base + (max_h * 0.30) * _np.sqrt(_np.maximum(0.0, 1.0 - (1.0 - chamfer) ** 2))), 0.0)
    else:
        norm_r = _np.clip(inside_r / max(1.0, r_ref * 0.75), 0.0, 1.0)
        z_map = _np.where(d < 0.8, _np.maximum(0.5, z_base + max_h * _np.sqrt(_np.maximum(0.0, 1.0 - (1.0 - norm_r) ** 2))), 0.0)
    return d, z_map, layer.get("group"), col, mat
