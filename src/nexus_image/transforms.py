"""4x4 3D Euler transforms, perspective projection, canonical layer classification, and hierarchical bone solver."""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Sequence

from nexus_simple.media.math_core import star_polygon_points

from .contracts import LayerRole

Mat4 = list[list[float]]

BACKDROP_IDS = frozenset({"bg", "background", "backdrop", "sky", "ground", "floor", "frame", "border", "wall", "canvas"})


def is_backdrop_layer(layer: dict[str, Any], width: int, height: int) -> bool:
    """Return True when a layer represents a background plate, sky/floor plane, or full-canvas frame."""
    role = str(layer.get("role") or "").strip().lower()
    if role == LayerRole.BACKDROP.value:
        return True
    lid = str(layer.get("id") or layer.get("label") or "").strip().lower()
    op = str(layer.get("op") or layer.get("type") or "").strip().lower()
    if lid in BACKDROP_IDS or op == "gradient":
        return True
    if op in ("rect", "rounded_rect"):
        area = float(layer.get("w", 0.0)) * float(layer.get("h", 0.0))
        return area >= 0.52 * float(max(1, width * height))
    return False


def resolve_layer_role(layer: dict[str, Any], width: int, height: int) -> LayerRole:
    """Resolve explicit declarative role first, falling back cleanly for legacy specs."""
    explicit = str(layer.get("role") or "").strip().lower()
    for r in LayerRole:
        if explicit == r.value:
            return r
    if is_backdrop_layer(layer, width, height):
        return LayerRole.BACKDROP
    lid = str(layer.get("id") or layer.get("label") or "").strip().lower()
    op = str(layer.get("op") or layer.get("type") or "").strip().lower()
    if lid.startswith("eye_"):
        return LayerRole.EYE_IRIS
    if lid.startswith("pupil_"):
        return LayerRole.EYE_PUPIL
    if lid.startswith("glint_"):
        return LayerRole.EYE_GLINT
    if "whisker" in lid:
        return LayerRole.WHISKER
    if "inner_ear" in lid:
        return LayerRole.INNER_EAR
    if "stripe" in lid:
        return LayerRole.MARKING
    if op in ("line", "bezier", "text") or any(
        tok in lid for tok in ("eye", "pupil", "glint", "nose", "mouth", "whisker", "inner_ear", "toe", "collar", "bell", "visor", "button", "core")
    ):
        return LayerRole.DETAIL
    return LayerRole.BODY


def mat4_identity() -> Mat4:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    out = [[0.0, 0.0, 0.0, 0.0] for _ in range(4)]
    for i in range(4):
        ai = a[i]
        for k in range(4):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            out[i][0] += aik * bk[0]
            out[i][1] += aik * bk[1]
            out[i][2] += aik * bk[2]
            out[i][3] += aik * bk[3]
    return out


def mat4_apply_point(m: Mat4, x: float, y: float, z: float = 0.0) -> tuple[float, float, float]:
    return (
        m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
        m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
        m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3],
    )


def mat4_trs_euler(
    tx: float = 0.0,
    ty: float = 0.0,
    tz: float = 0.0,
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
    rz_deg: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    sz: float = 1.0,
    pivot: Sequence[float] = (0.0, 0.0, 0.0),
) -> Mat4:
    """Compose 4x4 affine matrix M = T(pivot) * T(t) * Rz * Ry * Rx * S(s) * T(-pivot)."""
    px = float(pivot[0]) if len(pivot) > 0 else 0.0
    py = float(pivot[1]) if len(pivot) > 1 else 0.0
    pz = float(pivot[2]) if len(pivot) > 2 else 0.0

    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx_r = math.cos(rx), math.sin(rx)
    cy, sy_r = math.cos(ry), math.sin(ry)
    cz, sz_r = math.cos(rz), math.sin(rz)

    r00, r01, r02 = cz * cy, cz * sy_r * sx_r - sz_r * cx, cz * sy_r * cx + sz_r * sx_r
    r10, r11, r12 = sz_r * cy, sz_r * sy_r * sx_r + cz * cx, sz_r * sy_r * cx - cz * sx_r
    r20, r21, r22 = -sy_r, cy * sx_r, cy * cx

    rs: Mat4 = [
        [r00 * sx, r01 * sy, r02 * sz, tx],
        [r10 * sx, r11 * sy, r12 * sz, ty],
        [r20 * sx, r21 * sy, r22 * sz, tz],
        [0.0, 0.0, 0.0, 1.0],
    ]
    t_back: Mat4 = [[1.0, 0.0, 0.0, -px], [0.0, 1.0, 0.0, -py], [0.0, 0.0, 1.0, -pz], [0.0, 0.0, 0.0, 1.0]]
    t_fwd: Mat4 = [[1.0, 0.0, 0.0, px], [0.0, 1.0, 0.0, py], [0.0, 0.0, 1.0, pz], [0.0, 0.0, 0.0, 1.0]]
    return mat4_mul(t_fwd, mat4_mul(rs, t_back))


def mat3_from_mat4_2d(m: Mat4) -> tuple[list[list[float]], list[list[float]]]:
    """Extract upper-left 2x2 + translation 2D affine matrix M_2d and its inverse."""
    a, b, tx = m[0][0], m[0][1], m[0][3]
    c, d, ty = m[1][0], m[1][1], m[1][3]
    fwd = [[a, b, tx], [c, d, ty], [0.0, 0.0, 1.0]]
    det = a * d - b * c
    if abs(det) < 1e-8:
        return fwd, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    inv_det = 1.0 / det
    ia, ib, ic, id_ = d * inv_det, -b * inv_det, -c * inv_det, a * inv_det
    return fwd, [[ia, ib, -(ia * tx + ib * ty)], [ic, id_, -(ic * tx + id_ * ty)], [0.0, 0.0, 1.0]]


def project_point_persp(
    x: float,
    y: float,
    z: float,
    cam_cx: float,
    cam_cy: float,
    focal_dist: float = 950.0,
) -> tuple[float, float, float]:
    """Soft perspective projection onto the canvas plane."""
    scale = focal_dist / max(90.0, focal_dist - float(z))
    return cam_cx + (x - cam_cx) * scale, cam_cy + (y - cam_cy) * scale, scale


def layer_pivot(layer: dict[str, Any], w: int, h: int) -> tuple[float, float, float]:
    """Compute canonical local pivot (x, y, z) for any primitive op."""
    op = str(layer.get("op") or layer.get("type") or "").strip().lower()
    z = float(layer.get("z", 0.0) or 0.0)
    if "cx" in layer and "cy" in layer:
        return float(layer["cx"]), float(layer["cy"]), z
    if op in ("rect", "rounded_rect"):
        rw, rh = float(layer.get("w", 40)), float(layer.get("h", 40))
        return float(layer.get("x", 0)) + rw * 0.5, float(layer.get("y", 0)) + rh * 0.5, z
    if op == "line":
        return (
            (float(layer.get("x1", 0)) + float(layer.get("x2", w))) * 0.5,
            (float(layer.get("y1", 0)) + float(layer.get("y2", h))) * 0.5,
            z,
        )
    if op == "bezier":
        p0, p3 = layer.get("p0", [0, 0]), layer.get("p3", [w * 0.5, h * 0.5])
        return (float(p0[0]) + float(p3[0])) * 0.5, (float(p0[1]) + float(p3[1])) * 0.5, z
    pts = layer.get("points") or []
    if pts:
        xs = [float(p[0]) for p in pts if len(p) >= 2]
        ys = [float(p[1]) for p in pts if len(p) >= 2]
        if xs and ys:
            return sum(xs) / len(xs), sum(ys) / len(ys), z
    return w * 0.5, h * 0.5, z


def _normalize_coords(layer: dict[str, Any], w: int, h: int, coord_mode: str) -> None:
    if coord_mode != "normalized":
        return
    scale_r = min(w, h)
    for k in ("cx", "x", "x1", "x2", "pivot_x", "w", "rx", "tx"):
        if k in layer:
            layer[k] = float(layer[k]) * w
    for k in ("cy", "y", "y1", "y2", "pivot_y", "h", "ry", "ty"):
        if k in layer:
            layer[k] = float(layer[k]) * h
    for k in ("r", "outer_r", "inner_r", "major_r", "minor_r", "tube_r", "top_r", "bot_r", "thick", "radius", "smooth_k", "depth_radius", "sculpt_amp", "sculpt_cell"):
        if k in layer:
            layer[k] = float(layer[k]) * scale_r
    if "radii" in layer and isinstance(layer["radii"], list):
        layer["radii"] = [float(r) * w for r in layer["radii"]]
    for src, dst in (("width_rel", "width"), ("width_end_rel", "width_end"), ("stroke_width_rel", "stroke_width")):
        if src in layer:
            layer[dst] = max(0.5, float(layer[src]) * scale_r)
    for k in ("p0", "p1", "p2", "p3"):
        if k in layer and isinstance(layer[k], (list, tuple)) and len(layer[k]) >= 2:
            layer[k] = [float(layer[k][0]) * w, float(layer[k][1]) * h]
    if "points" in layer and isinstance(layer["points"], list):
        layer["points"] = [[float(p[0]) * w, float(p[1]) * h] for p in layer["points"] if len(p) >= 2]


def _bake_points(pts: Sequence[Sequence[float]], m: Mat4, cam_cx: float, cam_cy: float, focal_dist: float) -> list[list[float]]:
    out: list[list[float]] = []
    for p in pts:
        wx, wy, wz = mat4_apply_point(m, float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)
        sx, sy, _ = project_point_persp(wx, wy, wz, cam_cx, cam_cy, focal_dist)
        out.append([round(sx, 2), round(sy, 2)])
    return out


def _bake_world_layer(layer: dict[str, Any], world_m: Mat4, w: int, h: int, focal_dist: float) -> dict[str, Any]:
    """Bake 4x4 skeletal world matrix + perspective into concrete 2D geometry & SDF affine transform."""
    op = str(layer.get("op") or layer.get("type") or "").strip().lower()
    cam_cx, cam_cy = w * 0.5, h * 0.5
    baked = deepcopy(layer)

    a, b, tx = world_m[0][0], world_m[0][1], world_m[0][3]
    c, d, ty = world_m[1][0], world_m[1][1], world_m[1][3]
    has_xform = (
        abs(a - 1.0) > 1e-4 or abs(b) > 1e-4 or abs(tx) > 1e-4
        or abs(c) > 1e-4 or abs(d - 1.0) > 1e-4 or abs(ty) > 1e-4
        or abs(world_m[2][3]) > 1e-4
    )
    if not has_xform:
        baked.pop("transform", None)
        return baked

    if op in ("polygon", "triangle") and "points" in baked:
        baked["points"] = _bake_points(baked["points"], world_m, cam_cx, cam_cy, focal_dist)
        baked.pop("transform", None)
        return baked

    if op == "star":
        verts = star_polygon_points(
            float(baked.get("cx", cam_cx)), float(baked.get("cy", cam_cy)),
            float(baked.get("outer_r", 24)), float(baked.get("inner_r", 11)),
            int(baked.get("points", 5)), float(baked.get("angle_deg", -90.0)),
        )
        baked["op"] = "polygon"
        baked["points"] = _bake_points(verts, world_m, cam_cx, cam_cy, focal_dist)
        baked.pop("transform", None)
        return baked

    if op == "line":
        p1, p2 = _bake_points([[baked.get("x1", 0), baked.get("y1", 0)], [baked.get("x2", 10), baked.get("y2", 10)]], world_m, cam_cx, cam_cy, focal_dist)
        baked["x1"], baked["y1"] = p1
        baked["x2"], baked["y2"] = p2
        baked.pop("transform", None)
        return baked

    if op == "bezier":
        for k in ("p0", "p1", "p2", "p3"):
            if k in baked:
                baked[k] = _bake_points([baked[k]], world_m, cam_cx, cam_cy, focal_dist)[0]
        baked.pop("transform", None)
        return baked

    if op in (
        "circle", "ellipse", "rect", "rounded_rect", "lathe", "blob", "crescent",
        "superellipse", "squircle", "torus", "ring", "cone", "frustum", "arch", "portal",
    ):
        cx0, cy0, cz0 = layer_pivot(baked, w, h)
        wx, wy, wz = mat4_apply_point(world_m, cx0, cy0, cz0)
        sx, sy, persp = project_point_persp(wx, wy, wz, cam_cx, cam_cy, focal_dist)
        rot_deg = round(math.degrees(math.atan2(c, a)), 3)
        scale_x, scale_y = math.hypot(a, c) * persp, math.hypot(b, d) * persp

        if op == "circle":
            r0 = float(baked.get("r", 20.0))
            if abs(scale_x - scale_y) > 0.05 or abs(rot_deg) > 0.06:
                baked["op"], baked["rx"], baked["ry"] = "ellipse", round(r0 * scale_x, 2), round(r0 * scale_y, 2)
                baked.pop("r", None)
            else:
                baked["r"] = round(r0 * 0.5 * (scale_x + scale_y), 2)
            baked["cx"], baked["cy"] = round(sx, 2), round(sy, 2)
        elif op in ("ellipse", "blob", "superellipse", "squircle"):
            rx0 = float(baked.get("rx", float(baked.get("w", 60)) * 0.5))
            ry0 = float(baked.get("ry", float(baked.get("h", 40)) * 0.5))
            baked["cx"], baked["cy"], baked["rx"], baked["ry"] = round(sx, 2), round(sy, 2), round(rx0 * scale_x, 2), round(ry0 * scale_y, 2)
        elif op in ("torus", "ring"):
            s_avg = 0.5 * (scale_x + scale_y)
            baked["cx"], baked["cy"] = round(sx, 2), round(sy, 2)
            baked["major_r"] = round(float(baked.get("major_r", baked.get("r", 34.0))) * s_avg, 2)
            baked["minor_r"] = round(float(baked.get("minor_r", baked.get("tube_r", 9.0))) * s_avg, 2)
        elif op in ("cone", "frustum"):
            baked["cx"], baked["cy"] = round(sx, 2), round(sy, 2)
            baked["top_r"] = round(float(baked.get("top_r", 2.0)) * scale_x, 2)
            baked["bot_r"] = round(float(baked.get("bot_r", baked.get("r", 28.0))) * scale_x, 2)
            baked["h"] = round(float(baked.get("h", 68.0)) * scale_y, 2)
        elif op in ("arch", "portal"):
            rx0 = float(baked.get("rx", float(baked.get("w", 56)) * 0.5))
            baked["cx"], baked["cy"] = round(sx, 2), round(sy, 2)
            baked["rx"] = round(rx0 * scale_x, 2)
            baked["h"] = round(float(baked.get("h", 76.0)) * scale_y, 2)
        elif op == "lathe":
            baked["cx"], baked["cy"] = round(sx, 2), round(sy, 2)
            baked["h"] = round(float(baked.get("h", 80.0)) * scale_y, 2)
            baked["radii"] = [round(float(r) * scale_x, 2) for r in (baked.get("radii") or [24.0, 26.0, 20.0])]
        elif op == "crescent":
            r0 = float(baked.get("r", 24.0)) * 0.5 * (scale_x + scale_y)
            baked["cx"], baked["cy"], baked["r"] = round(sx, 2), round(sy, 2), round(r0, 2)
        else:
            rw, rh = float(baked.get("w", 40)) * scale_x, float(baked.get("h", 40)) * scale_y
            baked["w"], baked["h"] = round(rw, 2), round(rh, 2)
            baked["x"], baked["y"] = round(sx - rw * 0.5, 2), round(sy - rh * 0.5, 2)

        if abs(rot_deg) > 0.06 and baked.get("op") != "circle":
            baked["transform"] = {"rotate_deg": rot_deg, "cx": round(sx, 2), "cy": round(sy, 2)}
        else:
            baked.pop("transform", None)

    return baked


def expand_layer_for_stage1(layer: dict[str, Any], w: int, h: int) -> dict[str, Any]:
    """Convert extended 3D modeling primitives (`lathe`, `blob`, `crescent`) into standard 2D contour proxies."""
    op = str(layer.get("op") or layer.get("type") or "").strip().lower()
    if op == "lathe":
        cx = float(layer.get("cx", w * 0.5))
        cy = float(layer.get("cy", h * 0.5))
        hb = float(layer.get("h", 80.0))
        prof = [max(1.0, float(r)) for r in (layer.get("radii") or [24.0, 26.0, 20.0])]
        n = max(2, len(prof))
        right = [[round(cx + r, 2), round(cy - hb * 0.5 + (i / (n - 1)) * hb, 2)] for i, r in enumerate(prof)]
        left = [[round(cx - r, 2), round(cy - hb * 0.5 + (i / (n - 1)) * hb, 2)] for i, r in reversed(list(enumerate(prof)))]
        return {**layer, "op": "polygon", "points": right + left}
    if op == "blob":
        return {**layer, "op": "ellipse", "rx": float(layer.get("rx", 36.0)), "ry": float(layer.get("ry", 26.0))}
    if op == "crescent":
        return {**layer, "op": "circle", "r": float(layer.get("r", 24.0))}
    if op in ("superellipse", "squircle"):
        rx = float(layer.get("rx", float(layer.get("w", 64)) * 0.5))
        ry = float(layer.get("ry", float(layer.get("h", 64)) * 0.5))
        return {**layer, "op": "rounded_rect", "x": float(layer.get("cx", w * 0.5)) - rx, "y": float(layer.get("cy", h * 0.5)) - ry, "w": rx * 2.0, "h": ry * 2.0, "rx": min(rx, ry) * 0.42}
    if op in ("torus", "ring"):
        mr = float(layer.get("major_r", layer.get("r", 34.0)))
        ay = float(layer.get("tilt_aspect", 1.0))
        return {**layer, "op": "ellipse", "rx": mr, "ry": mr * ay}
    if op in ("cone", "frustum"):
        cx = float(layer.get("cx", w * 0.5))
        cy = float(layer.get("cy", h * 0.5))
        tr = float(layer.get("top_r", 2.0))
        br = float(layer.get("bot_r", layer.get("r", 28.0)))
        hh = float(layer.get("h", 68.0)) * 0.5
        return {**layer, "op": "polygon", "points": [[cx - tr, cy - hh], [cx + tr, cy - hh], [cx + br, cy + hh], [cx - br, cy + hh]]}
    if op in ("arch", "portal"):
        rx = float(layer.get("rx", float(layer.get("w", 56)) * 0.5))
        ch = float(layer.get("h", 76.0))
        return {**layer, "op": "rounded_rect", "x": float(layer.get("cx", w * 0.5)) - rx, "y": float(layer.get("cy", h * 0.5)) - ch * 0.5, "w": rx * 2.0, "h": ch, "rx": rx}
    return layer


def solve_rig_hierarchy(
    layers: Sequence[dict[str, Any]],
    width: int,
    height: int,
    *,
    coord_mode: str = "pixel",
    camera: dict[str, Any] | None = None,
    sort_by_z: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Mat4]]:
    """Resolve normalized coords, compute parent->child Mat4 transforms, project 3D, and sort cleanly by z."""
    focal_dist = max(250.0, float((camera or {}).get("focal_dist", 950.0)))
    work_layers: list[dict[str, Any]] = []
    by_id: dict[str, int] = {}

    for idx, raw in enumerate(layers):
        if not isinstance(raw, dict):
            continue
        item = deepcopy(raw)
        lid = str(item.get("id") or item.get("label") or f"el_{idx + 1}")
        item["id"] = lid
        _normalize_coords(item, width, height, coord_mode)
        by_id[lid] = len(work_layers)
        item["_orig_idx"] = len(work_layers)
        work_layers.append(item)

    world_mats: dict[str, Mat4] = {}
    visiting: set[str] = set()

    def _fval(val: Any, default: float = 0.0, idx: int = 0) -> float:
        if val is None:
            return default
        if isinstance(val, (list, tuple)):
            return float(val[idx]) if len(val) > idx else (float(val[0]) if val else default)
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    def _local_mat(layer: dict[str, Any]) -> Mat4:
        tr = layer.get("transform") or {}
        if not isinstance(tr, dict):
            tr = {}
        piv = layer_pivot(layer, width, height)
        raw_scale = tr.get("scale", layer.get("scale", 1.0))
        sx_def = _fval(raw_scale, 1.0, 0)
        sy_def = _fval(raw_scale, 1.0, 1)
        return mat4_trs_euler(
            tx=_fval(tr.get("tx", layer.get("tx")), 0.0),
            ty=_fval(tr.get("ty", layer.get("ty")), 0.0),
            tz=_fval(tr.get("tz", layer.get("tz")), 0.0),
            rx_deg=_fval(tr.get("rx", tr.get("rotate_x")), 0.0),
            ry_deg=_fval(tr.get("ry", tr.get("rotate_y")), 0.0),
            rz_deg=_fval(tr.get("rz", tr.get("rotate_z", tr.get("rotate_deg", layer.get("rotate_deg")))), 0.0),
            sx=_fval(tr.get("scale_x", tr.get("sx")), sx_def),
            sy=_fval(tr.get("scale_y", tr.get("sy")), sy_def),
            sz=_fval(tr.get("scale_z", tr.get("sz")), 1.0),
            pivot=(_fval(tr.get("cx", layer.get("pivot_x")), piv[0]), _fval(tr.get("cy", layer.get("pivot_y")), piv[1]), _fval(tr.get("cz", layer.get("pivot_z")), piv[2])),
        )

    def _resolve_world(lid: str) -> Mat4:
        if lid in world_mats:
            return world_mats[lid]
        if lid in visiting or lid not in by_id:
            return mat4_identity()
        visiting.add(lid)
        layer = work_layers[by_id[lid]]
        pid = str(layer.get("parent") or "").strip()
        pm = _resolve_world(pid) if (pid and pid in by_id and pid != lid) else mat4_identity()
        wm = mat4_mul(pm, _local_mat(layer))
        visiting.discard(lid)
        world_mats[lid] = wm
        return wm

    resolved: list[dict[str, Any]] = []
    for layer in work_layers:
        wm = _resolve_world(layer["id"])
        baked = _bake_world_layer(layer, wm, width, height, focal_dist)
        if layer.get("z") is not None:
            _, _, z0 = layer_pivot(layer, width, height)
            _, _, wz = mat4_apply_point(wm, 0.0, 0.0, z0)
            baked["z"] = round(wz, 3)
        resolved.append(baked)

    if sort_by_z:
        resolved.sort(
            key=lambda it: (
                -10000.0 if is_backdrop_layer(it, width, height) else (
                    float(it["z"]) if it.get("z") is not None else float(it.get("_orig_idx", 0)) * 0.001
                ),
                int(it.get("_orig_idx", 0)),
            )
        )

    for item in resolved:
        item.pop("_orig_idx", None)
    return resolved, world_mats
