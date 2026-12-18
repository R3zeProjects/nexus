"""Two-stage procedural Image Generator: White Canvas -> Contour Dataset -> Pixel Tensor Executor."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any

from .diffusion import apply_3d_lighting_and_groups, diffuse_tensor, encode_depth_png, mat3_trs
from .math_core import (
    TensorCanvas,
    cubic_bezier_points,
    encode_png,
    parse_color,
    star_polygon_points,
)

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


def _parse_points(raw: Any) -> list[list[float]]:
    """Parse nested point pairs `[[x, y], ...]`, flat lists, or SVG string `'x1,y1 x2,y2 ...'`."""
    if isinstance(raw, str):
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", raw)]
        return [[nums[i], nums[i + 1]] for i in range(0, len(nums) - 1, 2)]
    if isinstance(raw, (list, tuple)):
        if raw and all(isinstance(v, (int, float)) for v in raw):
            return [[float(raw[i]), float(raw[i + 1])] for i in range(0, len(raw) - 1, 2)]
        out: list[list[float]] = []
        for p in raw:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                out.append([float(p[0]), float(p[1])])
            elif isinstance(p, dict) and "x" in p and "y" in p:
                out.append([float(p["x"]), float(p["y"])])
        return out
    return []


def _circle_params(op_spec: dict[str, Any]) -> tuple[float, float, float]:
    if "cx" in op_spec or "cy" in op_spec or "r" in op_spec:
        cx = float(op_spec.get("cx", op_spec.get("x", 64)))
        cy = float(op_spec.get("cy", op_spec.get("y", 64)))
        r = float(op_spec.get("r", 20))
        return cx, cy, r
    w = float(op_spec.get("w", 40))
    h = float(op_spec.get("h", w))
    x = float(op_spec.get("x", 44))
    y = float(op_spec.get("y", 44))
    return x + w * 0.5, y + h * 0.5, max(1.0, min(w, h) * 0.5)


def _ellipse_params(op_spec: dict[str, Any]) -> tuple[float, float, float, float]:
    if "cx" in op_spec or "rx" in op_spec:
        return (
            float(op_spec.get("cx", op_spec.get("x", 64))),
            float(op_spec.get("cy", op_spec.get("y", 64))),
            float(op_spec.get("rx", 30)),
            float(op_spec.get("ry", 18)),
        )
    w = float(op_spec.get("w", 60))
    h = float(op_spec.get("h", 36))
    x = float(op_spec.get("x", 34))
    y = float(op_spec.get("y", 46))
    return x + w * 0.5, y + h * 0.5, max(1.0, w * 0.5), max(1.0, h * 0.5)


def _transform_points_2d(pts: list[list[float]], transform: dict[str, Any] | None) -> list[list[float]]:
    if not pts or not isinstance(transform, dict):
        return pts
    angle = float(transform.get("rotate_deg", 0.0))
    sx = float(transform.get("scale_x", transform.get("scale", 1.0)))
    sy = float(transform.get("scale_y", transform.get("scale", 1.0)))
    tx = float(transform.get("tx", 0.0))
    ty = float(transform.get("ty", 0.0))
    if angle == 0.0 and sx == 1.0 and sy == 1.0 and tx == 0.0 and ty == 0.0:
        return pts
    cx = float(transform.get("cx", sum(p[0] for p in pts) / len(pts)))
    cy = float(transform.get("cy", sum(p[1] for p in pts) / len(pts)))
    m = mat3_trs(tx, ty, angle, sx, sy, cx, cy)
    return [[m[0][0] * p[0] + m[0][1] * p[1] + m[0][2], m[1][0] * p[0] + m[1][1] * p[1] + m[1][2]] for p in pts]


def _bezier_params(op_spec: dict[str, Any]) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    if "p0" in op_spec:
        p0 = tuple(op_spec.get("p0", (0, 0)))
        p1 = tuple(op_spec.get("p1", (20, 0)))
        p2 = tuple(op_spec.get("p2", (40, 40)))
        p3 = tuple(op_spec.get("p3", (60, 40)))
        return (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])), (float(p3[0]), float(p3[1]))
    p0 = (float(op_spec.get("x1", 0)), float(op_spec.get("y1", 0)))
    p3 = (float(op_spec.get("x2", 60)), float(op_spec.get("y2", 40)))
    p1 = (float(op_spec.get("cx1", p0[0])), float(op_spec.get("cy1", p0[1])))
    p2 = (float(op_spec.get("cx2", p3[0])), float(op_spec.get("cy2", p3[1])))
    return p0, p1, p2, p3


def _element_bbox_and_points(op_spec: dict[str, Any]) -> tuple[list[int], list[float], list[list[float]]]:
    """Compute pixel bounding box `[x0, y0, x1, y1]`, center `[cx, cy]`, and representative contour points."""
    op = str(op_spec.get("op") or op_spec.get("type") or "rect").strip().lower()
    if op == "circle":
        cx, cy, r = _circle_params(op_spec)
        pts = [[round(cx + r * math.cos(k * math.pi / 8), 1), round(cy + r * math.sin(k * math.pi / 8), 1)] for k in range(16)]
        return [int(cx - r), int(cy - r), int(cx + r), int(cy + r)], [round(cx, 1), round(cy, 1)], pts
    if op == "ellipse":
        cx, cy, rx, ry = _ellipse_params(op_spec)
        pts = [[round(cx + rx * math.cos(k * math.pi / 8), 1), round(cy + ry * math.sin(k * math.pi / 8), 1)] for k in range(16)]
        return [int(cx - rx), int(cy - ry), int(cx + rx), int(cy + ry)], [round(cx, 1), round(cy, 1)], pts
    if op in ("rect", "rounded_rect", "gradient", "noise"):
        x, y, w, h = float(op_spec.get("x", 0)), float(op_spec.get("y", 0)), float(op_spec.get("w", 32)), float(op_spec.get("h", 32))
        pts = [[round(x, 1), round(y, 1)], [round(x + w, 1), round(y, 1)], [round(x + w, 1), round(y + h, 1)], [round(x, 1), round(y + h, 1)]]
        return [int(x), int(y), int(x + w), int(y + h)], [round(x + w * 0.5, 1), round(y + h * 0.5, 1)], pts
    if op == "line":
        x1, y1, x2, y2 = float(op_spec.get("x1", 0)), float(op_spec.get("y1", 0)), float(op_spec.get("x2", 32)), float(op_spec.get("y2", 32))
        return [int(min(x1, x2)), int(min(y1, y2)), int(max(x1, x2)), int(max(y1, y2))], [round((x1 + x2) * 0.5, 1), round((y1 + y2) * 0.5, 1)], [[x1, y1], [x2, y2]]
    if op == "bezier":
        p0, p1, p2, p3 = _bezier_params(op_spec)
        pts_t = cubic_bezier_points(p0, p1, p2, p3, steps=12)
        xs = [p[0] for p in pts_t]
        ys = [p[1] for p in pts_t]
        return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))], [round(sum(xs) / len(xs), 1), round(sum(ys) / len(ys), 1)], [[round(x, 1), round(y, 1)] for x, y in pts_t]
    if op == "star":
        cx, cy = float(op_spec.get("cx", 64)), float(op_spec.get("cy", 64))
        outer_r = float(op_spec.get("outer_r", 28))
        inner_r = float(op_spec.get("inner_r", outer_r * 0.45))
        pts_t = star_polygon_points(cx, cy, outer_r, inner_r, int(op_spec.get("points", 5)), float(op_spec.get("angle_deg", -90.0)))
        return [int(cx - outer_r), int(cy - outer_r), int(cx + outer_r), int(cy + outer_r)], [round(cx, 1), round(cy, 1)], [[round(x, 1), round(y, 1)] for x, y in pts_t]
    if op in ("polygon", "polyline"):
        raw = _parse_points(op_spec.get("points"))
        if not raw:
            return [0, 0, 0, 0], [0.0, 0.0], []
        xs = [p[0] for p in raw]
        ys = [p[1] for p in raw]
        return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))], [round(sum(xs) / len(xs), 1), round(sum(ys) / len(ys), 1)], raw
    if op == "text":
        x, y = float(op_spec.get("x", 0)), float(op_spec.get("y", 0))
        txt = str(op_spec.get("text") or "")
        s = max(1, int(op_spec.get("scale", 2)))
        w, h = len(txt) * 6 * s, 7 * s
        return [int(x), int(y), int(x + w), int(y + h)], [round(x + w * 0.5, 1), round(y + h * 0.5, 1)], [[x, y], [x + w, y + h]]
    if op == "pixels":
        pix = op_spec.get("pixels") or []
        if not pix:
            return [0, 0, 0, 0], [0.0, 0.0], []
        xs = [int(p[0]) for p in pix if len(p) >= 3]
        ys = [int(p[1]) for p in pix if len(p) >= 3]
        return [min(xs), min(ys), max(xs), max(ys)], [round(sum(xs) / max(1, len(xs)), 1), round(sum(ys) / max(1, len(ys)), 1)], [[xs[0], ys[0]]]
    return [0, 0, 0, 0], [0.0, 0.0], []


def execute_layer(canvas: TensorCanvas, op_spec: dict[str, Any], *, contour_only: bool = False) -> bool:
    """Execute one explicit pixel-level operation onto a TensorCanvas."""
    op = str(op_spec.get("op") or op_spec.get("type") or "").strip().lower()
    if not op:
        return False
    edge_col = op_spec.get("contour_color") or op_spec.get("stroke") or "#111827"
    if parse_color(edge_col)[3] <= 0.05:
        edge_col = "#111827"
    sw_contour = max(1.5, float(op_spec.get("stroke_width") or op_spec.get("width") or 1.5))

    if op == "circle":
        cx, cy, r = _circle_params(op_spec)
        canvas.draw_circle(
            cx,
            cy,
            r,
            fill=None if contour_only else op_spec.get("fill"),
            stroke=edge_col if contour_only else op_spec.get("stroke"),
            stroke_width=sw_contour if contour_only else float(op_spec.get("stroke_width", 0.0)),
        )
        return True

    if op == "ellipse":
        cx, cy, rx, ry = _ellipse_params(op_spec)
        canvas.draw_ellipse(
            cx,
            cy,
            rx,
            ry,
            fill=None if contour_only else op_spec.get("fill"),
            stroke=edge_col if contour_only else op_spec.get("stroke"),
            stroke_width=sw_contour if contour_only else float(op_spec.get("stroke_width", 0.0)),
        )
        return True

    if op in ("rect", "rounded_rect"):
        rad = float(op_spec.get("radius", op_spec.get("rx", 6.0 if op == "rounded_rect" else 0.0)))
        canvas.draw_rect(
            float(op_spec.get("x", 0)),
            float(op_spec.get("y", 0)),
            float(op_spec.get("w", 32)),
            float(op_spec.get("h", 32)),
            radius=rad,
            fill=None if contour_only else op_spec.get("fill"),
            stroke=edge_col if contour_only else op_spec.get("stroke"),
            stroke_width=sw_contour if contour_only else float(op_spec.get("stroke_width", 0.0)),
        )
        return True

    if op == "line":
        col = op_spec.get("color") or op_spec.get("stroke") or "#111827"
        lw = float(op_spec.get("width") or op_spec.get("stroke_width") or 2.0)
        canvas.draw_segment(
            float(op_spec.get("x1", 0)),
            float(op_spec.get("y1", 0)),
            float(op_spec.get("x2", 32)),
            float(op_spec.get("y2", 32)),
            color=edge_col if contour_only else col,
            width=sw_contour if contour_only else lw,
        )
        return True

    if op == "polyline":
        col = op_spec.get("color") or op_spec.get("stroke") or "#111827"
        lw = float(op_spec.get("width") or op_spec.get("stroke_width") or 2.0)
        pts = _transform_points_2d(_parse_points(op_spec.get("points")), op_spec.get("transform"))
        canvas.draw_polyline(
            pts,
            color=edge_col if contour_only else col,
            width=sw_contour if contour_only else lw,
            closed=bool(op_spec.get("closed", False)),
        )
        return True

    if op == "bezier":
        p0, p1, p2, p3 = _bezier_params(op_spec)
        pts_raw = _transform_points_2d([[x, y] for x, y in cubic_bezier_points(p0, p1, p2, p3, steps=int(op_spec.get("steps", 24)))], op_spec.get("transform"))
        pts = [(p[0], p[1]) for p in pts_raw]
        col = op_spec.get("color") or op_spec.get("stroke") or "#111827"
        lw = float(op_spec.get("width") or op_spec.get("stroke_width") or 2.0)
        canvas.draw_polyline(
            pts,
            color=edge_col if contour_only else col,
            width=sw_contour if contour_only else lw,
            closed=False,
        )
        return True

    if op == "polygon":
        pts = _transform_points_2d(_parse_points(op_spec.get("points")), op_spec.get("transform"))
        canvas.draw_polygon(
            pts,
            fill=None if contour_only else op_spec.get("fill"),
            stroke=edge_col if contour_only else op_spec.get("stroke"),
            stroke_width=sw_contour if contour_only else float(op_spec.get("stroke_width", 0.0)),
        )
        return True

    if op == "star":
        outer_r = float(op_spec.get("outer_r", 28))
        inner_r = float(op_spec.get("inner_r", outer_r * 0.45))
        verts = star_polygon_points(
            float(op_spec.get("cx", 64)),
            float(op_spec.get("cy", 64)),
            outer_r,
            inner_r,
            int(op_spec.get("points", 5)),
            float(op_spec.get("angle_deg", -90.0)),
        )
        canvas.draw_polygon(
            verts,
            fill=None if contour_only else op_spec.get("fill"),
            stroke=edge_col if contour_only else op_spec.get("stroke"),
            stroke_width=sw_contour if contour_only else float(op_spec.get("stroke_width", 0.0)),
        )
        return True

    if op == "gradient":
        if contour_only:
            canvas.draw_rect(
                float(op_spec.get("x", 0)),
                float(op_spec.get("y", 0)),
                float(op_spec.get("w", canvas.width)),
                float(op_spec.get("h", canvas.height)),
                stroke=edge_col,
                stroke_width=1.0,
            )
            return True
        canvas.draw_gradient(
            float(op_spec.get("x", 0)),
            float(op_spec.get("y", 0)),
            float(op_spec.get("w", canvas.width)),
            float(op_spec.get("h", canvas.height)),
            start_color=op_spec.get("start_color", "#e2e8f0"),
            end_color=op_spec.get("end_color", "#ffffff"),
            vertical=bool(op_spec.get("vertical", True)),
        )
        return True

    if op == "noise":
        if contour_only:
            canvas.draw_rect(
                float(op_spec.get("x", 0)),
                float(op_spec.get("y", 0)),
                float(op_spec.get("w", canvas.width)),
                float(op_spec.get("h", canvas.height)),
                stroke=edge_col,
                stroke_width=1.0,
            )
            return True
        canvas.draw_noise_field(
            float(op_spec.get("x", 0)),
            float(op_spec.get("y", 0)),
            float(op_spec.get("w", canvas.width)),
            float(op_spec.get("h", canvas.height)),
            color_a=op_spec.get("color_a", "#cbd5e1"),
            color_b=op_spec.get("color_b", "#ffffff"),
            scale=float(op_spec.get("scale", 0.04)),
            octaves=int(op_spec.get("octaves", 3)),
            seed=int(op_spec.get("seed", 11)),
        )
        return True

    if op == "text":
        canvas.draw_text(
            float(op_spec.get("x", 8)),
            float(op_spec.get("y", 8)),
            str(op_spec.get("text") or ""),
            color=edge_col if contour_only else op_spec.get("color", "#0f172a"),
            scale=int(op_spec.get("scale", 2)),
        )
        return True

    if op == "pixels":
        pts = op_spec.get("pixels") or []
        if contour_only:
            canvas.draw_pixels([[p[0], p[1], edge_col] for p in pts if len(p) >= 3])
        else:
            canvas.draw_pixels(pts)
        return True

    return False


class ImageGenerator:
    """Two-stage procedural Image Executor: White Canvas + Contour Dataset -> Pixel Rasterizer."""

    def extract_contours(self, spec: dict[str, Any]) -> tuple[TensorCanvas, dict[str, Any]]:
        """Stage 1: render structural outlines on a pure white sheet and build JSON contour dataset."""
        w = int(spec.get("width", 256))
        h = int(spec.get("height", 256))
        layers = list(spec.get("layers") or spec.get("elements") or spec.get("objects") or ())

        # Stage 1 always starts on a pure white canvas (#ffffff) for clear structural contour layout.
        contour_canvas = TensorCanvas(w, h, bg="#ffffff")
        elements_meta: list[dict[str, Any]] = []
        for idx, layer in enumerate(layers, 1):
            if not isinstance(layer, dict):
                continue
            execute_layer(contour_canvas, layer, contour_only=True)
            bbox, center, pts = _element_bbox_and_points(layer)
            area_px = max(0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            elements_meta.append({
                "id": str(layer.get("id") or layer.get("label") or f"el_{idx}"),
                "op": str(layer.get("op") or layer.get("type") or "shape"),
                "bbox": bbox,
                "center": center,
                "area_px": area_px,
                "contour_points": pts[:16],
                "group": layer.get("group"),
                "z": layer.get("z"),
                "fill": layer.get("fill"),
                "stroke": layer.get("stroke") or layer.get("color"),
            })

        rgba = contour_canvas.to_rgba_bytes()
        non_white = sum(1 for i in range(0, len(rgba), 4) if rgba[i] < 245 or rgba[i + 1] < 245 or rgba[i + 2] < 245)
        contour_density = round(non_white / max(1, w * h), 4)

        dataset = {
            "kind": "image_contour_dataset",
            "width": w,
            "height": h,
            "initial_canvas": "#ffffff",
            "final_background": str(spec.get("background", "#ffffff")),
            "contour_density": contour_density,
            "element_count": len(elements_meta),
            "elements": elements_meta,
            "spec": spec,
        }
        return contour_canvas, dataset

    def render(self, spec: dict[str, Any], *, output_dir: str | Path, stem: str = "image") -> dict[str, Any]:
        """Execute Stage 1 (white canvas + contours + dataset) and Stage 2 (full pixel rasterization)."""
        t0 = time.perf_counter()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        w = int(spec.get("width", 256))
        h = int(spec.get("height", 256))
        bg = spec.get("background", "#ffffff")
        layers = list(spec.get("layers") or spec.get("elements") or spec.get("objects") or ())

        # Stage 1: White canvas + contour map + dataset
        contour_canvas, dataset = self.extract_contours(spec)
        contour_img_path = out_dir / f"{stem}_contours.png"
        contour_json_path = out_dir / f"{stem}_contours.json"
        contour_img_path.write_bytes(encode_png(contour_canvas.to_rgba_bytes(), w, h))
        contour_json_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

        # Stage 2: Execute pixel primitives onto canvas starting from white -> final background
        final_canvas = TensorCanvas(w, h, bg="#ffffff")
        if parse_color(bg) != (1.0, 1.0, 1.0, 1.0):
            final_canvas.draw_rect(0, 0, w, h, fill=bg)

        ops_executed = 0
        for layer in layers:
            if isinstance(layer, dict) and execute_layer(final_canvas, layer, contour_only=False):
                ops_executed += 1

        # Stage 2.5: 3D volumetric connectivity (smooth-min SDF), surface normals & cast shadows
        diff_cfg = spec.get("diffusion") if isinstance(spec.get("diffusion"), dict) else {}
        has_3d_groups = any(isinstance(l, dict) and ("group" in l or "z" in l) for l in layers)
        use_3d_light = bool(spec.get("lighting_3d", diff_cfg.get("lighting", has_3d_groups)))
        depth_map = None
        normals = None
        depth_path: str | None = None
        if use_3d_light:
            depth_map, normals = apply_3d_lighting_and_groups(
                final_canvas,
                [l for l in layers if isinstance(l, dict)],
                light_dir=diff_cfg.get("light_dir", (-0.45, -0.65, 0.60)),
                ambient=float(diff_cfg.get("ambient", 0.44)),
                ao_strength=float(diff_cfg.get("ao_strength", 0.28)),
            )
            if depth_map is not None and (spec.get("save_depth_map") or diff_cfg.get("save_depth", False) or use_3d_light):
                dp = out_dir / f"{stem}_depth.png"
                dp.write_bytes(encode_depth_png(depth_map, w, h))
                depth_path = str(dp)

        # Stage 3: Canvas-aware, 3D-depth & contour-coupled reverse tensor diffusion
        diffusion_applied = False
        if bool(diff_cfg.get("enabled", False)):
            contour_barrier = None
            if _np is not None:
                c_arr = contour_canvas._arr
                contour_barrier = _np.clip(1.0 - _np.min(c_arr[..., :3], axis=-1), 0.0, 1.0)
            diffuse_tensor(
                final_canvas,
                contour_mask=contour_barrier,
                depth_map=depth_map,
                normals=normals,
                steps=int(diff_cfg.get("steps", 8)),
                strength=float(diff_cfg.get("strength", 0.28)),
                style=str(diff_cfg.get("style", "painterly")),
                seed=int(diff_cfg.get("seed", 11)),
            )
            diffusion_applied = True

        sobel_path: str | None = None
        if spec.get("save_sobel_contours"):
            sp = out_dir / f"{stem}_sobel.png"
            sp.write_bytes(encode_png(final_canvas.sobel_contour_rgba(), w, h))
            sobel_path = str(sp)

        img_path = out_dir / f"{stem}.png"
        img_path.write_bytes(encode_png(final_canvas.to_rgba_bytes(), w, h))

        summary_elems = ", ".join(f"{e['id']}({e['op']}@{e['bbox']})" for e in dataset["elements"][:8])
        context_record = (
            f"[IMAGE CONTOUR DATASET {stem}] size={w}x{h}, bg={bg}, elements={len(dataset['elements'])}, "
            f"3d={use_3d_light}, diffused={diffusion_applied}, contour_density={dataset['contour_density']} "
            f"| {summary_elems} | files={img_path.name}, {contour_img_path.name}"
        )

        return {
            "kind": "image",
            "width": w,
            "height": h,
            "ops_executed": ops_executed,
            "lighting_3d": use_3d_light,
            "diffusion_applied": diffusion_applied,
            "image_path": str(img_path),
            "contour_image_path": str(contour_img_path),
            "depth_map_path": depth_path,
            "contour_dataset_path": str(contour_json_path),
            "sobel_contour_path": sobel_path,
            "contour_dataset": dataset,
            "context_record": context_record,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
