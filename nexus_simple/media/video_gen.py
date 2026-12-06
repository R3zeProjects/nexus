"""Two-stage procedural Video Generator: White Canvas -> Contour Keyframes -> Physics Frame Tensor Executor."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

from .diffusion import apply_3d_lighting_and_groups, diffuse_tensor
from .image_gen import _element_bbox_and_points, execute_layer
from .math_core import (
    TensorCanvas,
    ease_value,
    encode_apng,
    encode_avi_uncompressed,
    encode_png,
    parse_color,
    spring_step,
)

_ANIMATABLE_FIELDS = ("cx", "cy", "r", "rx", "ry", "x", "y", "w", "h", "x1", "y1", "x2", "y2", "outer_r", "inner_r", "scale", "stroke_width")


def _evaluate_object_at_time(obj: dict[str, Any], t: float, duration_s: float, canvas_w: int, canvas_h: int) -> dict[str, Any]:
    """Evaluate exact pixel coordinates and dimensions of an animated object at time `t` seconds."""
    cur = dict(obj)
    # 1. Piecewise keyframe interpolation
    kfs = obj.get("keyframes")
    if isinstance(kfs, list) and kfs:
        ordered = sorted((dict(k) for k in kfs if isinstance(k, dict)), key=lambda k: float(k.get("t", 0.0)))
        if t <= float(ordered[0].get("t", 0.0)):
            for f in _ANIMATABLE_FIELDS:
                if f in ordered[0]:
                    cur[f] = ordered[0][f]
        elif t >= float(ordered[-1].get("t", duration_s)):
            for f in _ANIMATABLE_FIELDS:
                if f in ordered[-1]:
                    cur[f] = ordered[-1][f]
        else:
            for i in range(len(ordered) - 1):
                k0, k1 = ordered[i], ordered[i + 1]
                t0_k, t1_k = float(k0.get("t", 0.0)), float(k1.get("t", duration_s))
                if t0_k <= t <= t1_k:
                    u = (t - t0_k) / max(1e-6, t1_k - t0_k)
                    eased = ease_value(u, str(k1.get("easing") or obj.get("easing") or "linear"))
                    for f in _ANIMATABLE_FIELDS:
                        if f in k0 and f in k1:
                            cur[f] = float(k0[f]) + (float(k1[f]) - float(k0[f])) * eased
                        elif f in k0:
                            cur[f] = k0[f]
                    break

    # 2. Analytical damped harmonic spring target
    spr = obj.get("spring")
    if isinstance(spr, dict):
        omega = float(spr.get("omega", 7.0))
        damping = float(spr.get("damping", 0.45))
        if "target_cx" in spr and "cx" in cur:
            cur["cx"] = spring_step(float(obj.get("cx", cur["cx"])), float(spr["target_cx"]), t, omega=omega, damping=damping)
        if "target_cy" in spr and "cy" in cur:
            cur["cy"] = spring_step(float(obj.get("cy", cur["cy"])), float(spr["target_cy"]), t, omega=omega, damping=damping)
        if "target_x" in spr and "x" in cur:
            cur["x"] = spring_step(float(obj.get("x", cur["x"])), float(spr["target_x"]), t, omega=omega, damping=damping)
        if "target_y" in spr and "y" in cur:
            cur["y"] = spring_step(float(obj.get("y", cur["y"])), float(spr["target_y"]), t, omega=omega, damping=damping)

    # 3. Ballistic velocity / gravity + optional elastic wall bounce
    vel = obj.get("velocity")
    grav = obj.get("gravity") or (0.0, 0.0)
    if isinstance(vel, (list, tuple)) and len(vel) >= 2:
        vx, vy = float(vel[0]), float(vel[1])
        gx, gy = float(grav[0]), float(grav[1])
        dx = vx * t + 0.5 * gx * t * t
        dy = vy * t + 0.5 * gy * t * t
        for xf, yf in (("cx", "cy"), ("x", "y")):
            if xf in cur and yf in cur:
                nx = float(cur[xf]) + dx
                ny = float(cur[yf]) + dy
                if obj.get("bounce_bounds"):
                    rad = float(cur.get("r", 0.0))
                    w_obj = float(cur.get("w", 0.0))
                    h_obj = float(cur.get("h", 0.0))
                    lo_x, hi_x = rad, max(rad + 1.0, canvas_w - rad - w_obj)
                    lo_y, hi_y = rad, max(rad + 1.0, canvas_h - rad - h_obj)
                    if hi_x > lo_x:
                        span_x = hi_x - lo_x
                        m_x = (nx - lo_x) % (2.0 * span_x)
                        nx = lo_x + (m_x if m_x <= span_x else 2.0 * span_x - m_x)
                    if hi_y > lo_y:
                        span_y = hi_y - lo_y
                        m_y = (ny - lo_y) % (2.0 * span_y)
                        ny = lo_y + (m_y if m_y <= span_y else 2.0 * span_y - m_y)
                cur[xf] = nx
                cur[yf] = ny

    # 4. Circular / harmonic orbit
    orb = obj.get("orbit")
    if isinstance(orb, dict):
        ocx = float(orb.get("center_x", canvas_w * 0.5))
        ocy = float(orb.get("center_y", canvas_h * 0.5))
        rad = float(orb.get("radius", 30.0))
        omega = float(orb.get("omega", 2.0 * math.pi))
        phase = float(orb.get("phase", 0.0))
        cur["cx"] = ocx + rad * math.cos(omega * t + phase)
        cur["cy"] = ocy + rad * math.sin(omega * t + phase)

    # 5. Sinusoidal radius pulse
    pulse = obj.get("pulse")
    if isinstance(pulse, dict) and "r" in cur:
        amp = float(pulse.get("amp_r", 4.0))
        freq = float(pulse.get("freq_hz", 1.5))
        cur["r"] = max(1.0, float(cur["r"]) + amp * math.sin(2.0 * math.pi * freq * t))

    return cur


class VideoGenerator:
    """Two-stage procedural Video Executor: White Canvas -> Contour Keyframes -> APNG/AVI Tensor Renderer."""

    def extract_contour_keyframes(self, spec: dict[str, Any]) -> tuple[TensorCanvas, dict[str, Any]]:
        """Stage 1: render contour motion trails on white canvas and archive spatiotemporal keyframes."""
        w = int(spec.get("width", 192))
        h = int(spec.get("height", 128))
        fps = max(1, int(spec.get("fps", 10)))
        duration_s = max(0.1, float(spec.get("duration_s", 1.0)))
        n_frames = max(2, int(round(fps * duration_s)))
        objects = list(spec.get("objects") or spec.get("layers") or ())

        contour_canvas = TensorCanvas(w, h, bg="#ffffff")
        sample_indices = sorted(set([0, n_frames // 4, n_frames // 2, (3 * n_frames) // 4, n_frames - 1]))
        keyframes_data: list[dict[str, Any]] = []

        for fidx in sample_indices:
            t = fidx / fps
            frame_objs: list[dict[str, Any]] = []
            for oidx, obj in enumerate(objects, 1):
                if not isinstance(obj, dict):
                    continue
                ev = _evaluate_object_at_time(obj, t, duration_s, w, h)
                # Draw subtle contour trace for initial/mid/final keyframes on white sheet
                if fidx in (sample_indices[0], sample_indices[len(sample_indices) // 2], sample_indices[-1]):
                    ev_contour = dict(ev)
                    ev_contour["contour_color"] = "#111827" if fidx == sample_indices[0] else ("#64748b" if fidx == sample_indices[-1] else "#94a3b8")
                    execute_layer(contour_canvas, ev_contour, contour_only=True)
                bbox, center, _ = _element_bbox_and_points(ev)
                frame_objs.append({
                    "id": str(obj.get("id") or f"obj_{oidx}"),
                    "op": str(ev.get("op") or ev.get("type") or "shape"),
                    "bbox": bbox,
                    "center": center,
                })
            keyframes_data.append({"frame": fidx, "t": round(t, 4), "objects": frame_objs})

        dataset = {
            "kind": "video_contour_dataset",
            "width": w,
            "height": h,
            "fps": fps,
            "duration_s": duration_s,
            "frame_count": n_frames,
            "initial_canvas": "#ffffff",
            "final_background": str(spec.get("background", "#ffffff")),
            "keyframes": keyframes_data,
            "spec": spec,
        }
        return contour_canvas, dataset

    def render(
        self,
        spec: dict[str, Any],
        *,
        output_dir: str | Path,
        stem: str = "video",
        video_format: str = "apng",  # 'apng' | 'avi' | 'both'
    ) -> dict[str, Any]:
        """Execute Stage 1 (contour keyframes + dataset) and Stage 2 (all frames rasterized to APNG/AVI)."""
        t0 = time.perf_counter()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        w = int(spec.get("width", 192))
        h = int(spec.get("height", 128))
        fps = max(1, int(spec.get("fps", 10)))
        duration_s = max(0.1, float(spec.get("duration_s", 1.0)))
        n_frames = max(2, int(round(fps * duration_s)))
        bg = spec.get("background", "#ffffff")
        objects = list(spec.get("objects") or spec.get("layers") or ())

        contour_canvas, dataset = self.extract_contour_keyframes(spec)
        contour_img_path = out_dir / f"{stem}_contours.png"
        contour_json_path = out_dir / f"{stem}_contours.json"
        contour_img_path.write_bytes(encode_png(contour_canvas.to_rgba_bytes(), w, h))
        contour_json_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

        frames_rgba: list[bytes] = []
        base_canvas = TensorCanvas(w, h, bg="#ffffff")
        if parse_color(bg) != (1.0, 1.0, 1.0, 1.0):
            base_canvas.draw_rect(0, 0, w, h, fill=bg)

        diff_cfg = spec.get("diffusion") if isinstance(spec.get("diffusion"), dict) else {}
        has_3d = any(isinstance(o, dict) and ("group" in o or "z" in o) for o in objects)
        use_3d = bool(spec.get("lighting_3d", diff_cfg.get("lighting", has_3d)))
        use_diff = bool(diff_cfg.get("enabled", False))

        for fidx in range(n_frames):
            t = fidx / fps
            frame_canvas = base_canvas.copy()
            eval_objs: list[dict[str, Any]] = []
            for obj in objects:
                if not isinstance(obj, dict):
                    continue
                ev = _evaluate_object_at_time(obj, t, duration_s, w, h)
                eval_objs.append(ev)
                execute_layer(frame_canvas, ev, contour_only=False)
            depth_map = normals = None
            if use_3d and eval_objs:
                depth_map, normals = apply_3d_lighting_and_groups(
                    frame_canvas,
                    eval_objs,
                    light_dir=diff_cfg.get("light_dir", (-0.45, -0.65, 0.60)),
                    ambient=float(diff_cfg.get("ambient", 0.44)),
                    ao_strength=float(diff_cfg.get("ao_strength", 0.25)),
                )
            if use_diff:
                # Use fixed seed across frames so diffusion texture stays temporally coherent without flicker.
                diffuse_tensor(
                    frame_canvas,
                    depth_map=depth_map,
                    normals=normals,
                    steps=int(diff_cfg.get("steps", 5)),
                    strength=float(diff_cfg.get("strength", 0.22)),
                    style=str(diff_cfg.get("style", "painterly")),
                    seed=int(diff_cfg.get("seed", 11)),
                )
            frames_rgba.append(frame_canvas.to_rgba_bytes())

        fmt = (video_format or "apng").strip().lower()
        video_path = ""
        avi_path = ""
        if fmt in ("apng", "both"):
            apng_file = out_dir / f"{stem}.png"
            apng_file.write_bytes(encode_apng(frames_rgba, w, h, fps=fps))
            video_path = str(apng_file)
        if fmt in ("avi", "both"):
            avi_file = out_dir / f"{stem}.avi"
            avi_file.write_bytes(encode_avi_uncompressed(frames_rgba, w, h, fps=fps))
            avi_path = str(avi_file)
            if not video_path:
                video_path = avi_path

        first_objs = keyframes_data = dataset["keyframes"][0]["objects"] if dataset["keyframes"] else []
        last_objs = dataset["keyframes"][-1]["objects"] if dataset["keyframes"] else []
        trail = ", ".join(
            f"{a['id']}:{a['center']}->{b['center']}"
            for a, b in zip(first_objs[:6], last_objs[:6])
        )
        context_record = (
            f"[VIDEO CONTOUR DATASET {stem}] {w}x{h} @ {fps}fps, duration={duration_s}s ({n_frames} frames), "
            f"bg={bg} | motion={trail} | file={Path(video_path).name}"
        )

        return {
            "kind": "video",
            "width": w,
            "height": h,
            "fps": fps,
            "duration_s": duration_s,
            "frame_count": n_frames,
            "lighting_3d": use_3d,
            "diffusion_applied": use_diff,
            "video_path": video_path,
            "avi_path": avi_path or None,
            "contour_image_path": str(contour_img_path),
            "contour_dataset_path": str(contour_json_path),
            "contour_dataset": dataset,
            "context_record": context_record,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
