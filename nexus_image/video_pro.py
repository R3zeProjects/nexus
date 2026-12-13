"""Hierarchical skeletal 3D video generator with bone keyframes and cross-modal audio envelope sync."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

from nexus_simple.media.math_core import ease_value, encode_apng, encode_avi_uncompressed, encode_png
from nexus_simple.media.video_gen import VideoGenerator

from .render_pro import render_frame_pro


def _interpolate_keyframes(kfs: Sequence[dict[str, Any]], t: float, field: str, default: float) -> float:
    pts = [k for k in kfs if isinstance(k, dict) and field in k]
    if not pts:
        return default
    pts.sort(key=lambda k: float(k.get("t", 0.0)))
    if t <= float(pts[0].get("t", 0.0)):
        return float(pts[0][field])
    if t >= float(pts[-1].get("t", 0.0)):
        return float(pts[-1][field])
    for i in range(len(pts) - 1):
        t0 = float(pts[i].get("t", 0.0))
        t1 = float(pts[i + 1].get("t", 0.0))
        if t0 <= t <= t1:
            u = (t - t0) / max(1e-6, t1 - t0)
            w = ease_value(u, str(pts[i + 1].get("easing", "smoothstep")))
            v0, v1 = float(pts[i][field]), float(pts[i + 1][field])
            return v0 + (v1 - v0) * w
    return default


def _audio_amp_at_progress(bins: Sequence[float], prog: float) -> float:
    if not bins:
        return 0.0
    pos = max(0.0, min(len(bins) - 1.0001, prog * len(bins)))
    i0 = int(math.floor(pos))
    i1 = min(len(bins) - 1, i0 + 1)
    frac = pos - i0
    return float(bins[i0]) * (1.0 - frac) + float(bins[i1]) * frac


def _apply_bone_motion(
    layers: list[dict[str, Any]],
    bone_motions: dict[str, Any],
    t: float,
    duration_s: float,
    audio_amp: float,
) -> list[dict[str, Any]]:
    out = deepcopy(layers)
    by_id = {str(l.get("id") or ""): l for l in out if isinstance(l, dict)}
    prog = t / max(1e-6, duration_s)

    for bone_id, cfg in bone_motions.items():
        if bone_id not in by_id or not isinstance(cfg, dict):
            continue
        lyr = by_id[bone_id]
        tr = dict(lyr.get("transform") or {})

        # Keyframes for rotate_deg, tx, ty, scale
        if isinstance(cfg.get("keyframes"), list):
            kfs = cfg["keyframes"]
            for fld, tr_key in (("rotate_deg", "rotate_deg"), ("tx", "tx"), ("ty", "ty"), ("scale", "scale")):
                if any(fld in k for k in kfs):
                    tr[tr_key] = float(tr.get(tr_key, 1.0 if fld == "scale" else 0.0)) + _interpolate_keyframes(kfs, t, fld, 0.0)

        # Harmonic oscillation (`oscillate`: {"rotate_deg": 18, "hz": 1.5, "phase": 0})
        if isinstance(cfg.get("oscillate"), dict):
            osc = cfg["oscillate"]
            hz = float(osc.get("hz", 1.25))
            phase = float(osc.get("phase", 0.0))
            wave = math.sin(2.0 * math.pi * hz * t + phase)
            if "rotate_deg" in osc:
                tr["rotate_deg"] = float(tr.get("rotate_deg", 0.0)) + float(osc["rotate_deg"]) * wave
            if "ty" in osc:
                tr["ty"] = float(tr.get("ty", 0.0)) + float(osc["ty"]) * wave
            if "tx" in osc:
                tr["tx"] = float(tr.get("tx", 0.0)) + float(osc["tx"]) * wave

        # Cross-modal Audio reactive pulse (`audio_scale` / `audio_rotate_deg` / `audio_ty`)
        if audio_amp > 0.0:
            if "audio_scale" in cfg:
                s_base = float(tr.get("scale", 1.0))
                tr["scale"] = s_base + float(cfg["audio_scale"]) * audio_amp
            if "audio_rotate_deg" in cfg:
                tr["rotate_deg"] = float(tr.get("rotate_deg", 0.0)) + float(cfg["audio_rotate_deg"]) * audio_amp
            if "audio_ty" in cfg:
                tr["ty"] = float(tr.get("ty", 0.0)) + float(cfg["audio_ty"]) * audio_amp

        lyr["transform"] = tr
    return out


def _infer_default_motions(layers: Sequence[dict[str, Any]], coord_mode: str = "pixel", h: int = 320) -> dict[str, Any]:
    """Automatically infer skeletal + ambient open-scene motion tracks for arbitrary scenes (owl/cat/crystal/aurora/clouds)."""
    amp_y = 0.018 if str(coord_mode).lower() == "normalized" else max(4.0, h * 0.018)
    amp_x = 0.025 if str(coord_mode).lower() == "normalized" else max(5.0, h * 0.025)
    motions: dict[str, Any] = {
        "head": {"oscillate": {"rotate_deg": 5.5, "hz": 0.9}},
        "tail": {"oscillate": {"rotate_deg": 9.0, "hz": 1.6}},
        "tail_base": {"oscillate": {"rotate_deg": 12.0, "hz": 1.6}},
        "tail_mid": {"oscillate": {"rotate_deg": 10.0, "hz": 1.6, "phase": 0.4}},
        "wing_l": {"oscillate": {"rotate_deg": 6.0, "hz": 1.1}},
        "wing_r": {"oscillate": {"rotate_deg": -6.0, "hz": 1.1}},
    }
    for idx, lyr in enumerate(layers):
        if not isinstance(lyr, dict):
            continue
        lid = str(lyr.get("id") or "")
        low = lid.lower()
        if not lid or lid in motions:
            continue
        if any(k in low for k in ("crystal", "gem", "prism", "planet")):
            motions[lid] = {"oscillate": {"ty": amp_y * 1.25, "hz": 1.0, "phase": idx * 0.35}, "audio_scale": 0.06}
        elif any(k in low for k in ("steam", "cloud", "aurora", "nebula")):
            motions[lid] = {"oscillate": {"tx": amp_x, "ty": amp_y * 0.65, "hz": 0.75, "phase": idx * 0.6}}
        elif "lantern" in low:
            motions[lid] = {"oscillate": {"rotate_deg": 4.2, "ty": amp_y * 0.35, "hz": 1.1, "phase": idx * 0.4}}
        elif any(k in low for k in ("_b1", "_b2", "_b3", "pet", "canopy")):
            motions[lid] = {"oscillate": {"rotate_deg": 2.4, "hz": 0.85, "phase": idx * 0.3}}
    return motions


def render_video_pro(
    spec: dict[str, Any],
    *,
    output_dir: str | Path,
    stem: str = "video_pro",
    video_format: str = "apng",
    audio_contour: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render 3D rigged, metaball-blended, PBR-shaded & temporally diffused video frames."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    w = int(spec.get("width", 320))
    h = int(spec.get("height", 320))
    fps = max(1, min(30, int(spec.get("fps", 10))))
    duration_s = max(0.2, float(spec.get("duration_s", 1.2)))
    n_frames = max(2, int(round(fps * duration_s)))
    base_layers = list(spec.get("layers") or spec.get("objects") or ())
    if isinstance(spec.get("bone_motions"), dict) and spec.get("bone_motions"):
        bone_motions = spec["bone_motions"]
    else:
        bone_motions = _infer_default_motions(base_layers, coord_mode=str(spec.get("coord_mode", "pixel")), h=h)
    audio_bins = list((audio_contour or {}).get("envelope_bins_24") or ())

    frames_rgba: list[bytes] = []
    contour_first = None
    dataset_first = None

    for fidx in range(n_frames):
        t = fidx / fps
        prog = t / max(1e-6, duration_s)
        amp = _audio_amp_at_progress(audio_bins, prog)
        frame_layers = _apply_bone_motion(base_layers, bone_motions, t, duration_s, amp)
        frame_spec = dict(spec)
        frame_spec["layers"] = frame_layers
        # Keep deterministic diffusion seed constant across all frames -> temporal coherence
        diff_cfg = dict(frame_spec.get("diffusion") or {"enabled": True, "style": "fur", "steps": 6, "strength": 0.25, "seed": 42})
        diff_cfg.setdefault("seed", 42)
        frame_spec["diffusion"] = diff_cfg

        final_canvas, c_canvas, ds, _, _, _ = render_frame_pro(frame_spec)
        if fidx == 0:
            contour_first = c_canvas
            dataset_first = ds
        frames_rgba.append(final_canvas.to_rgba_bytes())

    contour_img_path = out_dir / f"{stem}_contours.png"
    contour_json_path = out_dir / f"{stem}_contours.json"
    if contour_first is not None:
        contour_img_path.write_bytes(encode_png(contour_first.to_rgba_bytes(), w, h))
        contour_json_path.write_text(json.dumps(dataset_first or {}, ensure_ascii=False, indent=2), encoding="utf-8")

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

    return {
        "kind": "video_pro",
        "width": w,
        "height": h,
        "fps": fps,
        "duration_s": duration_s,
        "frame_count": n_frames,
        "rig": spec.get("rig"),
        "audio_synced": bool(audio_bins),
        "video_path": video_path,
        "avi_path": avi_path or None,
        "contour_image_path": str(contour_img_path),
        "contour_dataset_path": str(contour_json_path),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
