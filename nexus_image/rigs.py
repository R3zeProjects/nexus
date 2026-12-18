"""Parametric hierarchical 3D rig library and NexusMemory Hot/Cold/FactStore rig bridge."""
from __future__ import annotations

from copy import deepcopy
import json
import re
from typing import Any, ClassVar

from nexus_image.contracts import ExtensionContext

_HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{6}\b")


def _normalized_rig_to_spec(
    *,
    width: int,
    height: int,
    bg_top: str,
    bg_bottom: str,
    floor_color: str,
    layers: list[dict[str, Any]],
    rig_id: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    return {
        "width": int(width),
        "height": int(height),
        "coord_mode": "normalized",
        "background": bg_top,
        "rig": rig_id,
        "rig_params": params,
        "lighting_3d": True,
        "diffusion": {"enabled": True, "style": params.get("diffusion_style", "fur"), "steps": 12, "strength": 0.34, "seed": int(params.get("seed", 42))},
        "layers": [
            {"id": "backdrop", "op": "gradient", "x": 0.0, "y": 0.0, "w": 1.0, "h": 0.72, "start_color": bg_top, "end_color": bg_bottom, "z": -1000},
            {"id": "floor", "op": "rect", "x": 0.0, "y": 0.72, "w": 1.0, "h": 0.28, "fill": floor_color, "z": -999},
            *layers,
        ],
    }


def _build_cat_rig(width: int, height: int, params: dict[str, Any], *, is_fox: bool = False) -> dict[str, Any]:
    coat = str(params.get("coat_color") or ("#d95f1e" if is_fox else "#d97326"))
    coat_light = str(params.get("coat_light") or ("#ea7b35" if is_fox else "#e88a3e"))
    belly = str(params.get("belly_color") or "#f8ecd9")
    stripe = str(params.get("stripe_color") or "#9b4212")
    eye_col = str(params.get("eye_color") or ("#d97706" if is_fox else "#2fa36b"))
    nose_col = str(params.get("nose_color") or ("#1f2937" if is_fox else "#e36f83"))
    ear_in = str(params.get("ear_inner_color") or ("#f4d4be" if is_fox else "#f2a1a8"))
    collar_on = bool(params.get("collar", False))
    collar_col = str(params.get("collar_color") or "#dc2626")
    stripes_on = bool(params.get("stripes", not is_fox))
    expr = str(params.get("expression") or "happy").strip().lower()

    body_tilt = float(params.get("body_tilt_deg", 0.0))
    head_tilt = float(params.get("head_tilt_deg", 0.0))
    head_yaw = float(params.get("head_yaw_offset", 0.0))
    tail_angle = float(params.get("tail_angle_deg", 0.0))
    paw_col = "#2b211b" if is_fox else belly

    head_cx = 0.50 + max(-0.04, min(0.04, head_yaw * 0.02))
    eye_scale_y = 0.032 if expr == "happy" else (0.038 if expr == "surprised" else 0.024)

    tail_dy = max(-0.08, min(0.08, -tail_angle * 0.003))
    layers: list[dict[str, Any]] = [
        # Root torso with body tilt inherited by children via Mat4 hierarchy
        {"id": "torso", "op": "ellipse", "cx": 0.50, "cy": 0.65, "rx": 0.175, "ry": 0.20, "transform": {"rotate_deg": body_tilt}, "z": 16, "group": "cat", "smooth_k": 0.048, "material": "fur", "fill": coat},
        # Haunches connected smoothly to torso
        {"id": "haunch_l", "parent": "torso", "op": "ellipse", "cx": 0.375, "cy": 0.72, "rx": 0.095, "ry": 0.112, "transform": {"rotate_deg": 12}, "z": 18, "group": "cat", "smooth_k": 0.040, "material": "fur", "fill": coat},
        {"id": "haunch_r", "parent": "torso", "op": "ellipse", "cx": 0.625, "cy": 0.72, "rx": 0.095, "ry": 0.112, "transform": {"rotate_deg": -12}, "z": 18, "group": "cat", "smooth_k": 0.040, "material": "fur", "fill": coat},
        # Continuous swept tapered spline fur tail (eliminates segmented oval bumps!)
        {
            "id": "tail",
            "parent": "torso",
            "op": "bezier",
            "p0": [0.60, 0.77],
            "p1": [0.76, 0.78 + tail_dy * 0.4],
            "p2": [0.86, 0.66 + tail_dy],
            "p3": [0.79, 0.53 + tail_dy * 1.4],
            "width_rel": 0.135,
            "width_end_rel": 0.078,
            "color": coat,
            "fill": coat,
            "z": 12,
            "group": "cat",
            "smooth_k": 0.040,
            "material": "fur",
        },
        {"id": "tail_tip_glow", "parent": "tail", "op": "circle", "cx": 0.79, "cy": 0.53 + tail_dy * 1.4, "r": 0.042, "z": 13, "group": "cat", "smooth_k": 0.036, "material": "fur", "fill": belly if is_fox else coat_light},
        # Chest ruff & front paws
        {"id": "chest_ruff", "parent": "torso", "op": "ellipse", "cx": 0.50, "cy": 0.61, "rx": 0.10, "ry": 0.125, "z": 20, "group": "cat", "smooth_k": 0.038, "material": "fur", "fill": belly},
        {"id": "paw_l", "parent": "torso", "op": "ellipse", "cx": 0.43, "cy": 0.825, "rx": 0.052, "ry": 0.035, "z": 22, "group": "cat", "smooth_k": 0.026, "material": "fur", "fill": paw_col},
        {"id": "paw_r", "parent": "torso", "op": "ellipse", "cx": 0.57, "cy": 0.825, "rx": 0.052, "ry": 0.035, "z": 22, "group": "cat", "smooth_k": 0.026, "material": "fur", "fill": paw_col},
        # Hierarchical Head bone — rotating head tilts ears, eyes, whiskers, stripes & nose automatically!
        {"id": "head", "parent": "torso", "op": "ellipse", "cx": head_cx, "cy": 0.37, "rx": 0.165, "ry": 0.142, "transform": {"rotate_deg": head_tilt}, "z": 24, "group": "cat", "smooth_k": 0.042, "material": "fur", "fill": coat_light},
        {"id": "cheek_l", "parent": "head", "op": "ellipse", "cx": head_cx - 0.075, "cy": 0.415, "rx": 0.074, "ry": 0.056, "transform": {"rotate_deg": -8}, "z": 25, "group": "cat", "smooth_k": 0.032, "material": "fur", "fill": coat_light},
        {"id": "cheek_r", "parent": "head", "op": "ellipse", "cx": head_cx + 0.075, "cy": 0.415, "rx": 0.074, "ry": 0.056, "transform": {"rotate_deg": 8}, "z": 25, "group": "cat", "smooth_k": 0.032, "material": "fur", "fill": coat_light},
        # Ears parented to head
        {"id": "ear_l", "parent": "head", "op": "polygon", "points": [[head_cx - 0.16, 0.34], [head_cx - 0.195, 0.175], [head_cx - 0.05, 0.275]], "z": 20, "group": "cat", "smooth_k": 0.026, "material": "fur", "fill": "#2c221d" if is_fox else coat},
        {"id": "ear_r", "parent": "head", "op": "polygon", "points": [[head_cx + 0.16, 0.34], [head_cx + 0.195, 0.175], [head_cx + 0.05, 0.275]], "z": 20, "group": "cat", "smooth_k": 0.026, "material": "fur", "fill": "#2c221d" if is_fox else coat},
        {"id": "inner_ear_l", "parent": "head", "op": "polygon", "points": [[head_cx - 0.145, 0.32], [head_cx - 0.170, 0.21], [head_cx - 0.078, 0.275]], "z": 21, "material": "fur", "fill": ear_in},
        {"id": "inner_ear_r", "parent": "head", "op": "polygon", "points": [[head_cx + 0.145, 0.32], [head_cx + 0.170, 0.21], [head_cx + 0.078, 0.275]], "z": 21, "material": "fur", "fill": ear_in},
        # Nose bridge & soft puffy muzzle pads
        {"id": "nose_bridge", "parent": "head", "op": "ellipse", "cx": head_cx, "cy": 0.372, "rx": 0.024, "ry": 0.044, "z": 26, "group": "cat", "smooth_k": 0.024, "material": "fur", "fill": coat_light},
        {"id": "muzzle_l", "parent": "head", "op": "circle", "cx": head_cx - 0.032, "cy": 0.422, "r": 0.035, "z": 28, "group": "cat", "smooth_k": 0.022, "material": "fur", "fill": belly},
        {"id": "muzzle_r", "parent": "head", "op": "circle", "cx": head_cx + 0.032, "cy": 0.422, "r": 0.035, "z": 28, "group": "cat", "smooth_k": 0.022, "material": "fur", "fill": belly},
        # Optical emerald/amber/sapphire eyes (photoreal iris + catchlights in photo mode; clean crisp fallback in pro mode)
        {"id": "eye_l", "parent": "head", "op": "ellipse", "cx": head_cx - 0.068, "cy": 0.358, "rx": 0.034, "ry": eye_scale_y, "transform": {"rotate_deg": 7}, "z": 31, "material": "gloss", "fill": eye_col},
        {"id": "eye_r", "parent": "head", "op": "ellipse", "cx": head_cx + 0.068, "cy": 0.358, "rx": 0.034, "ry": eye_scale_y, "transform": {"rotate_deg": -7}, "z": 31, "material": "gloss", "fill": eye_col},
        {"id": "pupil_l", "parent": "head", "op": "ellipse", "cx": head_cx - 0.068, "cy": 0.358, "rx": 0.013, "ry": eye_scale_y * 0.78, "z": 32, "material": "gloss", "fill": "#0d1317"},
        {"id": "pupil_r", "parent": "head", "op": "ellipse", "cx": head_cx + 0.068, "cy": 0.358, "rx": 0.013, "ry": eye_scale_y * 0.78, "z": 32, "material": "gloss", "fill": "#0d1317"},
        {"id": "glint_l", "parent": "head", "op": "circle", "cx": head_cx - 0.077, "cy": 0.346, "r": 0.008, "z": 33, "material": "gloss", "fill": "#ffffff"},
        {"id": "glint_r", "parent": "head", "op": "circle", "cx": head_cx + 0.059, "cy": 0.346, "r": 0.008, "z": 33, "material": "gloss", "fill": "#ffffff"},
        # Wet leather nose + bezier mouth + naturally tapered fine whiskers
        {"id": "nose", "parent": "head", "op": "polygon", "points": [[head_cx - 0.018, 0.396], [head_cx + 0.018, 0.396], [head_cx, 0.418]], "z": 32, "material": "wet", "fill": nose_col},
        {"id": "mouth_l", "parent": "head", "op": "bezier", "p0": [head_cx, 0.418], "p1": [head_cx - 0.012, 0.440], "p2": [head_cx - 0.032, 0.440], "p3": [head_cx - 0.044, 0.427], "color": "#5f2a10", "width_rel": 0.0048, "width_end_rel": 0.0025, "z": 33},
        {"id": "mouth_r", "parent": "head", "op": "bezier", "p0": [head_cx, 0.418], "p1": [head_cx + 0.012, 0.440], "p2": [head_cx + 0.032, 0.440], "p3": [head_cx + 0.044, 0.427], "color": "#5f2a10", "width_rel": 0.0048, "width_end_rel": 0.0025, "z": 33},
        {"id": "whisker_l1", "parent": "head", "op": "bezier", "p0": [head_cx - 0.052, 0.412], "p1": [head_cx - 0.11, 0.402], "p2": [head_cx - 0.17, 0.398], "p3": [head_cx - 0.225, 0.404], "color": "#f6eee2", "width_rel": 0.0048, "width_end_rel": 0.0010, "z": 34},
        {"id": "whisker_l2", "parent": "head", "op": "bezier", "p0": [head_cx - 0.056, 0.425], "p1": [head_cx - 0.12, 0.424], "p2": [head_cx - 0.18, 0.429], "p3": [head_cx - 0.24, 0.440], "color": "#f6eee2", "width_rel": 0.0048, "width_end_rel": 0.0010, "z": 34},
        {"id": "whisker_l3", "parent": "head", "op": "bezier", "p0": [head_cx - 0.052, 0.438], "p1": [head_cx - 0.11, 0.446], "p2": [head_cx - 0.16, 0.460], "p3": [head_cx - 0.21, 0.478], "color": "#f6eee2", "width_rel": 0.0045, "width_end_rel": 0.0010, "z": 34},
        {"id": "whisker_r1", "parent": "head", "op": "bezier", "p0": [head_cx + 0.052, 0.412], "p1": [head_cx + 0.11, 0.402], "p2": [head_cx + 0.17, 0.398], "p3": [head_cx + 0.225, 0.404], "color": "#f6eee2", "width_rel": 0.0048, "width_end_rel": 0.0010, "z": 34},
        {"id": "whisker_r2", "parent": "head", "op": "bezier", "p0": [head_cx + 0.056, 0.425], "p1": [head_cx + 0.12, 0.424], "p2": [head_cx + 0.18, 0.429], "p3": [head_cx + 0.24, 0.440], "color": "#f6eee2", "width_rel": 0.0048, "width_end_rel": 0.0010, "z": 34},
        {"id": "whisker_r3", "parent": "head", "op": "bezier", "p0": [head_cx + 0.052, 0.438], "p1": [head_cx + 0.11, 0.446], "p2": [head_cx + 0.16, 0.460], "p3": [head_cx + 0.21, 0.478], "color": "#f6eee2", "width_rel": 0.0045, "width_end_rel": 0.0010, "z": 34},
        {"id": "toe_l1", "parent": "paw_l", "op": "line", "x1": 0.415, "y1": 0.818, "x2": 0.415, "y2": 0.848, "color": "#9b8267", "width": 1.6, "z": 29},
        {"id": "toe_l2", "parent": "paw_l", "op": "line", "x1": 0.445, "y1": 0.818, "x2": 0.445, "y2": 0.848, "color": "#9b8267", "width": 1.6, "z": 29},
        {"id": "toe_r1", "parent": "paw_r", "op": "line", "x1": 0.555, "y1": 0.818, "x2": 0.555, "y2": 0.848, "color": "#9b8267", "width": 1.6, "z": 29},
        {"id": "toe_r2", "parent": "paw_r", "op": "line", "x1": 0.585, "y1": 0.818, "x2": 0.585, "y2": 0.848, "color": "#9b8267", "width": 1.6, "z": 29},
    ]

    if stripes_on:
        layers.extend([
            {"id": "stripe_f1", "role": "marking", "parent": "head", "op": "ellipse", "cx": head_cx, "cy": 0.268, "rx": 0.012, "ry": 0.032, "z": 27, "group": "cat", "smooth_k": 0.015, "material": "fur", "fill": stripe},
            {"id": "stripe_f2", "role": "marking", "parent": "head", "op": "ellipse", "cx": head_cx - 0.038, "cy": 0.276, "rx": 0.010, "ry": 0.026, "transform": {"rotate_deg": -16}, "z": 27, "group": "cat", "smooth_k": 0.015, "material": "fur", "fill": stripe},
            {"id": "stripe_f3", "role": "marking", "parent": "head", "op": "ellipse", "cx": head_cx + 0.038, "cy": 0.276, "rx": 0.010, "ry": 0.026, "transform": {"rotate_deg": 16}, "z": 27, "group": "cat", "smooth_k": 0.015, "material": "fur", "fill": stripe},
            {"id": "stripe_flank_l", "role": "marking", "parent": "torso", "op": "ellipse", "cx": 0.365, "cy": 0.62, "rx": 0.040, "ry": 0.014, "transform": {"rotate_deg": -18}, "z": 21, "group": "cat", "smooth_k": 0.016, "material": "fur", "fill": stripe},
            {"id": "stripe_flank_r", "role": "marking", "parent": "torso", "op": "ellipse", "cx": 0.635, "cy": 0.62, "rx": 0.040, "ry": 0.014, "transform": {"rotate_deg": 18}, "z": 21, "group": "cat", "smooth_k": 0.016, "material": "fur", "fill": stripe},
        ])

    if collar_on:
        layers.extend([
            {"id": "collar_band", "parent": "torso", "op": "rounded_rect", "x": 0.39, "y": 0.485, "w": 0.22, "h": 0.035, "radius": 0.015, "z": 29, "material": "matte", "fill": collar_col},
            {"id": "collar_bell", "parent": "collar_band", "op": "circle", "cx": 0.50, "cy": 0.525, "r": 0.018, "z": 30, "material": "metal", "fill": "#facc15"},
        ])

    return _normalized_rig_to_spec(
        width=width,
        height=height,
        bg_top=str(params.get("bg_top") or "#f8f4ed"),
        bg_bottom=str(params.get("bg_bottom") or "#efe4d2"),
        floor_color=str(params.get("floor_color") or "#e4d5be"),
        layers=layers,
        rig_id="fox_sitting" if is_fox else "cat_sitting",
        params=params,
    )


def _build_robot_rig(width: int, height: int, params: dict[str, Any]) -> dict[str, Any]:
    shell = str(params.get("coat_color") or "#64748b")
    accent = str(params.get("eye_color") or "#38bdf8")
    tilt = float(params.get("head_tilt_deg", 0.0))
    layers = [
        {"id": "torso", "op": "rounded_rect", "x": 0.36, "y": 0.50, "w": 0.28, "h": 0.26, "radius": 0.06, "z": 16, "group": "bot", "smooth_k": 0.03, "material": "metal", "fill": shell},
        {"id": "chest_core", "parent": "torso", "op": "circle", "cx": 0.50, "cy": 0.62, "r": 0.045, "z": 22, "material": "gloss", "fill": accent},
        {"id": "arm_l", "parent": "torso", "op": "rounded_rect", "x": 0.27, "y": 0.52, "w": 0.075, "h": 0.18, "radius": 0.03, "transform": {"rotate_deg": 10}, "z": 15, "group": "bot", "smooth_k": 0.025, "material": "metal", "fill": shell},
        {"id": "arm_r", "parent": "torso", "op": "rounded_rect", "x": 0.655, "y": 0.52, "w": 0.075, "h": 0.18, "radius": 0.03, "transform": {"rotate_deg": -10}, "z": 15, "group": "bot", "smooth_k": 0.025, "material": "metal", "fill": shell},
        {"id": "head", "parent": "torso", "op": "rounded_rect", "x": 0.33, "y": 0.24, "w": 0.34, "h": 0.23, "radius": 0.07, "transform": {"rotate_deg": tilt}, "z": 20, "group": "bot", "smooth_k": 0.025, "material": "metal", "fill": "#94a3b8"},
        {"id": "visor", "parent": "head", "op": "rounded_rect", "x": 0.37, "y": 0.29, "w": 0.26, "h": 0.12, "radius": 0.04, "z": 25, "material": "gloss", "fill": "#0f172a"},
        {"id": "eye_l", "parent": "visor", "op": "circle", "cx": 0.435, "cy": 0.35, "r": 0.026, "z": 28, "material": "gloss", "fill": accent},
        {"id": "eye_r", "parent": "visor", "op": "circle", "cx": 0.565, "cy": 0.35, "r": 0.026, "z": 28, "material": "gloss", "fill": accent},
        {"id": "antenna", "parent": "head", "op": "line", "x1": 0.50, "y1": 0.24, "x2": 0.50, "y2": 0.16, "color": "#cbd5e1", "width": 4.0, "z": 19},
        {"id": "antenna_tip", "parent": "head", "op": "circle", "cx": 0.50, "cy": 0.15, "r": 0.020, "z": 26, "material": "gloss", "fill": accent},
    ]
    return _normalized_rig_to_spec(
        width=width,
        height=height,
        bg_top=str(params.get("bg_top") or "#e2e8f0"),
        bg_bottom=str(params.get("bg_bottom") or "#cbd5e1"),
        floor_color=str(params.get("floor_color") or "#94a3b8"),
        layers=layers,
        rig_id="robot_mascot",
        params={**params, "diffusion_style": params.get("diffusion_style", "smooth")},
    )


def _build_oak_rig(width: int, height: int, params: dict[str, Any]) -> dict[str, Any]:
    trunk_col = str(params.get("trunk_color") or "#784421")
    leaf_col = str(params.get("coat_color") or "#2e8b57")
    leaf_hi = str(params.get("coat_light") or "#3cb371")
    layers = [
        {"id": "sun", "op": "circle", "cx": 0.80, "cy": 0.18, "r": 0.075, "z": -50, "material": "gloss", "fill": "#fde047"},
        {"id": "trunk", "op": "rounded_rect", "x": 0.45, "y": 0.46, "w": 0.10, "h": 0.34, "radius": 0.02, "z": 14, "group": "tree_wood", "smooth_k": 0.02, "material": "fur", "fill": trunk_col},
        {"id": "root_l", "parent": "trunk", "op": "ellipse", "cx": 0.44, "cy": 0.79, "rx": 0.055, "ry": 0.025, "z": 14, "group": "tree_wood", "smooth_k": 0.02, "material": "fur", "fill": trunk_col},
        {"id": "root_r", "parent": "trunk", "op": "ellipse", "cx": 0.56, "cy": 0.79, "rx": 0.055, "ry": 0.025, "z": 14, "group": "tree_wood", "smooth_k": 0.02, "material": "fur", "fill": trunk_col},
        {"id": "canopy_c", "op": "circle", "cx": 0.50, "cy": 0.34, "r": 0.17, "z": 20, "group": "canopy", "smooth_k": 0.05, "material": "foliage", "fill": leaf_col},
        {"id": "canopy_l", "parent": "canopy_c", "op": "circle", "cx": 0.35, "cy": 0.39, "r": 0.13, "z": 19, "group": "canopy", "smooth_k": 0.05, "material": "foliage", "fill": leaf_col},
        {"id": "canopy_r", "parent": "canopy_c", "op": "circle", "cx": 0.65, "cy": 0.39, "r": 0.13, "z": 19, "group": "canopy", "smooth_k": 0.05, "material": "foliage", "fill": leaf_hi},
        {"id": "canopy_top", "parent": "canopy_c", "op": "circle", "cx": 0.50, "cy": 0.22, "r": 0.11, "z": 22, "group": "canopy", "smooth_k": 0.05, "material": "foliage", "fill": leaf_hi},
    ]
    return _normalized_rig_to_spec(
        width=width,
        height=height,
        bg_top=str(params.get("bg_top") or "#cfe8ff"),
        bg_bottom=str(params.get("bg_bottom") or "#f1f8ff"),
        floor_color=str(params.get("floor_color") or "#88b36d"),
        layers=layers,
        rig_id="tree_oak",
        params={**params, "diffusion_style": params.get("diffusion_style", "painterly")},
    )


def _build_owl_rig(width: int, height: int, params: dict[str, Any]) -> dict[str, Any]:
    """Articulated perched owl rig with feathered plumage, facial disc, ear tufts, talons & bark branch."""
    plumage = str(params.get("coat_color") or "#6b4a33")
    plumage_dark = str(params.get("coat_dark") or "#4d3221")
    plumage_hi = str(params.get("coat_light") or "#8b6346")
    belly = str(params.get("belly_color") or "#eadbc7")
    disc_col = str(params.get("ear_inner_color") or "#f2e5d5")
    eye_col = str(params.get("eye_color") or "#f59e0b")
    branch_col = str(params.get("branch_color") or "#4a2e1b")
    head_tilt = float(params.get("head_tilt_deg", 0.0))

    layers: list[dict[str, Any]] = [
        # Main gnarled perch branch + upper snow/frost highlight + fork twig
        {"id": "branch", "op": "bezier", "p0": [0.06, 0.79], "p1": [0.34, 0.73], "p2": [0.68, 0.76], "p3": [0.95, 0.71], "width_rel": 0.064, "width_end_rel": 0.036, "color": branch_col, "fill": branch_col, "z": 6, "material": "bark"},
        {"id": "branch_twig", "op": "bezier", "p0": [0.76, 0.74], "p1": [0.83, 0.69], "p2": [0.89, 0.62], "p3": [0.94, 0.55], "width_rel": 0.022, "width_end_rel": 0.008, "color": branch_col, "fill": branch_col, "z": 5, "material": "bark"},
        # Layered fanned tail feathers tucked beneath branch
        {"id": "tail", "parent": "torso", "op": "polygon", "points": [[0.43, 0.73], [0.57, 0.73], [0.60, 0.90], [0.54, 0.92], [0.50, 0.905], [0.46, 0.92], [0.40, 0.90]], "z": 8, "material": "feather", "fill": plumage_dark},
        # Sculpted feathered torso, layered wing coverts & primary flight feathers
        {"id": "torso", "op": "ellipse", "cx": 0.50, "cy": 0.57, "rx": 0.155, "ry": 0.195, "z": 16, "group": "owl", "smooth_k": 0.038, "material": "feather", "fill": plumage},
        {"id": "wing_l_tip", "parent": "torso", "op": "ellipse", "cx": 0.365, "cy": 0.67, "rx": 0.056, "ry": 0.125, "transform": {"rotate_deg": 14}, "z": 17, "group": "owl", "smooth_k": 0.028, "material": "feather", "fill": plumage_dark},
        {"id": "wing_r_tip", "parent": "torso", "op": "ellipse", "cx": 0.635, "cy": 0.67, "rx": 0.056, "ry": 0.125, "transform": {"rotate_deg": -14}, "z": 17, "group": "owl", "smooth_k": 0.028, "material": "feather", "fill": plumage_dark},
        {"id": "wing_l", "parent": "torso", "op": "ellipse", "cx": 0.36, "cy": 0.58, "rx": 0.068, "ry": 0.145, "transform": {"rotate_deg": 10}, "z": 18, "group": "owl", "smooth_k": 0.032, "material": "feather", "fill": plumage},
        {"id": "wing_r", "parent": "torso", "op": "ellipse", "cx": 0.64, "cy": 0.58, "rx": 0.068, "ry": 0.145, "transform": {"rotate_deg": -10}, "z": 18, "group": "owl", "smooth_k": 0.032, "material": "feather", "fill": plumage},
        {"id": "chest_plumage", "parent": "torso", "op": "ellipse", "cx": 0.50, "cy": 0.59, "rx": 0.108, "ry": 0.142, "z": 20, "group": "owl", "smooth_k": 0.034, "material": "feather", "fill": belly},
        # Detailed 3-toe grippers + curved dark claws per foot gripping branch
        {"id": "talon_l1", "parent": "torso", "op": "ellipse", "cx": 0.405, "cy": 0.745, "rx": 0.011, "ry": 0.022, "transform": {"rotate_deg": 8}, "z": 27, "material": "stone", "fill": "#475569"},
        {"id": "talon_l2", "parent": "torso", "op": "ellipse", "cx": 0.425, "cy": 0.747, "rx": 0.011, "ry": 0.024, "z": 27, "material": "stone", "fill": "#475569"},
        {"id": "talon_l3", "parent": "torso", "op": "ellipse", "cx": 0.445, "cy": 0.745, "rx": 0.011, "ry": 0.022, "transform": {"rotate_deg": -8}, "z": 27, "material": "stone", "fill": "#475569"},
        {"id": "talon_r1", "parent": "torso", "op": "ellipse", "cx": 0.555, "cy": 0.740, "rx": 0.011, "ry": 0.022, "transform": {"rotate_deg": 8}, "z": 27, "material": "stone", "fill": "#475569"},
        {"id": "talon_r2", "parent": "torso", "op": "ellipse", "cx": 0.575, "cy": 0.742, "rx": 0.011, "ry": 0.024, "z": 27, "material": "stone", "fill": "#475569"},
        {"id": "talon_r3", "parent": "torso", "op": "ellipse", "cx": 0.595, "cy": 0.740, "rx": 0.011, "ry": 0.022, "transform": {"rotate_deg": -8}, "z": 27, "material": "stone", "fill": "#475569"},
        # Articulated owl head + layered feathered ear tufts
        {"id": "head", "parent": "torso", "op": "ellipse", "cx": 0.50, "cy": 0.355, "rx": 0.142, "ry": 0.122, "transform": {"rotate_deg": head_tilt}, "z": 24, "group": "owl", "smooth_k": 0.036, "material": "feather", "fill": plumage_hi},
        {"id": "ear_l", "parent": "head", "op": "polygon", "points": [[0.385, 0.285], [0.33, 0.165], [0.435, 0.24]], "z": 25, "group": "owl", "smooth_k": 0.016, "material": "feather", "fill": plumage_dark},
        {"id": "ear_r", "parent": "head", "op": "polygon", "points": [[0.615, 0.285], [0.67, 0.165], [0.565, 0.24]], "z": 25, "group": "owl", "smooth_k": 0.016, "material": "feather", "fill": plumage_dark},
        # Heart-shaped facial discs with dark outer rim contour
        {"id": "facial_rim_l", "parent": "head", "op": "circle", "cx": 0.434, "cy": 0.362, "r": 0.072, "z": 25, "material": "feather", "fill": plumage_dark},
        {"id": "facial_rim_r", "parent": "head", "op": "circle", "cx": 0.566, "cy": 0.362, "r": 0.072, "z": 25, "material": "feather", "fill": plumage_dark},
        {"id": "facial_disc_l", "parent": "head", "op": "circle", "cx": 0.435, "cy": 0.362, "r": 0.064, "z": 26, "material": "feather", "fill": disc_col},
        {"id": "facial_disc_r", "parent": "head", "op": "circle", "cx": 0.565, "cy": 0.362, "r": 0.064, "z": 26, "material": "feather", "fill": disc_col},
        # Brow ridge feathers framing eyes with intense gaze
        {"id": "brow_l", "parent": "head", "op": "bezier", "p0": [0.375, 0.312], "p1": [0.425, 0.320], "p2": [0.465, 0.336], "p3": [0.495, 0.360], "width_rel": 0.013, "width_end_rel": 0.006, "color": plumage_dark, "fill": plumage_dark, "z": 28, "material": "feather"},
        {"id": "brow_r", "parent": "head", "op": "bezier", "p0": [0.625, 0.312], "p1": [0.575, 0.320], "p2": [0.535, 0.336], "p3": [0.505, 0.360], "width_rel": 0.013, "width_end_rel": 0.006, "color": plumage_dark, "fill": plumage_dark, "z": 28, "material": "feather"},
        # Expressive binocular eyes + sharp curved beak
        {"id": "eye_l", "parent": "head", "op": "circle", "cx": 0.436, "cy": 0.358, "r": 0.034, "z": 31, "material": "gloss", "fill": eye_col},
        {"id": "eye_r", "parent": "head", "op": "circle", "cx": 0.564, "cy": 0.358, "r": 0.034, "z": 31, "material": "gloss", "fill": eye_col},
        {"id": "pupil_l", "parent": "head", "op": "circle", "cx": 0.436, "cy": 0.358, "r": 0.018, "z": 32, "material": "gloss", "fill": "#0f172a"},
        {"id": "pupil_r", "parent": "head", "op": "circle", "cx": 0.564, "cy": 0.358, "r": 0.018, "z": 32, "material": "gloss", "fill": "#0f172a"},
        {"id": "glint_l", "parent": "head", "op": "circle", "cx": 0.426, "cy": 0.346, "r": 0.008, "z": 33, "fill": "#ffffff"},
        {"id": "glint_r", "parent": "head", "op": "circle", "cx": 0.554, "cy": 0.346, "r": 0.008, "z": 33, "fill": "#ffffff"},
        {"id": "beak", "parent": "head", "op": "cone", "cx": 0.50, "cy": 0.398, "top_r": 0.018, "bot_r": 0.003, "h": 0.048, "z": 34, "material": "gloss", "fill": "#b45309"},
    ]
    return _normalized_rig_to_spec(
        width=width,
        height=height,
        bg_top=str(params.get("bg_top") or "#1e293b"),
        bg_bottom=str(params.get("bg_bottom") or "#475569"),
        floor_color=str(params.get("floor_color") or "#cbd5e1"),
        layers=layers,
        rig_id="owl_perched",
        params={**params, "diffusion_style": params.get("diffusion_style", "fur")},
    )


class RigLibrary:
    """Curated commercial-safe library of hierarchical 3D parametric rigs."""

    RIG_DESCRIPTIONS: ClassVar[dict[str, str]] = {
        "cat_sitting": "Sitting cat with parent->child head/ears/eyes/nose/whiskers, 3-joint tail, tabby stripes, optional collar",
        "fox_sitting": "Sitting fox with pointy ears, darker socks/ear tips, white belly and bushy white-tipped tail",
        "owl_perched": "Perched woodland owl with barred feather plumage, ear tufts, facial discs, glowing amber eyes & branch",
        "robot_mascot": "3D metallic robot mascot with chest core, visor, glowing eyes and antenna",
        "tree_oak": "3D organic oak tree with fused metaball canopy foliage, trunk/roots and sun",
    }

    @classmethod
    def list_rigs(cls) -> list[dict[str, str]]:
        return [{"rig": k, "description": v} for k, v in cls.RIG_DESCRIPTIONS.items()]

    @classmethod
    def detect_rig_from_prompt(cls, prompt: str) -> str | None:
        low = (prompt or "").lower()
        if any(w in low for w in ("owl", "сов", "филин", "сыч")):
            return "owl_perched"
        if any(w in low for w in ("cat", "kitty", "kitten", "кот", "кошк", "котён", "котен")):
            return "cat_sitting"
        if any(w in low for w in ("fox", "лис")):
            return "fox_sitting"
        if any(w in low for w in ("robot", "bot", "android", "робот", "бот")):
            return "robot_mascot"
        # Trigger hero oak tree only when explicitly requested as standalone tree/oak, not forest scenery prefabs
        if any(w in low for w in ("oak", "дуб")) or (
            any(w in low for w in ("tree", "дерев"))
            and not any(w in low for w in ("pine", "spruce", "forest", "ель", "ёлка", "сосн", "лес", "cottage", "aurora"))
        ):
            return "tree_oak"
        return None

    @classmethod
    def instantiate(
        cls,
        rig_id: str,
        *,
        width: int = 480,
        height: int = 480,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = dict(params or {})
        rid = (rig_id or "cat_sitting").strip().lower()
        if rid == "fox_sitting":
            return _build_cat_rig(width, height, p, is_fox=True)
        if rid == "owl_perched":
            return _build_owl_rig(width, height, p)
        if rid == "robot_mascot":
            return _build_robot_rig(width, height, p)
        if rid == "tree_oak":
            return _build_oak_rig(width, height, p)
        return _build_cat_rig(width, height, p, is_fox=False)


_COAT_PRESETS: list[tuple[tuple[str, ...], dict[str, str]]] = [
    (("ginger", "orange", "red fox", "рыж", "оранж"), {"coat_color": "#d97326", "coat_light": "#e88a3e"}),
    (("black", "noir", "чёрн", "черн"), {"coat_color": "#262a33", "coat_light": "#373d4a", "belly_color": "#d1d5db"}),
    (("white", "snow", "arctic", "бел", "снеж"), {"coat_color": "#ebeef3", "coat_light": "#f8fafc", "belly_color": "#ffffff"}),
    (("gray", "grey", "silver", "сер", "дымчат"), {"coat_color": "#7b8494", "coat_light": "#949eae"}),
]

_EYE_PRESETS: list[tuple[tuple[str, ...], str]] = [
    (("emerald", "green eye", "изумруд", "зелён", "зелен"), "#2fa36b"),
    (("blue", "sapphire", "cyan", "голуб", "син"), "#2589e6"),
    (("amber", "gold", "yellow", "янтар", "золот", "желт"), "#e69d18"),
]

_COLLAR_COLORS: list[tuple[tuple[str, ...], str]] = [
    (("red", "красн", "алый"), "#dc2626"),
    (("blue", "син", "голуб"), "#2563eb"),
    (("green", "зелен"), "#16a34a"),
]


def _extract_param_hints_from_text(prompt: str) -> dict[str, Any]:
    """Deterministic multilingual trait extractor using table-driven matching & contextual collar windowing."""
    low = (prompt or "").lower()
    out: dict[str, Any] = {}
    for keywords, patch in _COAT_PRESETS:
        if any(w in low for w in keywords):
            out.update(patch)
            break

    m_col = re.search(r"(?:collar|ошейник)", low)
    eye_low = low
    if m_col:
        out["collar"] = True
        c_lo, c_hi = max(0, m_col.start() - 24), min(len(low), m_col.end() + 24)
        win = low[c_lo:c_hi]
        for keywords, hex_c in _COLLAR_COLORS:
            if any(w in win for w in keywords):
                out["collar_color"] = hex_c
                break
        eye_low = low[:c_lo] + " " + low[c_hi:]

    for keywords, hex_c in _EYE_PRESETS:
        if any(w in eye_low for w in keywords):
            out["eye_color"] = hex_c
            break

    if any(w in low for w in ("tilt", "наклон", "набок", "curious", "любопыт")):
        out["head_tilt_deg"] = -11.0
    if any(w in low for w in ("tail up", "виля", "хвост вверх")):
        out["tail_angle_deg"] = 18.0
    m_hex = _HEX_COLOR_RE.findall(prompt or "")
    if m_hex:
        out.setdefault("coat_color", m_hex[0])
    return out


class MemoryRigBridge:
    """Bridges RigLibrary with NexusMemory (Hot/Cold context + FactStore) for multiplicative recall & incremental edits."""

    FACT_ENTITY = "media_pro_scene"

    def recall(self, memory: Any | None, prompt: str) -> dict[str, Any]:
        hints: dict[str, Any] = {"detected_rig": RigLibrary.detect_rig_from_prompt(prompt), "last_scene": None, "prompt_hints": _extract_param_hints_from_text(prompt)}
        if memory is None:
            return hints
        try:
            ctrl = getattr(memory, "ctrl", None)
            if ctrl is not None:
                fact = ctrl.svyaz.store.get(self.FACT_ENTITY, "last_rig_json", namespace=ctrl.config.namespace)
                if fact and fact.value:
                    hints["last_scene"] = json.loads(fact.value)
        except Exception:
            pass
        if hints["last_scene"] is None:
            try:
                tiered = getattr(memory, "tiered", None)
                if tiered is not None:
                    hits = tiered.search_cold("MEDIA_PRO_RIG", limit=1)
                    for h in hits:
                        txt = h.get("text", "") if isinstance(h, dict) else getattr(h, "text", "")
                        if "RIG_JSON=" in txt:
                            hints["last_scene"] = json.loads(txt.split("RIG_JSON=", 1)[1].strip())
                            break
            except Exception:
                pass
        return hints

    def save_scene(self, memory: Any | None, ctx: ExtensionContext) -> None:
        if memory is None:
            return
        spec = ctx.spec
        payload = {
            "rig": spec.get("rig"),
            "rig_params": deepcopy(spec.get("rig_params") or {}),
            "width": ctx.width,
            "height": ctx.height,
            "critic_score": ctx.critic_report.score if ctx.critic_report else 1.0,
        }
        payload_json = json.dumps(payload, ensure_ascii=False)
        try:
            ctrl = getattr(memory, "ctrl", None)
            if ctrl is not None:
                ctrl.svyaz.store.put(self.FACT_ENTITY, "last_rig_json", payload_json, namespace=ctrl.config.namespace)
                if payload.get("rig"):
                    ctrl.svyaz.store.put(self.FACT_ENTITY, "last_rig_id", str(payload["rig"]), namespace=ctrl.config.namespace)
        except Exception:
            pass
        try:
            summary = (
                f"[MEDIA_PRO_RIG] rig={payload.get('rig') or 'custom'} {ctx.width}x{ctx.height} "
                f"critic={payload['critic_score']} prompt={ctx.prompt[:120]} | RIG_JSON={payload_json}"
            )
            tiered = getattr(memory, "tiered", None)
            if tiered is not None:
                tiered.record_cold(summary, source="media_pro", rev=1)
                tiered.promote_hot(f"media_pro:{payload.get('rig') or 'custom'}", summary)
        except Exception:
            pass
        try:
            memory.ingest(
                f"[MEDIA_PRO] Generated {ctx.width}x{ctx.height} scene (rig={payload.get('rig') or 'custom'}, "
                f"params={json.dumps(payload['rig_params'], ensure_ascii=False)}, "
                f"file={ctx.result.get('image_path', '')})."
            )
        except Exception:
            pass
