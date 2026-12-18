"""Open-Vocabulary 3D AI Scene Composer: prefabs, normalized scene-graph expansion, and LLM prompt grammar."""
from __future__ import annotations

from copy import deepcopy
from typing import Any


def _expand_mug_ceramic(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cx = float(cfg.get("x", 0.50))
    cy = float(cfg.get("y", 0.62))
    sc = float(cfg.get("scale", 1.0))
    col = str(cfg.get("color") or "#f3ede2")
    coffee = str(cfg.get("liquid_color") or "#3b2314")
    g = str(cfg.get("id") or "mug")
    steam = bool(cfg.get("steam", True))
    layers: list[dict[str, Any]] = [
        # Handle on right side fused with cup body via metaball group
        {"id": f"{g}_handle", "op": "ellipse", "cx": cx + 0.125 * sc, "cy": cy + 0.01 * sc, "rx": 0.055 * sc, "ry": 0.068 * sc, "z": 17, "group": g, "smooth_k": 0.016, "material": "ceramic", "fill": col},
        {"id": f"{g}_handle_hole", "op": "ellipse", "cx": cx + 0.125 * sc, "cy": cy + 0.01 * sc, "rx": 0.028 * sc, "ry": 0.038 * sc, "z": 17, "group": g, "csg": "subtract", "smooth_k": 0.008, "fill": col},
        # Lathe vessel body
        {"id": f"{g}_body", "op": "lathe", "cx": cx, "cy": cy, "h": 0.23 * sc, "radii": [0.105 * sc, 0.110 * sc, 0.106 * sc, 0.092 * sc], "z": 20, "group": g, "smooth_k": 0.016, "material": "ceramic", "fill": col},
        # Dark rich coffee meniscus inside top opening
        {"id": f"{g}_coffee", "op": "ellipse", "cx": cx, "cy": cy - 0.10 * sc, "rx": 0.088 * sc, "ry": 0.024 * sc, "z": 24, "material": "wet", "fill": coffee},
        {"id": f"{g}_crema", "op": "ellipse", "cx": cx - 0.01 * sc, "cy": cy - 0.102 * sc, "rx": 0.055 * sc, "ry": 0.014 * sc, "z": 25, "material": "gloss", "fill": "#a97142"},
    ]
    if steam:
        layers.extend([
            {"id": f"{g}_steam1", "op": "blob", "cx": cx - 0.02 * sc, "cy": cy - 0.21 * sc, "rx": 0.036 * sc, "ry": 0.055 * sc, "sculpt_amp": 0.015 * sc, "seed": 11, "z": 26, "material": "cloud", "fill": "#f8fafc"},
            {"id": f"{g}_steam2", "op": "blob", "cx": cx + 0.02 * sc, "cy": cy - 0.30 * sc, "rx": 0.044 * sc, "ry": 0.060 * sc, "sculpt_amp": 0.018 * sc, "seed": 23, "z": 26, "material": "cloud", "fill": "#f1f5f9"},
        ])
    return layers


def _expand_house_cottage(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cx, cy, sc = float(cfg.get("x", 0.50)), float(cfg.get("y", 0.62)), float(cfg.get("scale", 1.0))
    wall = str(cfg.get("color") or "#d6c3a5")
    roof = str(cfg.get("roof_color") or "#6b2718")
    glow = str(cfg.get("window_glow") or "#fbbf24")
    gid = str(cfg.get("id") or "cottage")
    return [
        # Cozy curling chimney smoke plume
        {"id": f"{gid}_smoke1", "op": "blob", "cx": cx + 0.08 * sc, "cy": cy - 0.27 * sc, "rx": 0.025 * sc, "ry": 0.032 * sc, "sculpt_amp": 0.010 * sc, "seed": 17, "z": 12, "material": "cloud", "fill": "#cbd5e199"},
        {"id": f"{gid}_smoke2", "op": "blob", "cx": cx + 0.11 * sc, "cy": cy - 0.34 * sc, "rx": 0.036 * sc, "ry": 0.040 * sc, "sculpt_amp": 0.014 * sc, "seed": 31, "z": 12, "material": "cloud", "fill": "#cbd5e166"},
        {"id": f"{gid}_chimney", "op": "rounded_rect", "x": cx + 0.055 * sc, "y": cy - 0.22 * sc, "w": 0.042 * sc, "h": 0.11 * sc, "radius": 0.005 * sc, "z": 14, "material": "stone", "fill": "#64748b"},
        # Stone plinth foundation & timber wall
        {"id": f"{gid}_base", "op": "rounded_rect", "x": cx - 0.16 * sc, "y": cy + 0.11 * sc, "w": 0.32 * sc, "h": 0.05 * sc, "radius": 0.006 * sc, "z": 15, "material": "stone", "fill": "#475569"},
        {"id": f"{gid}_wall", "op": "rounded_rect", "x": cx - 0.15 * sc, "y": cy - 0.06 * sc, "w": 0.30 * sc, "h": 0.20 * sc, "radius": 0.008 * sc, "z": 16, "material": "wood", "fill": wall},
        # Timber roof & snow cap overhang
        {"id": f"{gid}_roof", "op": "polygon", "points": [[cx - 0.195 * sc, cy - 0.045 * sc], [cx, cy - 0.215 * sc], [cx + 0.195 * sc, cy - 0.045 * sc]], "z": 19, "material": "wood", "fill": roof},
        {"id": f"{gid}_roof_snow", "op": "polygon", "points": [[cx - 0.190 * sc, cy - 0.055 * sc], [cx, cy - 0.222 * sc], [cx + 0.190 * sc, cy - 0.055 * sc], [cx + 0.155 * sc, cy - 0.042 * sc], [cx, cy - 0.175 * sc], [cx - 0.155 * sc, cy - 0.042 * sc]], "z": 20, "material": "snow", "fill": "#e2e8f0"},
        # Door + warm porch lantern
        {"id": f"{gid}_door_frame", "op": "rounded_rect", "x": cx - 0.036 * sc, "y": cy + 0.025 * sc, "w": 0.072 * sc, "h": 0.125 * sc, "radius": 0.008 * sc, "z": 21, "material": "wood", "fill": "#3b2314"},
        {"id": f"{gid}_door", "op": "rounded_rect", "x": cx - 0.028 * sc, "y": cy + 0.033 * sc, "w": 0.056 * sc, "h": 0.115 * sc, "radius": 0.006 * sc, "z": 22, "material": "wood", "fill": "#5c3419"},
        {"id": f"{gid}_porch_lamp", "op": "circle", "cx": cx, "cy": cy + 0.008 * sc, "r": 0.011 * sc, "z": 24, "material": "emissive", "fill": glow},
        # Glowing windows with wooden frame & sash crossbars
        {"id": f"{gid}_win_l_fr", "op": "rounded_rect", "x": cx - 0.120 * sc, "y": cy - 0.010 * sc, "w": 0.062 * sc, "h": 0.066 * sc, "radius": 0.006 * sc, "z": 21, "material": "wood", "fill": "#3b2314"},
        {"id": f"{gid}_win_l", "op": "rounded_rect", "x": cx - 0.113 * sc, "y": cy - 0.003 * sc, "w": 0.048 * sc, "h": 0.052 * sc, "radius": 0.004 * sc, "z": 22, "material": "emissive", "fill": glow},
        {"id": f"{gid}_win_l_bar_v", "op": "line", "x1": cx - 0.089 * sc, "y1": cy - 0.003 * sc, "x2": cx - 0.089 * sc, "y2": cy + 0.049 * sc, "width_rel": 0.004 * sc, "z": 23, "material": "wood", "fill": "#3b2314"},
        {"id": f"{gid}_win_l_bar_h", "op": "line", "x1": cx - 0.113 * sc, "y1": cy + 0.023 * sc, "x2": cx - 0.065 * sc, "y2": cy + 0.023 * sc, "width_rel": 0.004 * sc, "z": 23, "material": "wood", "fill": "#3b2314"},
        {"id": f"{gid}_win_r_fr", "op": "rounded_rect", "x": cx + 0.058 * sc, "y": cy - 0.010 * sc, "w": 0.062 * sc, "h": 0.066 * sc, "radius": 0.006 * sc, "z": 21, "material": "wood", "fill": "#3b2314"},
        {"id": f"{gid}_win_r", "op": "rounded_rect", "x": cx + 0.065 * sc, "y": cy - 0.003 * sc, "w": 0.048 * sc, "h": 0.052 * sc, "radius": 0.004 * sc, "z": 22, "material": "emissive", "fill": glow},
        {"id": f"{gid}_win_r_bar_v", "op": "line", "x1": cx + 0.089 * sc, "y1": cy - 0.003 * sc, "x2": cx + 0.089 * sc, "y2": cy + 0.049 * sc, "width_rel": 0.004 * sc, "z": 23, "material": "wood", "fill": "#3b2314"},
        {"id": f"{gid}_win_r_bar_h", "op": "line", "x1": cx + 0.065 * sc, "y1": cy + 0.023 * sc, "x2": cx + 0.113 * sc, "y2": cy + 0.023 * sc, "width_rel": 0.004 * sc, "z": 23, "material": "wood", "fill": "#3b2314"},
    ]


def _expand_lantern_glow(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cx, cy, sc = float(cfg.get("x", 0.24)), float(cfg.get("y", 0.56)), float(cfg.get("scale", 1.0))
    col = str(cfg.get("color") or "#fde047")
    return [
        {"id": "lantern_post", "op": "line", "x1": cx, "y1": cy, "x2": cx, "y2": 0.80, "color": "#1e293b", "width_rel": 0.014 * sc, "z": 14, "material": "metal", "fill": "#1e293b"},
        {"id": "lantern_cap", "op": "polygon", "points": [[cx - 0.04 * sc, cy - 0.03 * sc], [cx, cy - 0.07 * sc], [cx + 0.04 * sc, cy - 0.03 * sc]], "z": 18, "material": "metal", "fill": "#334155"},
        {"id": "lantern_core", "op": "rounded_rect", "x": cx - 0.030 * sc, "y": cy - 0.032 * sc, "w": 0.060 * sc, "h": 0.072 * sc, "radius": 0.014 * sc, "z": 22, "material": "emissive", "fill": col},
    ]


def _expand_pine_tree(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cx, cy, sc = float(cfg.get("x", 0.20)), float(cfg.get("y", 0.58)), float(cfg.get("scale", 1.0))
    leaf = str(cfg.get("color") or "#1c4d35")
    gid = str(cfg.get("id") or "pine")
    layers: list[dict[str, Any]] = [
        {"id": f"{gid}_trunk", "op": "cone", "cx": cx, "cy": cy + 0.12 * sc, "top_r": 0.014 * sc, "bot_r": 0.025 * sc, "h": 0.20 * sc, "z": 8, "material": "bark", "fill": "#4a2e1b"},
    ]
    # 4 tiered serrated evergreen boughs with depth shadow & frost tint toward upper tip
    tiers = [
        (0.06 * sc, -0.05 * sc, 0.155 * sc, "#153d29", 10),
        (-0.01 * sc, -0.12 * sc, 0.130 * sc, leaf, 12),
        (-0.08 * sc, -0.19 * sc, 0.102 * sc, "#235c3f", 14),
        (-0.14 * sc, -0.26 * sc, 0.072 * sc, "#2e7350", 16),
    ]
    for t_idx, (y_bot_off, y_top_off, hw, col, tz) in enumerate(tiers):
        yb = cy + y_bot_off
        yt = cy + y_top_off
        ym = yb - (yb - yt) * 0.22
        pts = [
            [cx, yt],
            [cx + hw * 0.55, ym],
            [cx + hw, yb],
            [cx + hw * 0.45, yb - 0.015 * sc],
            [cx, yb + 0.012 * sc],
            [cx - hw * 0.45, yb - 0.015 * sc],
            [cx - hw, yb],
            [cx - hw * 0.55, ym],
        ]
        layers.append({"id": f"{gid}_b{t_idx+1}", "op": "polygon", "points": pts, "z": tz, "material": "foliage", "fill": col, "sculpt_amp": 0.003 * sc, "seed": 31 + t_idx * 17})
    return layers


def _expand_pond_water(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": str(cfg.get("id") or "pond"), "op": "ellipse", "cx": float(cfg.get("x", 0.50)), "cy": float(cfg.get("y", 0.85)), "rx": float(cfg.get("rx", 0.44)), "ry": float(cfg.get("ry", 0.11)), "z": -5, "material": "water", "fill": str(cfg.get("color") or "#13294b")}]


def _expand_moon_crescent(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": str(cfg.get("id") or "moon"), "op": "crescent", "cx": float(cfg.get("x", 0.22)), "cy": float(cfg.get("y", 0.20)), "r": float(cfg.get("r", 0.07)), "z": -10, "material": "emissive", "fill": str(cfg.get("color") or "#fef08a")}]


def _expand_mountain_rock(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": str(cfg.get("id") or "rock"), "op": "blob", "cx": float(cfg.get("x", 0.25)), "cy": float(cfg.get("y", 0.72)), "rx": float(cfg.get("rx", 0.11)), "ry": float(cfg.get("ry", 0.07)), "sculpt_amp": 0.022, "seed": int(cfg.get("seed", 41)), "z": 12, "material": "stone", "fill": str(cfg.get("color") or "#64748b")}]


def _expand_cloud_puff(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cx, cy = float(cfg.get("x", 0.35)), float(cfg.get("y", 0.24))
    rx, ry = float(cfg.get("rx", 0.14)), float(cfg.get("ry", 0.055))
    return [
        {"id": str(cfg.get("id") or "cloud"), "op": "blob", "cx": cx, "cy": cy, "rx": rx, "ry": ry, "sculpt_amp": 0.024, "seed": int(cfg.get("seed", 73)), "z": -12, "material": "cloud", "fill": str(cfg.get("color") or "#f1f5f9")},
    ]


def _expand_crystal_prism(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cx, cy, sc = float(cfg.get("x", 0.50)), float(cfg.get("y", 0.48)), float(cfg.get("scale", 1.0))
    col = str(cfg.get("color") or "#38bdf8")
    core = str(cfg.get("core_color") or "#a5f3fc")
    return [
        {"id": "crystal_body", "op": "polygon", "points": [[cx, cy - 0.18 * sc], [cx + 0.09 * sc, cy - 0.02 * sc], [cx, cy + 0.18 * sc], [cx - 0.09 * sc, cy - 0.02 * sc]], "z": 20, "material": "glass", "fill": col},
        {"id": "crystal_core", "op": "polygon", "points": [[cx, cy - 0.10 * sc], [cx + 0.04 * sc, cy - 0.01 * sc], [cx, cy + 0.10 * sc], [cx - 0.04 * sc, cy - 0.01 * sc]], "z": 24, "material": "emissive", "fill": core},
    ]


def _expand_city_skyline(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gid = str(cfg.get("id") or "city")
    accent1 = str(cfg.get("color") or "#22d3ee")
    accent2 = str(cfg.get("accent") or "#f472b6")
    warm = "#fde68a"
    layers: list[dict[str, Any]] = [
        # Wet reflective street/waterfront strip reflecting all skyscrapers & neon down below y=0.73
        {"id": f"{gid}_street", "op": "rect", "x": 0.0, "y": 0.73, "w": 1.0, "h": 0.27, "z": 26, "material": "water", "fill": "#090f1e"},
    ]
    # Distant silhouette skyline row for multi-layer atmospheric depth
    bg_towers = [
        (0.06, 0.50, 0.11, 0.48, "#0f172a"),
        (0.20, 0.44, 0.12, 0.58, "#111a30"),
        (0.37, 0.38, 0.13, 0.70, "#0f172a"),
        (0.56, 0.40, 0.14, 0.66, "#131c33"),
        (0.76, 0.45, 0.12, 0.56, "#0f172a"),
        (0.92, 0.51, 0.12, 0.46, "#111a30"),
    ]
    for d_idx, (dx, dy, dw, dh, dcol) in enumerate(bg_towers):
        layers.append({"id": f"{gid}_bg{d_idx}", "op": "rect", "x": dx - dw * 0.5, "y": dy - dh * 0.5, "w": dw, "h": dh, "z": 4, "material": "stone", "fill": dcol})

    # Foreground detailed skyscrapers with stepped penthouses, beacons & micro-window grids
    towers = [
        (0.11, 0.52, 0.15, 0.44, "#0b1120", accent1, 9),
        (0.28, 0.46, 0.16, 0.56, "#090e1a", warm, 12),
        (0.48, 0.40, 0.18, 0.68, "#0d1426", accent2, 15),
        (0.69, 0.45, 0.16, 0.58, "#0b1120", accent1, 13),
        (0.88, 0.51, 0.15, 0.46, "#090e1a", warm, 10),
    ]
    for b_idx, (bx, by, bw, bh, b_col, win_col, bz) in enumerate(towers):
        top_y = by - bh * 0.5
        layers.append({"id": f"{gid}_b{b_idx}", "op": "rounded_rect", "x": bx - bw * 0.5, "y": top_y, "w": bw, "h": bh, "radius": 0.004, "z": bz, "material": "stone", "fill": b_col})
        # Penthouse roof setback & thin glowing spire + aviation beacon
        cap_w, cap_h = bw * 0.56, 0.032
        layers.append({"id": f"{gid}_cap{b_idx}", "op": "rect", "x": bx - cap_w * 0.5, "y": top_y - cap_h, "w": cap_w, "h": cap_h + 0.004, "z": bz, "material": "stone", "fill": "#1e293b"})
        layers.append({"id": f"{gid}_spire{b_idx}", "op": "line", "x1": bx, "y1": top_y - cap_h, "x2": bx, "y2": max(0.05, top_y - cap_h - 0.065), "width_rel": 0.004, "z": bz + 1, "material": "metal", "fill": "#64748b"})
        layers.append({"id": f"{gid}_beacon{b_idx}", "op": "circle", "cx": bx, "cy": max(0.05, top_y - cap_h - 0.065), "r": 0.006, "z": bz + 2, "material": "emissive", "fill": win_col})
        # Neon roof trim sign on select foreground towers
        if b_idx in (1, 2, 3):
            layers.append({"id": f"{gid}_neonbar{b_idx}", "op": "rounded_rect", "x": bx - bw * 0.38, "y": top_y + 0.015, "w": bw * 0.76, "h": 0.010, "radius": 0.003, "z": bz + 2, "material": "emissive", "fill": accent1 if b_idx == 2 else accent2})

        # Crisp dense micro-window matrix (4 cols x 10 rows with realistic lit/unlit occupancy)
        cols = 4
        cell_w = (bw * 0.74) / cols
        win_w = cell_w * 0.62
        x_start = bx - (bw * 0.37) + (cell_w - win_w) * 0.5
        for row in range(10):
            wy = top_y + 0.036 + row * 0.040
            if wy > 0.705:
                break
            for c_idx in range(cols):
                # Deterministic architectural room occupancy (~70% lit)
                if ((b_idx * 17 + row * 11 + c_idx * 7) % 10) in (2, 7):
                    continue
                w_hue = win_col if ((row + c_idx + b_idx) % 3 != 0) else (warm if win_col != warm else accent1)
                layers.append({
                    "id": f"{gid}_w{b_idx}_{row}_{c_idx}",
                    "op": "rect",
                    "x": x_start + c_idx * cell_w,
                    "y": wy,
                    "w": win_w,
                    "h": 0.018,
                    "z": bz + 2,
                    "material": "emissive",
                    "fill": w_hue,
                })
    return layers


def _expand_aurora_ribbon(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    # Handled natively by volumetric pixel shader `render_aurora_sky_np` in render_pro.py!
    gid = str(cfg.get("id") or "aurora")
    return [
        {"id": f"{gid}_curtain", "op": "circle", "cx": 0.50, "cy": 0.22, "r": 0.01, "z": -950, "fill": "#00000000"},
    ]


def _expand_galaxy_nebula(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    # Volumetric galaxy + dust rendered via `render_galaxy_nebula_np`, paired with true Z-split 3D ringed planet!
    gid = str(cfg.get("id") or "galaxy")
    return [
        {"id": f"{gid}_curtain", "op": "circle", "cx": 0.46, "cy": 0.44, "r": 0.01, "z": -950, "fill": "#00000000"},
        {"id": f"{gid}_planet_ring_back", "op": "torus", "cx": 0.72, "cy": 0.66, "major_r": 0.145, "minor_r": 0.019, "tilt_aspect": 0.28, "transform": {"rotate_deg": -18}, "z": 16, "material": "gloss", "fill": "#f2d68a"},
        {"id": f"{gid}_planet", "op": "circle", "cx": 0.72, "cy": 0.66, "r": 0.072, "z": 20, "material": "stone", "fill": "#d97706"},
        {"id": f"{gid}_planet_ring_front", "op": "torus", "cx": 0.72, "cy": 0.66, "major_r": 0.145, "minor_r": 0.019, "tilt_aspect": 0.28, "clip_half": "front_arc", "transform": {"rotate_deg": -18}, "z": 24, "material": "gloss", "fill": "#f2d68a"},
    ]


def _expand_flower_garden(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gid = str(cfg.get("id") or "garden")
    petal = str(cfg.get("color") or "#f472b6")
    alt = str(cfg.get("alt_color") or "#fb7185")
    layers: list[dict[str, Any]] = []
    spots = [(0.26, 0.64, 1.0, petal), (0.50, 0.58, 1.15, alt), (0.74, 0.66, 0.95, petal)]
    for f_idx, (fx, fy, sc, pc) in enumerate(spots):
        layers.append({"id": f"{gid}_stem{f_idx}", "op": "line", "x1": fx, "y1": fy, "x2": fx, "y2": min(0.95, fy + 0.22), "width_rel": 0.012, "z": 12, "material": "foliage", "fill": "#15803d"})
        for p_idx in range(5):
            ang = p_idx * 72.0
            layers.append({"id": f"{gid}_pet{f_idx}_{p_idx}", "op": "ellipse", "cx": fx, "cy": fy - 0.032 * sc, "rx": 0.024 * sc, "ry": 0.040 * sc, "transform": {"rotate_deg": ang, "cx": fx, "cy": fy}, "z": 18, "material": "fabric", "fill": pc})
        layers.append({"id": f"{gid}_core{f_idx}", "op": "circle", "cx": fx, "cy": fy, "r": 0.022 * sc, "z": 22, "material": "emissive", "fill": "#fde047"})
    return layers


PREFAB_EXPANDERS = {
    "mug_ceramic": _expand_mug_ceramic,
    "house_cottage": _expand_house_cottage,
    "lantern_glow": _expand_lantern_glow,
    "pine_tree": _expand_pine_tree,
    "pond_water": _expand_pond_water,
    "moon_crescent": _expand_moon_crescent,
    "stone_rock": _expand_mountain_rock,
    "cloud_puff": _expand_cloud_puff,
    "crystal_prism": _expand_crystal_prism,
    "city_skyline": _expand_city_skyline,
    "aurora_ribbon": _expand_aurora_ribbon,
    "galaxy_nebula": _expand_galaxy_nebula,
    "flower_garden": _expand_flower_garden,
}


AI_COMPOSER_SYS_PROMPT = (
    "You are an autonomous 3D AI Scene Architect & Industrial/Visual Designer.\n"
    "Compose ANY scene cleanly in normalized coordinates [0..1] (with 0.5,0.5 = center, y=0.72 = ground line).\n\n"
    "1) Available Environments ('environment'):\n"
    "   'studio' | 'dark_luxury' | 'sunset' | 'night_neon' | 'cyber_city' | 'cosmos' | 'forest_day' | 'winter_snow'\n"
    "2) Optional Hero Character Rigs ('rig'):\n"
    "   'cat_sitting' | 'fox_sitting' | 'owl_perched' | 'robot_mascot' | 'tree_oak'\n"
    "3) Composable 3D Prop Prefabs ('prefabs' list):\n"
    "   - {'type':'mug_ceramic','x':0.5,'y':0.62,'scale':1.0,'color':'#f3ede2','steam':true}\n"
    "   - {'type':'house_cottage','x':0.5,'y':0.62,'scale':1.0,'color':'#e2e8f0','roof_color':'#7c2d12'}\n"
    "   - {'type':'lantern_glow','x':0.24,'y':0.56,'scale':1.0,'color':'#fde047'}\n"
    "   - {'type':'pine_tree','x':0.20,'y':0.58,'scale':1.0,'color':'#245c3e'}\n"
    "   - {'type':'pond_water','x':0.52,'y':0.82,'rx':0.28,'ry':0.07,'color':'#1d4ed8'}\n"
    "   - {'type':'moon_crescent','x':0.20,'y':0.18,'r':0.07,'color':'#fef08a'}\n"
    "   - {'type':'stone_rock','x':0.75,'y':0.74,'rx':0.10,'ry':0.06,'color':'#64748b'}\n"
    "   - {'type':'city_skyline','color':'#38bdf8','accent':'#f472b6'}\n"
    "   - {'type':'aurora_ribbon','color':'#34d399','cyan':'#22d3ee','violet':'#a855f7'}\n"
    "   - {'type':'galaxy_nebula','color':'#7c3aed','core_color':'#fef08a'}\n"
    "   - {'type':'flower_garden','color':'#f472b6'}\n"
    "4) Custom 3D Modeling Primitives ('layers' or 'extra_layers' list in [0..1] normalized coords):\n"
    "   - op='lathe'|'superellipse'|'torus'|'cone'|'arch'|'blob'|'crescent'|'bezier'|'polygon'|'ellipse'|'circle'|'rounded_rect'|'star'\n"
    "   - Rich PBR Materials ('material'): 'fur','feather','snow','wood','stone','metal','chrome','gold','ceramic','glass','water','fabric','foliage','cloud','emissive','gloss'\n\n"
    "Output STRICT JSON only (no markdown/prose):\n"
    '{"environment":"sunset","rig":null,"params":{},"prefabs":[...],"layers":[...]}'
)


def expand_ai_scene_spec(
    raw_obj: dict[str, Any],
    *,
    width: int = 512,
    height: int = 512,
    default_env: str = "studio",
) -> dict[str, Any]:
    """Expand an open-vocabulary AI composer blueprint (prefabs + 3D primitives + environment) into a complete render spec."""
    env = raw_obj.get("environment") or default_env
    layers: list[dict[str, Any]] = []

    has_hero = bool(raw_obj.get("rig"))
    for idx, pcfg in enumerate(raw_obj.get("prefabs") or (), 1):
        if not isinstance(pcfg, dict):
            continue
        ptype = str(pcfg.get("type") or pcfg.get("prefab") or "").strip().lower()
        expander = PREFAB_EXPANDERS.get(ptype)
        if expander is not None:
            copied = dict(pcfg)
            copied.setdefault("id", f"{ptype}_{idx}")
            # Keep foreground props beside hero rigs instead of blocking center torso
            if has_hero and ptype not in ("pond_water", "moon_crescent", "aurora_ribbon"):
                px = float(copied.get("x", 0.5))
                if 0.32 <= px <= 0.68:
                    copied["x"] = 0.16 if (idx % 2 == 1) else 0.84
            layers.extend(expander(copied))

    for lyr in (raw_obj.get("layers") or raw_obj.get("extra_layers") or ()):
        if isinstance(lyr, dict):
            layers.append(deepcopy(lyr))

    return {
        "width": int(raw_obj.get("width", width)),
        "height": int(raw_obj.get("height", height)),
        "coord_mode": "normalized",
        "render_quality": str(raw_obj.get("render_quality", "generative")),
        "environment": env,
        "rig": raw_obj.get("rig"),
        "rig_params": raw_obj.get("params") or {},
        "lighting_3d": True,
        "diffusion": raw_obj.get("diffusion") or {"enabled": True, "style": "painterly", "sampler": "heun", "steps": 8, "strength": 0.25, "seed": int(raw_obj.get("seed", 42))},
        "layers": layers,
    }


def detect_environment_from_prompt(prompt: str) -> str | None:
    low = (prompt or "").lower()
    if any(w in low for w in ("galaxy", "nebula", "cosmos", "space", "planet", "космос", "галактик", "туманност", "планет")):
        return "cosmos"
    if any(w in low for w in ("city", "skyline", "skyscraper", "metropolis", "город", "небоскреб", "мегаполис", "улиц")):
        return "cyber_city"
    if any(w in low for w in ("aurora", "northern lights", "сияние", "северное сияние")):
        return "night_neon"
    if any(w in low for w in ("sunset", "dusk", "закат", "вечер")):
        return "sunset"
    if any(w in low for w in ("night", "neon", "moon", "cyberpunk", "ночь", "ночн", "неон", "лун")):
        return "night_neon"
    if any(w in low for w in ("snow", "winter", "frost", "зима", "зимн", "снег")):
        return "winter_snow"
    if any(w in low for w in ("forest", "woods", "lake", "meadow", "лес", "озер", "природ")):
        return "forest_day"
    if any(w in low for w in ("dark studio", "luxury", "espresso", "темн", "черн", "мрачн")):
        return "dark_luxury"
    return None


def detect_prefabs_from_prompt(prompt: str) -> list[dict[str, Any]]:
    """Deterministic prompt-to-prefab detector for offline/fallback arbitrary scene composition."""
    low = (prompt or "").lower()
    prefabs: list[dict[str, Any]] = []
    if any(w in low for w in ("mug", "coffee", "tea", "cup", "кружк", "кофе", "чашк", "чай")):
        prefabs.append({"type": "mug_ceramic", "x": 0.50, "y": 0.62, "scale": 1.15, "steam": True})
    if any(w in low for w in ("house", "cottage", "cabin", "дом", "избуш", "хижин")):
        prefabs.append({"type": "house_cottage", "x": 0.52, "y": 0.60, "scale": 1.0})
    if any(w in low for w in ("lantern", "lamp", "фонар", "ламп")):
        prefabs.append({"type": "lantern_glow", "x": 0.22, "y": 0.54, "scale": 1.0})
    if any(w in low for w in ("pine", "spruce", "forest", "ель", "ёлка", "сосн", "лес")):
        prefabs.append({"type": "pine_tree", "x": 0.16, "y": 0.58, "scale": 1.0})
        prefabs.append({"type": "pine_tree", "x": 0.84, "y": 0.60, "scale": 0.85})
    if any(w in low for w in ("lake", "pond", "water", "озер", "пруд", "вод")):
        prefabs.append({"type": "pond_water", "x": 0.52, "y": 0.82, "rx": 0.30, "ry": 0.075})
    if any(w in low for w in ("moon", "crescent", "лун", "месяц")):
        prefabs.append({"type": "moon_crescent", "x": 0.20, "y": 0.18, "r": 0.07})
    if any(w in low for w in ("rock", "stone", "boulder", "кам", "валун")):
        prefabs.append({"type": "stone_rock", "x": 0.78, "y": 0.74, "rx": 0.11, "ry": 0.06})
    if any(w in low for w in ("cloud", "облак", "туман")) and not any(w in low for w in ("galaxy", "nebula", "cosmos", "галактик", "туманност", "космос")):
        prefabs.append({"type": "cloud_puff", "x": 0.32, "y": 0.24})
        prefabs.append({"type": "cloud_puff", "x": 0.72, "y": 0.28, "seed": 99})
    if any(w in low for w in ("crystal", "gem", "diamond", "prism", "кристалл", "призм")):
        prefabs.append({"type": "crystal_prism", "x": 0.50, "y": 0.48, "scale": 1.1})
    if any(w in low for w in ("city", "skyline", "skyscraper", "город", "небоскреб", "мегаполис")):
        prefabs.append({"type": "city_skyline"})
    if any(w in low for w in ("aurora", "northern lights", "сияние", "северное")):
        prefabs.append({"type": "aurora_ribbon"})
    if any(w in low for w in ("galaxy", "nebula", "planet", "cosmos", "галактик", "туманност", "космос", "планет")):
        prefabs.append({"type": "galaxy_nebula"})
    if any(w in low for w in ("flower", "garden", "blossom", "цвет", "сад", "ромаш", "роз")):
        prefabs.append({"type": "flower_garden"})
    return prefabs
