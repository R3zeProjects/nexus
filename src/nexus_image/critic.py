"""Deterministic geometric integrity analyzer and automatic Z/hierarchy repair (Stage 1.5 Critic)."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Sequence

from nexus_simple.media.image_gen import _element_bbox_and_points

from .contracts import CriticIssue, CriticReport, LayerRole
from .transforms import expand_layer_for_stage1, is_backdrop_layer, resolve_layer_role


def _bbox_contains_center(outer: list[float], inner_center: list[float], tol: float = 4.0) -> bool:
    return (
        outer[0] - tol <= inner_center[0] <= outer[2] + tol
        and outer[1] - tol <= inner_center[1] <= outer[3] + tol
    )


class ContourCritic:
    """Validates and repairs backdrop leakage, Z/draw-order inversions, and small-detail occlusion."""

    def analyze_and_repair(
        self,
        layers: Sequence[dict[str, Any]],
        width: int,
        height: int,
        *,
        auto_repair: bool = True,
    ) -> tuple[list[dict[str, Any]], CriticReport]:
        items = [deepcopy(l) for l in layers if isinstance(l, dict)]
        issues: list[CriticIssue] = []
        repaired = 0

        bboxes: list[list[float]] = []
        centers: list[list[float]] = []
        areas: list[float] = []
        roles: list[LayerRole] = []

        for idx, layer in enumerate(items):
            lid = str(layer.get("id") or layer.get("label") or f"el_{idx + 1}")
            layer["id"] = lid
            bbox, center, _ = _element_bbox_and_points(expand_layer_for_stage1(layer, width, height))
            area = max(0.0, float(bbox[2] - bbox[0]) * float(bbox[3] - bbox[1]))
            role = resolve_layer_role(layer, width, height)
            bd = is_backdrop_layer(layer, width, height) or role == LayerRole.BACKDROP
            bboxes.append(bbox)
            centers.append(center)
            areas.append(area)
            roles.append(LayerRole.BACKDROP if bd else role)

            if bd:
                if layer.get("group") or layer.get("z") is None or float(layer["z"]) > -500.0:
                    issues.append(CriticIssue(
                        kind="backdrop_3d_leak",
                        severity="repaired" if auto_repair else "warning",
                        layer_id=lid,
                        message="Full-canvas backdrop/gradient stripped from 3D object groups and moved behind foreground.",
                    ))
                    if auto_repair:
                        layer.pop("group", None)
                        layer["z"] = -1000.0 + idx * 0.01
                        repaired += 1
                continue

            if layer.get("z") is None:
                layer["z"] = 10.0 + idx * 0.1

            if center[0] < -width * 0.15 or center[0] > width * 1.15 or center[1] < -height * 0.15 or center[1] > height * 1.15:
                issues.append(CriticIssue(
                    kind="out_of_bounds",
                    severity="repaired" if auto_repair else "warning",
                    layer_id=lid,
                    message=f"Layer center {center} lies outside canvas {width}x{height}.",
                ))
                if auto_repair:
                    tr = dict(layer.get("transform") or {})
                    tr["tx"] = float(tr.get("tx", 0.0)) + (min(max(center[0], 16.0), float(width - 16)) - center[0])
                    tr["ty"] = float(tr.get("ty", 0.0)) + (min(max(center[1], 16.0), float(height - 16)) - center[1])
                    layer["transform"] = tr
                    repaired += 1

            # Celestial Safe Zone Guard: keep moons, crescents & suns cleanly in upper sky away from hero silhouettes/ground
            op_low = str(layer.get("op") or layer.get("type") or "").strip().lower()
            is_celestial = (
                op_low == "crescent"
                or any(tok in lid.lower() for tok in ("moon", "crescent", "sun_orb"))
            ) and ("reflect" not in lid.lower()) and ("planet" not in lid.lower())
            if is_celestial and center[1] > height * 0.34:
                issues.append(CriticIssue(
                    kind="celestial_overlap",
                    severity="repaired" if auto_repair else "warning",
                    layer_id=lid,
                    message=f"Celestial body '{lid}' placed too low at y={center[1]:.1f}/{height}; lifted to safe upper sky.",
                ))
                if auto_repair:
                    target_y = round(height * 0.18, 2)
                    target_x = float(center[0])
                    if 0.35 * width <= target_x <= 0.65 * width:
                        target_x = round(width * 0.20, 2)
                    if "cy" in layer:
                        layer["cy"] = target_y
                        layer["cx"] = target_x
                    else:
                        tr = dict(layer.get("transform") or {})
                        tr["tx"] = float(tr.get("tx", 0.0)) + (target_x - center[0])
                        tr["ty"] = float(tr.get("ty", 0.0)) + (target_y - center[1])
                        layer["transform"] = tr
                    layer["z"] = min(float(layer.get("z", -10.0)), -20.0)
                    centers[-1] = [target_x, target_y]
                    repaired += 1

        n = len(items)
        for i in range(n):
            if roles[i] in (LayerRole.BACKDROP, LayerRole.BODY, LayerRole.MARKING):
                continue
            zi = float(items[i].get("z", 10.0))
            for j in range(n):
                if i == j or roles[j] != LayerRole.BODY:
                    continue
                if areas[j] > max(areas[i] * 2.5, 400.0) and _bbox_contains_center(bboxes[j], centers[i]):
                    zj = float(items[j].get("z", 10.0))
                    if (zj > zi) or (zj == zi and j > i):
                        issues.append(CriticIssue(
                            kind="z_occlusion",
                            severity="repaired" if auto_repair else "critical",
                            layer_id=items[i]["id"],
                            related_id=items[j]["id"],
                            message=f"Detail '{items[i]['id']}' (z={zi}) occluded by '{items[j]['id']}' (z={zj}).",
                        ))
                        if auto_repair:
                            items[i]["z"] = round(zj + 2.0, 2)
                            zi = float(items[i]["z"])
                            repaired += 1

        if auto_repair:
            indexed = sorted(enumerate(items), key=lambda p: (float(p[1].get("z", 10.0)), p[0]))
            if [p[0] for p in indexed] != list(range(len(items))):
                items = [p[1] for p in indexed]
                issues.append(CriticIssue(
                    kind="z_order_resorted",
                    severity="repaired",
                    layer_id="*",
                    message="Re-ordered draw list to strictly honor back-to-front Z coordinates.",
                ))
                repaired += 1

        critical_left = sum(1 for iss in issues if iss.severity == "critical")
        warn_left = sum(1 for iss in issues if iss.severity == "warning")
        score = max(0.0, round(1.0 - 0.25 * critical_left - 0.08 * warn_left - 0.015 * repaired, 3))
        hint = "; ".join(iss.message for iss in issues[:4]) if issues else ""
        return items, CriticReport(score=score, issues=issues, repaired_count=repaired, repair_hint=hint)
