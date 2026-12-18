"""Typed contracts, hooks, material presets, role enums, and pipeline buffers for nexus_image."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class HookPoint(str, Enum):
    """Lifecycle stages where extensions can inspect, augment, or repair media generation."""

    BEFORE_PLAN = "before_plan"
    AFTER_PLAN = "after_plan"
    BEFORE_CONTOUR = "before_contour"
    AFTER_CONTOUR = "after_contour"
    BEFORE_SHADE = "before_shade"
    AFTER_RENDER = "after_render"


class LayerRole(str, Enum):
    """Semantic drawing roles eliminating brittle ID substring checks inside rasterizers."""

    BACKDROP = "backdrop"
    BODY = "body"
    MARKING = "marking"
    EYE_IRIS = "eye_iris"
    EYE_PUPIL = "eye_pupil"
    EYE_GLINT = "eye_glint"
    WHISKER = "whisker"
    INNER_EAR = "inner_ear"
    DETAIL = "detail"


@dataclass(frozen=True, slots=True)
class MaterialSpec:
    """Physically inspired per-layer surface parameters for commercial-safe PBR-light shading."""

    kind: str = "matte"
    roughness: float = 0.65
    specular: float = 0.12
    gloss_power: float = 18.0
    sss: float = 0.15
    advect_edge: float = 0.0

    @classmethod
    def resolve(cls, spec_or_name: Any) -> "MaterialSpec":
        if isinstance(spec_or_name, MaterialSpec):
            return spec_or_name
        if isinstance(spec_or_name, dict):
            base = cls.resolve(spec_or_name.get("kind", "matte"))
            return cls(
                kind=str(spec_or_name.get("kind", base.kind)),
                roughness=float(spec_or_name.get("roughness", base.roughness)),
                specular=float(spec_or_name.get("specular", base.specular)),
                gloss_power=float(spec_or_name.get("gloss_power", base.gloss_power)),
                sss=float(spec_or_name.get("sss", base.sss)),
                advect_edge=float(spec_or_name.get("advect_edge", base.advect_edge)),
            )
        name = str(spec_or_name or "matte").strip().lower()
        return _MATERIAL_PRESETS.get(name, cls())


_MATERIAL_PRESETS: dict[str, MaterialSpec] = {
    "fur": MaterialSpec(kind="fur", roughness=0.78, specular=0.10, gloss_power=10.0, sss=0.28, advect_edge=2.4),
    "hair": MaterialSpec(kind="fur", roughness=0.72, specular=0.16, gloss_power=14.0, sss=0.22, advect_edge=2.0),
    "gloss": MaterialSpec(kind="gloss", roughness=0.12, specular=0.78, gloss_power=54.0, sss=0.05, advect_edge=0.0),
    "ceramic": MaterialSpec(kind="ceramic", roughness=0.16, specular=0.72, gloss_power=48.0, sss=0.08, advect_edge=0.0),
    "wet": MaterialSpec(kind="wet", roughness=0.18, specular=0.65, gloss_power=42.0, sss=0.10, advect_edge=0.0),
    "water": MaterialSpec(kind="water", roughness=0.08, specular=0.90, gloss_power=64.0, sss=0.18, advect_edge=0.0),
    "glass": MaterialSpec(kind="glass", roughness=0.06, specular=0.95, gloss_power=72.0, sss=0.25, advect_edge=0.0),
    "metal": MaterialSpec(kind="metal", roughness=0.25, specular=0.85, gloss_power=48.0, sss=0.0, advect_edge=0.0),
    "chrome": MaterialSpec(kind="metal", roughness=0.12, specular=0.96, gloss_power=68.0, sss=0.0, advect_edge=0.0),
    "gold": MaterialSpec(kind="metal", roughness=0.22, specular=0.88, gloss_power=52.0, sss=0.0, advect_edge=0.0),
    "wood": MaterialSpec(kind="wood", roughness=0.58, specular=0.20, gloss_power=20.0, sss=0.04, advect_edge=0.0),
    "bark": MaterialSpec(kind="wood", roughness=0.82, specular=0.08, gloss_power=10.0, sss=0.02, advect_edge=1.0),
    "stone": MaterialSpec(kind="stone", roughness=0.86, specular=0.10, gloss_power=12.0, sss=0.0, advect_edge=1.2),
    "rock": MaterialSpec(kind="stone", roughness=0.86, specular=0.10, gloss_power=12.0, sss=0.0, advect_edge=1.2),
    "fabric": MaterialSpec(kind="fabric", roughness=0.84, specular=0.07, gloss_power=8.0, sss=0.15, advect_edge=0.8),
    "foliage": MaterialSpec(kind="foliage", roughness=0.70, specular=0.12, gloss_power=12.0, sss=0.35, advect_edge=1.8),
    "cloud": MaterialSpec(kind="cloud", roughness=0.92, specular=0.04, gloss_power=6.0, sss=0.45, advect_edge=3.2),
    "feather": MaterialSpec(kind="feather", roughness=0.62, specular=0.22, gloss_power=18.0, sss=0.22, advect_edge=1.6),
    "plumage": MaterialSpec(kind="feather", roughness=0.62, specular=0.22, gloss_power=18.0, sss=0.22, advect_edge=1.6),
    "snow": MaterialSpec(kind="snow", roughness=0.72, specular=0.26, gloss_power=24.0, sss=0.34, advect_edge=0.4),
    "emissive": MaterialSpec(kind="emissive", roughness=0.15, specular=0.40, gloss_power=32.0, sss=0.60, advect_edge=0.0),
    "neon": MaterialSpec(kind="emissive", roughness=0.12, specular=0.50, gloss_power=36.0, sss=0.75, advect_edge=0.0),
}


@dataclass(frozen=True, slots=True)
class CriticIssue:
    """Single structural or spatial integrity defect found between Stage 1 Contours and Stage 2 Shading."""

    kind: str
    severity: str  # 'info' | 'warning' | 'repaired' | 'critical'
    layer_id: str
    message: str
    related_id: str = ""


@dataclass(slots=True)
class CriticReport:
    """Summary of geometric validation and automatic Z/hierarchy repairs."""

    score: float
    issues: list[CriticIssue] = field(default_factory=list)
    repaired_count: int = 0
    repair_hint: str = ""


@dataclass(slots=True)
class SceneBuffers:
    """Typed surface and auxiliary maps built during rasterization and consumed by lighting/optics."""

    depth_raw: Any
    fg_alpha: Any
    fur_mask: Any
    roughness: Any
    specular: Any
    gloss_power: Any
    sss: Any
    eye_layers: dict[str, dict[str, Any]] = field(default_factory=dict)
    pupil_layers: dict[str, dict[str, Any]] = field(default_factory=dict)
    material_masks: dict[str, Any] = field(default_factory=dict)
    region_masks: dict[str, Any] = field(default_factory=dict)
    value_map: Any = None
    emissive_color: Any = None
    emissive_mask: Any = None
    head_xy: tuple[float, float] = (0.0, 0.0)
    torso_xy: tuple[float, float] = (0.0, 0.0)


@dataclass(slots=True)
class ExtensionContext:
    """Mutable pipeline packet passed cleanly across hook stages."""

    prompt: str = ""
    width: int = 480
    height: int = 480
    spec: dict[str, Any] = field(default_factory=dict)
    memory_hints: dict[str, Any] = field(default_factory=dict)
    critic_report: CriticReport | None = None
    result: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


HookCallback = Callable[[ExtensionContext], None]
