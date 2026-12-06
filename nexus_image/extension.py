"""MediaProExtension: pluggable extension connecting NexusMemory + RigLibrary + Critic + Pro 3D/Diffusion Renderer."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any

from nexus_simple.media.runner import _recover_truncated_blueprint, _sanitize_json_text
from nexus_simple.runtimes.agent_modes import ToolSpec

from .ai_composer import (
    AI_COMPOSER_SYS_PROMPT,
    PREFAB_EXPANDERS,
    detect_environment_from_prompt,
    detect_prefabs_from_prompt,
    expand_ai_scene_spec,
)
from .continuity import (
    SceneAnchor,
    edit_image_region,
    extend_canvas_seamless,
    generate_micro_delta_series,
    generate_variant_frame,
    load_anchor_from_memory,
    refine_external_image,
    save_anchor_to_memory,
)
from .contracts import ExtensionContext, HookCallback, HookPoint
from .critic import ContourCritic
from .micro_experts import MicroExpertRegistry
from .model_profiler import ModelZooProfile, profile_nexus_image
from .z_image_backend import DEFAULT_Z_IMAGE_DIR, generate_with_z_image_turbo
from .render_pro import render_image_pro
from .rigs import MemoryRigBridge, RigLibrary, _extract_param_hints_from_text
from .video_pro import _infer_default_motions, render_video_pro

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)

_PLANNER_SYS_PROMPT = (
    "You are an autonomous 3D AI Scene Planner driving a CSG/Lathe/Metaball/PBR + Diffusion engine.\n"
    "Output STRICT JSON (no markdown/prose) combining:\n"
    "1) 'environment': 'studio'|'dark_luxury'|'sunset'|'night_neon'|'cyber_city'|'cosmos'|'forest_day'|'winter_snow'\n"
    "2) 'rig': null by default! ONLY set 'rig' ('cat_sitting'|'fox_sitting'|'owl_perched'|'robot_mascot'|'tree_oak') if the user explicitly asks for that animal/robot/tree.\n"
    "3) 'prefabs': list of 3D prop objects among: mug_ceramic, house_cottage, lantern_glow, pine_tree, pond_water, moon_crescent, stone_rock, crystal_prism, city_skyline, aurora_ribbon, galaxy_nebula, flower_garden.\n"
    "4) 'layers': custom 3D modeling shapes in normalized [0..1] coords using lathe, superellipse, torus, cone, arch, blob, crescent, bezier, polygon, ellipse, circle, rounded_rect\n"
    "   with rich PBR 'material' ('fur','feather','snow','wood','stone','metal','chrome','gold','ceramic','glass','water','fabric','foliage','cloud','emissive','gloss')\n"
    "   and optional 'csg':'subtract' inside a 'group'.\n"
    'Example schema: {"environment":"dark_luxury","rig":null,"params":{},"prefabs":[{"type":"mug_ceramic","x":0.5,"y":0.62,"scale":1.1}],"layers":[]}\n'
    "Use remembered scene context cleanly when user asks to modify or continue a previous scene!"
)


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    cleaned = _sanitize_json_text(raw)
    if not cleaned:
        return None
    for cand in ([m.group(1) for m in _JSON_BLOCK_RE.finditer(cleaned)] + [cleaned]):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(cleaned[s : e + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return _recover_truncated_blueprint(cleaned, is_video=False)


class HookRegistry:
    """Lifecycle hook dispatcher for modular stage plugins."""

    def __init__(self) -> None:
        self._hooks: dict[HookPoint, list[HookCallback]] = {hp: [] for hp in HookPoint}

    def register(self, hook: HookPoint, fn: HookCallback) -> None:
        self._hooks[hook].append(fn)

    def emit(self, hook: HookPoint, ctx: ExtensionContext) -> None:
        for fn in self._hooks[hook]:
            fn(ctx)


class NexusImageExtension:
    """NexusExtension delivering 3-Phase Generation, Region Micro-Experts, StyleEngine & Zero-Rerender Visual Continuity."""

    name = "nexus_image"
    version = "0.2.0"

    def __init__(self) -> None:
        self.memory: Any | None = None
        self.hooks = HookRegistry()
        self.bridge = MemoryRigBridge()
        self.critic = ContourCritic()
        self.expert_registry = MicroExpertRegistry()

    def attach(self, memory: Any) -> "NexusImageExtension":
        self.memory = memory
        self.expert_registry.memory = memory
        for attr in ("nexus_image", "media_pro"):
            try:
                setattr(memory, attr, self)
            except Exception:
                pass
        return self

    def register_region_expert(self, region: str, checkpoint_path: str | Path, *, strength: float = 0.72) -> None:
        """Bind an external PyTorch `.pt`, `.npz`, or compressed `.rnc` neural weight pack to a scene region."""
        self.expert_registry.register_external(region, checkpoint_path, strength=strength)

    def detach(self) -> None:
        if self.memory is not None:
            for attr in ("nexus_image", "media_pro"):
                try:
                    if getattr(self.memory, attr, None) is self:
                        setattr(self.memory, attr, None)
                except Exception:
                    pass
        self.memory = None

    def _query_llm_plan(
        self,
        prompt: str,
        width: int,
        height: int,
        last_scene: dict[str, Any] | None,
        ctx: ExtensionContext,
    ) -> dict[str, Any] | None:
        llm = getattr(self.memory, "llm", None) if self.memory is not None else None
        if llm is None:
            return None
        mem_snippet = f"\nPrevious remembered scene in NexusMemory: {json.dumps(last_scene, ensure_ascii=False)}\n" if last_scene else ""
        user_msg = (
            f"Canvas: {width}x{height}.{mem_snippet}"
            f"User request: {prompt}\n"
            "Return strict JSON blueprint (prefer 'rig' + 'params' if subject fits cat_sitting/fox_sitting/robot_mascot/tree_oak)."
        )
        try:
            reply = llm.chat(_PLANNER_SYS_PROMPT, user_msg)
            parsed = _extract_json_obj(getattr(reply, "text", str(reply)))
            if parsed is None:
                ctx.metadata["llm_fallback_reason"] = "unparseable_json"
            return parsed
        except Exception as exc:
            ctx.metadata["llm_fallback_reason"] = f"{type(exc).__name__}: {exc}"
            return None

    def plan_scene(
        self,
        prompt: str = "",
        *,
        spec: dict[str, Any] | None = None,
        width: int = 480,
        height: int = 480,
        use_llm: bool = True,
    ) -> ExtensionContext:
        """Resolve scene spec via Memory Recall + LLM Semantic Delta/Custom Plan + Curated Rig Instantiation."""
        ctx = ExtensionContext(prompt=prompt, width=width, height=height)
        self.hooks.emit(HookPoint.BEFORE_PLAN, ctx)

        if spec is not None:
            ctx.spec = {**deepcopy(spec), "width": spec.get("width", width), "height": spec.get("height", height)}
            self.hooks.emit(HookPoint.AFTER_PLAN, ctx)
            return ctx

        hints = self.bridge.recall(self.memory, prompt)
        ctx.memory_hints = hints
        last_scene = hints.get("last_scene") if isinstance(hints.get("last_scene"), dict) else None
        detected_prefabs = detect_prefabs_from_prompt(prompt)
        detected_env = detect_environment_from_prompt(prompt)
        low_p = (prompt or "").lower()
        is_followup = bool(
            last_scene and not detected_prefabs and hints.get("detected_rig") is None
            and any(w in low_p for w in ("now", "also", "add", "tilt", "turn", "make", "change", "collar", "eye", "теперь", "добав", "поверн", "сдела", "измен", "глаз", "ошейник"))
        )
        detected_rig = hints.get("detected_rig") or (last_scene.get("rig") if is_followup and last_scene else None)
        base_params: dict[str, Any] = deepcopy(last_scene.get("rig_params") or {}) if (last_scene and detected_rig == last_scene.get("rig")) else {}
        base_params.update(hints.get("prompt_hints") or {})

        llm_obj = self._query_llm_plan(prompt, width, height, last_scene, ctx) if use_llm else None
        if isinstance(llm_obj, dict) and detected_prefabs and not hints.get("detected_rig") and not is_followup:
            llm_obj = {**llm_obj, "rig": None}

        if isinstance(llm_obj, dict) and llm_obj.get("rig"):
            merged = {**base_params, **(llm_obj.get("params") if isinstance(llm_obj.get("params"), dict) else {}), **(hints.get("prompt_hints") or {})}
            resolved = RigLibrary.instantiate(str(llm_obj["rig"]).strip().lower(), width=width, height=height, params=merged)
            if llm_obj.get("environment") or detected_env:
                resolved["environment"] = llm_obj.get("environment") or detected_env
            # Keep clean recognized prefabs alongside a curated hero rig; suppress ad-hoc LLM overlay circles
            if detected_prefabs:
                resolved["layers"].extend(expand_ai_scene_spec({"prefabs": detected_prefabs, "rig": llm_obj["rig"]}, width=width, height=height)["layers"])
            elif llm_obj.get("prefabs"):
                resolved["layers"].extend(expand_ai_scene_spec({"prefabs": llm_obj.get("prefabs"), "rig": llm_obj["rig"]}, width=width, height=height)["layers"])
            ctx.spec = resolved
            ctx.metadata["planner"] = "hybrid_llm_rig"
        elif isinstance(llm_obj, dict) and (llm_obj.get("prefabs") or llm_obj.get("layers") or llm_obj.get("elements")):
            if detected_prefabs:
                det_types = {str(p.get("type") or "").lower() for p in detected_prefabs}
                extra_llm = [
                    p for p in (llm_obj.get("prefabs") or [])
                    if isinstance(p, dict) and str(p.get("type") or p.get("prefab") or "").lower() not in det_types
                    and not ("galaxy_nebula" in det_types and str(p.get("type") or "").lower() == "moon_crescent")
                ]
                # Prefer curated procedural prefabs over erratic 8B LLM overlay geometry
                llm_obj = {"environment": detected_env or llm_obj.get("environment"), "prefabs": list(detected_prefabs) + extra_llm}
            ctx.spec = expand_ai_scene_spec(llm_obj, width=width, height=height, default_env=detected_env or "studio")
            ctx.metadata["planner"] = "ai_open_composer"
        elif detected_prefabs and (detected_rig is None or hints.get("detected_rig") is None):
            ctx.spec = expand_ai_scene_spec(
                {"environment": detected_env or "studio", "prefabs": detected_prefabs},
                width=width,
                height=height,
            )
            ctx.metadata["planner"] = "prefab_scene_composer"
        else:
            resolved = RigLibrary.instantiate(detected_rig or "cat_sitting", width=width, height=height, params=base_params)
            if detected_env:
                resolved["environment"] = detected_env
            if detected_prefabs:
                resolved["layers"].extend(expand_ai_scene_spec({"prefabs": detected_prefabs}, width=width, height=height)["layers"])
            ctx.spec = resolved
            ctx.metadata["planner"] = "memory_rig_fallback"

        self.hooks.emit(HookPoint.AFTER_PLAN, ctx)
        return ctx

    def generate_image(
        self,
        prompt: str = "",
        *,
        spec: dict[str, Any] | None = None,
        output_dir: str | Path = ".",
        stem: str = "media_pro",
        width: int = 480,
        height: int = 480,
        use_llm: bool = True,
        remember: bool = True,
        render_quality: str = "generative",
        save_trajectory: bool = False,
        save_phases: bool = False,
        style: str | None = None,
        diffusion_style: str | None = None,
        diffusion_steps: int | None = None,
        diffusion_strength: float | None = None,
        diffusion_sampler: str | None = None,
        cfg_scale: float | None = None,
        backend: str = "procedural",
        model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Generate an image via local neural Z-Image-Turbo GPU pipeline (`backend='z_image_turbo'`) or 3-phase SDF renderer."""
        b_mode = (backend or "procedural").strip().lower()
        if b_mode in ("z_image_turbo", "neural", "cuda", "diffusers") and prompt:
            out_p = Path(output_dir) / f"{stem}.png"
            steps_n = int(diffusion_steps if diffusion_steps is not None else 9)
            res = generate_with_z_image_turbo(
                prompt,
                model_dir=model_dir,
                output_path=out_p,
                width=int(width),
                height=int(height),
                steps=steps_n,
                guidance_scale=float(cfg_scale if cfg_scale is not None else 0.0),
                seed=int(seed),
            )
            if remember and self.memory is not None:
                save_anchor_to_memory(
                    self.memory,
                    SceneAnchor(
                        anchor_id=str(res.get("anchor_id") or "active"),
                        image_path=str(res.get("image_path") or ""),
                        width=int(res["width"]),
                        height=int(res["height"]),
                        seed=int(seed),
                        style=str(style or "photoreal_film"),
                    ),
                )
            return res
        ctx = self.plan_scene(prompt, spec=spec, width=width, height=height, use_llm=use_llm)
        ctx.spec["render_quality"] = render_quality if spec is None else spec.get("render_quality", render_quality)
        if style:
            ctx.spec["style"] = str(style)
        if save_phases:
            ctx.spec["save_phases"] = True
        if diffusion_style or diffusion_steps is not None or diffusion_strength is not None or diffusion_sampler or cfg_scale is not None:
            d_cfg = dict(ctx.spec.get("diffusion") or {"enabled": True})
            if diffusion_style:
                d_cfg["style"] = diffusion_style
            if diffusion_steps is not None:
                d_cfg["steps"] = int(diffusion_steps)
                d_cfg["ddim_steps"] = int(diffusion_steps)
            if diffusion_strength is not None:
                d_cfg["strength"] = float(diffusion_strength)
                d_cfg["noise_strength"] = float(diffusion_strength)
            if diffusion_sampler:
                d_cfg["sampler"] = str(diffusion_sampler)
            if cfg_scale is not None:
                d_cfg["cfg_scale"] = float(cfg_scale)
            ctx.spec["diffusion"] = d_cfg

        self.hooks.emit(HookPoint.BEFORE_CONTOUR, ctx)
        res = render_image_pro(
            ctx.spec,
            output_dir=output_dir,
            stem=stem,
            critic=self.critic,
            save_trajectory=save_trajectory,
            memory=self.memory,
            expert_registry=self.expert_registry,
        )
        ctx.result = res
        ctx.metadata["planner"] = ctx.metadata.get("planner", "direct_spec")
        res["planner"] = ctx.metadata["planner"]
        self.hooks.emit(HookPoint.AFTER_RENDER, ctx)

        if remember and self.memory is not None:
            self.bridge.save_scene(self.memory, ctx)
            save_anchor_to_memory(
                self.memory,
                SceneAnchor(
                    anchor_id=str(res.get("anchor_id") or "active"),
                    image_path=str(res.get("image_path") or ""),
                    width=int(ctx.spec.get("width", width)),
                    height=int(ctx.spec.get("height", height)),
                    seed=int((ctx.spec.get("diffusion") or {}).get("seed", 42)),
                    rig=ctx.spec.get("rig"),
                    rig_params=dict(ctx.spec.get("rig_params") or {}),
                    environment=str(ctx.spec.get("environment") or "studio"),
                    style=str((res.get("diffusion") or {}).get("style") or style or "photoreal_film"),
                    spec=deepcopy(ctx.spec),
                ),
            )
        return res

    def edit_region(
        self,
        base_image: str | Path | Any | None = None,
        *,
        anchor_id: str = "active",
        prompt: str = "",
        output_dir: str | Path = ".",
        stem: str = "edited_region",
        mask=None,
        bbox: list[float] | tuple[float, ...] | None = None,
        region: str | None = None,
        patch_layers: list[dict[str, Any]] | None = None,
        patch_prefabs: list[dict[str, Any]] | None = None,
        style: str | None = None,
        seed: int = 42,
        remember: bool = True,
    ) -> dict[str, Any]:
        """Modify ONLY a target region/mask of an image (ours or external) while freezing untouched pixels."""
        src = base_image
        if src is None and self.memory is not None:
            anc = load_anchor_from_memory(self.memory, anchor_id)
            if anc and anc.image_path:
                src = anc.image_path
        if src is None:
            raise ValueError("base_image is required when no active SceneAnchor is stored in NexusMemory")
        out_path = Path(output_dir) / f"{stem}.png"
        res = edit_image_region(
            src,
            prompt=prompt,
            output_path=out_path,
            mask=mask,
            bbox=bbox,
            region=region,
            patch_layers=patch_layers,
            patch_prefabs=patch_prefabs,
            style=style,
            memory=self.memory,
            expert_registry=self.expert_registry,
            seed=seed,
        )
        if remember and self.memory is not None and res.get("image_path"):
            prev = load_anchor_from_memory(self.memory, anchor_id)
            if prev is not None:
                prev.image_path = str(res["image_path"])
                save_anchor_to_memory(self.memory, prev)
        return res

    def extend_canvas(
        self,
        base_image: str | Path | Any | None = None,
        *,
        anchor_id: str = "active",
        direction: str = "right",
        expand_ratio: float = 0.5,
        expand_px: int | None = None,
        prompt: str = "",
        output_dir: str | Path = ".",
        stem: str = "extended_canvas",
        style: str | None = None,
        seed: int = 42,
        remember: bool = True,
    ) -> dict[str, Any]:
        """Seamlessly continue an existing image left/right/up/down without re-rolling original pixels."""
        src = base_image
        if src is None and self.memory is not None:
            anc = load_anchor_from_memory(self.memory, anchor_id)
            if anc and anc.image_path:
                src = anc.image_path
        if src is None:
            raise ValueError("base_image is required when no active SceneAnchor is stored in NexusMemory")
        out_path = Path(output_dir) / f"{stem}.png"
        res = extend_canvas_seamless(
            src,
            direction=direction,
            expand_ratio=expand_ratio,
            expand_px=expand_px,
            prompt=prompt,
            output_path=out_path,
            style=style,
            memory=self.memory,
            expert_registry=self.expert_registry,
            seed=seed,
        )
        if remember and self.memory is not None and res.get("image_path"):
            prev = load_anchor_from_memory(self.memory, anchor_id) or SceneAnchor(anchor_id=anchor_id)
            prev.image_path = str(res["image_path"])
            prev.width, prev.height = int(res["new_size"][0]), int(res["new_size"][1])
            save_anchor_to_memory(self.memory, prev)
        return res

    def continue_series(
        self,
        prompt: str = "",
        *,
        anchor_id: str = "active",
        output_dir: str | Path = ".",
        stem: str = "series_next",
        environment: str | None = None,
        param_updates: dict[str, Any] | None = None,
        style: str | None = None,
        use_llm: bool = False,
    ) -> dict[str, Any]:
        """Generate a consistent follow-up frame locking character traits, seed, style & priors from NexusMemory."""
        anc = load_anchor_from_memory(self.memory, anchor_id)
        if anc is None:
            return self.generate_image(prompt=prompt, output_dir=output_dir, stem=stem, style=style, use_llm=use_llm)
        merged_params = dict(anc.rig_params)
        merged_params.update(_extract_param_hints_from_text(prompt))
        if param_updates:
            merged_params.update(param_updates)
        merged_params.setdefault("seed", anc.seed)

        new_spec = deepcopy(anc.spec) if anc.spec else {}
        if anc.rig:
            new_spec = RigLibrary.instantiate(anc.rig, width=anc.width, height=anc.height, params=merged_params)
        new_spec["environment"] = environment or detect_environment_from_prompt(prompt) or anc.environment
        new_spec["style"] = style or anc.style
        if new_spec.get("diffusion") and isinstance(new_spec["diffusion"], dict):
            new_spec["diffusion"]["seed"] = anc.seed
        else:
            new_spec["diffusion"] = {"enabled": True, "seed": anc.seed, "sampler": "heun", "steps": 12}

        return self.generate_image(
            prompt=prompt,
            spec=new_spec,
            output_dir=output_dir,
            stem=stem,
            width=anc.width,
            height=anc.height,
            style=new_spec["style"],
            use_llm=False,
            remember=True,
        )

    def refine_external_image(
        self,
        external_image: str | Path | Any,
        *,
        target_regions: list[str] | tuple[str, ...] | None = None,
        style: str | None = None,
        style_blend: float = 0.55,
        output_dir: str | Path = ".",
        stem: str = "external_addon",
    ) -> dict[str, Any]:
        """Addon adapter: apply loadable MicroRegionExperts + StyleEngine over ANY external neural model output."""
        out_path = Path(output_dir) / f"{stem}.png"
        return refine_external_image(
            external_image,
            target_regions=target_regions,
            style=style,
            style_blend=style_blend,
            output_path=out_path,
            memory=self.memory,
            expert_registry=self.expert_registry,
        )

    def generate_video(
        self,
        prompt: str = "",
        *,
        spec: dict[str, Any] | None = None,
        output_dir: str | Path = ".",
        stem: str = "video_pro",
        width: int = 320,
        height: int = 320,
        fps: int = 10,
        duration_s: float = 1.4,
        video_format: str = "apng",
        bone_motions: dict[str, Any] | None = None,
        audio_contour: dict[str, Any] | None = None,
        use_llm: bool = False,
    ) -> dict[str, Any]:
        """Animate any hierarchical rig or spec using parent->child Mat4 bones and optional audio sync."""
        ctx = self.plan_scene(prompt, spec=spec, width=width, height=height, use_llm=use_llm)
        vspec = dict(ctx.spec)
        vspec["fps"] = fps
        vspec["duration_s"] = duration_s
        if bone_motions is not None:
            vspec["bone_motions"] = bone_motions
        elif "bone_motions" not in vspec:
            vspec["bone_motions"] = _infer_default_motions(
                vspec.get("layers") or (), coord_mode=str(vspec.get("coord_mode", "pixel")), h=height
            )
        res = render_video_pro(vspec, output_dir=output_dir, stem=stem, video_format=video_format, audio_contour=audio_contour)
        if self.memory is not None:
            try:
                self.memory.ingest(f"[MEDIA_PRO_VIDEO] {width}x{height} rig={vspec.get('rig')} frames={res['frame_count']} file={res['video_path']}")
            except Exception:
                pass
        return res

    def profile_models(self, models_root: str | Path = r"G:\mdels", *, fit_showcases: bool = True) -> ModelZooProfile:
        """Calibrate scheduler speed, spectral texture priors & LoRA micro-experts from an external model folder."""
        return profile_nexus_image(
            models_root,
            memory=self.memory,
            expert_registry=self.expert_registry,
            fit_showcases=fit_showcases,
        )

    def variant_frame(
        self,
        base_source: str | Path | dict[str, Any] | Any | None = None,
        *,
        anchor_id: str = "active",
        layer_deltas: dict[str, dict[str, Any]] | None = None,
        rig_param_deltas: dict[str, Any] | None = None,
        prompt: str = "",
        bbox: Any | None = None,
        region: str | None = None,
        change_strength: float = 1.0,
        detail_boost: float = 0.25,
        speed_profile: str = "turbo",
        style: str | None = None,
        output_dir: str | Path = ".",
        stem: str = "variant",
        backend: str = "procedural",
        model_dir: str | Path = DEFAULT_Z_IMAGE_DIR,
        steps: int = 9,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Produce a consistent frame with a single localized change from an anchor/image or scene delta."""
        src = base_source
        if src is None:
            anc = load_anchor_from_memory(self.memory, anchor_id)
            if anc is None or not anc.image_path:
                raise ValueError("No base_source or active anchor found in NexusMemory")
            src = anc
        out_p = Path(output_dir) / f"{stem}.png"
        b_mode = (backend or "procedural").strip().lower()
        if b_mode in ("z_image_turbo", "neural", "cuda", "diffusers") and not isinstance(src, dict):
            img_in = src.image_path if isinstance(src, SceneAnchor) else src
            res = generate_with_z_image_turbo(
                prompt or "subtle photorealistic refinement",
                model_dir=model_dir,
                output_path=out_p,
                steps=int(steps),
                seed=int(seed),
                base_image=img_in,
                bbox=bbox,
                strength=float(change_strength),
            )
            return res
        return generate_variant_frame(
            src,
            layer_deltas=layer_deltas,
            rig_param_deltas=rig_param_deltas,
            prompt=prompt,
            bbox=bbox,
            region=region,
            change_strength=change_strength,
            detail_boost=detail_boost,
            speed_profile=speed_profile,
            style=style,
            output_path=out_p,
            memory=self.memory,
            expert_registry=self.expert_registry,
        )

    def tools(self, output_dir: str | Path = "nexus_media_out") -> list[ToolSpec]:
        """Return ToolSpec definitions pluggable directly into NexusMemory.ask_with_tools()."""
        out_root = Path(output_dir)

        def _tool_image(prompt: str = "", stem: str = "pro_img", width: int = 480, height: int = 480) -> dict[str, Any]:
            return self.generate_image(prompt=prompt, output_dir=out_root, stem=stem, width=int(width), height=int(height))

        def _tool_video(prompt: str = "", stem: str = "pro_vid", width: int = 320, height: int = 320, duration_s: float = 1.2) -> dict[str, Any]:
            return self.generate_video(prompt=prompt, output_dir=out_root, stem=stem, width=int(width), height=int(height), duration_s=float(duration_s))

        def _tool_rigs() -> list[dict[str, str]]:
            return RigLibrary.list_rigs()

        def _tool_edit(base_image: str = "", prompt: str = "", region: str = "", stem: str = "edited") -> dict[str, Any]:
            return self.edit_region(base_image=base_image or None, prompt=prompt, region=region or None, output_dir=out_root, stem=stem)

        def _tool_extend(base_image: str = "", direction: str = "right", prompt: str = "", stem: str = "extended") -> dict[str, Any]:
            return self.extend_canvas(base_image=base_image or None, direction=direction, prompt=prompt, output_dir=out_root, stem=stem)

        def _tool_variant(base_image: str = "", prompt: str = "", region: str = "", stem: str = "variant", speed_profile: str = "turbo") -> dict[str, Any]:
            return self.variant_frame(base_source=base_image or None, prompt=prompt, region=region or None, output_dir=out_root, stem=stem, speed_profile=speed_profile)

        return [
            ToolSpec(
                name="media_pro_image",
                description="Generate 3-phase (Silhouette->Shadows->Paint+Style) image using NexusMemory recall.",
                fn=_tool_image,
                parameters={
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "stem": {"type": "string"},
                        "width": {"type": "integer"},
                        "height": {"type": "integer"},
                    },
                    "required": ["prompt"],
                },
            ),
            ToolSpec(
                name="nexus_image_edit_region",
                description="Modify only a specific region or mask on an existing image without re-rendering untouched pixels.",
                fn=_tool_edit,
                parameters={
                    "type": "object",
                    "properties": {
                        "base_image": {"type": "string"},
                        "prompt": {"type": "string"},
                        "region": {"type": "string"},
                        "stem": {"type": "string"},
                    },
                    "required": ["prompt"],
                },
            ),
            ToolSpec(
                name="nexus_image_extend_canvas",
                description="Seamlessly continue an existing image left/right/up/down without re-rolling original pixels.",
                fn=_tool_extend,
                parameters={
                    "type": "object",
                    "properties": {
                        "base_image": {"type": "string"},
                        "direction": {"type": "string"},
                        "prompt": {"type": "string"},
                        "stem": {"type": "string"},
                    },
                },
            ),
            ToolSpec(
                name="nexus_image_variant_frame",
                description="Create a consistent variant frame with one small localized change at turbo speed.",
                fn=_tool_variant,
                parameters={
                    "type": "object",
                    "properties": {
                        "base_image": {"type": "string"},
                        "prompt": {"type": "string"},
                        "region": {"type": "string"},
                        "stem": {"type": "string"},
                        "speed_profile": {"type": "string"},
                    },
                },
            ),
            ToolSpec(
                name="media_pro_video",
                description="Animate hierarchical 3D rig (Mat4 parent-child bones + temporal diffusion) into APNG/AVI.",
                fn=_tool_video,
                parameters={
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "stem": {"type": "string"},
                        "width": {"type": "integer"},
                        "height": {"type": "integer"},
                        "duration_s": {"type": "number"},
                    },
                    "required": ["prompt"],
                },
            ),
            ToolSpec(
                name="media_pro_rigs",
                description="List available parametric 3D rigs and templates supported by NexusImageExtension.",
                fn=_tool_rigs,
                parameters={"type": "object", "properties": {}},
            ),
        ]


MediaProExtension = NexusImageExtension


def attach_nexus_image(memory: Any) -> NexusImageExtension:
    """One-line helper to attach NexusImageExtension cleanly to any NexusMemory host."""
    ext = NexusImageExtension()
    reg = getattr(memory, "register_extension", None)
    if callable(reg):
        reg(ext)
    else:
        ext.attach(memory)
    return ext


attach_media_pro = attach_nexus_image
