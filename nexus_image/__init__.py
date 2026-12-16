"""Standalone commercial-safe visual extension & continuity addon for NexusSimple."""
from .ai_composer import (
    AI_COMPOSER_SYS_PROMPT,
    PREFAB_EXPANDERS,
    detect_environment_from_prompt,
    detect_prefabs_from_prompt,
    expand_ai_scene_spec,
)
from .rewriting_pipeline import ImageRewriteRequest, ImageRewriteResult, ImageRewritingPipeline
from .api import IMAGE_MODES, ImageModePreset, NexusImage, draw, draw_4k, edit, register_mode, resolve_image_mode
from .reference_bank import analyze_references, harmonize_image_with_references, resolve_reference_paths
from .continuity import (
    SceneAnchor,
    edit_image_region,
    estimate_pseudo_depth_and_regions,
    estimate_scene_lighting,
    extend_canvas_seamless,
    generate_micro_delta_series,
    generate_variant_frame,
    load_anchor_from_memory,
    load_rgb_image,
    raised_cosine_feather_np,
    refine_external_image,
    save_anchor_to_memory,
)
from .contracts import CriticIssue, CriticReport, ExtensionContext, HookPoint, LayerRole, MaterialSpec, SceneBuffers
from .critic import ContourCritic
from .extension import (
    HookRegistry,
    MediaProExtension,
    NexusImageExtension,
    attach_media_pro,
    attach_nexus_image,
)
from .generative_diffusion import apply_detail_micro_enhance_np, sample_cascaded_diffusion
from .heavy_bridge import (
    DEFAULT_SLAB_CACHE_DIR,
    NexusPromptEmbedCache,
    load_packed_module_slab,
    quantize_module_to_device,
    recommended_quant_bits,
    save_packed_module_slab,
    vae_micro_latent_delta,
)
from .lighting import apply_pbr_and_soft_shadows, apply_water_reflections_np, compute_shadow_value_map, diffuse_edge_locked_np
from .materials import apply_procedural_materials_np
from .micro_experts import MicroExpertRegistry, MicroRegionExpert, project_external_state_dict
from .model_profiler import ModelZooProfile, profile_nexus_image, scan_model_zoo
from .modeling import ENVIRONMENT_PRESETS, build_environment_backdrop, csg_intersect, csg_subtract, sdf_blob_np, sdf_lathe_profile_np
from .neural_prior import SpectralTexturePrior
from .photoreal import (
    apply_aerial_depth_haze,
    apply_chromatic_aberration,
    apply_photoreal_camera_optics,
    apply_photoreal_fur_coat_and_kajiya,
    build_studio_cyclorama_backdrop,
    compute_fur_flow_field,
    render_photoreal_eye_np,
)
from .render_pro import render_frame_pro, render_image_pro
from .rigs import MemoryRigBridge, RigLibrary
from .safetensors_io import read_safetensors_header, read_safetensors_tensor
from .sdf import sdf_primitive_2d_np
from .style_engine import STYLE_PRESETS, apply_style_grading_np, run_style_synthesis
from .transforms import (
    is_backdrop_layer,
    layer_pivot,
    mat4_apply_point,
    mat4_identity,
    mat4_mul,
    mat4_trs_euler,
    project_point_persp,
    resolve_layer_role,
    solve_rig_hierarchy,
)
from .video_pro import render_video_pro
from .z_image_backend import (
    DEFAULT_Z_IMAGE_DIR,
    HeavyZImageSession,
    POST_HOOKS,
    find_cuda_python,
    generate_with_z_image_turbo,
    get_heavy_zimage_session,
    release_heavy_zimage_session,
    has_inprocess_diffusers_cuda,
    register_post_hook,
)

__version__ = "0.6.8"

__all__ = [
    "ImageRewriteRequest",
    "ImageRewriteResult",
    "ImageRewritingPipeline",
    "AI_COMPOSER_SYS_PROMPT",
    "ContourCritic",
    "CriticIssue",
    "CriticReport",
    "DEFAULT_SLAB_CACHE_DIR",
    "DEFAULT_Z_IMAGE_DIR",
    "ENVIRONMENT_PRESETS",
    "ExtensionContext",
    "HeavyZImageSession",
    "HookPoint",
    "HookRegistry",
    "IMAGE_MODES",
    "ImageModePreset",
    "LayerRole",
    "MaterialSpec",
    "MediaProExtension",
    "MemoryRigBridge",
    "MicroExpertRegistry",
    "MicroRegionExpert",
    "ModelZooProfile",
    "NexusImage",
    "NexusImageExtension",
    "NexusPromptEmbedCache",
    "PREFAB_EXPANDERS",
    "RigLibrary",
    "STYLE_PRESETS",
    "SceneAnchor",
    "SceneBuffers",
    "SpectralTexturePrior",
    "apply_aerial_depth_haze",
    "apply_chromatic_aberration",
    "apply_detail_micro_enhance_np",
    "apply_pbr_and_soft_shadows",
    "apply_photoreal_camera_optics",
    "apply_photoreal_fur_coat_and_kajiya",
    "apply_procedural_materials_np",
    "apply_style_grading_np",
    "apply_water_reflections_np",
    "attach_media_pro",
    "attach_nexus_image",
    "build_environment_backdrop",
    "build_studio_cyclorama_backdrop",
    "compute_fur_flow_field",
    "compute_shadow_value_map",
    "csg_intersect",
    "csg_subtract",
    "detect_environment_from_prompt",
    "detect_prefabs_from_prompt",
    "diffuse_edge_locked_np",
    "draw",
    "draw_4k",
    "edit",
    "edit_image_region",
    "estimate_pseudo_depth_and_regions",
    "estimate_scene_lighting",
    "expand_ai_scene_spec",
    "extend_canvas_seamless",
    "find_cuda_python",
    "generate_micro_delta_series",
    "generate_variant_frame",
    "generate_with_z_image_turbo",
    "get_heavy_zimage_session",
    "release_heavy_zimage_session",
    "has_inprocess_diffusers_cuda",
    "is_backdrop_layer",
    "layer_pivot",
    "load_anchor_from_memory",
    "load_packed_module_slab",
    "load_rgb_image",
    "mat4_apply_point",
    "mat4_identity",
    "mat4_mul",
    "mat4_trs_euler",
    "profile_nexus_image",
    "project_external_state_dict",
    "project_point_persp",
    "quantize_module_to_device",
    "raised_cosine_feather_np",
    "read_safetensors_header",
    "read_safetensors_tensor",
    "recommended_quant_bits",
    "refine_external_image",
    "render_frame_pro",
    "render_image_pro",
    "render_photoreal_eye_np",
    "render_video_pro",
    "resolve_layer_role",
    "run_style_synthesis",
    "sample_cascaded_diffusion",
    "save_anchor_to_memory",
    "save_packed_module_slab",
    "scan_model_zoo",
    "sdf_blob_np",
    "sdf_lathe_profile_np",
    "sdf_primitive_2d_np",
    "solve_rig_hierarchy",
    "vae_micro_latent_delta",
]
