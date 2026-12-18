"""Generation and compression runtimes (lazy-loads optional torch layers)."""
from __future__ import annotations

__all__ = [
    "PackedLinear",
    "PackedEmbedding",
    "ResourceProfile",
    "RESOURCE_PROFILES",
    "resolve_resource_profile",
    "parse_spec",
    "format_spec",
    "pack_profile_bits",
    "register_codec",
    "list_codecs",
    "profile",
    "auto_profile",
    "pack",
    "pack_module",
    "pack_module_mixed",
    "module_tensor_bytes",
    "HybridResidentStreamer",
    "MoEExpertCache",
    "SpeculativeDecoder",
    "TitanPlacementPlan",
    "estimate_120b_plan",
    "UNIVERSAL_SENSITIVE_PATTERNS",
    "detect_repeating_blocks",
    "accelerate_neural_model",
    "save_universal_slab",
    "load_universal_slab",
    "MoEDeltaBank",
    "MoELowRankBank",
    "TieredMoECompressor",
    "DepartmentNode",
    "DepartmentEdge",
    "DepartmentGraph",
    "ResourceBudget",
    "SharedDepartmentMemory",
    "ModelInstancePool",
    "NodeExecutionResult",
    "DepartmentRunResult",
    "DepartmentRunner",
    "MIN_SAFE_RAM_RESERVE_MIB",
    "MIN_SAFE_VRAM_RESERVE_MIB",
    "CLOUD_PROVIDER_PRESETS",
    "check_runtime_headroom",
    "compute_slot_ram_cap_mib",
    "recommended_department_timeout",
    "generate_with_auto_continue",
    "extract_artifact_contract",
    "format_artifact_contract",
    "estimate_safe_instances",
    "builtin_department_templates",
    "TURBOQUANT_PROFILES",
    "LLOYD_MAX_CENTROIDS",
    "TurboQuantTensor",
    "LayerBitDecision",
    "LayerWiseTurboQuantPlan",
    "quantize_turboquant_np",
    "evaluate_quantization_metrics",
    "plan_layerwise_turboquant",
    "get_torch_turboquant",
    "GGML_BLOCK_SPECS",
    "ErpackValidationError",
    "CODEC_RAW",
    "CODEC_FIELD_DICT",
    "CODEC_RAW_ZLIB",
    "CODEC_FIELD_ZLIB",
    "ErpackWriter",
    "ErpackReader",
    "parse_gguf_full_spans",
    "ExpertTraceMetrics",
    "audit_f01_rms",
    "audit_f02_shared_scales",
    "audit_f03_affine_correction",
    "StateContractError",
    "TriGateParameters",
    "StateCheckpoint",
    "save_state_checkpoint",
    "load_state_checkpoint",
    "state_step",
    "state_rollout",
    "get_torch_state_cells",
    "LAYERWISE_GGUF_PROFILES",
    "LayerWiseGGUFTensorRule",
    "LayerWiseGGUFPlan",
    "plan_layerwise_gguf",
    "find_llama_quantize_binary",
    "build_layerwise_gguf",
]

_TITAN_EXPORTS = frozenset({
    "HybridResidentStreamer",
    "MoEExpertCache",
    "SpeculativeDecoder",
    "TitanPlacementPlan",
    "estimate_120b_plan",
})

_UNIVERSAL_EXPORTS = frozenset({
    "UNIVERSAL_SENSITIVE_PATTERNS",
    "detect_repeating_blocks",
    "accelerate_neural_model",
    "save_universal_slab",
    "load_universal_slab",
})

_MOE_COMPRESS_EXPORTS = frozenset({
    "MoEDeltaBank",
    "MoELowRankBank",
    "MoEHybridBank",
    "TieredMoECompressor",
})

_DEPARTMENT_EXPORTS = frozenset({
    "DepartmentNode",
    "DepartmentEdge",
    "DepartmentGraph",
    "ResourceBudget",
    "SharedDepartmentMemory",
    "ModelInstancePool",
    "NodeExecutionResult",
    "DepartmentRunResult",
    "DepartmentRunner",
    "MIN_SAFE_RAM_RESERVE_MIB",
    "MIN_SAFE_VRAM_RESERVE_MIB",
    "CLOUD_PROVIDER_PRESETS",
    "check_runtime_headroom",
    "compute_slot_ram_cap_mib",
    "recommended_department_timeout",
    "generate_with_auto_continue",
    "extract_artifact_contract",
    "format_artifact_contract",
    "estimate_safe_instances",
    "builtin_department_templates",
})


_TURBOQUANT_EXPORTS = frozenset({
    "TURBOQUANT_PROFILES",
    "LLOYD_MAX_CENTROIDS",
    "TurboQuantTensor",
    "LayerBitDecision",
    "LayerWiseTurboQuantPlan",
    "quantize_turboquant_np",
    "evaluate_quantization_metrics",
    "plan_layerwise_turboquant",
    "get_torch_turboquant",
})

_ERPACK_EXPORTS = frozenset({
    "GGML_BLOCK_SPECS",
    "ErpackValidationError",
    "CODEC_RAW",
    "CODEC_FIELD_DICT",
    "CODEC_RAW_ZLIB",
    "CODEC_FIELD_ZLIB",
    "ErpackWriter",
    "ErpackReader",
    "parse_gguf_full_spans",
    "ExpertTraceMetrics",
})

_FORMULA_AUDIT_EXPORTS = frozenset({
    "audit_f01_rms",
    "audit_f02_shared_scales",
    "audit_f03_affine_correction",
})

_TRIGATE_EXPORTS = frozenset({
    "StateContractError",
    "TriGateParameters",
    "StateCheckpoint",
    "save_state_checkpoint",
    "load_state_checkpoint",
    "state_step",
    "state_rollout",
    "get_torch_state_cells",
})

_GGUF_LAYERWISE_EXPORTS = frozenset({
    "LAYERWISE_GGUF_PROFILES",
    "LayerWiseGGUFTensorRule",
    "LayerWiseGGUFPlan",
    "plan_layerwise_gguf",
    "find_llama_quantize_binary",
    "build_layerwise_gguf",
})


def __getattr__(name: str):
    if name in _GGUF_LAYERWISE_EXPORTS:
        from . import gguf_layerwise
        return getattr(gguf_layerwise, name)
    if name in _ERPACK_EXPORTS:
        from . import erpack
        return getattr(erpack, name)
    if name in _FORMULA_AUDIT_EXPORTS:
        from . import formula_audit
        return getattr(formula_audit, name)
    if name in _TRIGATE_EXPORTS:
        from . import trigate_state
        return getattr(trigate_state, name)
    if name in _TURBOQUANT_EXPORTS:
        from . import turboquant
        return getattr(turboquant, name)
    if name in _DEPARTMENT_EXPORTS:
        from . import department
        return getattr(department, name)
    if name in _MOE_COMPRESS_EXPORTS:
        from . import moe_compress
        return getattr(moe_compress, name)
    if name in _TITAN_EXPORTS:
        from . import titan_120b
        return getattr(titan_120b, name)
    if name in _UNIVERSAL_EXPORTS:
        from . import universal_accelerator
        return getattr(universal_accelerator, name)
    if name in __all__:
        from . import packed_layers
        return getattr(packed_layers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
