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
]

_TITAN_EXPORTS = frozenset({
    "HybridResidentStreamer",
    "MoEExpertCache",
    "SpeculativeDecoder",
    "TitanPlacementPlan",
    "estimate_120b_plan",
})


def __getattr__(name: str):
    if name in _TITAN_EXPORTS:
        from . import titan_120b
        return getattr(titan_120b, name)
    if name in __all__:
        from . import packed_layers
        return getattr(packed_layers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
