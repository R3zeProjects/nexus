"""Generation and compression runtimes (lazy-loads optional torch layers)."""
from __future__ import annotations

__all__ = [
    "PackedLinear",
    "PackedEmbedding",
    "ResourceProfile",
    "RESOURCE_PROFILES",
    "resolve_resource_profile",
    "profile",
    "auto_profile",
    "pack",
    "pack_module",
    "pack_module_mixed",
    "module_tensor_bytes",
    "DiskPagedKVStore",
    "paged_attention_np",
]


def __getattr__(name: str):
    if name in ("DiskPagedKVStore", "paged_attention_np"):
        from . import paged_attention
        return getattr(paged_attention, name)
    if name in __all__:
        from . import packed_layers
        return getattr(packed_layers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
