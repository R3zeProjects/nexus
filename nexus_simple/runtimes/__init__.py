"""Generation and compression runtimes (lazy-loads optional torch layers)."""
from __future__ import annotations

__all__ = [
    "PackedLinear",
    "PackedEmbedding",
    "pack_module",
    "module_tensor_bytes",
]


def __getattr__(name: str):
    if name in __all__:
        from . import packed_layers
        return getattr(packed_layers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
