"""Universal Neural Acceleration Bridge for Nexus Code (nexus-studio v0.5.0).

Connects every local neural model loaded by Nexus Code — across Video (Wan2.1 / LTX-Video /
CogVideoX), Audio/Music (MusicGen / ACE-Step), Voice (Bark / VITS / Whisper), and 3D
(Shap-E / TripoSR / DPT-MiDaS) — to ``nexus_simple.accelerate_neural_model``.

Philosophy: Nexus libraries NEVER degrade or replace neural models with toy substitutes;
they strictly reduce VRAM, RAM, and SSD hardware requirements using salient-channel
FP16 outlier protection (``:hq``) and 3-tier hybrid GPU/Pinned-RAM streaming while
preserving near-baseline generation quality.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Tuple

_BRIDGE_LOCK = threading.Lock()
_ACCELERATED_MODELS: Dict[str, Dict[str, Any]] = {}

_PIPELINE_SUBMODULES = (
    "transformer",
    "unet",
    "prior",
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "audio_encoder",
    "decoder",
)


def resolve_studio_spec(
    cfg: Any,
    explicit_spec: str | None = None,
    *,
    size_bytes: int = 0,
    free_vram_gb: float | None = None,
) -> str:
    """Choose a quality-preserving Nexus spec for a neural model given live free VRAM, caps, and model size."""
    raw = (explicit_spec or getattr(cfg, "image_spec", "") or "ultra:hq").strip()
    # Small models (< 180 MB, e.g. VITS / compact DPT heads) use 8-bit FP8/INT8 so zero subtle artifacts occur
    if 0 < size_bytes < 180 * 1024 * 1024 and explicit_spec is None:
        return "fp8"
    # Live free-VRAM awareness (v0.5.0): if a co-resident LLM leaves < 5 GB free, step down to nano:hq streaming
    if explicit_spec is None:
        if free_vram_gb is None:
            try:
                import torch
                if torch.cuda.is_available():
                    free_vram_gb = torch.cuda.mem_get_info(0)[0] / (1024 ** 3)
            except Exception:
                free_vram_gb = None
        if free_vram_gb is not None and free_vram_gb < 5.0 and raw.lower() not in ("nano", "nano:hq", "zero"):
            return "nano:hq"
    # Ensure low-bit profiles carry :hq outlier protection by default unless user explicitly disabled it
    low = raw.lower()
    if any(low.startswith(p) for p in ("ultra", "nano", "eco", "extreme", "titan")) and (
        ":hq" not in low and ":nohq" not in low and ":oc" not in low
    ):
        return f"{raw}:hq"
    return raw


def accelerate_studio_model(
    model_or_pipe: Any,
    cfg: Any = None,
    *,
    spec: str | None = None,
    modality: str = "general",
    model_id: str = "",
    device: str = "auto",
) -> Tuple[Any, Dict[str, Any]]:
    """Compress and VRAM-govern a PyTorch ``nn.Module`` or ``diffusers`` pipeline via ``nexus_simple``."""
    import torch
    from torch import nn
    from nexus_simple import accelerate_neural_model
    from nexus_simple.runtimes.packed_layers import module_tensor_bytes

    max_vram = getattr(cfg, "max_vram_gb", None) if cfg is not None else None
    max_ram = getattr(cfg, "max_ram_gb", None) if cfg is not None else None

    if isinstance(model_or_pipe, nn.Module):
        sz = int(module_tensor_bytes(model_or_pipe))
        eff_spec = resolve_studio_spec(cfg, spec, size_bytes=sz)
        acc_mod, rep = accelerate_neural_model(
            model_or_pipe,
            eff_spec,
            max_vram_gb=max_vram,
            max_ram_gb=max_ram,
            device=device,
        )
        summary = {
            "modality": modality,
            "model_id": model_id or type(model_or_pipe).__name__,
            "spec": eff_spec,
            "kind": "nn.Module",
            "raw_mb": round(rep["raw_bytes"] / (1024 ** 2), 2),
            "packed_mb": round(rep["packed_bytes"] / (1024 ** 2), 2),
            "compression_ratio": rep["compression_ratio"],
            "outlier_cols": rep["outlier_cols"],
            "streaming": rep["streaming"],
            "device": rep["device"],
        }
        with _BRIDGE_LOCK:
            _ACCELERATED_MODELS[summary["model_id"]] = summary
        return acc_mod, summary

    # Diffusers pipeline or composite model wrapper: accelerate heavy internal nn.Module backbones
    sub_reports: Dict[str, Any] = {}
    total_raw = 0
    total_packed = 0
    has_cuda = bool(torch.cuda.is_available())
    target_dev = ("cuda:0" if has_cuda else "cpu") if device == "auto" else str(device)

    for attr in _PIPELINE_SUBMODULES:
        sub = getattr(model_or_pipe, attr, None)
        if isinstance(sub, nn.Module):
            sz = int(module_tensor_bytes(sub))
            if sz < 2 * 1024 * 1024:
                continue
            eff_spec = resolve_studio_spec(cfg, spec, size_bytes=sz)
            _, rep = accelerate_neural_model(
                sub,
                eff_spec,
                max_vram_gb=max_vram,
                max_ram_gb=max_ram,
                device=target_dev,
            )
            sub_reports[attr] = rep
            total_raw += int(rep["raw_bytes"])
            total_packed += int(rep["packed_bytes"])

    # Enable memory-safe VAE slicing & tiling without losing pixel/audio/mesh fidelity
    vae = getattr(model_or_pipe, "vae", None)
    if isinstance(vae, nn.Module):
        if hasattr(vae, "enable_slicing"):
            try:
                vae.enable_slicing()
            except Exception:
                pass
        if hasattr(vae, "enable_tiling"):
            try:
                vae.enable_tiling()
            except Exception:
                pass
        if target_dev.startswith("cuda") and has_cuda:
            vae.to(target_dev)

    summary = {
        "modality": modality,
        "model_id": model_id or type(model_or_pipe).__name__,
        "spec": spec or getattr(cfg, "image_spec", "ultra:hq"),
        "kind": "pipeline",
        "components": list(sub_reports.keys()),
        "raw_mb": round(total_raw / (1024 ** 2), 2),
        "packed_mb": round(total_packed / (1024 ** 2), 2),
        "compression_ratio": round(total_raw / max(1, total_packed), 3) if total_raw else 1.0,
        "streaming": any(r.get("streaming") for r in sub_reports.values()),
        "device": target_dev,
    }
    with _BRIDGE_LOCK:
        _ACCELERATED_MODELS[summary["model_id"]] = summary
    return model_or_pipe, summary


def get_bridge_telemetry() -> Dict[str, Any]:
    """Return telemetry of all neural models compressed/streamed in this Studio session."""
    with _BRIDGE_LOCK:
        items = list(_ACCELERATED_MODELS.values())
    saved_mb = sum(max(0.0, float(i.get("raw_mb", 0.0)) - float(i.get("packed_mb", 0.0))) for i in items)
    return {
        "engine": "nexus-simple v0.5.0 Universal Neural Accelerator",
        "accelerated_count": len(items),
        "memory_saved_mb": round(saved_mb, 2),
        "models": items,
    }
