"""Universal Multi-Modal Neural Model Accelerator for nexus-simple v0.4.0.

Reduces VRAM, RAM, and SSD requirements of ANY real PyTorch neural model — across LLM,
Image DiT, Video DiT (Wan2.1 / LTX-Video / CogVideoX), Audio (MusicGen / ACE-Step),
Voice (Bark / VITS / Whisper), and 3D (Shap-E / TripoSR / DPT-MiDaS) — while preserving
near-baseline quality through:

1. Salient-Channel Outlier-Protected Quantization (``PackedLinear`` with FP16 ``outlier_cols``).
2. Modality-Aware Mixed-Precision Guarding (protecting norms, routers, patch/audio/time embedders,
   attention QKV projections, and output heads).
3. Automatic Repeating-Block Detection + ``HybridResidentStreamer`` attachment so models exceeding
   available VRAM keep hot blocks resident on GPU and async double-buffer remaining blocks from
   page-locked host RAM over PCIe.
4. Universal 4KB-aligned ``.nxsb`` Slab Persistence & Zero-Copy ``PinnedBusStreamer`` Loading.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from .bus_io import MappedSlab, PinnedBusStreamer, write_aligned_slab
from .packed_layers import (
    PackedEmbedding,
    PackedLinear,
    ResourceProfile,
    fuse_fp8_qkv,
    fuse_fp8_swiglu,
    has_fp8_tensor_cores,
    module_tensor_bytes,
    parse_spec,
    weight_outlier_ratio,
)
from .titan_120b import HybridResidentStreamer

UNIVERSAL_SENSITIVE_PATTERNS: tuple[str, ...] = (
    "attn",
    "to_q",
    "to_k",
    "to_v",
    "to_out",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "out_proj",
    "qkv",
    "x_embedder",
    "patch_embed",
    "time_embed",
    "t_embedder",
    "cap_embedder",
    "audio_proj",
    "text_proj",
    "final_layer",
    "proj_out",
    "lm_head",
    "vocoder",
    "nerf",
    "sdf",
)

_TORCH_TO_STORE_DTYPE: dict[str, tuple[str, str]] = {
    "torch.bfloat16": ("uint16", "bfloat16"),
    "torch.float16": ("float16", "float16"),
    "torch.float32": ("float32", "float32"),
    "torch.float64": ("float64", "float64"),
    "torch.int8": ("int8", "int8"),
    "torch.uint8": ("uint8", "uint8"),
    "torch.int16": ("int16", "int16"),
    "torch.int32": ("int32", "int32"),
    "torch.int64": ("int64", "int64"),
    "torch.bool": ("bool", "bool"),
}


def detect_repeating_blocks(model: nn.Module, *, min_blocks: int = 3) -> list[tuple[str, nn.ModuleList]]:
    """Locate repeating Transformer/DiT/Backbone ``nn.ModuleList`` stacks sorted by byte footprint."""
    found: list[tuple[int, str, nn.ModuleList]] = []
    for path, sub in model.named_modules():
        if isinstance(sub, nn.ModuleList) and len(sub) >= min_blocks:
            types = {type(ch).__name__ for ch in sub}
            if len(types) <= 2:
                b_bytes = sum(module_tensor_bytes(ch) for ch in sub)
                if b_bytes > 0:
                    found.append((b_bytes, path, sub))
    found.sort(key=lambda item: item[0], reverse=True)
    return [(path, ml) for _, path, ml in found]


def _resolve_compute_dtype(dtype_name: str, dev: torch.device) -> torch.dtype:
    req = getattr(torch, str(dtype_name), torch.bfloat16)
    if dev.type == "cuda":
        if req == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            return torch.float16
        return req
    if req in (torch.float16, torch.bfloat16):
        return torch.bfloat16
    return torch.float32


def _is_fragile_head_or_router(full_name: str, child: nn.Linear) -> bool:
    low = full_name.lower()
    leaf = low.rsplit(".", 1)[-1]
    if child.out_features <= 256 and (leaf in ("gate", "router", "classifier") or "router" in low):
        return True
    if child.out_features <= 16:
        return True
    return False


def accelerate_neural_model(
    model: nn.Module,
    spec: str | ResourceProfile = "ultra:hq",
    *,
    max_vram_gb: float | None = None,
    max_ram_gb: float | None = None,
    device: str | torch.device = "auto",
    sensitive_patterns: tuple[str, ...] = UNIVERSAL_SENSITIVE_PATTERNS,
    fuse_fp8: bool = True,
    attach_streamer: bool = True,
    cast_non_linear: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Compress and optionally stream ANY PyTorch neural model with near-baseline quality preservation."""
    t0 = time.perf_counter()
    overrides: dict[str, Any] = {}
    if max_vram_gb is not None:
        overrides["max_vram_gb"] = float(max_vram_gb)
    if max_ram_gb is not None:
        overrides["max_ram_gb"] = float(max_ram_gb)
    cfg = parse_spec(spec, **overrides)

    has_cuda = bool(torch.cuda.is_available())
    if str(device) == "auto":
        t_dev = torch.device("cuda:0" if has_cuda else "cpu")
    else:
        t_dev = torch.device(device)
        if t_dev.type == "cuda" and not has_cuda:
            t_dev = torch.device("cpu")

    q_dev = t_dev if (t_dev.type == "cuda" and has_cuda) else torch.device("cpu")
    work_dt = _resolve_compute_dtype(cfg.dtype, t_dev)
    use_fp8_hw = bool(cfg.fp8_compute and t_dev.type == "cuda" and has_fp8_tensor_cores(t_dev))

    # Detach any prior streamer cleanly before re-packing
    old_streamer = getattr(model, "_nexus_streamer", None)
    if old_streamer is not None and hasattr(old_streamer, "detach"):
        old_streamer.detach()
        model._nexus_streamer = None

    raw_bytes = int(module_tensor_bytes(model))
    quantized_linear = 0
    quantized_emb = 0
    skipped_fragile = 0
    bit_hist: dict[int, int] = {2: 0, 3: 0, 4: 0, 8: 0}

    def _pack_walk(mod: nn.Module, prefix: str = "") -> None:
        nonlocal quantized_linear, quantized_emb, skipped_fragile
        for name, child in list(mod.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and child.weight.numel() >= cfg.min_numel:
                if _is_fragile_head_or_router(full_name, child):
                    skipped_fragile += 1
                    continue
                lowered = full_name.lower()
                if cfg.quant_mode == "mixed":
                    is_sens = any(pat in lowered for pat in sensitive_patterns)
                    if not is_sens and cfg.adaptive_sensitivity and cfg.sensitive_bits > cfg.quant_bits:
                        is_sens = weight_outlier_ratio(child.weight) >= cfg.sensitivity_threshold
                    bits = int(cfg.sensitive_bits if is_sens else cfg.quant_bits)
                elif cfg.quant_mode in ("fp8", "int8"):
                    bits = 8
                elif cfg.quant_mode == "int4":
                    bits = 4
                elif cfg.quant_mode == "int3":
                    bits = 3
                elif cfg.quant_mode == "int2":
                    bits = 2
                else:
                    bits = int(cfg.quant_bits)

                if bits == 8:
                    l_scheme = "fp8" if (cfg.quant_scheme == "fp8" or use_fp8_hw) else "int8"
                elif bits == 2:
                    l_scheme = "ternary5" if cfg.quant_scheme == "ternary5" else ("ternary" if cfg.quant_scheme == "ternary" else "nf2")
                elif bits == 3:
                    l_scheme = "nf3"
                else:
                    l_scheme = "nf4" if cfg.quant_scheme in ("nf2", "ternary", "ternary5", "nf3", "fp8") else cfg.quant_scheme

                orig_dev = child.weight.device
                lin_work = child.to(q_dev) if orig_dev != q_dev else child
                packed = PackedLinear.from_linear(
                    lin_work,
                    bits=bits,
                    group_size=cfg.group_size,
                    scheme=l_scheme,
                    mse_scale_opt=cfg.mse_scale_opt,
                    double_quant=cfg.double_quant,
                    fp8_compute=cfg.fp8_compute,
                    outlier_cols=0 if bits == 8 else int(cfg.outlier_cols),
                )
                # Keep packed layer on CPU momentarily if block streaming may partition layers
                if cfg.stream_blocks or (cfg.max_vram_gb is not None):
                    packed = packed.to("cpu")
                setattr(mod, name, packed)
                del lin_work, child
                quantized_linear += 1
                bit_hist[bits] = bit_hist.get(bits, 0) + 1
            elif isinstance(child, nn.Embedding) and child.weight.numel() >= max(16384, cfg.min_numel * 4):
                emb_bits = 8 if cfg.sensitive_bits >= 8 else 4
                packed_emb = PackedEmbedding.from_embedding(child, bits=emb_bits, group_size=cfg.group_size)
                if cfg.stream_blocks or (cfg.max_vram_gb is not None):
                    packed_emb = packed_emb.to("cpu")
                setattr(mod, name, packed_emb)
                del child
                quantized_emb += 1
            else:
                _pack_walk(child, full_name)

    _pack_walk(model)

    if cast_non_linear:
        for sub in model.modules():
            if isinstance(sub, (PackedLinear, PackedEmbedding)):
                continue
            for pname, param in list(sub.named_parameters(recurse=False)):
                if param is not None and param.is_floating_point() and param.dtype != work_dt:
                    param.data = param.data.to(dtype=work_dt)
            for bname, buf in list(sub.named_buffers(recurse=False)):
                if buf is not None and buf.is_floating_point() and buf.dtype == torch.float64:
                    buf.data = buf.data.to(dtype=torch.float32)

    fused_qkv = 0
    fused_swiglu = 0
    if fuse_fp8 and (cfg.quant_scheme == "fp8" or cfg.quant_mode == "fp8"):
        fused_qkv = fuse_fp8_qkv(model)
        fused_swiglu = fuse_fp8_swiglu(model)

    packed_bytes = int(module_tensor_bytes(model))

    # Determine VRAM budget and whether HybridResidentStreamer is needed
    eff_vram_gb = cfg.max_vram_gb
    if eff_vram_gb is None and t_dev.type == "cuda" and has_cuda:
        try:
            free_b, _ = torch.cuda.mem_get_info(t_dev)
            auto_cap = max(0.25, (float(free_b) / (1024.0 ** 3)) * 0.85)
            if packed_bytes > int(auto_cap * (1024 ** 3)):
                eff_vram_gb = auto_cap
        except Exception:
            pass

    needs_streamer = bool(
        attach_streamer
        and t_dev.type == "cuda"
        and (
            cfg.stream_blocks
            or (eff_vram_gb is not None and packed_bytes > int(float(eff_vram_gb) * (1024 ** 3)))
        )
    )

    streaming_active = False
    plan_dict: dict[str, Any] | None = None
    stream_blocks_path: str | None = None

    if needs_streamer:
        candidates = detect_repeating_blocks(model, min_blocks=3)
        if candidates:
            stream_blocks_path, block_list = candidates[0]
            block_ids = {id(m) for blk in block_list for m in blk.modules()}
            # Move non-block stem/embeddings/heads onto target GPU
            non_block_bytes = 0
            for sub in model.modules():
                if id(sub) in block_ids:
                    continue
                for pname, param in list(sub.named_parameters(recurse=False)):
                    if param is not None:
                        param.data = param.data.to(device=t_dev)
                        non_block_bytes += param.numel() * param.element_size()
                for bname, buf in list(sub.named_buffers(recurse=False)):
                    if buf is not None:
                        buf.data = buf.data.to(device=t_dev)
                        non_block_bytes += buf.numel() * buf.element_size()
            cap_gb = float(eff_vram_gb if eff_vram_gb is not None else 4.0)
            rem_vram_gb = max(0.0001, cap_gb - (non_block_bytes / (1024.0 ** 3)))
            ram_gb = float(cfg.max_ram_gb if cfg.max_ram_gb is not None else 24.0)
            streamer = HybridResidentStreamer(
                block_list,
                device=t_dev,
                max_vram_gb=rem_vram_gb,
                max_ram_gb=ram_gb,
                pin_host_memory=True,
            )
            model._nexus_streamer = streamer  # type: ignore[attr-defined]
            streaming_active = streamer.plan.pinned_ram_layers > 0 or streamer.plan.disk_overflow_layers > 0
            plan_dict = {
                "blocks_path": stream_blocks_path,
                "total_layers": streamer.plan.total_layers,
                "gpu_resident_layers": streamer.plan.gpu_resident_layers,
                "pinned_ram_layers": streamer.plan.pinned_ram_layers,
                "disk_overflow_layers": streamer.plan.disk_overflow_layers,
                "vram_used_gb": streamer.plan.vram_used_gb,
                "ram_used_gb": streamer.plan.ram_used_gb,
            }
        else:
            model.to(t_dev)
    else:
        model.to(t_dev)

    model.eval()
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    report = {
        "profile": cfg.name,
        "quant_mode": cfg.quant_mode,
        "quant_scheme": cfg.quant_scheme,
        "quant_bits": cfg.quant_bits,
        "sensitive_bits": cfg.sensitive_bits,
        "outlier_cols": int(cfg.outlier_cols),
        "raw_bytes": raw_bytes,
        "packed_bytes": packed_bytes,
        "compression_ratio": round(raw_bytes / max(1, packed_bytes), 3),
        "quantized_linear": quantized_linear,
        "quantized_embeddings": quantized_emb,
        "skipped_fragile_layers": skipped_fragile,
        "bit_histogram": {str(k): v for k, v in bit_hist.items() if v > 0},
        "fused_fp8_qkv": fused_qkv,
        "fused_fp8_swiglu": fused_swiglu,
        "device": str(t_dev),
        "compute_dtype": str(work_dt).replace("torch.", ""),
        "streaming": streaming_active,
        "placement_plan": plan_dict,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    model._nexus_accel_report = report  # type: ignore[attr-defined]
    return model, report


def _tensor_to_array(tensor: torch.Tensor) -> tuple[np.ndarray, str]:
    t = tensor.detach().contiguous().cpu()
    t_dt = str(t.dtype)
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy(), "bfloat16"
    if t_dt in _TORCH_TO_STORE_DTYPE:
        _, tag = _TORCH_TO_STORE_DTYPE[t_dt]
        return t.numpy(), tag
    return t.to(torch.float32).numpy(), "float32"


def _array_to_tensor(raw: Any, dtype_tag: str, *, copy: bool = True) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        t = raw
    elif copy:
        t = torch.from_numpy(np.array(raw, copy=True))
    else:
        t = torch.from_numpy(raw if raw.flags.writeable else np.array(raw, copy=True))
    if dtype_tag == "bfloat16":
        return t.view(torch.bfloat16)
    target = getattr(torch, dtype_tag, None)
    if target is not None and t.dtype != target:
        return t.to(target)
    return t


def _set_submodule(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
    parts = dotted.split(".")
    cur: Any = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    setattr(cur, parts[-1], new_mod)


def _assign_state_tensor(root: nn.Module, full_key: str, tensor: torch.Tensor) -> None:
    parts = full_key.split(".")
    cur: Any = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    leaf = parts[-1]
    if leaf in cur._parameters:
        cur._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in cur._buffers:
        cur._buffers[leaf] = tensor
    else:
        setattr(cur, leaf, tensor)


def save_universal_slab(
    model: nn.Module,
    slab_path: str | Path,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist any accelerated PyTorch model into a 4KB-aligned ``.nxsb`` zero-copy binary slab."""
    t0 = time.perf_counter()
    slab_p = Path(slab_path)
    meta_p = slab_p.with_suffix(slab_p.suffix + ".meta.json")
    tmp_slab = slab_p.with_suffix(slab_p.suffix + ".tmp")
    tmp_meta = meta_p.with_suffix(".meta.json.tmp")
    slab_p.parent.mkdir(parents=True, exist_ok=True)

    packed_linear_specs: list[dict[str, Any]] = []
    packed_emb_specs: list[dict[str, Any]] = []
    for mod_name, sub in model.named_modules():
        if isinstance(sub, PackedLinear):
            packed_linear_specs.append({
                "path": mod_name,
                "in_features": int(sub.in_features),
                "out_features": int(sub.out_features),
                "bits": int(sub.bits),
                "group_size": int(sub.group_size),
                "scheme": str(sub.scheme),
                "double_quant": bool(sub.double_quant),
                "fp8_compute": bool(sub.fp8_compute),
                "bias": sub.bias is not None,
                "outlier_cols": int(getattr(sub, "outlier_cols", 0)),
            })
        elif isinstance(sub, PackedEmbedding):
            packed_emb_specs.append({
                "path": mod_name,
                "num_embeddings": int(sub.num_embeddings),
                "embedding_dim": int(sub.embedding_dim),
                "bits": int(sub.bits),
                "padding_idx": sub.padding_idx,
                "group_size": int(sub.group_size),
            })

    arrays: dict[str, Any] = {}
    tensor_dtypes: dict[str, str] = {}
    for key, val in model.state_dict().items():
        arr, tag = _tensor_to_array(val)
        arrays[key] = arr
        tensor_dtypes[key] = tag

    write_info = write_aligned_slab(tmp_slab, arrays)
    meta = {
        "format": "nexus_universal_slab_v1",
        "packed_layers": packed_linear_specs,
        "packed_embeddings": packed_emb_specs,
        "tensor_dtypes": tensor_dtypes,
        "packed_bytes": int(module_tensor_bytes(model)),
        "extra": dict(extra_meta or {}),
    }
    tmp_meta.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp_slab, slab_p)
    os.replace(tmp_meta, meta_p)
    return {
        "slab_path": str(slab_p),
        "meta_path": str(meta_p),
        "total_bytes": int(write_info["total_bytes"]),
        "tensors": len(arrays),
        "packed_layers": len(packed_linear_specs),
        "packed_embeddings": len(packed_emb_specs),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def load_universal_slab(
    empty_model: nn.Module,
    slab_path: str | Path,
    *,
    device: str = "auto",
    use_pinned_bus: bool = True,
    io_chunk_bytes: int = 8 * 1024 * 1024,
) -> dict[str, Any]:
    """Hydrate a model skeleton directly from a 4KB-aligned ``.nxsb`` slab onto CPU or CUDA."""
    t0 = time.perf_counter()
    slab_p = Path(slab_path)
    meta_p = slab_p.with_suffix(slab_p.suffix + ".meta.json")
    if not slab_p.is_file() or not meta_p.is_file():
        raise FileNotFoundError(f"Missing universal slab or metadata: {slab_p}")

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    tensor_dtypes: dict[str, str] = meta["tensor_dtypes"]
    has_cuda = bool(torch.cuda.is_available())
    t_dev = ("cuda:0" if has_cuda else "cpu") if device == "auto" else str(device)
    if t_dev.startswith("cuda") and not has_cuda:
        t_dev = "cpu"

    with torch.device("meta"):
        for spec in meta.get("packed_layers", []):
            shell = PackedLinear(
                int(spec["in_features"]),
                int(spec["out_features"]),
                bits=int(spec["bits"]),
                bias=bool(spec["bias"]),
                group_size=int(spec["group_size"]),
                scheme=str(spec.get("scheme", "nf4")),
                double_quant=bool(spec.get("double_quant", False)),
                fp8_compute=bool(spec.get("fp8_compute", True)),
                outlier_cols=int(spec.get("outlier_cols", 0)),
            )
            _set_submodule(empty_model, str(spec["path"]), shell)
        for espec in meta.get("packed_embeddings", []):
            eshell = PackedEmbedding(
                int(espec["num_embeddings"]),
                int(espec["embedding_dim"]),
                bits=int(espec["bits"]),
                padding_idx=espec.get("padding_idx"),
                group_size=int(espec["group_size"]),
            )
            _set_submodule(empty_model, str(espec["path"]), eshell)

    if use_pinned_bus and t_dev.startswith("cuda"):
        streamer = PinnedBusStreamer(device=t_dev, chunk_bytes=int(io_chunk_bytes))
        with MappedSlab(slab_p, prefetch=False) as slab:
            for name in slab.keys():
                arr = slab.view_numpy(name, copy=True)
                cpu_t = _array_to_tensor(arr, tensor_dtypes[name], copy=False)
                nbytes = cpu_t.numel() * cpu_t.element_size()
                if nbytes >= 1_048_576 and streamer.use_pinned:
                    dev_t = streamer.stage_pinned(cpu_t).to(t_dev, non_blocking=True)
                else:
                    dev_t = cpu_t.to(t_dev)
                _assign_state_tensor(empty_model, name, dev_t)
        torch.cuda.synchronize()
    else:
        with MappedSlab(slab_p, prefetch=True) as slab:
            for name in slab.keys():
                arr = slab.view_numpy(name, copy=True)
                t = _array_to_tensor(arr, tensor_dtypes[name], copy=False).to(t_dev)
                _assign_state_tensor(empty_model, name, t)

    dev_obj = torch.device(t_dev)
    for sub in empty_model.modules():
        for bname, buf in list(sub._buffers.items()):
            if buf is not None and buf.is_meta:
                sub._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device=dev_obj)
            elif buf is not None and buf.device != dev_obj:
                sub._buffers[bname] = buf.to(dev_obj)
        for pname, param in list(sub._parameters.items()):
            if param is not None and param.device != dev_obj:
                sub._parameters[pname] = nn.Parameter(param.data.to(dev_obj), requires_grad=False)

    empty_model.eval()
    return {
        "slab_path": str(slab_p),
        "device": t_dev,
        "packed_bytes": int(module_tensor_bytes(empty_model)),
        "packed_layers": len(meta.get("packed_layers", [])),
        "packed_embeddings": len(meta.get("packed_embeddings", [])),
        "tensors": len(tensor_dtypes),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
