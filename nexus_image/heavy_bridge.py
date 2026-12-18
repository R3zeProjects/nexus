"""NexusSimple <-> Heavy Diffusion Model Bridge (PackedLinear + MappedSlab + PinnedBusStreamer + NexusMemory).

Enables running large multi-billion-parameter diffusion models (e.g. G:\\mdels\\Z-Image-Turbo, 6.15B)
cleanly within consumer GPU VRAM (6-16 GB) and 16-32 GB system RAM without pagefile deadlocks:
1. Quantizes heavyweight nn.Linear layers to INT8 / INT4 using ``nexus_simple.runtimes.packed_layers``.
2. Persists & streams 4KB page-aligned ``.nxsb`` binary weight slabs via ``write_aligned_slab`` /
   ``MappedSlab`` / ``PinnedBusStreamer`` from ``nexus_simple.runtimes.bus_io`` so warm startups skip
   reading multi-gigabyte F32 checkpoint shards completely.
3. Caches text-encoder ``prompt_embeds`` in ``.nxsb`` slabs indexed by ``NexusMemory`` so Qwen3 (8 GB)
   is loaded only on cache misses and freed immediately before DiT inference.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from nexus_simple import NexusMemory
from nexus_simple.runtimes.bus_io import MappedSlab, PinnedBusStreamer, write_aligned_slab
# Packed layers depend on torch. Procedural rendering and the optional
# external CUDA worker do not require torch inside this Python environment.
if torch is not None:
    from nexus_simple.runtimes.packed_layers import (
        DEFAULT_GROUP_SIZE,
        PackedLinear,
        _DEFAULT_SENSITIVE_PATTERNS,
        has_fp8_tensor_cores,
        module_tensor_bytes,
        resolve_resource_profile,
        weight_outlier_ratio,
    )
else:
    # Default arguments only: all quantization methods check torch before use.
    DEFAULT_GROUP_SIZE = 64
    _DEFAULT_SENSITIVE_PATTERNS = ()

    def resolve_resource_profile(*args, **kwargs):
        raise RuntimeError("The in-process diffusion backend requires PyTorch. "
                           "Use attach_nexus_image for procedural CPU rendering.")

DEFAULT_SLAB_CACHE_DIR = Path(
    os.environ.get("NEXUS_IMAGE_CACHE_DIR")
    or str(Path.home() / ".cache" / "nexus_image" / "heavy_bridge")
)

_TORCH_TO_STORE_DTYPE = {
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


def recommended_quant_bits(vram_gb: float | None = None) -> int:
    """Choose 8-bit (near-lossless, ~6.2 GB) for >=10 GB VRAM or 4-bit (~3.3 GB) for tighter GPUs."""
    if vram_gb is None and torch is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = float(props.total_memory) / (1024.0 ** 3)
    if vram_gb is not None and vram_gb < 10.0:
        return 4
    return 8


def _tensor_to_storable_array(tensor: Any) -> tuple[Any, str]:
    if _np is None or torch is None:
        raise RuntimeError("NumPy and PyTorch are required")
    t = tensor.detach().contiguous().cpu()
    t_dtype = str(t.dtype)
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy(), "bfloat16"
    if t_dtype in _TORCH_TO_STORE_DTYPE:
        _, tag = _TORCH_TO_STORE_DTYPE[t_dtype]
        return t.numpy(), tag
    return t.to(torch.float32).numpy(), "float32"


def _stored_tensor_to_torch(raw_tensor: Any, torch_dtype_tag: str, *, copy: bool = True) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required")
    if isinstance(raw_tensor, torch.Tensor):
        t = raw_tensor
    elif copy:
        t = torch.from_numpy(_np.array(raw_tensor, copy=True))
    else:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            t = torch.from_numpy(raw_tensor)
    if torch_dtype_tag == "bfloat16":
        return t.view(torch.bfloat16)
    target_dtype = getattr(torch, torch_dtype_tag, None)
    if target_dtype is not None and t.dtype != target_dtype:
        return t.to(target_dtype)
    return t


def _set_submodule(root: Any, dotted_path: str, new_mod: Any) -> None:
    parts = dotted_path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


_FIXED_MODE_BITS = {"fp8": 8, "int8": 8, "int4": 4, "int3": 3, "int2": 2}


def _select_layer_quant_spec(
    full_name: str,
    weight: Any,
    *,
    q_mode: str,
    bits: int,
    sensitive_bits: int,
    sensitive_patterns: tuple[str, ...],
    adaptive_sensitivity: bool,
    sensitivity_threshold: float,
    quant_scheme: str,
    allow_fp8_mixed: bool,
) -> tuple[int, str, bool]:
    """Choose `(layer_bits, layer_scheme, promoted)` for one heavyweight nn.Linear layer."""
    promoted = False
    if q_mode == "mixed":
        lowered = full_name.lower()
        if any(p in lowered for p in sensitive_patterns):
            layer_bits = sensitive_bits
        elif adaptive_sensitivity and sensitive_bits > bits and weight_outlier_ratio(weight) >= sensitivity_threshold:
            layer_bits = sensitive_bits
            promoted = True
        else:
            layer_bits = bits
    else:
        layer_bits = _FIXED_MODE_BITS.get(q_mode, bits)

    if layer_bits == 8:
        use_fp8 = q_mode == "fp8" or quant_scheme == "fp8" or (q_mode == "mixed" and allow_fp8_mixed)
        layer_scheme = "fp8" if use_fp8 else "int8"
    elif layer_bits == 2:
        layer_scheme = quant_scheme if quant_scheme in ("ternary5", "ternary") else "nf2"
    elif layer_bits == 3:
        layer_scheme = "nf3"
    else:
        layer_scheme = "nf4" if quant_scheme in ("nf2", "ternary", "ternary5", "nf3", "fp8") else quant_scheme
    return layer_bits, layer_scheme, promoted


def _align_non_packed_tensors(module: Any, target_dev: Any, dtype_obj: Any) -> None:
    """Move lightweight non-packed norms/convs/embeddings and align floating dtypes."""
    if module is None:
        return
    for _, sub in list(module.named_children()):
        if not isinstance(sub, PackedLinear):
            sub.to(device=target_dev)
    for mod in module.modules():
        if isinstance(mod, PackedLinear):
            continue
        for _, param in list(mod.named_parameters(recurse=False)):
            if param.is_floating_point() and (param.dtype != dtype_obj or param.device != target_dev):
                param.data = param.data.to(device=target_dev, dtype=dtype_obj)
            elif param.device != target_dev:
                param.data = param.data.to(device=target_dev)
        for _, buf in list(mod.named_buffers(recurse=False)):
            if buf is None:
                continue
            if buf.is_floating_point() and (buf.dtype != dtype_obj or buf.device != target_dev):
                buf.data = buf.data.to(device=target_dev, dtype=dtype_obj)
            elif buf.device != target_dev:
                buf.data = buf.data.to(device=target_dev)


def quantize_module_to_device(
    module: Any,
    *,
    bits: int = 8,
    quant_mode: str = "auto",
    quant_scheme: str = "nf4",
    sensitive_bits: int = 8,
    sensitive_patterns: tuple[str, ...] = _DEFAULT_SENSITIVE_PATTERNS,
    min_numel: int = 4096,
    group_size: int = DEFAULT_GROUP_SIZE,
    mse_scale_opt: bool = True,
    double_quant: bool = False,
    adaptive_sensitivity: bool = True,
    sensitivity_threshold: float = 12.0,
    fp8_compute: bool = True,
    outlier_cols: int = 0,
    quant_device: str = "auto",
    target_device: str = "auto",
    keep_dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Quantize heavyweight ``nn.Linear`` layers via ``PackedLinear`` (int8 / fp8 / int4 / mixed / int3 / int2) with minimal peak RAM/VRAM."""
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required")
    if bits not in (2, 3, 4, 8):
        raise ValueError("bits must be 2, 3, 4, or 8")
    q_mode = (quant_mode or "auto").strip().lower()
    if q_mode == "auto":
        q_mode = "mixed" if bits in (2, 3, 4) and sensitive_bits > bits else f"int{bits}"

    t0 = time.perf_counter()
    raw_bytes = int(module_tensor_bytes(module))
    has_cuda = bool(torch.cuda.is_available())
    q_dev = (torch.device("cuda") if has_cuda else torch.device("cpu")) if quant_device == "auto" else torch.device(quant_device)
    t_dev = (torch.device("cuda") if has_cuda else torch.device("cpu")) if target_device == "auto" else torch.device(target_device)
    allow_fp8_mixed = bool(fp8_compute and t_dev.type == "cuda" and has_fp8_tensor_cores())

    dtype_obj = getattr(torch, keep_dtype)
    counts = {8: 0, 4: 0, 3: 0, 2: 0}
    replaced = 0
    adaptive_promoted = 0

    def _walk(mod: Any, prefix: str = "") -> None:
        nonlocal replaced, adaptive_promoted
        for name, child in list(mod.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and child.weight.numel() >= min_numel:
                if child.weight.device != q_dev:
                    child = child.to(q_dev)
                layer_bits, layer_scheme, promoted = _select_layer_quant_spec(
                    full_name,
                    child.weight,
                    q_mode=q_mode,
                    bits=bits,
                    sensitive_bits=sensitive_bits,
                    sensitive_patterns=sensitive_patterns,
                    adaptive_sensitivity=adaptive_sensitivity,
                    sensitivity_threshold=sensitivity_threshold,
                    quant_scheme=quant_scheme,
                    allow_fp8_mixed=allow_fp8_mixed,
                )
                if promoted:
                    adaptive_promoted += 1
                packed = PackedLinear.from_linear(
                    child,
                    bits=layer_bits,
                    group_size=group_size,
                    scheme=layer_scheme,
                    mse_scale_opt=mse_scale_opt,
                    double_quant=double_quant,
                    fp8_compute=fp8_compute,
                    outlier_cols=0 if layer_bits == 8 else int(outlier_cols),
                )
                if packed.qweight.device != t_dev:
                    packed = packed.to(t_dev)
                setattr(mod, name, packed)
                del child
                replaced += 1
                counts[layer_bits] = counts.get(layer_bits, 0) + 1
                if t_dev.type == "cpu" and has_cuda and (replaced & 31) == 0:
                    torch.cuda.empty_cache()
            else:
                _walk(child, full_name)

    _walk(module)
    _align_non_packed_tensors(module, t_dev, dtype_obj)

    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    packed_bytes = int(module_tensor_bytes(module))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "bits": int(bits),
        "quant_mode": q_mode,
        "quantized_layers": replaced,
        "quantized_8bit": counts[8],
        "quantized_4bit": counts[4],
        "quantized_3bit": counts[3],
        "quantized_2bit": counts[2],
        "outlier_cols": int(outlier_cols),
        "adaptive_promoted": adaptive_promoted,
        "double_quant": bool(double_quant),
        "group_size": int(group_size),
        "raw_bytes": raw_bytes,
        "packed_bytes": packed_bytes,
        "compression_ratio": round(raw_bytes / max(1, packed_bytes), 3),
        "elapsed_ms": elapsed_ms,
        "device": str(t_dev),
    }


def save_packed_module_slab(
    module: Any,
    slab_path: str | Path,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a packed PyTorch module's entire state dict into an aligned ``.nxsb`` MappedSlab + JSON manifest."""
    if torch is None:
        raise RuntimeError("PyTorch is required")
    t0 = time.perf_counter()
    slab_p = Path(slab_path)
    meta_p = slab_p.with_suffix(slab_p.suffix + ".meta.json")
    tmp_slab = slab_p.with_suffix(slab_p.suffix + ".tmp")
    tmp_meta = meta_p.with_suffix(".meta.json.tmp")
    slab_p.parent.mkdir(parents=True, exist_ok=True)

    packed_specs: list[dict[str, Any]] = []
    for mod_name, sub in module.named_modules():
        if isinstance(sub, PackedLinear):
            packed_specs.append({
                "path": mod_name,
                "in_features": int(sub.in_features),
                "out_features": int(sub.out_features),
                "bits": int(sub.bits),
                "group_size": int(sub.group_size),
                "scheme": str(getattr(sub, "scheme", "minmax")),
                "double_quant": bool(getattr(sub, "double_quant", False)),
                "fp8_compute": bool(getattr(sub, "fp8_compute", True)),
                "bias": sub.bias is not None,
                "outlier_cols": int(getattr(sub, "outlier_cols", 0)),
            })

    arrays: dict[str, Any] = {}
    tensor_dtypes: dict[str, str] = {}
    state = module.state_dict()
    for key, val in state.items():
        arr, tag = _tensor_to_storable_array(val)
        arrays[key] = arr
        tensor_dtypes[key] = tag

    write_info = write_aligned_slab(tmp_slab, arrays)
    meta = {
        "format": "nexus_packed_module_v2",
        "packed_layers": packed_specs,
        "tensor_dtypes": tensor_dtypes,
        "packed_bytes": int(module_tensor_bytes(module)),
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
        "packed_layers": len(packed_specs),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _assign_state_tensor(module: Any, full_key: str, tensor: Any) -> None:
    parts = full_key.split(".")
    target = module
    for p in parts[:-1]:
        target = getattr(target, p)
    leaf = parts[-1]
    if leaf in target._parameters and target._parameters[leaf] is not None or leaf in target._parameters:
        is_param = True
    else:
        is_param = False
    if is_param:
        target._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in target._buffers:
        target._buffers[leaf] = tensor
    else:
        setattr(target, leaf, tensor)


def _trim_process_ram() -> None:
    """Release freed Python heap & cold OS working-set pages immediately (v0.2.1+ RAM compression across all modes)."""
    gc.collect()
    if os.name == "nt":
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
            k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1))
        except Exception:
            pass


def slab_cache_stats(cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR) -> dict[str, Any]:
    """Inspect SSD disk usage of cached ``.nxsb`` weight slabs."""
    slabs_dir = Path(cache_dir) / "slabs"
    if not slabs_dir.is_dir():
        return {"dir": str(slabs_dir), "count": 0, "total_gb": 0.0, "files": []}
    files = []
    total = 0
    for p in sorted(slabs_dir.glob("*.nxsb")):
        sz = p.stat().st_size
        meta_p = p.with_suffix(p.suffix + ".meta.json")
        if meta_p.is_file():
            sz += meta_p.stat().st_size
        total += sz
        files.append({"name": p.name, "size_gb": round(sz / 1e9, 3), "mtime": p.stat().st_mtime})
    return {"dir": str(slabs_dir), "count": len(files), "total_gb": round(total / 1e9, 3), "files": files}


def prune_slab_cache(
    cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR,
    *,
    keep_latest: int = 2,
    keep_substrings: tuple[str, ...] = ("text_encoder",),
) -> dict[str, Any]:
    """Reclaim SSD space by removing older unused ``.nxsb`` slabs while keeping the newest/essential ones."""
    slabs_dir = Path(cache_dir) / "slabs"
    if not slabs_dir.is_dir():
        return {"removed": [], "freed_gb": 0.0}
    all_slabs = sorted(slabs_dir.glob("*.nxsb"), key=lambda p: p.stat().st_mtime, reverse=True)
    kept = 0
    removed: list[str] = []
    freed = 0
    for p in all_slabs:
        if any(s in p.name for s in keep_substrings):
            continue
        if kept < max(0, int(keep_latest)):
            kept += 1
            continue
        meta_p = p.with_suffix(p.suffix + ".meta.json")
        for target in (p, meta_p):
            if target.is_file():
                freed += target.stat().st_size
                target.unlink()
        removed.append(p.name)
    return {"removed": removed, "freed_gb": round(freed / 1e9, 3)}


def load_packed_module_slab(
    empty_module: Any,
    slab_path: str | Path,
    *,
    target_device: str = "auto",
    use_pinned_bus: bool = True,
    mmap_zero_copy: bool = False,
    io_chunk_bytes: int = 8 * 1024 * 1024,
) -> dict[str, Any]:
    """Hydrate a meta/empty model skeleton directly from a 4KB-aligned ``.nxsb`` slab onto CPU or CUDA."""
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required")
    t0 = time.perf_counter()
    slab_p = Path(slab_path)
    meta_p = slab_p.with_suffix(slab_p.suffix + ".meta.json")
    if not slab_p.is_file() or not meta_p.is_file():
        raise FileNotFoundError(f"Missing slab or metadata: {slab_p}")

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    tensor_dtypes: dict[str, str] = meta["tensor_dtypes"]
    has_cuda = bool(torch.cuda.is_available())
    if target_device == "auto":
        t_dev = "cuda" if has_cuda else "cpu"
    else:
        t_dev = str(target_device)

    # First replace PackedLinear placeholders on meta device cleanly (0 bytes RAM) so slots match slab keys
    with torch.device("meta"):
        for spec in meta.get("packed_layers", []):
            shell = PackedLinear(
                int(spec["in_features"]),
                int(spec["out_features"]),
                bits=int(spec["bits"]),
                bias=bool(spec["bias"]),
                group_size=int(spec["group_size"]),
                scheme=str(spec.get("scheme", "minmax")),
                double_quant=bool(spec.get("double_quant", False)),
                fp8_compute=bool(spec.get("fp8_compute", True)),
                outlier_cols=int(spec.get("outlier_cols", 0)),
            )
            _set_submodule(empty_module, str(spec["path"]), shell)

    io_ms_sum = 0.0
    bus_ms_sum = 0.0
    if use_pinned_bus and t_dev.startswith("cuda"):
        streamer = PinnedBusStreamer(device=t_dev, chunk_bytes=int(io_chunk_bytes))
        bytes_since_trim = 0
        with MappedSlab(slab_p, prefetch=False) as slab:
            for name in slab.keys():
                t_io0 = time.perf_counter()
                arr = slab.view_numpy(name, copy=False)
                cpu_t = _stored_tensor_to_torch(arr, tensor_dtypes[name], copy=False)
                nbytes = cpu_t.numel() * cpu_t.element_size()
                del arr
                io_ms_sum += (time.perf_counter() - t_io0) * 1000.0
                t_bus0 = time.perf_counter()
                if nbytes >= 1_048_576 and streamer.use_pinned:
                    dev_t = streamer.stage_pinned(cpu_t).to(t_dev, non_blocking=True)
                else:
                    dev_t = cpu_t.to(t_dev)
                del cpu_t
                bus_ms_sum += (time.perf_counter() - t_bus0) * 1000.0
                _assign_state_tensor(empty_module, name, dev_t)
                bytes_since_trim += nbytes
                if bytes_since_trim >= 512 * 1024 * 1024:
                    torch.cuda.synchronize()
                    _trim_process_ram()
                    bytes_since_trim = 0
        torch.cuda.synchronize()
        del streamer
        _trim_process_ram()
    elif mmap_zero_copy and t_dev == "cpu":
        slab = MappedSlab(slab_p, prefetch=False)
        empty_module._nexus_mapped_slab = slab
        for name in slab.keys():
            arr = slab.view_numpy(name, copy=False)
            t = _stored_tensor_to_torch(arr, tensor_dtypes[name], copy=False)
            _assign_state_tensor(empty_module, name, t)
    else:
        with MappedSlab(slab_p, prefetch=True) as slab:
            for name in slab.keys():
                arr = slab.view_numpy(name, copy=True)
                t = _stored_tensor_to_torch(arr, tensor_dtypes[name]).to(t_dev)
                del arr
                _assign_state_tensor(empty_module, name, t)

    # Materialize any remaining meta buffers (such as positional RoPE tables created dynamically or non-persistent)
    dev_obj = torch.device(t_dev)
    for mod in empty_module.modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.is_meta:
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device=dev_obj)
            elif buf is not None and buf.device != dev_obj:
                mod._buffers[bname] = buf.to(dev_obj)
        for pname, param in list(mod._parameters.items()):
            if param is not None and param.device != dev_obj:
                mod._parameters[pname] = nn.Parameter(param.data.to(dev_obj), requires_grad=False)

    return {
        "slab_path": str(slab_p),
        "device": t_dev,
        "packed_bytes": int(module_tensor_bytes(empty_module)),
        "packed_layers": len(meta.get("packed_layers", [])),
        "tensors": len(tensor_dtypes),
        "ssd_to_ram_ms": round(io_ms_sum, 2),
        "ram_to_vram_ms": round(bus_ms_sum, 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


class NexusPromptEmbedCache:
    """Caches text-encoder prompt embeddings in ``.nxsb`` MappedSlabs indexed in ``NexusMemory``."""

    def __init__(self, cache_dir: str | Path = DEFAULT_SLAB_CACHE_DIR) -> None:
        self.root = Path(cache_dir) / "prompts"
        self.slabs_dir = self.root / "slabs"
        self.slabs_dir.mkdir(parents=True, exist_ok=True)
        self.mem = NexusMemory(
            save_dir=str(self.root / "memory"),
            embed_provider="hash_offline",
            use_bpcn=False,
            use_vector_db=False,
        )

    @staticmethod
    def key_for(model_id: str, prompt: str, max_sequence_length: int = 512) -> str:
        raw = json.dumps([str(Path(model_id).resolve()), int(max_sequence_length), prompt], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _slab_path(self, key: str) -> Path:
        return self.slabs_dir / f"{key}.nxsb"

    def has(self, model_id: str, prompt: str, max_sequence_length: int = 512) -> bool:
        key = self.key_for(model_id, prompt, max_sequence_length)
        p = self._slab_path(key)
        return p.is_file() and p.with_suffix(".nxsb.meta.json").is_file()

    def get(self, model_id: str, prompt: str, max_sequence_length: int = 512) -> list[Any] | None:
        if torch is None:
            return None
        key = self.key_for(model_id, prompt, max_sequence_length)
        slab_p = self._slab_path(key)
        meta_p = slab_p.with_suffix(".nxsb.meta.json")
        if not slab_p.is_file() or not meta_p.is_file():
            return None
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        dtypes = meta.get("dtypes", {})
        out: list[Any] = []
        with MappedSlab(slab_p, prefetch=False) as slab:
            for i in range(int(meta.get("count", 0))):
                tkey = f"emb_{i}"
                arr = slab.view_numpy(tkey, copy=True)
                out.append(_stored_tensor_to_torch(arr, dtypes[tkey]))
        return out or None

    def put(
        self,
        model_id: str,
        prompt: str,
        embeds: list[Any],
        max_sequence_length: int = 512,
    ) -> dict[str, Any]:
        if torch is None:
            raise RuntimeError("PyTorch is required")
        key = self.key_for(model_id, prompt, max_sequence_length)
        slab_p = self._slab_path(key)
        meta_p = slab_p.with_suffix(".nxsb.meta.json")
        tmp_slab = slab_p.with_suffix(".nxsb.tmp")
        tmp_meta = meta_p.with_suffix(".meta.json.tmp")

        arrays: dict[str, Any] = {}
        dtypes: dict[str, str] = {}
        shapes: list[list[int]] = []
        for idx, t in enumerate(embeds):
            arr, tag = _tensor_to_storable_array(t)
            name = f"emb_{idx}"
            arrays[name] = arr
            dtypes[name] = tag
            shapes.append(list(t.shape))

        write_aligned_slab(tmp_slab, arrays)
        meta = {
            "key": key,
            "model_id": Path(model_id).name,
            "max_sequence_length": int(max_sequence_length),
            "count": len(embeds),
            "shapes": shapes,
            "dtypes": dtypes,
        }
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp_slab, slab_p)
        os.replace(tmp_meta, meta_p)

        self.mem.ctrl.svyaz.store.put(
            "zimage_prompt_embed",
            f"prompt:{key}",
            json.dumps({
                "key": key,
                "model": Path(model_id).name,
                "prompt": prompt[:160],
                "shapes": shapes,
                "slab": str(slab_p),
            }, ensure_ascii=False),
        )
        return {"key": key, "slab_path": str(slab_p), "shapes": shapes}

    def save_scene_context(self, image_path: str | Path, prompt: str) -> None:
        """Persist the generating scene prompt in NexusMemory keyed by resolved image path."""
        img_key = hashlib.sha256(str(Path(image_path).resolve()).encode("utf-8")).hexdigest()[:24]
        self.mem.ctrl.svyaz.store.put("nexus_scene_ctx", f"img:{img_key}", str(prompt))

    def get_scene_context(self, image_path: str | Path) -> str | None:
        """Recall the original scene context prompt for an image from NexusMemory."""
        img_key = hashlib.sha256(str(Path(image_path).resolve()).encode("utf-8")).hexdigest()[:24]
        fact = self.mem.ctrl.svyaz.store.get("nexus_scene_ctx", f"img:{img_key}")
        if fact is None:
            return None
        return str(getattr(fact, "value", getattr(fact, "obj", fact)))

    def record_generation(self, entry: dict[str, Any]) -> None:
        """Persist generation/edit lineage and quality telemetry in NexusMemory."""
        ts_key = f"gen:{int(time.time() * 1000)}_{hashlib.sha256(str(entry.get('image_path', '')).encode('utf-8')).hexdigest()[:8]}"
        self.mem.ctrl.svyaz.store.put("nexus_gen_history", ts_key, json.dumps(entry, ensure_ascii=False))

    def list_generations(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent generation/edit records stored in NexusMemory."""
        facts = [
            f
            for f in self.mem.ctrl.svyaz.store.list(limit=4096)
            if str(getattr(f, "entity", "")) == "nexus_gen_history"
        ]
        out: list[dict[str, Any]] = []
        for f in facts[-max(1, int(limit)) :]:
            raw = str(getattr(f, "value", getattr(f, "obj", "{}")))
            try:
                out.append(json.loads(raw))
            except Exception:
                continue
        return list(reversed(out))

    def close(self) -> None:
        close_fn = getattr(self.mem, "close", None)
        if callable(close_fn):
            close_fn()


def vae_micro_latent_delta(
    vae: Any,
    base_rgb: Any,
    mask: Any,
    *,
    hue_shift_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
    contrast_boost: float = 1.0,
    latent_strength: float = 0.25,
) -> dict[str, Any]:
    """Ultra-fast (<0.3s) standalone 167 MB VAE masked latent micro-edit with hard outside lock."""
    if torch is None or _np is None:
        raise RuntimeError("PyTorch and NumPy are required")
    t0 = time.perf_counter()
    img_np = _np.asarray(base_rgb, dtype=_np.float32)
    if float(img_np.max()) > 1.5:
        img_np = img_np / 255.0
    m_np = _np.asarray(mask, dtype=_np.float32)
    if float(m_np.max()) > 1.5:
        m_np = m_np / 255.0
    if m_np.ndim == 3:
        m_np = m_np[..., 0]

    h, w = img_np.shape[:2]
    # Prepare perturbed reference inside mask to steer latent refinement naturally through VAE manifold
    target_np = img_np.copy()
    shift = _np.array(hue_shift_rgb, dtype=_np.float32).reshape(1, 1, 3)
    target_np = _np.clip((target_np - 0.5) * float(contrast_boost) + 0.5 + shift, 0.0, 1.0)
    m3 = m_np[..., None]
    steered_np = _np.clip(img_np * (1.0 - m3) + target_np * m3, 0.0, 1.0)

    dev = next(vae.parameters()).device
    dt = next(vae.parameters()).dtype
    x_in = torch.from_numpy((steered_np * 2.0 - 1.0).transpose(2, 0, 1)).unsqueeze(0).to(device=dev, dtype=dt)
    with torch.no_grad():
        lat = vae.encode(x_in).latent_dist.mean
        if abs(float(latent_strength)) > 1e-6:
            m_t = torch.from_numpy(m_np).unsqueeze(0).unsqueeze(0).to(device=dev, dtype=lat.dtype)
            m_lat = torch.nn.functional.interpolate(m_t, size=lat.shape[-2:], mode="bilinear", align_corners=False)
            lat = lat + m_lat * float(latent_strength) * (lat - lat.mean(dim=(-2, -1), keepdim=True)) * 0.15
        dec = vae.decode(lat).sample
    dec_np = ((dec[0].float().cpu().numpy().transpose(1, 2, 0)) * 0.5 + 0.5).clip(0.0, 1.0)

    outer = m_np > 0.02
    out_np = _np.clip(img_np * (1.0 - m3) + dec_np * m3, 0.0, 1.0)
    out_np[~outer] = img_np[~outer]
    max_diff = float(_np.max(_np.abs(out_np[~outer] - img_np[~outer]))) if bool(_np.any(~outer)) else 0.0
    return {
        "image_rgb": out_np,
        "max_outside_diff": max_diff,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "shape": [h, w, 3],
    }
