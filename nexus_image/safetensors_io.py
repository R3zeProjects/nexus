"""Zero-dependency selective `.safetensors`, TorchScript `.pt`, and PyTorch `.bin` weight extractor."""
from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

try:
    import torch as _torch
except ImportError:  # pragma: no cover
    _torch = None


_DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def read_safetensors_header(path: str | Path) -> tuple[int, dict[str, dict[str, Any]], dict[str, str]]:
    """Read only the JSON header of a `.safetensors` file without loading multi-GB weights into RAM."""
    p = Path(path)
    with p.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"Invalid safetensors header in {p}")
        hdr_len = int(struct.unpack("<Q", hdr_len_bytes)[0])
        if hdr_len <= 0 or hdr_len > 128 * 1024 * 1024:
            raise ValueError(f"Suspicious safetensors header length {hdr_len} in {p}")
        raw_json = f.read(hdr_len)
    raw_obj = json.loads(raw_json.decode("utf-8"))
    meta = dict(raw_obj.pop("__metadata__", {}) or {})
    data_start = 8 + hdr_len
    return data_start, raw_obj, meta


def _raw_bytes_to_float32(raw: bytes, dtype_name: str, shape: list[int]):
    if _np is None:
        raise RuntimeError("NumPy is required to decode safetensors payloads")
    dt = str(dtype_name).upper()
    if dt == "BF16":
        u16 = _np.frombuffer(raw, dtype=_np.uint16)
        u32 = u16.astype(_np.uint32) << 16
        arr = u32.view(_np.float32)
    elif dt == "F16":
        arr = _np.frombuffer(raw, dtype=_np.float16).astype(_np.float32)
    elif dt == "F32":
        arr = _np.frombuffer(raw, dtype=_np.float32).copy()
    elif dt == "F64":
        arr = _np.frombuffer(raw, dtype=_np.float64).astype(_np.float32)
    elif dt in ("I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64"):
        np_dt = {
            "I8": _np.int8, "U8": _np.uint8,
            "I16": _np.int16, "U16": _np.uint16,
            "I32": _np.int32, "U32": _np.uint32,
            "I64": _np.int64, "U64": _np.uint64,
        }[dt]
        arr = _np.frombuffer(raw, dtype=np_dt).astype(_np.float32)
    else:
        raise ValueError(f"Unsupported safetensors dtype {dtype_name!r}")
    return arr.reshape(tuple(int(s) for s in shape))


def read_safetensors_tensor(
    path: str | Path,
    tensor_name: str,
    *,
    header_info: tuple[int, dict[str, dict[str, Any]], dict[str, str]] | None = None,
):
    """Seek and decode a single named tensor from `.safetensors` as float32 ndarray."""
    data_start, tensors, _ = header_info if header_info is not None else read_safetensors_header(path)
    entry = tensors[tensor_name]
    off0, off1 = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
    with Path(path).open("rb") as f:
        f.seek(data_start + off0)
        raw = f.read(max(0, off1 - off0))
    return _raw_bytes_to_float32(raw, str(entry["dtype"]), list(entry["shape"]))


def extract_safetensors_projection_tensors(
    path: str | Path,
    *,
    max_pairs: int = 2,
    max_tensor_bytes: int = 8 * 1024 * 1024,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Selectively read small conv4d or LoRA A/B tensor slices from any safetensors model/LoRA."""
    if _np is None:
        return {}, {}
    p = Path(path)
    data_start, tensors, meta = read_safetensors_header(p)
    hdr_info = (data_start, tensors, meta)

    extracted: dict[str, Any] = {}
    conv_candidates: list[tuple[str, list[int], int]] = []
    lora_a_keys: dict[str, str] = {}
    lora_b_keys: dict[str, str] = {}
    lin_candidates: list[tuple[str, list[int], int]] = []

    for name, info in tensors.items():
        if not isinstance(info, dict) or "data_offsets" not in info:
            continue
        shape = [int(d) for d in info.get("shape", ())]
        nbytes = int(info["data_offsets"][1]) - int(info["data_offsets"][0])
        if nbytes <= 0 or nbytes > max_tensor_bytes:
            continue
        if len(shape) == 4 and min(shape[:2]) >= 1:
            conv_candidates.append((name, shape, nbytes))
        elif len(shape) == 2 and min(shape) >= 2:
            if ".lora_A." in name or ".lora_down." in name:
                prefix = name.replace(".lora_A.", ".").replace(".lora_down.", ".")
                lora_a_keys[prefix] = name
            elif ".lora_B." in name or ".lora_up." in name:
                prefix = name.replace(".lora_B.", ".").replace(".lora_up.", ".")
                lora_b_keys[prefix] = name
            else:
                lin_candidates.append((name, shape, nbytes))

    # 1. Prefer compact 4D spatial convolution kernels (VAE decoder/encoder, UNet convs)
    if conv_candidates:
        # Sort to prefer RGB/input-facing convs first (in_ch == 3 or out_ch == 3), then smallest bytes
        conv_candidates.sort(key=lambda c: (0 if (c[1][1] == 3 or c[1][0] == 3) else 1, c[2]))
        for name, _, _ in conv_candidates[: max_pairs * 2]:
            extracted[name] = read_safetensors_tensor(p, name, header_info=hdr_info)

    # 2. Extract LoRA A/B low-rank pairs and materialize compact delta B @ A matrices
    common_prefixes = sorted(set(lora_a_keys) & set(lora_b_keys))
    if common_prefixes:
        count = 0
        for pref in common_prefixes:
            ka, kb = lora_a_keys[pref], lora_b_keys[pref]
            a_mat = read_safetensors_tensor(p, ka, header_info=hdr_info)
            b_mat = read_safetensors_tensor(p, kb, header_info=hdr_info)
            # Slice columns/rows cleanly before matmul to stay sub-millisecond on large adapters
            if a_mat.shape[0] == b_mat.shape[1] and min(a_mat.shape[0], a_mat.shape[1], b_mat.shape[0]) >= 2:
                a_sub = a_mat[:, : min(64, a_mat.shape[1])]
                b_sub = b_mat[: min(64, b_mat.shape[0]), :]
                extracted[f"lora_delta:{pref}"] = (b_sub @ a_sub).astype(_np.float32)
            else:
                extracted[ka] = a_mat[: min(32, a_mat.shape[0]), : min(64, a_mat.shape[1])].copy()
                extracted[kb] = b_mat[: min(64, b_mat.shape[0]), : min(32, b_mat.shape[1])].copy()
            count += 1
            if count >= max_pairs:
                break

    # 3. Fallback to compact 2D projection matrices if neither conv4d nor LoRA pairs were chosen
    if not extracted and lin_candidates:
        lin_candidates.sort(key=lambda c: c[2])
        for name, _, _ in lin_candidates[: max_pairs]:
            extracted[name] = read_safetensors_tensor(p, name, header_info=hdr_info)

    stats = {
        "tensor_count": len(tensors),
        "conv4d_candidates": len(conv_candidates),
        "lora_pairs": len(common_prefixes),
        "extracted_count": len(extracted),
        "metadata": meta,
    }
    return extracted, stats


def load_torch_or_bin_state_dict(path: str | Path, *, max_tensors: int = 32) -> dict[str, Any]:
    """Load state_dict safely from `.pt`, `.pth`, TorchScript `.pt`, or `.bin` files."""
    if _torch is None:
        return {}
    p = Path(path)
    obj: Any = None
    try:
        obj = _torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception:
        pass
    if obj is None:
        try:
            ts = _torch.jit.load(str(p), map_location="cpu")
            sd = dict(ts.state_dict())
            keys = list(sd.keys())[:max_tensors]
            return {k: sd[k] for k in keys}
        except Exception:
            return {}
    if hasattr(obj, "state_dict") and not isinstance(obj, dict):
        obj = obj.state_dict()
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if hasattr(v, "shape"):
            out[str(k)] = v
            if len(out) >= max_tensors:
                break
    return out
