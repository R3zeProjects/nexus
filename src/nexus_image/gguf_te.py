"""Zero-dependency pure-PyTorch GGUF loader for Qwen3-4B Z-Image-Turbo text encoders (e.g. AbliteratedV1 Q8_0)."""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

_GGUF_ALIGNMENT_DEFAULT = 32


def discover_abliterated_text_encoder_gguf() -> Optional[Path]:
    """Auto-discover installed Qwen3-4b-Z-Image-Turbo-AbliteratedV1 GGUF text encoder."""
    env_override = os.environ.get("NEXUS_IMAGE_TEXT_ENCODER_GGUF", "").strip()
    if env_override:
        if env_override.lower() in ("off", "none", "default", "stock", "0", "false"):
            return None
        p = Path(env_override)
        if p.is_file():
            return p.resolve()

    patterns: List[Tuple[Path, str]] = [
        (Path("G:/Mdl/hub"), "models--*Z-Image*Abliterated*/snapshots/*/*.gguf"),
        (Path.home() / ".cache" / "huggingface" / "hub", "models--*Z-Image*Abliterated*/snapshots/*/*.gguf"),
        (Path("G:/mdels"), "*Z-Image*Abliterated*/*.gguf"),
        (Path("G:/Mdl/models"), "*Z-Image*Abliterated*/*.gguf"),
        (Path("G:/Mdl"), "*Z-Image*Abliterated*.gguf"),
        (Path("G:/mdels"), "*Z-Image*Abliterated*.gguf"),
    ]
    for root, pat in patterns:
        if not root.is_dir():
            continue
        try:
            matches = sorted(root.glob(pat), key=lambda x: x.stat().st_size, reverse=True)
            for m in matches:
                if m.is_file() and m.stat().st_size > 500_000_000:
                    return m.resolve()
        except OSError:
            continue
    return None


def gguf_fingerprint(path: Path) -> str:
    st = path.stat()
    raw = f"{path.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:10]


def map_gguf_qwen3_name(gguf_name: str) -> Optional[str]:
    """Map llama.cpp GGUF tensor name for Qwen3 to HuggingFace Qwen3Model state_dict key."""
    if gguf_name == "token_embd.weight":
        return "embed_tokens.weight"
    if gguf_name == "output_norm.weight":
        return "norm.weight"
    if gguf_name == "output.weight":
        return None  # lm_head not needed for text encoder hidden states
    if gguf_name.startswith("blk."):
        parts = gguf_name.split(".", 2)
        if len(parts) != 3:
            return None
        idx, rest = parts[1], parts[2]
        table = {
            "attn_norm.weight": f"layers.{idx}.input_layernorm.weight",
            "ffn_norm.weight": f"layers.{idx}.post_attention_layernorm.weight",
            "attn_q.weight": f"layers.{idx}.self_attn.q_proj.weight",
            "attn_k.weight": f"layers.{idx}.self_attn.k_proj.weight",
            "attn_v.weight": f"layers.{idx}.self_attn.v_proj.weight",
            "attn_output.weight": f"layers.{idx}.self_attn.o_proj.weight",
            "attn_q_norm.weight": f"layers.{idx}.self_attn.q_norm.weight",
            "attn_k_norm.weight": f"layers.{idx}.self_attn.k_norm.weight",
            "ffn_gate.weight": f"layers.{idx}.mlp.gate_proj.weight",
            "ffn_up.weight": f"layers.{idx}.mlp.up_proj.weight",
            "ffn_down.weight": f"layers.{idx}.mlp.down_proj.weight",
        }
        return table.get(rest)
    return None


def _read_gguf_header(f) -> Tuple[int, List[Tuple[str, Tuple[int, ...], int, int]]]:
    """Parse GGUF v2/v3 header and return (data_offset, [(name, dims, ggml_type, rel_offset), ...])."""
    magic = f.read(4)
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file (magic={magic!r})")
    ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    if ver not in (2, 3):
        raise ValueError(f"Unsupported GGUF version: {ver}")

    def read_str() -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def read_val(t: int) -> Any:
        if t == 8:
            return read_str()
        if t == 0:
            return struct.unpack("<B", f.read(1))[0]
        if t == 1:
            return struct.unpack("<b", f.read(1))[0]
        if t == 2:
            return struct.unpack("<H", f.read(2))[0]
        if t == 3:
            return struct.unpack("<h", f.read(2))[0]
        if t == 4:
            return struct.unpack("<I", f.read(4))[0]
        if t == 5:
            return struct.unpack("<i", f.read(4))[0]
        if t == 6:
            return struct.unpack("<f", f.read(4))[0]
        if t == 7:
            return bool(struct.unpack("<B", f.read(1))[0])
        if t == 10:
            return struct.unpack("<Q", f.read(8))[0]
        if t == 11:
            return struct.unpack("<q", f.read(8))[0]
        if t == 12:
            return struct.unpack("<d", f.read(8))[0]
        if t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in (0, 1, 7):
                f.seek(cnt, 1)
            elif et in (2, 3):
                f.seek(2 * cnt, 1)
            elif et in (4, 5, 6):
                f.seek(4 * cnt, 1)
            elif et in (10, 11, 12):
                f.seek(8 * cnt, 1)
            else:
                for _ in range(cnt):
                    read_val(et)
            return None
        raise ValueError(f"Unsupported GGUF metadata type: {t}")

    alignment = _GGUF_ALIGNMENT_DEFAULT
    for _ in range(n_kv):
        k = read_str()
        vt = struct.unpack("<I", f.read(4))[0]
        val = read_val(vt)
        if k == "general.alignment" and isinstance(val, int) and val > 0:
            alignment = val

    tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name = read_str()
        ndim = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
        ttype, rel_off = struct.unpack("<IQ", f.read(12))
        tensors.append((name, dims, ttype, rel_off))

    pos = f.tell()
    rem = pos % alignment
    data_offset = pos + ((alignment - rem) if rem else 0)
    return data_offset, tensors


def _dequantize_tensor(raw: bytes, dims: Tuple[int, ...], ttype: int, torch_mod: Any, out_dtype: Any):
    """Dequantize a single GGUF tensor (F32 / F16 / BF16 / Q8_0) to a row-major PyTorch tensor."""
    # GGUF dims are column-major (ne0, ne1, ...); PyTorch shape is reversed (..., ne1, ne0)
    shape = tuple(reversed(dims))
    numel = 1
    for d in shape:
        numel *= d

    if ttype == GGML_TYPE_F32:
        t = torch_mod.frombuffer(bytearray(raw), dtype=torch_mod.float32).reshape(shape)
        return t.to(out_dtype)
    if ttype == GGML_TYPE_F16:
        t = torch_mod.frombuffer(bytearray(raw), dtype=torch_mod.float16).reshape(shape)
        return t.to(out_dtype)
    if ttype == GGML_TYPE_BF16:
        t = torch_mod.frombuffer(bytearray(raw), dtype=torch_mod.bfloat16).reshape(shape)
        return t.to(out_dtype)
    if ttype == GGML_TYPE_Q8_0:
        if numel % 32 != 0:
            raise ValueError(f"Q8_0 numel {numel} not divisible by 32")
        n_blocks = numel // 32
        buf = torch_mod.frombuffer(bytearray(raw), dtype=torch_mod.uint8).reshape(n_blocks, 34)
        scales = buf[:, :2].contiguous().view(torch_mod.float16).to(torch_mod.float32)  # (n_blocks, 1)
        quants = buf[:, 2:].view(torch_mod.int8).to(torch_mod.float32)  # (n_blocks, 32)
        out = (quants * scales).reshape(shape).to(out_dtype)
        return out
    raise ValueError(f"Unsupported GGUF tensor type {ttype} for text encoder (supported: F32, F16, BF16, Q8_0)")


def _tensor_nbytes(dims: Tuple[int, ...], ttype: int) -> int:
    numel = 1
    for d in dims:
        numel *= d
    if ttype == GGML_TYPE_F32:
        return numel * 4
    if ttype in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return numel * 2
    if ttype == GGML_TYPE_Q8_0:
        return (numel // 32) * 34
    raise ValueError(f"Unsupported GGUF tensor type: {ttype}")


def load_qwen3_text_encoder_from_gguf(gguf_path: Path, config_dir: Path, *, dtype: Any = None):
    """Stream-load a Qwen3-4B GGUF (e.g. AbliteratedV1 Q8_0) into a HuggingFace Qwen3Model."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel

    out_dtype = dtype or torch.bfloat16
    te_cfg = AutoConfig.from_pretrained(str(config_dir))
    with init_empty_weights():
        model = AutoModel.from_config(te_cfg)

    state_dict: Dict[str, Any] = {}
    with gguf_path.open("rb") as f:
        data_offset, tensors = _read_gguf_header(f)
        for gguf_name, dims, ttype, rel_off in tensors:
            hf_key = map_gguf_qwen3_name(gguf_name)
            if hf_key is None:
                continue
            nbytes = _tensor_nbytes(dims, ttype)
            f.seek(data_offset + rel_off)
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise EOFError(f"Truncated GGUF tensor {gguf_name}: got {len(raw)}/{nbytes}")
            state_dict[hf_key] = _dequantize_tensor(raw, dims, ttype, torch, out_dtype)

    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    # Ignore non-persistent rotary buffers if any
    real_missing = [k for k in missing if not k.endswith("inv_freq")]
    if real_missing:
        raise RuntimeError(f"GGUF text encoder missing keys ({len(real_missing)}): {real_missing[:6]}")
    if unexpected:
        raise RuntimeError(f"GGUF text encoder unexpected keys ({len(unexpected)}): {unexpected[:6]}")
    del state_dict
    return model
