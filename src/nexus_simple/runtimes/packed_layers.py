"""Runtime packed 4-bit / 8-bit PyTorch layers for actual RAM/VRAM weight reduction.

Uses group-wise asymmetric 4-bit quantization (all 16 levels [0..15] per 64 weights)
or per-row 8-bit quantization, plus FP16 scales/mins and FP16 bias.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence
import sys
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_GROUP_SIZE = 64

# Information-theoretically optimal 4-bit NormalFloat (NF4) codebook in [-1, 1]
_NF4_LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
_NF4_MIDPOINTS = tuple((_NF4_LEVELS[i] + _NF4_LEVELS[i + 1]) * 0.5 for i in range(15))
_NF4_TABLE_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_NF4_BYTE_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_NF4_QUAD_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_NF4_MID_CACHE: dict[str, torch.Tensor] = {}

# Information-theoretically optimal 3-bit NormalFloat (NF3) codebook in [-1, 1] (8 symmetric levels)
_NF3_LEVELS = (
    -1.0,
    -0.592041015625,
    -0.3359375,
    -0.1109619140625,
    0.1109619140625,
    0.3359375,
    0.592041015625,
    1.0,
)
_NF3_MIDPOINTS = tuple((_NF3_LEVELS[i] + _NF3_LEVELS[i + 1]) * 0.5 for i in range(7))
_NF3_TABLE_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_NF3_QUAD_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_NF3_MID_CACHE: dict[str, torch.Tensor] = {}

# 2-bit NF2 (4-level Lloyd-Max Gaussian optimal) and BitNet 1.58-bit Ternary {-1, 0, +1}
_NF2_LEVELS: tuple[float, ...] = (-1.0, -0.2998047, 0.2998047, 1.0)
_NF2_MIDPOINTS: tuple[float, ...] = (-0.64990235, 0.0, 0.64990235)
_TERNARY_LEVELS: tuple[float, ...] = (-1.0, 0.0, 1.0, 0.0)
_TERNARY_MIDPOINTS: tuple[float, ...] = (-0.5, 0.5, 1e9)
_NF2_QUAD_LUT_CACHE: dict[tuple[str, torch.dtype, bool], torch.Tensor] = {}
_TERNARY5_QUINT_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_NF2_TABLE_CACHE: dict[tuple[str, torch.dtype, bool], torch.Tensor] = {}
_NF2_MID_CACHE: dict[tuple[str, bool], torch.Tensor] = {}


def _get_nf2_table(device: torch.device, dtype: torch.dtype, ternary: bool = False) -> torch.Tensor:
    key = (str(device), dtype, ternary)
    tbl = _NF2_TABLE_CACHE.get(key)
    if tbl is None:
        levels = _TERNARY_LEVELS if ternary else _NF2_LEVELS
        tbl = torch.tensor(levels, device=device, dtype=dtype)
        _NF2_TABLE_CACHE[key] = tbl
    return tbl


def _get_nf2_midpoints(device: torch.device, ternary: bool = False) -> torch.Tensor:
    key = (str(device), ternary)
    mids = _NF2_MID_CACHE.get(key)
    if mids is None:
        vals = _TERNARY_MIDPOINTS if ternary else _NF2_MIDPOINTS
        mids = torch.tensor(vals, device=device, dtype=torch.float32)
        _NF2_MID_CACHE[key] = mids
    return mids


def _get_nf2_quad_lut(device: torch.device, dtype: torch.dtype, ternary: bool = False) -> torch.Tensor:
    """Precomputed (256, 4) 2 KB L1-cache-resident 8-bit Quad-LUT: unpacks 4 2-bit weights per byte in 1 gather."""
    key = (str(device), dtype, ternary)
    lut = _NF2_QUAD_LUT_CACHE.get(key)
    if lut is None:
        t2 = _get_nf2_table(device, dtype, ternary=ternary)
        b = torch.arange(256, device=device, dtype=torch.int32)
        lut = torch.stack(
            (t2[b & 0x03], t2[(b >> 2) & 0x03], t2[(b >> 4) & 0x03], t2[(b >> 6) & 0x03]),
            dim=-1,
        ).contiguous()
        _NF2_QUAD_LUT_CACHE[key] = lut
    return lut


def _get_ternary5_quint_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Precomputed (256, 5) 2.5 KB L1-cache-resident Base-3 Quint-LUT: unpacks 5 1.58-bit trits per byte (1.60 bpw) in 1 gather."""
    key = (str(device), dtype)
    lut = _TERNARY5_QUINT_LUT_CACHE.get(key)
    if lut is None:
        t = _get_nf2_table(device, dtype, ternary=True)
        b = torch.clamp(torch.arange(256, device=device, dtype=torch.int32), max=242)
        lut = torch.stack(
            (
                t[b % 3],
                t[(b // 3) % 3],
                t[(b // 9) % 3],
                t[(b // 27) % 3],
                t[(b // 81) % 3],
            ),
            dim=-1,
        ).contiguous()
        _TERNARY5_QUINT_LUT_CACHE[key] = lut
    return lut
_FP8_CAP_CACHE: dict[int, bool] = {}
# 1-entry shared activation FP8 cache: eliminates 60% of input quantizations across Q/K/V and SwiGLU Gate/Up
_FP8_ACT_CACHE: dict[int, tuple[torch.Tensor, torch.dtype, torch.Tensor, torch.Tensor]] = {}


def _quantize_act_fp8_cached(x_orig: torch.Tensor, x2d: torch.Tensor, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D activation tensor to FP8 E4M3 via single multiply (no clamp alloc) with 1-entry identity cache."""
    dev_idx = 0 if x2d.device.index is None else int(x2d.device.index)
    entry = _FP8_ACT_CACHE.get(dev_idx)
    if entry is not None and entry[0] is x_orig and entry[1] == dt:
        return entry[2], entry[3]
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    amax = x2d.abs().amax().clamp_min(1e-12)
    xs = (amax * (1.0 / 448.0)).to(torch.float32)
    inv_xs = (448.0 / amax).to(dt)
    # x2d * (448 / amax) is mathematically bounded in [-448, 448] -> skips redundant clamp allocation!
    x_fp8 = (x2d * inv_xs).to(torch.float8_e4m3fn)
    _FP8_ACT_CACHE[dev_idx] = (x_orig, dt, x_fp8, xs)
    return x_fp8, xs


def clear_fp8_activation_cache() -> None:
    """Release any cached FP8 activation tensor references."""
    _FP8_ACT_CACHE.clear()


def has_fp8_tensor_cores(device: torch.device | None = None) -> bool:
    """Return True if the CUDA device supports native FP8 E4M3 Tensor Cores (SM >= 8.9, Ada/Hopper+)."""
    if not torch.cuda.is_available() or not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
        return False
    idx = 0 if device is None or device.index is None else int(device.index)
    cached = _FP8_CAP_CACHE.get(idx)
    if cached is None:
        try:
            major, minor = torch.cuda.get_device_capability(idx)
            cached = (major, minor) >= (8, 9)
        except Exception:
            cached = False
        _FP8_CAP_CACHE[idx] = cached
    return cached


def _get_nf4_table(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    tbl = _NF4_TABLE_CACHE.get(key)
    if tbl is None:
        tbl = torch.tensor(_NF4_LEVELS, device=device, dtype=dtype)
        _NF4_TABLE_CACHE[key] = tbl
    return tbl


def _get_nf4_byte_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Precomputed (256, 2) byte->pair LUT for fast single-lookup NF4 unpacking (4x less index VRAM)."""
    key = (str(device), dtype)
    lut = _NF4_BYTE_LUT_CACHE.get(key)
    if lut is None:
        pairs = [(_NF4_LEVELS[(b >> 4) & 0x0F], _NF4_LEVELS[b & 0x0F]) for b in range(256)]
        lut = torch.tensor(pairs, device=device, dtype=dtype)
        _NF4_BYTE_LUT_CACHE[key] = lut
    return lut


def _get_nf4_quad_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Precomputed (65536, 4) L2-resident uint16->quad LUT for 2x fewer NF4 gathers on CUDA."""
    key = (str(device), dtype)
    lut = _NF4_QUAD_LUT_CACHE.get(key)
    if lut is None:
        t4 = _get_nf4_table(device, dtype)
        v16 = torch.arange(65536, device=device, dtype=torch.int32)
        # Little-endian uint16: low byte = byte0 (hi nibble, lo nibble), high byte = byte1
        lut = torch.stack(
            (
                t4[(v16 >> 4) & 0x0F],
                t4[v16 & 0x0F],
                t4[(v16 >> 12) & 0x0F],
                t4[(v16 >> 8) & 0x0F],
            ),
            dim=-1,
        ).contiguous()
        _NF4_QUAD_LUT_CACHE[key] = lut
    return lut


def _get_nf4_midpoints(device: torch.device) -> torch.Tensor:
    key = str(device)
    mids = _NF4_MID_CACHE.get(key)
    if mids is None:
        mids = torch.tensor(_NF4_MIDPOINTS, device=device, dtype=torch.float32)
        _NF4_MID_CACHE[key] = mids
    return mids


def _get_nf3_table(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    tbl = _NF3_TABLE_CACHE.get(key)
    if tbl is None:
        tbl = torch.tensor(_NF3_LEVELS, device=device, dtype=dtype)
        _NF3_TABLE_CACHE[key] = tbl
    return tbl


def _get_nf3_quad_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Precomputed (4096, 4) 32KB L1/L2-resident 12-bit quad LUT for 1.65x faster NF3 unpacking."""
    key = (str(device), dtype)
    lut = _NF3_QUAD_LUT_CACHE.get(key)
    if lut is None:
        t3 = _get_nf3_table(device, dtype)
        v12 = torch.arange(4096, device=device, dtype=torch.int32)
        lut = torch.stack(
            (
                t3[v12 & 0x07],
                t3[(v12 >> 3) & 0x07],
                t3[(v12 >> 6) & 0x07],
                t3[(v12 >> 9) & 0x07],
            ),
            dim=-1,
        ).contiguous()
        _NF3_QUAD_LUT_CACHE[key] = lut
    return lut


def _get_nf3_midpoints(device: torch.device) -> torch.Tensor:
    key = str(device)
    mids = _NF3_MID_CACHE.get(key)
    if mids is None:
        mids = torch.tensor(_NF3_MIDPOINTS, device=device, dtype=torch.float32)
        _NF3_MID_CACHE[key] = mids
    return mids


@dataclass(frozen=True)
class ResourceProfile:
    """Tunable compression, quality, chunking, and VRAM/speed knobs (default: ``zero`` / zero-regym)."""

    name: str = "zero"
    quant_mode: str = "int8"  # "int8" | "mixed" | "int4" | "int3"
    quant_scheme: str = "nf4"  # "nf4" | "nf3" | "minmax"
    quant_bits: int = 8
    sensitive_bits: int = 8
    group_size: int = 64
    min_numel: int = 4096
    io_chunk_bytes: int = 8 * 1024 * 1024
    default_steps: int = 9
    mse_scale_opt: bool = True
    double_quant: bool = False
    adaptive_sensitivity: bool = True
    sensitivity_threshold: float = 12.0
    fp8_compute: bool = True
    step_cache_threshold: float = 0.0
    stream_blocks: bool = False
    max_vram_gb: float | None = None
    max_ram_gb: float | None = None
    vae_offload: bool = False
    vae_tiling: bool = False
    vae_slicing: bool = False
    allow_tf32: bool = True
    cudnn_benchmark: bool = False
    inference_mode: bool = True
    dtype: str = "bfloat16"
    outlier_cols: int = 0


RESOURCE_PROFILES: dict[str, ResourceProfile] = {
    "zero": ResourceProfile(
        name="zero",
        quant_mode="int8",
        quant_scheme="nf4",
        quant_bits=8,
        sensitive_bits=8,
        group_size=64,
        min_numel=4096,
        io_chunk_bytes=8 * 1024 * 1024,
        default_steps=9,
        fp8_compute=True,
        vae_offload=False,
        allow_tf32=True,
        inference_mode=True,
    ),
    "fp8": ResourceProfile(
        name="fp8",
        quant_mode="fp8",
        quant_scheme="fp8",
        quant_bits=8,
        sensitive_bits=8,
        group_size=64,
        min_numel=4096,
        io_chunk_bytes=16 * 1024 * 1024,
        default_steps=9,
        fp8_compute=True,
        step_cache_threshold=0.28,
        vae_offload=False,
        allow_tf32=True,
        inference_mode=True,
    ),
    "stream_fp8": ResourceProfile(
        name="stream_fp8",
        quant_mode="fp8",
        quant_scheme="fp8",
        quant_bits=8,
        sensitive_bits=8,
        group_size=64,
        min_numel=4096,
        io_chunk_bytes=16 * 1024 * 1024,
        default_steps=9,
        fp8_compute=True,
        step_cache_threshold=0.34,
        stream_blocks=True,
        max_vram_gb=4.0,
        max_ram_gb=4.0,
        vae_offload=False,
        vae_tiling=True,
        vae_slicing=True,
        allow_tf32=True,
        cudnn_benchmark=False,
        inference_mode=True,
    ),
    "nano": ResourceProfile(
        name="nano",
        quant_mode="mixed",
        quant_scheme="nf3",
        quant_bits=3,
        sensitive_bits=4,
        group_size=128,
        min_numel=2048,
        io_chunk_bytes=8 * 1024 * 1024,
        default_steps=9,
        double_quant=True,
        adaptive_sensitivity=True,
        fp8_compute=True,
        step_cache_threshold=0.34,
        stream_blocks=True,
        max_vram_gb=4.0,
        max_ram_gb=4.0,
        vae_offload=True,
        vae_tiling=True,
        vae_slicing=True,
        allow_tf32=True,
        cudnn_benchmark=False,
        inference_mode=True,
        outlier_cols=16,
    ),
    "mixed": ResourceProfile(
        name="mixed",
        quant_mode="mixed",
        quant_scheme="nf4",
        quant_bits=4,
        sensitive_bits=8,
        group_size=128,
        min_numel=4096,
        io_chunk_bytes=8 * 1024 * 1024,
        default_steps=9,
        fp8_compute=True,
        step_cache_threshold=0.26,
        vae_offload=False,
        allow_tf32=True,
        inference_mode=True,
    ),
    "eco": ResourceProfile(
        name="eco",
        quant_mode="int4",
        quant_scheme="nf4",
        quant_bits=4,
        sensitive_bits=4,
        group_size=128,
        min_numel=2048,
        io_chunk_bytes=4 * 1024 * 1024,
        default_steps=9,
        double_quant=True,
        fp8_compute=True,
        step_cache_threshold=0.34,
        vae_offload=True,
        allow_tf32=True,
        inference_mode=True,
    ),
    "turbo": ResourceProfile(
        name="turbo",
        quant_mode="mixed",
        quant_scheme="nf4",
        quant_bits=4,
        sensitive_bits=8,
        group_size=128,
        min_numel=4096,
        io_chunk_bytes=16 * 1024 * 1024,
        default_steps=6,
        fp8_compute=True,
        step_cache_threshold=0.30,
        vae_offload=False,
        allow_tf32=True,
        inference_mode=True,
    ),
    "max_speed": ResourceProfile(
        name="max_speed",
        quant_mode="fp8",
        quant_scheme="fp8",
        quant_bits=8,
        sensitive_bits=8,
        group_size=64,
        min_numel=4096,
        io_chunk_bytes=16 * 1024 * 1024,
        default_steps=5,
        fp8_compute=True,
        step_cache_threshold=0.36,
        vae_offload=False,
        allow_tf32=True,
        inference_mode=True,
    ),
    "ultra": ResourceProfile(
        name="ultra",
        quant_mode="mixed",
        quant_scheme="nf3",
        quant_bits=3,
        sensitive_bits=4,
        group_size=128,
        min_numel=2048,
        io_chunk_bytes=8 * 1024 * 1024,
        default_steps=9,
        double_quant=True,
        adaptive_sensitivity=True,
        fp8_compute=True,
        step_cache_threshold=0.34,
        vae_offload=True,
        allow_tf32=True,
        inference_mode=True,
        outlier_cols=16,
    ),
    "extreme": ResourceProfile(
        name="extreme",
        quant_mode="int3",
        quant_scheme="nf3",
        quant_bits=3,
        sensitive_bits=3,
        group_size=128,
        min_numel=2048,
        io_chunk_bytes=4 * 1024 * 1024,
        default_steps=9,
        double_quant=True,
        fp8_compute=True,
        step_cache_threshold=0.34,
        vae_offload=True,
        allow_tf32=True,
        inference_mode=True,
        outlier_cols=16,
    ),
    "titan_120b": ResourceProfile(
        name="titan_120b",
        quant_mode="mixed",
        quant_scheme="nf2",
        quant_bits=2,
        sensitive_bits=4,
        group_size=128,
        min_numel=2048,
        io_chunk_bytes=16 * 1024 * 1024,
        default_steps=9,
        mse_scale_opt=True,
        double_quant=True,
        adaptive_sensitivity=True,
        fp8_compute=True,
        stream_blocks=True,
        max_vram_gb=14.0,
        max_ram_gb=26.0,
        allow_tf32=True,
        cudnn_benchmark=False,
        inference_mode=True,
        outlier_cols=32,
    ),
    "titan_ternary": ResourceProfile(
        name="titan_ternary",
        quant_mode="mixed",
        quant_scheme="ternary",
        quant_bits=2,
        sensitive_bits=4,
        group_size=128,
        min_numel=2048,
        io_chunk_bytes=16 * 1024 * 1024,
        default_steps=9,
        mse_scale_opt=True,
        double_quant=True,
        adaptive_sensitivity=True,
        fp8_compute=True,
        stream_blocks=True,
        max_vram_gb=14.0,
        max_ram_gb=26.0,
        allow_tf32=True,
        cudnn_benchmark=False,
        inference_mode=True,
        outlier_cols=32,
    ),
    "titan_ternary5": ResourceProfile(
        name="titan_ternary5",
        quant_mode="int2",
        quant_scheme="ternary5",
        quant_bits=2,
        sensitive_bits=2,
        group_size=250,
        min_numel=2048,
        io_chunk_bytes=16 * 1024 * 1024,
        default_steps=9,
        mse_scale_opt=True,
        double_quant=True,
        adaptive_sensitivity=False,
        fp8_compute=True,
        stream_blocks=True,
        max_vram_gb=14.0,
        max_ram_gb=26.0,
        allow_tf32=True,
        cudnn_benchmark=False,
        inference_mode=True,
        outlier_cols=0,
    ),
}


def pack_profile_bits(cfg: ResourceProfile) -> int:
    """Bit-pack all boolean & discrete ResourceProfile flags into a single 32-bit integer (4 bytes)."""
    mode_map = {"int8": 0, "fp8": 1, "mixed": 2, "int4": 3, "int3": 4, "int2": 5}
    scheme_map = {"int8": 0, "fp8": 1, "nf4": 2, "nf3": 3, "minmax": 4, "nf2": 5, "ternary": 6, "ternary5": 7}
    bits = 0
    bits |= (mode_map.get(cfg.quant_mode, 0) & 0x07) << 0
    bits |= (scheme_map.get(cfg.quant_scheme, 2) & 0x07) << 3
    bits |= (cfg.quant_bits & 0x0F) << 6
    bits |= (cfg.sensitive_bits & 0x0F) << 10
    bits |= (1 if cfg.mse_scale_opt else 0) << 14
    bits |= (1 if cfg.double_quant else 0) << 15
    bits |= (1 if cfg.adaptive_sensitivity else 0) << 16
    bits |= (1 if cfg.fp8_compute else 0) << 17
    bits |= (1 if cfg.stream_blocks else 0) << 18
    bits |= (1 if cfg.vae_offload else 0) << 19
    bits |= (1 if cfg.vae_tiling else 0) << 20
    bits |= (1 if cfg.vae_slicing else 0) << 21
    bits |= (1 if cfg.allow_tf32 else 0) << 22
    bits |= (1 if cfg.cudnn_benchmark else 0) << 23
    bits |= (1 if cfg.inference_mode else 0) << 24
    bits |= (min(31, max(0, int(cfg.default_steps))) & 0x1F) << 25
    bits |= (1 if int(cfg.outlier_cols) > 0 else 0) << 30
    return bits


def format_spec(cfg: ResourceProfile) -> str:
    """Serialize any ResourceProfile into a ultra-compact DSL string (e.g. 'nano', 'fp8:5s:fb0.3')."""
    parts = [cfg.name]
    base = RESOURCE_PROFILES.get(cfg.name)
    if base is None or cfg.quant_mode != base.quant_mode:
        parts.append(cfg.quant_mode)
    if base is None or cfg.quant_scheme != base.quant_scheme:
        parts.append("t5" if cfg.quant_scheme == "ternary5" else cfg.quant_scheme)
    if base is None or cfg.group_size != base.group_size:
        parts.append(f"g{cfg.group_size}")
    if base is None or cfg.default_steps != base.default_steps:
        parts.append(f"{cfg.default_steps}s")
    if base is None or cfg.double_quant != base.double_quant:
        parts.append("dq" if cfg.double_quant else "nodq")
    if base is None or cfg.stream_blocks != base.stream_blocks:
        parts.append("stream" if cfg.stream_blocks else "nostream")
    if base is None or cfg.max_vram_gb != base.max_vram_gb or cfg.max_ram_gb != base.max_ram_gb:
        if cfg.max_vram_gb is not None and cfg.max_ram_gb == cfg.max_vram_gb:
            parts.append(f"{cfg.max_vram_gb:g}g")
        else:
            if cfg.max_vram_gb is not None:
                parts.append(f"vram{cfg.max_vram_gb:g}g")
            if cfg.max_ram_gb is not None:
                parts.append(f"ram{cfg.max_ram_gb:g}g")
    if base is None or abs(cfg.step_cache_threshold - base.step_cache_threshold) > 1e-6:
        parts.append(f"fb{cfg.step_cache_threshold:g}")
    if base is None or int(cfg.outlier_cols) != int(base.outlier_cols):
        parts.append(f"oc{int(cfg.outlier_cols)}")
    return ":".join(parts)


def parse_spec(spec: str | ResourceProfile = "zero", **overrides) -> ResourceProfile:
    """Parse a compact Nexus 0.2.0 spec string (e.g. 'nano', 'fp8:5s', 'nf3:g128:dq:stream:4g:fb0.28')."""
    if isinstance(spec, ResourceProfile):
        clean = {k: v for k, v in overrides.items() if v is not None and hasattr(spec, k)}
        return replace(spec, **clean) if clean else spec
    raw = (spec or "zero").strip()
    if ":" not in raw:
        return resolve_resource_profile(raw, **overrides)
    tokens = [t.strip().lower() for t in raw.split(":") if t.strip()]
    base_tok = tokens[0]
    if base_tok == "auto":
        cfg = auto_profile()
    elif base_tok in ("2b", "2bit", "nf2", "120b"):
        cfg = resolve_resource_profile("titan_120b")
    elif base_tok in ("ternary5", "1.58b5", "t5", "bitnet5"):
        cfg = resolve_resource_profile("titan_ternary5")
    elif base_tok in ("ternary", "1.58b", "bitnet"):
        cfg = resolve_resource_profile("titan_ternary")
    elif base_tok in ("3b", "3bit"):
        cfg = resolve_resource_profile("ultra")
    elif base_tok in ("4b", "4bit"):
        cfg = resolve_resource_profile("eco")
    elif base_tok in ("8b", "8bit"):
        cfg = resolve_resource_profile("zero")
    else:
        cfg = resolve_resource_profile(base_tok)
    patch: dict[str, object] = {}
    for tok in tokens[1:]:
        if tok == "dq":
            patch["double_quant"] = True
        elif tok == "nodq":
            patch["double_quant"] = False
        elif tok == "stream":
            patch["stream_blocks"] = True
        elif tok == "nostream":
            patch["stream_blocks"] = False
        elif tok == "tile":
            patch["vae_tiling"] = True
            patch["vae_slicing"] = True
        elif tok == "nofp8":
            patch["fp8_compute"] = False
        elif tok == "hq":
            patch["outlier_cols"] = max(16, int(cfg.outlier_cols))
        elif tok == "nohq":
            patch["outlier_cols"] = 0
        elif tok.startswith("oc") and tok[2:].isdigit():
            patch["outlier_cols"] = int(tok[2:])
        elif tok.startswith("g") and tok[1:].isdigit():
            patch["group_size"] = int(tok[1:])
        elif tok.endswith("s") and tok[:-1].isdigit():
            patch["default_steps"] = int(tok[:-1])
        elif tok.startswith(("vram", "v")) and tok.endswith("g"):
            num = tok[4:-1] if tok.startswith("vram") else tok[1:-1]
            try:
                cap = float(num)
                patch["max_vram_gb"] = cap
                patch["cudnn_benchmark"] = False
                patch["vae_tiling"] = True
                patch["vae_slicing"] = True
                if cap <= 4.5:
                    patch["stream_blocks"] = True
            except ValueError as exc:
                raise ValueError(f"Invalid VRAM cap token {tok!r} in {spec!r}") from exc
        elif tok.startswith(("ram", "r")) and tok.endswith("g"):
            num = tok[3:-1] if tok.startswith("ram") else tok[1:-1]
            try:
                patch["max_ram_gb"] = float(num)
            except ValueError as exc:
                raise ValueError(f"Invalid RAM cap token {tok!r} in {spec!r}") from exc
        elif tok.endswith("g"):
            try:
                cap = float(tok[:-1])
                patch["max_vram_gb"] = cap
                patch["max_ram_gb"] = cap
                patch["cudnn_benchmark"] = False
                patch["vae_tiling"] = True
                patch["vae_slicing"] = True
                if cap <= 4.5:
                    patch["stream_blocks"] = True
            except ValueError:
                pass
        elif tok.startswith("fb"):
            try:
                patch["step_cache_threshold"] = float(tok[2:])
            except ValueError:
                pass
        elif tok in ("t5", "ternary5"):
            patch["quant_scheme"] = "ternary5"
            patch["quant_bits"] = 2
        elif tok == "ternary":
            patch["quant_scheme"] = "ternary"
            patch["quant_bits"] = 2
        elif tok == "nf2":
            patch["quant_scheme"] = "nf2"
            patch["quant_bits"] = 2
        elif tok == "nf3":
            patch["quant_scheme"] = "nf3"
            patch["quant_bits"] = 3
        elif tok == "nf4":
            patch["quant_scheme"] = "nf4"
            patch["quant_bits"] = 4
        elif tok in ("int8", "fp8", "mixed", "int4", "int3", "int2"):
            patch["quant_mode"] = tok
            if tok == "fp8":
                patch["quant_scheme"] = "fp8"
                patch["quant_bits"] = 8
        else:
            raise ValueError(f"Unknown Nexus spec token {tok!r} in {spec!r}")
    patch.update({k: v for k, v in overrides.items() if v is not None and hasattr(cfg, k)})
    return replace(cfg, **patch) if patch else cfg


# Thin extensible codec registry for v0.2.0 custom quantization plugins (zero hot-path overhead)
_CUSTOM_CODECS: dict[str, tuple[object, object]] = {}


def register_codec(name: str, quant_fn, dequant_fn) -> None:
    """Register a custom quantization codec ``(quant_fn, dequant_fn)`` for Nexus 0.2.0 extensions."""
    key = name.strip().lower()
    if not key:
        raise ValueError("codec name must be non-empty")
    _CUSTOM_CODECS[key] = (quant_fn, dequant_fn)


def list_codecs() -> list[str]:
    """Return built-in + registered custom quantization codec names."""
    return ["int8", "fp8", "nf4", "nf3", "nf2", "ternary", "ternary5", "minmax", *sorted(_CUSTOM_CODECS.keys())]


def resolve_resource_profile(profile: str | ResourceProfile = "zero", **overrides) -> ResourceProfile:
    """Resolve a named ``ResourceProfile`` or compact v0.2.0 spec DSL string with optional overrides."""
    if isinstance(profile, ResourceProfile):
        clean = {k: v for k, v in overrides.items() if v is not None and hasattr(profile, k)}
        return replace(profile, **clean) if clean else profile
    if ":" in (profile or ""):
        return parse_spec(profile, **overrides)
    key = (profile or "zero").strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("zero_regym", "zero_regime", "default"):
        key = "zero"
    elif key == "balanced":
        key = "mixed"
    elif key == "4bit":
        key = "eco"
    elif key == "eco_hq":
        key = "eco"
        overrides.setdefault("outlier_cols", 16)
    elif key in ("3bit", "nf3"):
        key = "extreme"
    elif key in ("ultra_compress", "max_compress", "ultra_hq"):
        key = "ultra"
    elif key in ("zero_fp8", "fast_fp8", "fp8_e4m3"):
        key = "fp8"
    elif key in ("fp8_stream", "stream8"):
        key = "stream_fp8"
    elif key in ("o1", "o1_vram", "1gb", "4gb", "lowmem", "stream_ultra", "stream", "nano_hq"):
        key = "nano"
    elif key in ("2bit", "nf2", "120b"):
        key = "titan_120b"
    elif key in ("ternary5", "1_58b5", "t5", "bitnet5"):
        key = "titan_ternary5"
    elif key in ("ternary", "bitnet", "1_58b"):
        key = "titan_ternary"
    elif key in ("maxspeed", "fast", "fastest"):
        key = "max_speed"
    if key not in RESOURCE_PROFILES:
        raise ValueError(f"Unknown resource profile {profile!r}; expected one of {sorted(RESOURCE_PROFILES)}")
    base = RESOURCE_PROFILES[key]
    clean = {k: v for k, v in overrides.items() if v is not None and hasattr(base, k)}
    # v0.2.3: auto-enforce low-VRAM safeguards whenever caller passes explicit max_vram_gb
    mv = clean.get("max_vram_gb")
    if mv is not None and float(mv) > 0.0:
        clean.setdefault("cudnn_benchmark", False)
        clean.setdefault("vae_tiling", True)
        clean.setdefault("vae_slicing", True)
        if float(mv) <= 4.5 and "stream_blocks" not in clean and base.quant_bits >= 4:
            clean["stream_blocks"] = True
    return replace(base, **clean) if clean else base


def _pack_3bit_octets(u: torch.Tensor) -> torch.Tensor:
    """Pack uint8 values in [0..7] with shape (rows, 8*k) into (rows, 3*k) bytes (3.0 bpw)."""
    rows = u.shape[0]
    g = u.view(rows, -1, 8)
    b0 = g[..., 0] | (g[..., 1] << 3) | ((g[..., 2] & 0x03) << 6)
    b1 = ((g[..., 2] >> 2) & 0x01) | (g[..., 3] << 1) | (g[..., 4] << 4) | ((g[..., 5] & 0x01) << 7)
    b2 = ((g[..., 5] >> 1) & 0x03) | (g[..., 6] << 2) | (g[..., 7] << 5)
    return torch.stack((b0, b1, b2), dim=-1).reshape(rows, -1).contiguous()


def _unpack_3bit_octets(packed: torch.Tensor) -> torch.Tensor:
    """Unpack (rows, 3*k) bytes back to (rows, 8*k) uint8 indices in [0..7]."""
    rows = packed.shape[0]
    b = packed.view(rows, -1, 3)
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    i0 = b0 & 0x07
    i1 = (b0 >> 3) & 0x07
    i2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
    i3 = (b1 >> 1) & 0x07
    i4 = (b1 >> 4) & 0x07
    i5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
    i6 = (b2 >> 2) & 0x07
    i7 = (b2 >> 5) & 0x07
    return torch.stack((i0, i1, i2, i3, i4, i5, i6, i7), dim=-1).reshape(rows, -1)


def weight_outlier_ratio(weight: torch.Tensor) -> float:
    """Return peak-to-RMS outlier ratio max(|W|)/rms(W) to detect heavy-tailed sensitive layers (low-scratch v0.5.2)."""
    with torch.no_grad():
        w = weight.detach()
        numel = w.numel()
        if numel == 0:
            return 0.0
        # Avoid allocating a full w.square() copy; vector_norm computes L2 norm in one reduction kernel
        if w.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            w = w.to(torch.float32)
        rms = float(torch.linalg.vector_norm(w, dtype=torch.float32).item()) / (numel ** 0.5)
        if rms <= 1e-12:
            return 0.0
        peak = float(w.abs().amax().item())
        return peak / rms


def _quantize_scales_u8(scale_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Double-quantize positive per-group scales (rows, num_groups) -> (uint8, fp16 row_factor)."""
    row_max = scale_f32.amax(dim=1, keepdim=True)
    sf = torch.where(row_max > 1e-12, row_max / 255.0, torch.ones_like(row_max))
    sq = torch.clamp(torch.round(scale_f32 / sf), 0.0, 255.0).to(torch.uint8)
    sq = torch.where((scale_f32 > 0.0) & (sq == 0), torch.ones_like(sq), sq)
    return sq, sf.to(torch.float16)


_QUANT_CHUNK_ROWS = 2048


def _mse_optimal_nf_quantize(
    wg: torch.Tensor,
    mids: torch.Tensor,
    levels_tbl: torch.Tensor,
    *,
    mse_scale_opt: bool = True,
    alphas: tuple[float, ...] = (0.96, 0.92, 0.86, 0.80),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find per-group optimal scale via in-place low-VRAM MSE search + closed-form ALS refinement (v0.5.2)."""
    absmax = wg.abs().amax(dim=-1, keepdim=True)
    base_scale = torch.where(absmax > 1e-12, absmax, torch.ones_like(absmax))
    wn = torch.empty_like(wg)
    torch.div(wg, base_scale, out=wn)
    wn.clamp_(-1.0, 1.0)
    u32 = torch.bucketize(wn, mids, out_int32=True)
    best_u = u32.to(torch.uint8)
    if not mse_scale_opt:
        return best_u, base_scale

    best_scale = base_scale
    q_buf = levels_tbl[u32]
    del u32
    q_buf.mul_(base_scale).sub_(wg).square_()
    best_err = q_buf.sum(dim=-1, keepdim=True)
    del q_buf

    for alpha in alphas:
        cand_scale = base_scale * alpha
        torch.div(wg, cand_scale, out=wn)
        wn.clamp_(-1.0, 1.0)
        u_c32 = torch.bucketize(wn, mids, out_int32=True)
        q_buf = levels_tbl[u_c32]
        q_buf.mul_(cand_scale).sub_(wg).square_()
        err = q_buf.sum(dim=-1, keepdim=True)
        del q_buf
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, cand_scale, best_scale)
        best_u = torch.where(better, u_c32.to(torch.uint8), best_u)
        del u_c32

    # Closed-form Alternating Least-Squares (ALS) scale refinement + 1 re-bucketize pass
    q_val = levels_tbl[best_u.to(torch.int32)]
    denom = q_val.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    q_val.mul_(wg)
    ls_scale = q_val.sum(dim=-1, keepdim=True) / denom
    del q_val
    ls_scale = torch.where(ls_scale > 1e-12, ls_scale, best_scale)
    torch.div(wg, ls_scale, out=wn)
    wn.clamp_(-1.0, 1.0)
    u_ls32 = torch.bucketize(wn, mids, out_int32=True)
    del wn
    q_ls = levels_tbl[u_ls32]
    denom2 = q_ls.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    ls_scale2 = (wg * q_ls).sum(dim=-1, keepdim=True) / denom2
    ls_scale2 = torch.where(ls_scale2 > 1e-12, ls_scale2, ls_scale)
    q_ls.mul_(ls_scale2).sub_(wg).square_()
    err_ls = q_ls.sum(dim=-1, keepdim=True)
    del q_ls
    better_ls = err_ls < best_err
    best_scale = torch.where(better_ls, ls_scale2, best_scale)
    best_u = torch.where(better_ls, u_ls32.to(torch.uint8), best_u)
    return best_u, best_scale


def _mse_optimal_int8_quantize(
    w: torch.Tensor,
    *,
    mse_scale_opt: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row INT8 quantization with in-place low-VRAM MSE search + closed-form LS refinement (v0.5.2)."""
    max_abs = w.abs().amax(dim=1, keepdim=True)
    base_scale = torch.where(max_abs > 1e-12, max_abs / 127.0, torch.ones_like(max_abs))
    buf = torch.empty_like(w)
    torch.div(w, base_scale, out=buf)
    buf.round_().clamp_(-127.0, 127.0)
    best_q = buf.to(torch.int8)
    if not mse_scale_opt:
        return best_q, base_scale

    best_scale = base_scale
    buf.mul_(base_scale).sub_(w).square_()
    best_err = buf.sum(dim=1, keepdim=True)
    for alpha in (0.97, 0.93, 0.88):
        cand_scale = base_scale * alpha
        torch.div(w, cand_scale, out=buf)
        buf.round_().clamp_(-127.0, 127.0)
        q_c = buf.to(torch.int8)
        buf.mul_(cand_scale).sub_(w).square_()
        err = buf.sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, cand_scale, best_scale)
        best_q = torch.where(better, q_c, best_q)

    # Closed-form LS scale refinement for chosen int8 codes
    qf = best_q.to(torch.float32)
    denom = qf.square().sum(dim=1, keepdim=True).clamp_min(1e-12)
    torch.mul(w, qf, out=buf)
    ls_scale = buf.sum(dim=1, keepdim=True) / denom
    ls_scale = torch.where(ls_scale > 1e-12, ls_scale, best_scale)
    qf.mul_(ls_scale).sub_(w).square_()
    err_ls = qf.sum(dim=1, keepdim=True)
    best_scale = torch.where(err_ls < best_err, ls_scale, best_scale)
    return best_q, best_scale


def _quantize_rows(
    weight: torch.Tensor,
    bits: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    scheme: str = "nf4",
    mse_scale_opt: bool = True,
    *,
    zero_cols: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
    """Quantize a 2D weight tensor into packed 2-bit (NF2/Ternary), 3-bit (NF3), 4-bit (NF4/minmax), or 8-bit.

    v0.5.2: Automatically chunks large matrices (rows > 2048) along rows so peak quantization VRAM stays O(1)
    (< 250 MB even for giant 151k x 4096 lm_head tensors) with bit-identical results.
    """
    if bits not in (2, 3, 4, 8):
        raise ValueError("bits must be 2, 3, 4, or 8")
    w_src = weight.detach()
    rows, orig_cols = w_src.shape
    # Row-chunking for large per-row quantized matrices (all modes except per-tensor fp8)
    if rows > _QUANT_CHUNK_ROWS and not (bits == 8 and str(scheme).lower() == "fp8"):
        q_chunks: list[torch.Tensor] = []
        s_chunks: list[torch.Tensor] = []
        z_chunks: list[torch.Tensor] = []
        gs_out = group_size
        for r0 in range(0, rows, _QUANT_CHUNK_ROWS):
            r1 = min(rows, r0 + _QUANT_CHUNK_ROWS)
            qc, sc, zc, _, gs_out = _quantize_rows(
                w_src[r0:r1],
                bits,
                group_size,
                scheme=scheme,
                mse_scale_opt=mse_scale_opt,
                zero_cols=zero_cols,
            )
            q_chunks.append(qc)
            s_chunks.append(sc)
            if zc is not None:
                z_chunks.append(zc)
        return (
            torch.cat(q_chunks, dim=0),
            torch.cat(s_chunks, dim=0),
            torch.cat(z_chunks, dim=0) if z_chunks else None,
            orig_cols,
            gs_out,
        )
    w = w_src.to(torch.float32)
    if zero_cols is not None:
        if w.data_ptr() == w_src.data_ptr():
            w = w.clone()
        w.index_fill_(1, zero_cols, 0.0)
    if bits == 2:
        scheme_low = str(scheme).lower()
        if scheme_low == "ternary5":
            gs = max(5, min(group_size, orig_cols))
            gs = ((gs + 4) // 5) * 5
            pad_cols = (gs - (orig_cols % gs)) % gs
            if pad_cols:
                w = F.pad(w, (0, pad_cols), value=0.0)
            num_groups = w.shape[1] // gs
            wg = w.view(rows, num_groups, gs)
            mids = _get_nf2_midpoints(w.device, ternary=True)
            tbl = _get_nf2_table(w.device, torch.float32, ternary=True)
            u, scale = _mse_optimal_nf_quantize(
                wg, mids, tbl, mse_scale_opt=mse_scale_opt, alphas=(0.88, 0.76, 0.64, 0.54, 0.45)
            )
            u_flat = torch.clamp(u.view(rows, -1), 0, 2).to(torch.int32)
            packed = (
                u_flat[:, 0::5]
                + u_flat[:, 1::5] * 3
                + u_flat[:, 2::5] * 9
                + u_flat[:, 3::5] * 27
                + u_flat[:, 4::5] * 81
            ).to(torch.uint8)
            return packed, scale.squeeze(-1).to(torch.float16), None, orig_cols, gs
        ternary = scheme_low == "ternary"
        gs = max(4, min(group_size, orig_cols))
        gs = ((gs + 3) // 4) * 4
        pad_cols = (gs - (orig_cols % gs)) % gs
        if pad_cols:
            w = F.pad(w, (0, pad_cols), value=0.0)
        num_groups = w.shape[1] // gs
        wg = w.view(rows, num_groups, gs)
        mids = _get_nf2_midpoints(w.device, ternary=ternary)
        tbl = _get_nf2_table(w.device, torch.float32, ternary=ternary)
        u, scale = _mse_optimal_nf_quantize(
            wg, mids, tbl, mse_scale_opt=mse_scale_opt, alphas=(0.88, 0.76, 0.64, 0.54, 0.45)
        )
        u_flat = u.view(rows, -1).to(torch.uint8)
        packed = (
            (u_flat[:, 0::4] & 0x03)
            | ((u_flat[:, 1::4] & 0x03) << 2)
            | ((u_flat[:, 2::4] & 0x03) << 4)
            | ((u_flat[:, 3::4] & 0x03) << 6)
        )
        return packed, scale.squeeze(-1).to(torch.float16), None, orig_cols, gs
    if bits == 8:
        if scheme == "fp8" and hasattr(torch, "float8_e4m3fn"):
            w_amax = w.abs().amax().clamp_min(1e-12)
            scale = (w_amax / 448.0).reshape(1, 1).to(torch.float32)
            q_fp8 = torch.clamp(w / scale, -448.0, 448.0).to(torch.float8_e4m3fn)
            return q_fp8.view(torch.uint8), scale, None, orig_cols, orig_cols
        q, scale = _mse_optimal_int8_quantize(w, mse_scale_opt=mse_scale_opt)
        return q, scale.to(torch.float16), None, orig_cols, orig_cols

    if bits == 3:
        gs = max(8, min(group_size, orig_cols))
        gs = ((gs + 7) // 8) * 8
        pad_cols = (gs - (orig_cols % gs)) % gs
        if pad_cols:
            w = F.pad(w, (0, pad_cols), value=0.0)
        num_groups = w.shape[1] // gs
        wg = w.view(rows, num_groups, gs)
        mids = _get_nf3_midpoints(w.device)
        tbl = _get_nf3_table(w.device, torch.float32)
        u, scale = _mse_optimal_nf_quantize(
            wg, mids, tbl, mse_scale_opt=mse_scale_opt, alphas=(0.95, 0.90)
        )
        packed = _pack_3bit_octets(u.view(rows, -1))
        return packed, scale.squeeze(-1).to(torch.float16), None, orig_cols, gs

    gs = max(2, min(group_size, orig_cols))
    if gs % 2 != 0:
        gs += 1
    pad_cols = (gs - (orig_cols % gs)) % gs
    if pad_cols:
        w = F.pad(w, (0, pad_cols), value=0.0)
    num_groups = w.shape[1] // gs
    wg = w.view(rows, num_groups, gs)

    if scheme in ("nf4", "nf3"):
        mids = _get_nf4_midpoints(w.device)
        tbl = _get_nf4_table(w.device, torch.float32)
        u, scale = _mse_optimal_nf_quantize(wg, mids, tbl, mse_scale_opt=mse_scale_opt)
        u_flat = u.view(rows, -1)
        packed = (u_flat[:, 0::2] << 4) | (u_flat[:, 1::2] & 0x0F)
        return packed, scale.squeeze(-1).to(torch.float16), None, orig_cols, gs

    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    span = w_max - w_min
    scale = torch.where(span > 1e-12, span / 15.0, torch.ones_like(span))
    u = torch.clamp(torch.round((wg - w_min) / scale), 0.0, 15.0).to(torch.uint8).view(rows, -1)
    packed = (u[:, 0::2] << 4) | (u[:, 1::2] & 0x0F)
    return packed, scale.squeeze(-1).to(torch.float16), w_min.squeeze(-1).to(torch.float16), orig_cols, gs


_NF3_TRITON_STATE: list = [None]


def _nf3_triton_ok() -> bool:
    """True when the optional fused Triton NF3 dequant kernel is importable (cached; set NEXUS_NO_TRITON=1 to disable)."""
    st = _NF3_TRITON_STATE[0]
    if st is None:
        import os

        st = False
        if os.environ.get("NEXUS_NO_TRITON", "") != "1":
            try:
                from . import triton_dequant as _td

                st = bool(_td.HAS_TRITON)
            except Exception:  # pragma: no cover
                st = False
        _NF3_TRITON_STATE[0] = st
    return st


def _dequantize_rows(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zeros: torch.Tensor | None,
    bits: int,
    orig_cols: int,
    group_size: int,
    dtype: torch.dtype,
    scheme: str = "nf4",
) -> torch.Tensor:
    """Dequantize packed weight rows back to ``dtype`` on the target device."""
    if bits == 8:
        if scheme == "fp8" and hasattr(torch, "float8_e4m3fn"):
            w_f = packed.view(torch.float8_e4m3fn)
            if dtype in (torch.bfloat16, torch.float16):
                s = scale if scale.dtype == dtype else scale.to(dtype)
                return w_f.to(dtype).mul_(s)
            return w_f.to(torch.float32).mul_(scale.to(torch.float32)).to(dtype)
        if dtype in (torch.bfloat16, torch.float16):
            s = scale if scale.dtype == dtype else scale.to(dtype)
            return packed.to(dtype).mul_(s)
        return packed.to(torch.float32).mul_(scale.to(torch.float32)).to(dtype)
    rows = packed.shape[0]
    num_groups = scale.shape[1]
    padded_cols = num_groups * group_size
    if bits == 2:
        scheme_low = str(scheme).lower()
        work_dt = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32
        if scheme_low == "ternary5":
            quint_lut = _get_ternary5_quint_lut(packed.device, work_dt)
            unpacked = F.embedding(packed.to(torch.int32), quint_lut).view(rows, num_groups, group_size)
        else:
            ternary = scheme_low == "ternary"
            quad_lut = _get_nf2_quad_lut(packed.device, work_dt, ternary=ternary)
            unpacked = F.embedding(packed.to(torch.int32), quad_lut).view(rows, num_groups, group_size)
        s = scale if scale.dtype == work_dt else scale.to(work_dt)
        unpacked.mul_(s.unsqueeze(-1))
        out = unpacked.view(rows, padded_cols)
        if padded_cols != orig_cols:
            out = out[:, :orig_cols]
        return out if work_dt == dtype else out.to(dtype)
    if bits == 3:
        work_dt = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32
        if (
            packed.is_cuda
            and work_dt == dtype
            and packed.is_contiguous()
            and _nf3_triton_ok()
        ):
            from . import triton_dequant as _td

            lv = _get_nf3_table(packed.device, work_dt)
            s_t = scale if (scale.dtype == work_dt and scale.is_contiguous()) else scale.to(work_dt).contiguous()
            out = _td.nf3_dequant(packed, s_t, lv, rows, padded_cols, group_size, work_dt)
            return out if padded_cols == orig_cols else out[:, :orig_cols]
        quad_lut = _get_nf3_quad_lut(packed.device, work_dt)
        b = packed.view(rows, -1, 3).to(torch.int16)
        # v0.5.5: In-place bit-algebraic NF3 unpack cuts temporary scratch VRAM by ~45%
        b1 = b[..., 1]
        lo = b1.bitwise_and(0x0F).bitwise_left_shift_(8).bitwise_or_(b[..., 0])
        hi = b[..., 2].bitwise_left_shift(4).bitwise_or_(b1.bitwise_right_shift(4))
        del b, b1
        idx = torch.stack((lo, hi), dim=-1).to(torch.int32)
        del lo, hi
        unpacked = F.embedding(idx, quad_lut).view(rows, num_groups, group_size)
        del idx
        s = scale if scale.dtype == work_dt else scale.to(work_dt)
        unpacked.mul_(s.unsqueeze(-1))
        out = unpacked.view(rows, padded_cols)
        if padded_cols != orig_cols:
            out = out[:, :orig_cols]
        return out if work_dt == dtype else out.to(dtype)
    if scheme in ("nf4", "nf3") or zeros is None:
        work_dt = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32
        if (
            packed.is_cuda
            and work_dt == dtype
            and packed.is_contiguous()
            and _nf3_triton_ok()
        ):
            from . import triton_dequant as _td

            lv = _get_nf4_table(packed.device, work_dt)
            s_t = scale if (scale.dtype == work_dt and scale.is_contiguous()) else scale.to(work_dt).contiguous()
            out = _td.nf4_dequant(packed, s_t, lv, rows, padded_cols, group_size, work_dt)
            return out if padded_cols == orig_cols else out[:, :orig_cols]
        if (
            packed.is_cuda
            and packed.is_contiguous()
            and (packed.shape[1] & 1) == 0
            and sys.byteorder == "little"
            and hasattr(torch, "uint16")
        ):
            quad_lut = _get_nf4_quad_lut(packed.device, work_dt)
            idx16 = packed.view(torch.uint16).to(torch.int32)
            unpacked = F.embedding(idx16, quad_lut).view(rows, num_groups, group_size)
        else:
            byte_lut = _get_nf4_byte_lut(packed.device, work_dt)
            unpacked = F.embedding(packed.to(torch.int32), byte_lut).view(rows, num_groups, group_size)
        s = scale if scale.dtype == work_dt else scale.to(work_dt)
        unpacked.mul_(s.unsqueeze(-1))
        out = unpacked.view(rows, padded_cols)
        if padded_cols != orig_cols:
            out = out[:, :orig_cols]
        return out if work_dt == dtype else out.to(dtype)
    hi = (packed >> 4) & 0x0F
    lo = packed & 0x0F
    if dtype in (torch.bfloat16, torch.float16):
        unpacked = torch.stack((hi, lo), dim=-1).reshape(rows, num_groups, group_size).to(dtype)
        unpacked.mul_(scale.to(dtype).unsqueeze(-1)).add_(zeros.to(dtype).unsqueeze(-1))
        out = unpacked.view(rows, padded_cols)
        return out if padded_cols == orig_cols else out[:, :orig_cols]
    unpacked = torch.stack((hi, lo), dim=-1).reshape(rows, -1).to(torch.float32)
    ug = unpacked.view(rows, num_groups, group_size)
    ug.mul_(scale.unsqueeze(-1).to(torch.float32)).add_(zeros.unsqueeze(-1).to(torch.float32))
    out = ug.view(rows, padded_cols)
    return (out if padded_cols == orig_cols else out[:, :orig_cols]).to(dtype)


class PackedLinear(nn.Module):
    """Drop-in inference replacement for ``nn.Linear`` storing 2-bit (NF2/Ternary), 3-bit (NF3), 4-bit (NF4/minmax), or 8-bit weights with optional FP16 salient-channel outlier protection."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int = 4,
        bias: bool = True,
        group_size: int = DEFAULT_GROUP_SIZE,
        scheme: str = "nf4",
        double_quant: bool = False,
        fp8_compute: bool = True,
        outlier_cols: int = 0,
    ) -> None:
        super().__init__()
        if bits not in (2, 3, 4, 8):
            raise ValueError("bits must be 2, 3, 4, or 8")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.fp8_compute = bool(fp8_compute)
        max_oc = max(0, in_features // 4) if in_features >= 8 else 0
        self.outlier_cols = max(0, min(int(outlier_cols), max_oc))
        if bits == 8:
            self.scheme = "fp8" if (str(scheme).lower() == "fp8" and hasattr(torch, "float8_e4m3fn")) else "int8"
            self.group_size = in_features
            packed_cols = in_features
            num_groups = 1
            q_dtype = torch.uint8 if self.scheme == "fp8" else torch.int8
        elif bits == 2:
            scheme_low = str(scheme).lower()
            if scheme_low == "ternary5":
                self.scheme = "ternary5"
                gs = max(5, min(group_size, in_features))
                gs = ((gs + 4) // 5) * 5
                self.group_size = gs
                padded_cols = in_features + ((gs - (in_features % gs)) % gs)
                packed_cols = padded_cols // 5
                num_groups = padded_cols // gs
                q_dtype = torch.uint8
            else:
                self.scheme = "ternary" if scheme_low == "ternary" else "nf2"
                gs = max(4, min(group_size, in_features))
                gs = ((gs + 3) // 4) * 4
                self.group_size = gs
                padded_cols = in_features + ((gs - (in_features % gs)) % gs)
                packed_cols = padded_cols // 4
                num_groups = padded_cols // gs
                q_dtype = torch.uint8
        elif bits == 3:
            self.scheme = "nf3"
            gs = max(8, min(group_size, in_features))
            gs = ((gs + 7) // 8) * 8
            self.group_size = gs
            padded_cols = in_features + ((gs - (in_features % gs)) % gs)
            packed_cols = (padded_cols // 8) * 3
            num_groups = padded_cols // gs
            q_dtype = torch.uint8
        else:
            self.scheme = str(scheme)
            gs = max(2, min(group_size, in_features))
            if gs % 2 != 0:
                gs += 1
            self.group_size = gs
            padded_cols = in_features + ((gs - (in_features % gs)) % gs)
            packed_cols = padded_cols // 2
            num_groups = padded_cols // gs
            q_dtype = torch.uint8

        self.double_quant = bool(double_quant and bits in (2, 3, 4) and num_groups > 1)
        self.register_buffer("qweight", torch.zeros((out_features, packed_cols), dtype=q_dtype))
        if self.scheme == "fp8":
            self.register_buffer("scale", torch.ones((1, 1), dtype=torch.float32))
            self.register_buffer("scale_factor", None)
        elif self.double_quant:
            self.register_buffer("scale", torch.ones((out_features, num_groups), dtype=torch.uint8))
            self.register_buffer("scale_factor", torch.ones((out_features, 1), dtype=torch.float16))
        else:
            self.register_buffer("scale", torch.ones((out_features, num_groups), dtype=torch.float16))
            self.register_buffer("scale_factor", None)
        if bits == 4 and self.scheme == "minmax":
            self.register_buffer("zeros", torch.zeros((out_features, num_groups), dtype=torch.float16))
        else:
            self.register_buffer("zeros", None)
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_buffer("bias", None)
        if self.outlier_cols > 0:
            self.register_buffer("outlier_idx", torch.zeros((self.outlier_cols,), dtype=torch.int32))
            self.register_buffer("outlier_w", torch.zeros((out_features, self.outlier_cols), dtype=torch.float16))
        else:
            self.register_buffer("outlier_idx", None)
            self.register_buffer("outlier_w", None)
        self._cached_dt: torch.dtype | None = None
        self._cached_dev: torch.device | None = None
        self._cached_scale: torch.Tensor | None = None
        self._cached_scale_factor: torch.Tensor | None = None
        self._cached_bias: torch.Tensor | None = None
        self._cached_outlier_idx: torch.Tensor | None = None
        self._cached_outlier_w: torch.Tensor | None = None
        self._cached_outlier_w_t: torch.Tensor | None = None
        self._cached_fp8_sb: torch.Tensor | None = None
        self._cached_fp8_inv: torch.Tensor | None = None
        self._cached_fp8_sc: torch.Tensor | None = None
        self._cached_w_fp8_t: torch.Tensor | None = None
        self._fp8_hw_ok: bool | None = None
        self._fast_path: int = -1  # -1=uninit, 0=generic, 1=native_fp8_mm, 2=nf_to_fp8_mm

    def clear_runtime_cache(self) -> None:
        """Reset transient device/dtype caches (used when streaming tensors between CPU and GPU)."""
        self._cached_dt = None
        self._cached_dev = None
        self._cached_scale = None
        self._cached_scale_factor = None
        self._cached_bias = None
        self._cached_outlier_idx = None
        self._cached_outlier_w = None
        self._cached_outlier_w_t = None
        self._cached_fp8_sb = None
        self._cached_fp8_inv = None
        self._cached_fp8_sc = None
        self._cached_w_fp8_t = None
        self._fast_path = -1

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        bits: int = 4,
        group_size: int = DEFAULT_GROUP_SIZE,
        scheme: str = "nf4",
        mse_scale_opt: bool = True,
        double_quant: bool = False,
        fp8_compute: bool = True,
        outlier_cols: int = 0,
    ) -> "PackedLinear":
        """Quantize an ``nn.Linear`` into a ``PackedLinear`` with optional FP16 salient-channel protection."""
        mod = cls(
            linear.in_features,
            linear.out_features,
            bits=bits,
            bias=linear.bias is not None,
            group_size=group_size,
            scheme=scheme,
            double_quant=double_quant,
            fp8_compute=fp8_compute,
            outlier_cols=outlier_cols,
        )
        with torch.no_grad():
            dev = linear.weight.device
            w_src = linear.weight.detach()
            top_idx: torch.Tensor | None = None
            if mod.outlier_cols > 0 and mod.outlier_idx is not None and mod.outlier_w is not None:
                # v0.5.2: Chunked column-salience scan avoids allocating a full FP32 copy + clone of giant layers
                rows = w_src.shape[0]
                if rows > _QUANT_CHUNK_ROWS:
                    col_max = torch.zeros(w_src.shape[1], device=dev, dtype=torch.float32)
                    col_sq = torch.zeros(w_src.shape[1], device=dev, dtype=torch.float32)
                    for r0 in range(0, rows, _QUANT_CHUNK_ROWS):
                        c = w_src[r0 : min(rows, r0 + _QUANT_CHUNK_ROWS)].to(torch.float32)
                        col_max = torch.maximum(col_max, c.abs().amax(dim=0))
                        col_sq.add_(c.square().sum(dim=0))
                        del c
                    salience = col_max + 0.15 * col_sq.sqrt()
                else:
                    w_f32 = w_src.to(torch.float32)
                    salience = w_f32.abs().amax(dim=0) + 0.15 * w_f32.norm(dim=0)
                    del w_f32
                top_idx = torch.topk(salience, k=mod.outlier_cols, largest=True, sorted=True).indices
                out_w = w_src.index_select(1, top_idx).to(torch.float16)
                mod.outlier_idx.copy_(top_idx.to(device=dev, dtype=torch.int32))
                mod.outlier_w.copy_(out_w.to(device=dev))
                del out_w
            q, scale, zeros, _, _ = _quantize_rows(
                w_src, bits, group_size, scheme=mod.scheme, mse_scale_opt=mse_scale_opt, zero_cols=top_idx
            )
            mod.qweight.copy_(q.to(dev))
            if mod.double_quant and mod.scale_factor is not None:
                sq, sf = _quantize_scales_u8(scale.to(torch.float32))
                mod.scale.copy_(sq.to(dev))
                mod.scale_factor.copy_(sf.to(dev))
            else:
                mod.scale.copy_(scale.to(dev))
            if zeros is not None and mod.zeros is not None:
                mod.zeros.copy_(zeros.to(dev))
            if linear.bias is not None and mod.bias is not None:
                # v0.2.0: preserve compact bf16/fp16 bias (50% smaller than fp32) while keeping fp32 modules compatible
                b_dt = linear.bias.dtype if linear.bias.dtype in (torch.float16, torch.bfloat16) else torch.float32
                mod.register_buffer("bias", linear.bias.detach().to(device=dev, dtype=b_dt))
            return mod.to(dev)

    def _resolve_scale(self, dt: torch.dtype) -> torch.Tensor:
        if self._cached_scale is not None:
            return self._cached_scale
        if self.double_quant and self.scale_factor is not None:
            work_dt = dt if dt in (torch.bfloat16, torch.float16) else torch.float32
            sf = self._cached_scale_factor
            if sf is None or sf.dtype != work_dt or sf.device != self.scale_factor.device:
                sf = self.scale_factor if self.scale_factor.dtype == work_dt else self.scale_factor.to(work_dt)
                self._cached_scale_factor = sf
            sc = self.scale.to(work_dt).mul_(sf)
            self._cached_scale = sc
            return sc
        return self.scale

    @property
    def weight(self) -> torch.Tensor:
        """On-the-fly dequantized weight for modules (e.g. MultiheadAttention) reading .weight directly."""
        sc = (
            self.scale.to(torch.float32) * self.scale_factor.to(torch.float32)
            if (self.double_quant and self.scale_factor is not None)
            else self.scale
        )
        base_w = _dequantize_rows(
            self.qweight,
            sc,
            self.zeros,
            self.bits,
            self.in_features,
            self.group_size,
            torch.float32,
            scheme=self.scheme,
        )
        if self.outlier_cols > 0 and self.outlier_idx is not None and self.outlier_w is not None:
            base_w = base_w.clone()
            base_w.index_add_(1, self.outlier_idx.to(torch.long), self.outlier_w.to(torch.float32))
        return base_w

    def _apply_outlier_residual(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if self.outlier_cols > 0 and self._cached_outlier_idx is not None and self._cached_outlier_w_t is not None:
            x_sel = x.index_select(-1, self._cached_outlier_idx).reshape(-1, self.outlier_cols)
            out.reshape(-1, self.out_features).addmm_(x_sel, self._cached_outlier_w_t)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        dev = x.device
        if (
            self._cached_dt != dt
            or self._cached_dev != dev
            or (self._cached_scale is not None and self._cached_scale.device != self.scale.device)
        ):
            self._cached_dt = dt
            self._cached_dev = dev
            if not self.double_quant:
                self._cached_scale = self.scale if self.scale.dtype == dt else self.scale.to(dt)
            else:
                self._cached_scale = None
                self._cached_scale_factor = None
            self._cached_bias = (
                None if self.bias is None else (self.bias if self.bias.dtype == dt else self.bias.to(dt))
            )
            if self.outlier_cols > 0 and self.outlier_idx is not None and self.outlier_w is not None:
                self._cached_outlier_idx = self.outlier_idx.to(device=dev, dtype=torch.long)
                ow = (
                    self.outlier_w if (self.outlier_w.dtype == dt and self.outlier_w.device == dev) else self.outlier_w.to(device=dev, dtype=dt)
                )
                self._cached_outlier_w = ow
                self._cached_outlier_w_t = ow.t().contiguous()
            else:
                self._cached_outlier_idx = None
                self._cached_outlier_w = None
                self._cached_outlier_w_t = None
            self._cached_fp8_sb = None
            self._cached_fp8_inv = None
            self._cached_fp8_sc = None
            self._cached_w_fp8_t = None
            self._fast_path = -1

        # v0.2.0: 1-check compiled hot-path dispatch (eliminates 4-way branch tree on every layer call)
        fp = self._fast_path
        if fp == -1:
            if x.is_cuda and dt in (torch.bfloat16, torch.float16) and (self.in_features & 15) == 0 and (self.out_features & 15) == 0:
                if self._fp8_hw_ok is None:
                    self._fp8_hw_ok = has_fp8_tensor_cores(x.device)
                if self._fp8_hw_ok:
                    if self.scheme == "fp8":
                        fp = 1
                    elif self.fp8_compute and self.bits in (2, 3, 4) and self.zeros is None:
                        fp = 2
                    else:
                        fp = 0
                else:
                    fp = 0
            else:
                fp = 0
            self._fast_path = fp

        if fp == 1:
            orig_shape = x.shape
            x2d = x.reshape(-1, self.in_features)
            if (x2d.shape[0] & 15) == 0:
                if self._cached_fp8_sb is None or self._cached_fp8_sb.device != self.scale.device:
                    self._cached_fp8_sb = self.scale.reshape(()).to(torch.float32)
                    self._cached_w_fp8_t = self.qweight.view(torch.float8_e4m3fn).t()
                x_fp8, xs = _quantize_act_fp8_cached(x, x2d, dt)
                out2d = torch._scaled_mm(
                    x_fp8,
                    self._cached_w_fp8_t,
                    scale_a=xs,
                    scale_b=self._cached_fp8_sb,
                    bias=self._cached_bias,
                    out_dtype=dt,
                    use_fast_accum=True,
                )
                out = out2d.reshape(*orig_shape[:-1], self.out_features)
                return self._apply_outlier_residual(x, out)
        elif fp == 2:
            orig_shape = x.shape
            x2d = x.reshape(-1, self.in_features)
            if x2d.shape[0] >= 256 and (x2d.shape[0] & 15) == 0:
                if self._cached_fp8_sc is None or self._cached_fp8_sb is None or self._cached_fp8_sb.device != self.scale.device:
                    sc = self._resolve_scale(dt)
                    w_amax = sc.to(torch.float32).amax().clamp_min(1e-12)
                    self._cached_fp8_sb = (w_amax / 448.0).reshape(()).to(torch.float32)
                    self._cached_fp8_inv = (448.0 / w_amax).to(dt)
                    self._cached_fp8_sc = sc * self._cached_fp8_inv
                    # v0.5.5: Drop duplicate unscaled _cached_scale once FP8-fused scale is cached (-50% scale cache VRAM)
                    if self.double_quant:
                        self._cached_scale = None
                        self._cached_scale_factor = None
                # Direct Triton NF3/NF4 -> FP8_E4M3FN skips BF16 temp buffer + conversion kernel (~2x faster dequant)
                if (
                    self.bits in (3, 4)
                    and self.scheme in ("nf3", "nf4")
                    and self.qweight.is_cuda
                    and self.qweight.is_contiguous()
                    and _nf3_triton_ok()
                ):
                    from . import triton_dequant as _td

                    rows = self.qweight.shape[0]
                    padded_cols = self._cached_fp8_sc.shape[1] * self.group_size
                    s_t = (
                        self._cached_fp8_sc
                        if (self._cached_fp8_sc.dtype == dt and self._cached_fp8_sc.is_contiguous())
                        else self._cached_fp8_sc.to(dt).contiguous()
                    )
                    if self.bits == 3:
                        lv = _get_nf3_table(self.qweight.device, dt)
                        w_fp8 = _td.nf3_dequant(
                            self.qweight, s_t, lv, rows, padded_cols, self.group_size, torch.float8_e4m3fn
                        )
                    else:
                        lv = _get_nf4_table(self.qweight.device, dt)
                        w_fp8 = _td.nf4_dequant(
                            self.qweight, s_t, lv, rows, padded_cols, self.group_size, torch.float8_e4m3fn
                        )
                    if padded_cols != self.in_features:
                        w_fp8 = w_fp8[:, : self.in_features].contiguous()
                    w_fp8_t = w_fp8.t()
                    del w_fp8
                else:
                    w_dt = _dequantize_rows(
                        self.qweight,
                        self._cached_fp8_sc,
                        None,
                        self.bits,
                        self.in_features,
                        self.group_size,
                        dt,
                        scheme=self.scheme,
                    )
                    w_fp8_t = w_dt.to(torch.float8_e4m3fn).t()
                    del w_dt
                x_fp8, xs = _quantize_act_fp8_cached(x, x2d, dt)
                out2d = torch._scaled_mm(
                    x_fp8,
                    w_fp8_t,
                    scale_a=xs,
                    scale_b=self._cached_fp8_sb,
                    bias=self._cached_bias,
                    out_dtype=dt,
                    use_fast_accum=True,
                )
                del w_fp8_t
                out = out2d.reshape(*orig_shape[:-1], self.out_features)
                return self._apply_outlier_residual(x, out)

        w = _dequantize_rows(
            self.qweight,
            self._resolve_scale(dt),
            self.zeros,
            self.bits,
            self.in_features,
            self.group_size,
            dt,
            scheme=self.scheme,
        )
        out = F.linear(x, w, self._cached_bias)
        return self._apply_outlier_residual(x, out)


class PackedEmbedding(nn.Module):
    """Drop-in inference replacement for ``nn.Embedding`` that dequantizes only queried rows."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        bits: int = 4,
        padding_idx: int | None = None,
        group_size: int = DEFAULT_GROUP_SIZE,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.bits = bits
        self.padding_idx = padding_idx
        self.scheme = "int8" if bits == 8 else "nf4"
        if bits == 8:
            self.group_size = embedding_dim
            packed_cols = embedding_dim
            num_groups = 1
            q_dtype = torch.int8
        else:
            gs = max(2, min(group_size, embedding_dim))
            if gs % 2 != 0:
                gs += 1
            self.group_size = gs
            padded_cols = embedding_dim + ((gs - (embedding_dim % gs)) % gs)
            packed_cols = padded_cols // 2
            num_groups = padded_cols // gs
            q_dtype = torch.uint8

        self.register_buffer("qweight", torch.zeros((num_embeddings, packed_cols), dtype=q_dtype))
        self.register_buffer("scale", torch.ones((num_embeddings, num_groups), dtype=torch.float16))
        self.register_buffer("zeros", None)

    @classmethod
    def from_embedding(
        cls, emb: nn.Embedding, *, bits: int = 4, group_size: int = DEFAULT_GROUP_SIZE
    ) -> "PackedEmbedding":
        """Quantize an ``nn.Embedding`` into a ``PackedEmbedding``."""
        mod = cls(
            emb.num_embeddings,
            emb.embedding_dim,
            bits=bits,
            padding_idx=emb.padding_idx,
            group_size=group_size,
        )
        q, scale, zeros, _, _ = _quantize_rows(emb.weight, bits, group_size, scheme=mod.scheme)
        dev = emb.weight.device
        mod.qweight.copy_(q.to(dev))
        mod.scale.copy_(scale.to(dev))
        if zeros is not None and mod.zeros is not None:
            mod.zeros.copy_(zeros.to(dev))
        return mod.to(dev)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        flat = indices.reshape(-1)
        q_rows = self.qweight.index_select(0, flat)
        s_rows = self.scale.index_select(0, flat)
        z_rows = self.zeros.index_select(0, flat) if self.zeros is not None else None
        deq = _dequantize_rows(
            q_rows, s_rows, z_rows, self.bits, self.embedding_dim, self.group_size, torch.float32, scheme=self.scheme
        )
        if self.padding_idx is not None:
            deq = deq.masked_fill(flat.unsqueeze(-1) == self.padding_idx, 0.0)
        return deq.reshape(*indices.shape, self.embedding_dim)


def pack_module(
    module: nn.Module,
    *,
    bits: int = 4,
    min_numel: int = 128,
    group_size: int = DEFAULT_GROUP_SIZE,
    scheme: str = "nf4",
    mse_scale_opt: bool = True,
    double_quant: bool = False,
    fp8_compute: bool = True,
    outlier_cols: int = 0,
) -> nn.Module:
    """Recursively replace ``nn.Linear`` and ``nn.Embedding`` with packed equivalents in-place."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.weight.numel() >= min_numel:
            setattr(
                module,
                name,
                PackedLinear.from_linear(
                    child,
                    bits=bits,
                    group_size=group_size,
                    scheme=scheme,
                    mse_scale_opt=mse_scale_opt,
                    double_quant=double_quant,
                    fp8_compute=fp8_compute,
                    outlier_cols=outlier_cols,
                ),
            )
        elif isinstance(child, nn.Embedding) and child.weight.numel() >= min_numel:
            emb_bits = 4 if bits in (2, 3) else bits
            setattr(module, name, PackedEmbedding.from_embedding(child, bits=emb_bits, group_size=group_size))
        else:
            pack_module(
                child,
                bits=bits,
                min_numel=min_numel,
                group_size=group_size,
                scheme=scheme,
                mse_scale_opt=mse_scale_opt,
                double_quant=double_quant,
                fp8_compute=fp8_compute,
                outlier_cols=outlier_cols,
            )
    return module


_DEFAULT_SENSITIVE_PATTERNS = (
    "attn",
    "to_q",
    "to_k",
    "to_v",
    "to_out",
    "qkv",
    "x_embedder",
    "final_layer",
    "proj_out",
    "t_embedder",
    "cap_embedder",
)


def pack_module_mixed(
    module: nn.Module,
    *,
    sensitive_bits: int = 8,
    default_bits: int = 4,
    sensitive_patterns: tuple[str, ...] = _DEFAULT_SENSITIVE_PATTERNS,
    min_numel: int = 128,
    group_size: int = DEFAULT_GROUP_SIZE,
    scheme: str = "nf4",
    mse_scale_opt: bool = True,
    double_quant: bool = False,
    adaptive_sensitivity: bool = True,
    sensitivity_threshold: float = 12.0,
    fp8_compute: bool = True,
    outlier_cols: int = 0,
    prefix: str = "",
) -> nn.Module:
    """Quantize sensitive/high-outlier layers at higher precision and bulky MLPs at lower precision."""
    use_fp8_8bit = bool(fp8_compute and has_fp8_tensor_cores())
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and child.weight.numel() >= min_numel:
            lowered = full_name.lower()
            is_sensitive = any(pat in lowered for pat in sensitive_patterns)
            if not is_sensitive and adaptive_sensitivity and sensitive_bits > default_bits:
                is_sensitive = weight_outlier_ratio(child.weight) >= sensitivity_threshold
            bits = sensitive_bits if is_sensitive else default_bits
            if bits == 8:
                layer_scheme = "fp8" if (scheme == "fp8" or (use_fp8_8bit and child.weight.is_cuda)) else "int8"
            elif bits == 2:
                layer_scheme = "ternary5" if scheme == "ternary5" else ("ternary" if scheme == "ternary" else "nf2")
            elif bits == 3:
                layer_scheme = "nf3"
            else:
                layer_scheme = "nf4" if scheme in ("nf2", "ternary", "ternary5", "nf3", "fp8") else scheme
            layer_oc = 0 if bits == 8 else int(outlier_cols)
            setattr(
                module,
                name,
                PackedLinear.from_linear(
                    child,
                    bits=bits,
                    group_size=group_size,
                    scheme=layer_scheme,
                    mse_scale_opt=mse_scale_opt,
                    double_quant=double_quant,
                    fp8_compute=fp8_compute,
                    outlier_cols=layer_oc,
                ),
            )
        elif isinstance(child, nn.Embedding) and child.weight.numel() >= min_numel:
            emb_bits = 4 if sensitive_bits in (2, 3) else sensitive_bits
            setattr(module, name, PackedEmbedding.from_embedding(child, bits=emb_bits, group_size=group_size))
        else:
            pack_module_mixed(
                child,
                sensitive_bits=sensitive_bits,
                default_bits=default_bits,
                sensitive_patterns=sensitive_patterns,
                min_numel=min_numel,
                group_size=group_size,
                scheme=scheme,
                mse_scale_opt=mse_scale_opt,
                double_quant=double_quant,
                adaptive_sensitivity=adaptive_sensitivity,
                sensitivity_threshold=sensitivity_threshold,
                fp8_compute=fp8_compute,
                outlier_cols=outlier_cols,
                prefix=full_name,
            )
    return module


def profile(name: str = "zero", **overrides) -> ResourceProfile:
    """Short alias for ``resolve_resource_profile`` (default: ``zero`` / zero-regym)."""
    return resolve_resource_profile(name, **overrides)


def auto_profile(**overrides) -> ResourceProfile:
    """Select an optimal ``ResourceProfile`` from live FREE GPU VRAM (respecting co-resident models)."""
    vram_gb = 0.0
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_gb = float(free_b) / (1024.0 ** 3)
        except Exception:
            vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
    else:
        from .bus_io import detect_bus_topology

        topo = detect_bus_topology()
        vram_gb = float(topo.get("cuda_total_vram_gb", topo.get("vram_gb", 0.0)) or 0.0)
    # v0.5.3: Always reserve >= 2.0 GB free VRAM for OS/display stability
    safe_vram = max(0.0, vram_gb - 2.0) if vram_gb > 0.0 else 0.0
    if safe_vram >= 9.0:
        chosen = "fp8" if has_fp8_tensor_cores() else "zero"
    elif safe_vram >= 5.5:
        chosen = "mixed"
    elif safe_vram >= 3.5:
        chosen = "ultra"
    elif vram_gb > 0.0:
        chosen = "nano"
    else:
        chosen = "eco"
    return resolve_resource_profile(chosen, **overrides)


def pack(module: nn.Module, profile_name: str = "zero", **overrides) -> nn.Module:
    """One-line model compression using a ResourceProfile (``zero`` | ``fp8`` | ``mixed`` | ``eco`` | ``ultra`` | ``extreme`` | ``titan_120b``)."""
    cfg = resolve_resource_profile(profile_name, **overrides)
    if cfg.quant_mode == "mixed":
        return pack_module_mixed(
            module,
            sensitive_bits=cfg.sensitive_bits,
            default_bits=cfg.quant_bits,
            min_numel=cfg.min_numel,
            group_size=cfg.group_size,
            scheme=cfg.quant_scheme,
            mse_scale_opt=cfg.mse_scale_opt,
            double_quant=cfg.double_quant,
            adaptive_sensitivity=cfg.adaptive_sensitivity,
            sensitivity_threshold=cfg.sensitivity_threshold,
            fp8_compute=cfg.fp8_compute,
            outlier_cols=cfg.outlier_cols,
        )
    return pack_module(
        module,
        bits=cfg.quant_bits,
        min_numel=cfg.min_numel,
        group_size=cfg.group_size,
        scheme=cfg.quant_scheme,
        mse_scale_opt=cfg.mse_scale_opt,
        double_quant=cfg.double_quant,
        fp8_compute=cfg.fp8_compute,
        outlier_cols=0 if cfg.quant_bits == 8 else cfg.outlier_cols,
    )


def _tensor_bytes(t: torch.Tensor) -> int:
    if getattr(t, "is_sparse_csr", False):
        return (
            _tensor_bytes(t.crow_indices())
            + _tensor_bytes(t.col_indices())
            + _tensor_bytes(t.values())
        )
    if getattr(t, "is_sparse", False):
        return _tensor_bytes(t._indices()) + _tensor_bytes(t._values())
    return t.numel() * t.element_size()


class FusedFP8SwiGLU(nn.Module):
    """Fused FP8 SwiGLU MLP replacing separate w1(x), w3(x), w2(...) with 1 combined FP8 w13 GEMM + in-place SiLU."""

    def __init__(self, w13: PackedLinear, w2: PackedLinear, hidden_dim: int) -> None:
        super().__init__()
        self.w13 = w13
        self.w2 = w2
        self.hidden_dim = int(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.w13(x)
        gate, up = gate_up.split(self.hidden_dim, dim=-1)
        return self.w2(F.silu(gate).mul_(up))


def fuse_fp8_swiglu(module: nn.Module) -> int:
    """In-place fuse SwiGLU modules (with FP8 PackedLinear w1, w3, w2) into FusedFP8SwiGLU for fewer GEMM launches."""
    fused = 0
    for name, child in list(module.named_children()):
        w1 = getattr(child, "w1", None)
        w2 = getattr(child, "w2", None)
        w3 = getattr(child, "w3", None)
        if (
            isinstance(w1, PackedLinear)
            and isinstance(w2, PackedLinear)
            and isinstance(w3, PackedLinear)
            and w1.scheme == "fp8"
            and w3.scheme == "fp8"
            and w1.in_features == w3.in_features
            and w1.out_features == w3.out_features
            and w1.bias is None
            and w3.bias is None
            and hasattr(torch, "float8_e4m3fn")
        ):
            s1 = float(w1.scale.item())
            s3 = float(w3.scale.item())
            ratio = max(s1, s3) / max(min(s1, s3), 1e-12)
            if ratio <= 2.5:
                dev = w1.qweight.device
                w1_f = w1.qweight.view(torch.float8_e4m3fn).to(torch.float32) * s1
                w3_f = w3.qweight.view(torch.float8_e4m3fn).to(torch.float32) * s3
                w13_f = torch.cat((w1_f, w3_f), dim=0)
                w_amax = w13_f.abs().amax().clamp_min(1e-12)
                s13 = (w_amax / 448.0).reshape(1, 1).to(torch.float32)
                q13 = torch.clamp(w13_f / s13, -448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
                w13_mod = PackedLinear(
                    w1.in_features,
                    w1.out_features + w3.out_features,
                    bits=8,
                    bias=False,
                    scheme="fp8",
                    fp8_compute=True,
                ).to(dev)
                w13_mod.qweight.copy_(q13)
                w13_mod.scale.copy_(s13.to(dev))
                setattr(module, name, FusedFP8SwiGLU(w13_mod, w2, w1.out_features))
                del w1_f, w3_f, w13_f, q13, w1, w3
                fused += 1
                continue
        fused += fuse_fp8_swiglu(child)
    return fused


class _FusedFP8QKVShared(nn.Module):
    """Shared 3x-wide FP8 PackedLinear backing fused to_q/to_k/to_v attention projections."""

    def __init__(self, qkv: PackedLinear, dim: int) -> None:
        super().__init__()
        self.qkv = qkv
        self.dim = int(dim)
        self._last_x: torch.Tensor | None = None
        self._last_k: torch.Tensor | None = None
        self._last_v: torch.Tensor | None = None

    def run_slot(self, slot: int, x: torch.Tensor) -> torch.Tensor:
        if slot == 0:
            out = self.qkv(x)
            q, k, v = out.split(self.dim, dim=-1)
            self._last_x = x
            self._last_k = k
            self._last_v = v
            return q
        if slot == 1 and self._last_x is x and self._last_k is not None:
            k = self._last_k
            self._last_k = None
            return k
        if slot == 2 and self._last_x is x and self._last_v is not None:
            v = self._last_v
            self._last_x = None
            self._last_v = None
            return v
        # Fallback for cross-attention or out-of-order calls
        out = self.qkv(x)
        return out.split(self.dim, dim=-1)[slot]


class FusedFP8QKVSlot(nn.Module):
    """Lightweight proxy slot replacing to_q / to_k / to_v with 1 shared FP8 QKV GEMM."""

    def __init__(self, shared: _FusedFP8QKVShared, slot: int, *, own_shared: bool = False) -> None:
        super().__init__()
        self.slot = int(slot)
        self.in_features = shared.qkv.in_features
        self.out_features = shared.dim
        if own_shared:
            self._shared = shared
        else:
            # Non-module reference avoids duplicating parameters/buffers in state_dict()
            object.__setattr__(self, "_shared", shared)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._shared.run_slot(self.slot, x)


def fuse_fp8_qkv(module: nn.Module) -> int:
    """In-place fuse FP8 attention projections (to_q, to_k, to_v) into 1 shared FP8 GEMM (zero extra VRAM)."""
    fused = 0
    for child in list(module.modules()):
        tq = getattr(child, "to_q", None)
        tk = getattr(child, "to_k", None)
        tv = getattr(child, "to_v", None)
        if (
            isinstance(tq, PackedLinear)
            and isinstance(tk, PackedLinear)
            and isinstance(tv, PackedLinear)
            and tq.scheme == "fp8"
            and tk.scheme == "fp8"
            and tv.scheme == "fp8"
            and tq.in_features == tk.in_features == tv.in_features
            and tq.out_features == tk.out_features == tv.out_features
            and (tq.bias is None) == (tk.bias is None) == (tv.bias is None)
            and hasattr(torch, "float8_e4m3fn")
        ):
            sq = float(tq.scale.item())
            sk = float(tk.scale.item())
            sv = float(tv.scale.item())
            ratio = max(sq, sk, sv) / max(min(sq, sk, sv), 1e-12)
            if ratio <= 2.5:
                dev = tq.qweight.device
                wq = tq.qweight.view(torch.float8_e4m3fn).to(torch.float32) * sq
                wk = tk.qweight.view(torch.float8_e4m3fn).to(torch.float32) * sk
                wv = tv.qweight.view(torch.float8_e4m3fn).to(torch.float32) * sv
                wqkv = torch.cat((wq, wk, wv), dim=0)
                w_amax = wqkv.abs().amax().clamp_min(1e-12)
                sqkv = (w_amax / 448.0).reshape(1, 1).to(torch.float32)
                qqkv = torch.clamp(wqkv / sqkv, -448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
                has_bias = tq.bias is not None
                qkv_mod = PackedLinear(
                    tq.in_features,
                    tq.out_features * 3,
                    bits=8,
                    bias=has_bias,
                    scheme="fp8",
                    fp8_compute=True,
                ).to(dev)
                qkv_mod.qweight.copy_(qqkv)
                qkv_mod.scale.copy_(sqkv.to(dev))
                if has_bias and tq.bias is not None and tk.bias is not None and tv.bias is not None:
                    bcat = torch.cat((tq.bias.detach(), tk.bias.detach(), tv.bias.detach()), dim=0)
                    qkv_mod.register_buffer("bias", bcat.to(dev))
                shared = _FusedFP8QKVShared(qkv_mod, tq.out_features)
                child.to_q = FusedFP8QKVSlot(shared, 0, own_shared=True)
                child.to_k = FusedFP8QKVSlot(shared, 1, own_shared=False)
                child.to_v = FusedFP8QKVSlot(shared, 2, own_shared=False)
                del wq, wk, wv, wqkv, qqkv, tq, tk, tv
                fused += 1
    return fused


def _concat_packed_linears(mods: Sequence[PackedLinear]) -> PackedLinear | None:
    """Bit-exact vertical concatenation of compatible PackedLinear layers (NF3/NF4/INT4/Ternary5/FP8, v0.6.5)."""
    if len(mods) < 2:
        return None
    m0 = mods[0]
    if m0.scheme not in ("nf3", "nf4", "int4", "nf2", "ternary5", "fp8"):
        return None
    if any(getattr(m, "sparse_out_rows", None) is not None for m in mods):
        return None
    for m in mods[1:]:
        if (
            m.scheme != m0.scheme
            or m.bits != m0.bits
            or m.in_features != m0.in_features
            or m.group_size != m0.group_size
            or m.double_quant != m0.double_quant
            or (m.bias is None) != (m0.bias is None)
            or (m.scale_factor is None) != (m0.scale_factor is None)
            or m.qweight.device != m0.qweight.device
        ):
            return None
    if m0.scheme == "fp8":
        return None  # Handled by fuse_fp8_* with per-tensor scale harmonization

    dev = m0.qweight.device
    total_out = sum(m.out_features for m in mods)
    has_bias = m0.bias is not None

    # Union outlier column indices across fused projections (100% bit-exact!)
    has_out = any(m.outlier_idx is not None and m.outlier_w is not None and m.outlier_idx.numel() > 0 for m in mods)
    union_idx: torch.Tensor | None = None
    union_w: torch.Tensor | None = None
    if has_out:
        all_idx = torch.cat([m.outlier_idx for m in mods if m.outlier_idx is not None and m.outlier_idx.numel() > 0])
        union_idx = torch.unique(all_idx, sorted=True).to(device=dev, dtype=torch.int64)
        idx_map = {int(c): pos for pos, c in enumerate(union_idx.tolist())}
        odtype = next(m.outlier_w.dtype for m in mods if m.outlier_w is not None)
        union_w = torch.zeros((total_out, int(union_idx.numel())), device=dev, dtype=odtype)
        row_off = 0
        for m in mods:
            if m.outlier_idx is not None and m.outlier_w is not None and m.outlier_idx.numel() > 0:
                cols = torch.tensor([idx_map[int(c)] for c in m.outlier_idx.tolist()], device=dev, dtype=torch.long)
                union_w[row_off : row_off + m.out_features, cols] = m.outlier_w.to(device=dev, dtype=odtype)
            row_off += m.out_features

    fused = PackedLinear(
        m0.in_features,
        total_out,
        bits=m0.bits,
        bias=has_bias,
        group_size=m0.group_size,
        scheme=m0.scheme,
        double_quant=m0.double_quant,
        fp8_compute=m0.fp8_compute,
        outlier_cols=int(union_idx.numel()) if union_idx is not None else 0,
    ).to(dev)
    fused.qweight.copy_(torch.cat([m.qweight for m in mods], dim=0))
    fused.scale.copy_(torch.cat([m.scale for m in mods], dim=0))
    if m0.scale_factor is not None and fused.scale_factor is not None:
        fused.scale_factor.copy_(torch.cat([m.scale_factor for m in mods], dim=0))  # type: ignore[arg-type]
    if has_bias:
        fused.register_buffer("bias", torch.cat([m.bias.detach() for m in mods], dim=0).to(dev))  # type: ignore[union-attr]
    if union_idx is not None and union_w is not None:
        fused.outlier_idx.copy_(union_idx)
        fused.outlier_w.copy_(union_w)
    fused.clear_runtime_cache()
    return fused


def fuse_packed_swiglu(module: nn.Module) -> int:
    """Universal bit-exact SwiGLU fusion (w1+w3 -> 1 GEMM) for NF3/NF4/INT4/Ternary5/FP8 PackedLinear (v0.6.5)."""
    fused = fuse_fp8_swiglu(module)
    for name, child in list(module.named_children()):
        if isinstance(child, FusedFP8SwiGLU):
            continue
        w1 = getattr(child, "w1", None)
        w2 = getattr(child, "w2", None)
        w3 = getattr(child, "w3", None)
        if isinstance(w1, PackedLinear) and isinstance(w2, PackedLinear) and isinstance(w3, PackedLinear) and w1.scheme != "fp8":
            if w1.out_features == w3.out_features and w1.bias is None and w3.bias is None:
                w13 = _concat_packed_linears((w1, w3))
                if w13 is not None:
                    setattr(module, name, FusedFP8SwiGLU(w13, w2, w1.out_features))
                    fused += 1
                    continue
        fused += fuse_packed_swiglu(child)
    return fused


def fuse_packed_qkv(module: nn.Module) -> int:
    """Universal bit-exact QKV attention fusion (to_q/k/v -> 1 GEMM) for NF3/NF4/INT4/Ternary5/FP8 (v0.6.5)."""
    fused = fuse_fp8_qkv(module)
    for child in list(module.modules()):
        tq = getattr(child, "to_q", None)
        tk = getattr(child, "to_k", None)
        tv = getattr(child, "to_v", None)
        if isinstance(tq, PackedLinear) and isinstance(tk, PackedLinear) and isinstance(tv, PackedLinear) and tq.scheme != "fp8":
            if tq.out_features == tk.out_features == tv.out_features:
                qkv = _concat_packed_linears((tq, tk, tv))
                if qkv is not None:
                    shared = _FusedFP8QKVShared(qkv, tq.out_features)
                    child.to_q = FusedFP8QKVSlot(shared, 0, own_shared=True)
                    child.to_k = FusedFP8QKVSlot(shared, 1, own_shared=False)
                    child.to_v = FusedFP8QKVSlot(shared, 2, own_shared=False)
                    fused += 1
    return fused


def pin_module_tensors(module: nn.Module) -> nn.Module:
    """Move all parameters & buffers of ``module`` to pinned CPU RAM for max-speed async PCIe DMA streaming."""
    module.to("cpu")
    if not torch.cuda.is_available():
        return module
    for mod in module.modules():
        for pname, p in list(mod._parameters.items()):
            if p is not None and not p.is_pinned():
                mod._parameters[pname] = nn.Parameter(p.detach().contiguous().pin_memory(), requires_grad=False)
        for bname, b in list(mod._buffers.items()):
            if b is not None and not b.is_pinned():
                mod._buffers[bname] = b.detach().contiguous().pin_memory()
    return module


def module_tensor_bytes(module: nn.Module) -> int:
    """Return total bytes of all parameters and buffers held in RAM/VRAM by ``module``."""
    total = 0
    seen: set[int] = set()
    for t in list(module.parameters()) + list(module.buffers()):
        if id(t) not in seen:
            seen.add(id(t))
            total += _tensor_bytes(t)
    return total
