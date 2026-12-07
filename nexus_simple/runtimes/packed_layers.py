"""Runtime packed 4-bit / 8-bit PyTorch layers for actual RAM/VRAM weight reduction.

Uses group-wise asymmetric 4-bit quantization (all 16 levels [0..15] per 64 weights)
or per-row 8-bit quantization, plus FP16 scales/mins and FP16 bias.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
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
_NF3_MID_CACHE: dict[str, torch.Tensor] = {}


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
    vae_offload: bool = False
    vae_tiling: bool = False
    vae_slicing: bool = False
    allow_tf32: bool = True
    cudnn_benchmark: bool = True
    inference_mode: bool = True
    dtype: str = "bfloat16"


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
        vae_offload=False,
        allow_tf32=True,
        inference_mode=True,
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
        vae_offload=False,
        allow_tf32=True,
        inference_mode=True,
    ),
    "max_speed": ResourceProfile(
        name="max_speed",
        quant_mode="int8",
        quant_scheme="nf4",
        quant_bits=8,
        sensitive_bits=8,
        group_size=64,
        min_numel=4096,
        io_chunk_bytes=16 * 1024 * 1024,
        default_steps=5,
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
        vae_offload=True,
        allow_tf32=True,
        inference_mode=True,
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
        vae_offload=True,
        allow_tf32=True,
        inference_mode=True,
    ),
    "weightopt_2bit": ResourceProfile(
        name="weightopt_2bit",
        quant_mode="mixed",
        quant_scheme="ternary",
        quant_bits=2,
        sensitive_bits=4,
        group_size=128,
        min_numel=2048,
        io_chunk_bytes=4 * 1024 * 1024,
        default_steps=9,
        vae_offload=True,
        allow_tf32=True,
        inference_mode=True,
    ),
}


def resolve_resource_profile(profile: str = "zero", **overrides) -> ResourceProfile:
    """Resolve a named ``ResourceProfile`` (default ``zero`` / ``zero-regym``) with optional field overrides."""
    key = (profile or "zero").strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("zero_regym", "zero_regime", "default"):
        key = "zero"
    elif key == "balanced":
        key = "mixed"
    elif key == "4bit":
        key = "eco"
    elif key in ("3bit", "nf3"):
        key = "extreme"
    elif key in ("ultra_compress", "max_compress"):
        key = "ultra"
    elif key in ("maxspeed", "fast", "fastest"):
        key = "max_speed"
    if key not in RESOURCE_PROFILES:
        raise ValueError(f"Unknown resource profile {profile!r}; expected one of {sorted(RESOURCE_PROFILES)}")
    base = RESOURCE_PROFILES[key]
    clean = {k: v for k, v in overrides.items() if v is not None and hasattr(base, k)}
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


def _mse_optimal_nf_quantize(
    wg: torch.Tensor,
    mids: torch.Tensor,
    levels_tbl: torch.Tensor,
    *,
    mse_scale_opt: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find per-group scale (via fast 3-point outlier-clipping MSE search) and NF3/NF4 indices."""
    absmax = wg.abs().amax(dim=-1, keepdim=True)
    base_scale = torch.where(absmax > 1e-12, absmax, torch.ones_like(absmax))
    if not mse_scale_opt:
        wn = torch.clamp(wg / base_scale, -1.0, 1.0)
        return torch.bucketize(wn, mids).to(torch.uint8), base_scale

    best_scale = base_scale
    wn0 = torch.clamp(wg / base_scale, -1.0, 1.0)
    best_u = torch.bucketize(wn0, mids)
    best_err = ((levels_tbl[best_u] * base_scale) - wg).square().sum(dim=-1, keepdim=True)

    for alpha in (0.94, 0.88):
        cand_scale = base_scale * alpha
        wn = torch.clamp(wg / cand_scale, -1.0, 1.0)
        u_c = torch.bucketize(wn, mids)
        err = ((levels_tbl[u_c] * cand_scale) - wg).square().sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, cand_scale, best_scale)
        best_u = torch.where(better, u_c, best_u)

    return best_u.to(torch.uint8), best_scale


def _pack_ternary_2bit(t: torch.Tensor) -> torch.Tensor:
    """Pack ternary values in {-1, 0, +1} (mapped to {0, 1, 2}) 4 per byte (WeightOpt 1.4 bit-plane spirit, 2.0 bpw)."""
    rows = t.shape[0]
    codes = (t + 1).to(torch.uint8).view(rows, -1, 4)
    return (
        codes[..., 0]
        | (codes[..., 1] << 2)
        | (codes[..., 2] << 4)
        | (codes[..., 3] << 6)
    ).contiguous()


def _unpack_ternary_2bit(packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Unpack 2-bit packed ternary codes {0,1,2} back to {-1, 0, +1} in ``dtype``."""
    rows = packed.shape[0]
    c0 = (packed & 0x03).to(torch.int8) - 1
    c1 = ((packed >> 2) & 0x03).to(torch.int8) - 1
    c2 = ((packed >> 4) & 0x03).to(torch.int8) - 1
    c3 = ((packed >> 6) & 0x03).to(torch.int8) - 1
    return torch.stack((c0, c1, c2, c3), dim=-1).reshape(rows, -1).to(dtype)


def _quantize_rows(
    weight: torch.Tensor,
    bits: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    scheme: str = "nf4",
    mse_scale_opt: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
    """Quantize a 2D weight tensor into packed 2-bit (WeightOpt ternary), 3-bit (NF3), 4-bit (NF4/minmax), or 8-bit int8."""
    if bits not in (2, 3, 4, 8):
        raise ValueError("bits must be 2, 3, 4, or 8")
    w = weight.detach().to(torch.float32)
    rows, orig_cols = w.shape
    if bits == 8:
        max_abs = w.abs().amax(dim=1, keepdim=True)
        scale = torch.where(max_abs > 1e-12, max_abs / 127.0, torch.ones_like(max_abs))
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0).to(torch.int8)
        return q, scale.to(torch.float16), None, orig_cols, orig_cols

    if bits == 2:
        gs = max(4, min(group_size, orig_cols))
        gs = ((gs + 3) // 4) * 4
        pad_cols = (gs - (orig_cols % gs)) % gs
        if pad_cols:
            w = F.pad(w, (0, pad_cols), value=0.0)
        num_groups = w.shape[1] // gs
        wg = w.view(rows, num_groups, gs)
        # Optimal ternary threshold Delta = 0.7 * mean(|w|) and scale = mean(|w| where |w| > Delta)
        thresh = 0.7 * wg.abs().mean(dim=-1, keepdim=True)
        pos = wg > thresh
        neg = wg < -thresh
        active = pos | neg
        active_cnt = active.sum(dim=-1, keepdim=True).clamp_min(1)
        scale = (wg.abs() * active).sum(dim=-1, keepdim=True) / active_cnt
        scale = torch.where(scale > 1e-12, scale, torch.ones_like(scale))
        t = pos.to(torch.int8) - neg.to(torch.int8)
        packed = _pack_ternary_2bit(t.view(rows, -1))
        return packed, scale.squeeze(-1).to(torch.float16), None, orig_cols, gs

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
        # 3-bit has only 8 levels: exact absmax preserves outer-tail accuracy (cos=0.99837 on DPT)
        u, scale = _mse_optimal_nf_quantize(wg, mids, tbl, mse_scale_opt=False)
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
        if dtype in (torch.bfloat16, torch.float16):
            s = scale if scale.dtype == dtype else scale.to(dtype)
            return packed.to(dtype) * s
        return (packed.to(torch.float32) * scale.to(torch.float32)).to(dtype)
    rows = packed.shape[0]
    num_groups = scale.shape[1]
    if bits == 2:
        work_dt = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32
        unpacked = _unpack_ternary_2bit(packed, work_dt).view(rows, num_groups, group_size)
        s = scale if scale.dtype == work_dt else scale.to(work_dt)
        out = (unpacked * s.unsqueeze(-1)).view(rows, -1)[:, :orig_cols]
        return out if work_dt == dtype else out.to(dtype)
    if bits == 3:
        work_dt = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32
        tbl = _get_nf3_table(packed.device, work_dt)
        idx = _unpack_3bit_octets(packed).to(torch.int32)
        unpacked = tbl[idx].view(rows, num_groups, group_size)
        s = scale if scale.dtype == work_dt else scale.to(work_dt)
        deq = unpacked * s.unsqueeze(-1)
        out = deq.view(rows, -1)[:, :orig_cols]
        return out if work_dt == dtype else out.to(dtype)
    if scheme in ("nf4", "nf3") or zeros is None:
        work_dt = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32
        byte_lut = _get_nf4_byte_lut(packed.device, work_dt)
        unpacked = byte_lut[packed.to(torch.int32)].view(rows, num_groups, group_size)
        s = scale if scale.dtype == work_dt else scale.to(work_dt)
        deq = unpacked * s.unsqueeze(-1)
        out = deq.view(rows, -1)[:, :orig_cols]
        return out if work_dt == dtype else out.to(dtype)
    hi = (packed >> 4) & 0x0F
    lo = packed & 0x0F
    if dtype in (torch.bfloat16, torch.float16):
        unpacked = torch.stack((hi, lo), dim=-1).reshape(rows, num_groups, group_size).to(dtype)
        deq = unpacked * scale.to(dtype).unsqueeze(-1) + zeros.to(dtype).unsqueeze(-1)
        return deq.view(rows, -1)[:, :orig_cols]
    unpacked = torch.stack((hi, lo), dim=-1).reshape(rows, -1).to(torch.float32)
    ug = unpacked.view(rows, num_groups, group_size)
    deq = ug * scale.unsqueeze(-1).to(torch.float32) + zeros.unsqueeze(-1).to(torch.float32)
    return deq.view(rows, -1)[:, :orig_cols].to(dtype)


class PackedLinear(nn.Module):
    """Drop-in inference replacement for ``nn.Linear`` storing 3-bit (NF3), 4-bit (NF4/minmax), or 8-bit weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int = 4,
        bias: bool = True,
        group_size: int = DEFAULT_GROUP_SIZE,
        scheme: str = "nf4",
        outlier_count: int = 0,
    ) -> None:
        super().__init__()
        if bits not in (2, 3, 4, 8):
            raise ValueError("bits must be 2, 3, 4, or 8")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.scheme = "int8" if bits == 8 else ("ternary" if bits == 2 else ("nf3" if bits == 3 else str(scheme)))
        if bits == 8:
            self.group_size = in_features
            packed_cols = in_features
            num_groups = 1
            q_dtype = torch.int8
        elif bits == 2:
            gs = max(4, min(group_size, in_features))
            gs = ((gs + 3) // 4) * 4
            self.group_size = gs
            padded_cols = in_features + ((gs - (in_features % gs)) % gs)
            packed_cols = padded_cols // 4
            num_groups = padded_cols // gs
            q_dtype = torch.uint8
        elif bits == 3:
            gs = max(8, min(group_size, in_features))
            gs = ((gs + 7) // 8) * 8
            self.group_size = gs
            padded_cols = in_features + ((gs - (in_features % gs)) % gs)
            packed_cols = (padded_cols // 8) * 3
            num_groups = padded_cols // gs
            q_dtype = torch.uint8
        else:
            gs = max(2, min(group_size, in_features))
            if gs % 2 != 0:
                gs += 1
            self.group_size = gs
            padded_cols = in_features + ((gs - (in_features % gs)) % gs)
            packed_cols = padded_cols // 2
            num_groups = padded_cols // gs
            q_dtype = torch.uint8

        self.register_buffer("qweight", torch.zeros((out_features, packed_cols), dtype=q_dtype))
        self.register_buffer("scale", torch.ones((out_features, num_groups), dtype=torch.float16))
        if bits == 4 and self.scheme == "minmax":
            self.register_buffer("zeros", torch.zeros((out_features, num_groups), dtype=torch.float16))
        else:
            self.register_buffer("zeros", None)
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_buffer("bias", None)
        if outlier_count > 0:
            self.register_buffer("outlier_idx", torch.zeros(int(outlier_count), dtype=torch.int32))
            self.register_buffer("outlier_val", torch.zeros(int(outlier_count), dtype=torch.float16))
        else:
            self.register_buffer("outlier_idx", None)
            self.register_buffer("outlier_val", None)
        self._cached_dt: torch.dtype | None = None
        self._cached_scale: torch.Tensor | None = None
        self._cached_bias: torch.Tensor | None = None
        self._cached_outlier_val: torch.Tensor | None = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        bits: int = 4,
        group_size: int = DEFAULT_GROUP_SIZE,
        scheme: str = "nf4",
        mse_scale_opt: bool = True,
        outlier_pct: float = 0.0,
    ) -> "PackedLinear":
        """Quantize an ``nn.Linear`` into a ``PackedLinear`` with optional WeightOpt-style sparse outlier residuals."""
        numel = linear.weight.numel()
        k_out = int(round(numel * float(outlier_pct))) if float(outlier_pct) > 0.0 and bits < 8 else 0
        k_out = min(k_out, numel // 10)
        mod = cls(
            linear.in_features,
            linear.out_features,
            bits=bits,
            bias=linear.bias is not None,
            group_size=group_size,
            scheme=scheme,
            outlier_count=k_out,
        )
        q, scale, zeros, _, _ = _quantize_rows(
            linear.weight, bits, group_size, scheme=mod.scheme, mse_scale_opt=mse_scale_opt
        )
        dev = linear.weight.device
        mod.qweight.copy_(q.to(dev))
        mod.scale.copy_(scale.to(dev))
        if zeros is not None and mod.zeros is not None:
            mod.zeros.copy_(zeros.to(dev))
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(torch.float32))
        if k_out > 0 and mod.outlier_idx is not None and mod.outlier_val is not None:
            deq = _dequantize_rows(
                q.to(dev), scale.to(dev), zeros.to(dev) if zeros is not None else None,
                bits, linear.in_features, mod.group_size, torch.float32, scheme=mod.scheme,
            )
            resid = (linear.weight.detach().to(torch.float32) - deq).reshape(-1)
            _, top_idx = torch.topk(resid.abs(), k_out, sorted=False)
            mod.outlier_idx.copy_(top_idx.to(torch.int32).to(dev))
            mod.outlier_val.copy_(resid.index_select(0, top_idx).to(torch.float16).to(dev))
        return mod.to(dev)

    @property
    def weight(self) -> torch.Tensor:
        """On-the-fly dequantized weight for modules (e.g. MultiheadAttention) reading .weight directly."""
        w = _dequantize_rows(
            self.qweight,
            self.scale,
            self.zeros,
            self.bits,
            self.in_features,
            self.group_size,
            torch.float32,
            scheme=self.scheme,
        )
        if self.outlier_idx is not None and self.outlier_val is not None:
            w = w.contiguous()
            w.view(-1).index_add_(0, self.outlier_idx.to(torch.long), self.outlier_val.to(torch.float32))
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        if self._cached_dt != dt or (self._cached_scale is not None and self._cached_scale.device != self.scale.device):
            self._cached_dt = dt
            self._cached_scale = self.scale if self.scale.dtype == dt else self.scale.to(dt)
            self._cached_bias = (
                None if self.bias is None else (self.bias if self.bias.dtype == dt else self.bias.to(dt))
            )
            self._cached_outlier_val = (
                None if self.outlier_val is None else (self.outlier_val if self.outlier_val.dtype == dt else self.outlier_val.to(dt))
            )
        w = _dequantize_rows(
            self.qweight,
            self._cached_scale if self._cached_scale is not None else self.scale,
            self.zeros,
            self.bits,
            self.in_features,
            self.group_size,
            dt,
            scheme=self.scheme,
        )
        if self.outlier_idx is not None and self._cached_outlier_val is not None:
            w = w.contiguous()
            w.view(-1).index_add_(0, self.outlier_idx.to(torch.long), self._cached_outlier_val)
        return F.linear(x, w, self._cached_bias)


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
) -> nn.Module:
    """Recursively replace ``nn.Linear`` and ``nn.Embedding`` with packed equivalents in-place."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.weight.numel() >= min_numel:
            setattr(module, name, PackedLinear.from_linear(child, bits=bits, group_size=group_size, scheme=scheme))
        elif isinstance(child, nn.Embedding) and child.weight.numel() >= min_numel:
            setattr(module, name, PackedEmbedding.from_embedding(child, bits=bits, group_size=group_size))
        else:
            pack_module(child, bits=bits, min_numel=min_numel, group_size=group_size, scheme=scheme)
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
    prefix: str = "",
) -> nn.Module:
    """Quantize sensitive attention/IO layers at higher precision (8-bit) and bulky MLPs at 4-bit (NF4)."""
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and child.weight.numel() >= min_numel:
            lowered = full_name.lower()
            bits = sensitive_bits if any(pat in lowered for pat in sensitive_patterns) else default_bits
            setattr(module, name, PackedLinear.from_linear(child, bits=bits, group_size=group_size, scheme=scheme))
        elif isinstance(child, nn.Embedding) and child.weight.numel() >= min_numel:
            setattr(module, name, PackedEmbedding.from_embedding(child, bits=sensitive_bits, group_size=group_size))
        else:
            pack_module_mixed(
                child,
                sensitive_bits=sensitive_bits,
                default_bits=default_bits,
                sensitive_patterns=sensitive_patterns,
                min_numel=min_numel,
                group_size=group_size,
                scheme=scheme,
                prefix=full_name,
            )
    return module


def profile(name: str = "zero", **overrides) -> ResourceProfile:
    """Short alias for ``resolve_resource_profile`` (default: ``zero`` / zero-regym)."""
    return resolve_resource_profile(name, **overrides)


def auto_profile(**overrides) -> ResourceProfile:
    """Select an optimal ``ResourceProfile`` from detected GPU VRAM / system bus topology."""
    vram_gb = 0.0
    if torch.cuda.is_available():
        vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
    else:
        from .bus_io import detect_bus_topology

        topo = detect_bus_topology()
        vram_gb = float(topo.get("cuda_total_vram_gb", topo.get("vram_gb", 0.0)) or 0.0)
    if vram_gb >= 12.0:
        chosen = "zero"
    elif vram_gb >= 7.5:
        chosen = "mixed"
    elif vram_gb >= 5.5:
        chosen = "eco"
    elif vram_gb > 0.0:
        chosen = "ultra"
    else:
        chosen = "eco"
    return resolve_resource_profile(chosen, **overrides)


def pack(module: nn.Module, profile_name: str = "zero", **overrides) -> nn.Module:
    """One-line model compression using a ResourceProfile (``zero`` | ``mixed`` | ``eco`` | ``turbo``)."""
    cfg = resolve_resource_profile(profile_name, **overrides)
    if cfg.quant_mode == "mixed":
        return pack_module_mixed(
            module,
            sensitive_bits=cfg.sensitive_bits,
            default_bits=cfg.quant_bits,
            min_numel=cfg.min_numel,
            group_size=cfg.group_size,
            scheme=cfg.quant_scheme,
        )
    return pack_module(
        module,
        bits=cfg.quant_bits,
        min_numel=cfg.min_numel,
        group_size=cfg.group_size,
        scheme=cfg.quant_scheme,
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


def module_tensor_bytes(module: nn.Module) -> int:
    """Return total bytes of all parameters and buffers held in RAM/VRAM by ``module``."""
    total = 0
    seen: set[int] = set()
    for t in list(module.parameters()) + list(module.buffers()):
        if id(t) not in seen:
            seen.add(id(t))
            total += _tensor_bytes(t)
    return total
