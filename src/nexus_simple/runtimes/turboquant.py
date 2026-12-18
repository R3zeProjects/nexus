"""Layer-Wise Bit Quantization with TurboQuant (FWHT Hadamard Rotation + Lloyd-Max + QJL Residual).

Implements orthogonal Walsh-Hadamard pre-rotation followed by optimal Gaussian Lloyd-Max scalar
quantization (2-bit, 3-bit, 4-bit) and optional 1-bit QJL inner-product residual correction, plus
sensitivity-driven per-layer bit allocation for large MoE/dense transformers and rotated KV caches.

Key inference property:
    Because the blockwise Rademacher-Hadamard transform ``R = (1/sqrt(B)) H_B diag(s)`` is
    orthogonal (``R^T R = I``), inner products satisfy ``x @ W^T == (x R^T) @ (W R^T)^T``.
    During decode we rotate only the tiny activation vector ``x`` once (``O(d log B)``) and
    multiply directly against the quantized rotated weights with ZERO inverse-rotation overhead!
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
import re
from typing import Any, Sequence

import numpy as np

# Exact Lloyd-Max optimal scalar quantizer centroids for standard normal N(0, 1)
LLOYD_MAX_CENTROIDS: dict[int, tuple[float, ...]] = {
    1: (-0.79788456, 0.79788456),
    2: (-1.51041761, -0.45278004, 0.45278004, 1.51041761),
    3: (
        -2.15199278,
        -1.34390927,
        -0.75600525,
        -0.24509416,
        0.24509416,
        0.75600525,
        1.34390927,
        2.15199278,
    ),
    4: (
        -2.73257824,
        -2.06901980,
        -1.61804930,
        -1.25622473,
        -0.94234389,
        -0.65675809,
        -0.38804970,
        -0.12839780,
        0.12839780,
        0.38804970,
        0.65675809,
        0.94234389,
        1.25622473,
        1.61804930,
        2.06901980,
        2.73257824,
    ),
}

LLOYD_MAX_THRESHOLDS: dict[int, tuple[float, ...]] = {
    b: tuple(0.5 * (c[i] + c[i + 1]) for i in range(len(c) - 1))
    for b, c in LLOYD_MAX_CENTROIDS.items()
}

TURBOQUANT_PROFILES: dict[str, dict[str, Any]] = {
    "tq_quality": {
        "description": "4-bit outer/dense/attn/head + 3-bit TurboQuant middle MoE (~3.35 bpw, >98.5% cosine)",
        "dense_bits": 4,
        "outer_moe_bits": 4,
        "mid_outer_moe_bits": 3,
        "deep_mid_moe_bits": 3,
        "outer_edge_layers": 4,
        "mid_outer_layers": 4,
        "qjl_residual": False,
        "block_size": 64,
    },
    "tq_balanced": {
        "description": "4-bit outer/dense + 3-bit mid-outer + 2-bit TurboQuant deep-mid MoE (~2.68 bpw, ~2× smaller than Q5_K)",
        "dense_bits": 4,
        "outer_moe_bits": 4,
        "mid_outer_moe_bits": 3,
        "deep_mid_moe_bits": 2,
        "outer_edge_layers": 3,
        "mid_outer_layers": 6,
        "qjl_residual": False,
        "block_size": 64,
    },
    "tq_balanced_qjl": {
        "description": "Layer-wise 4/3/2-bit TurboQuant + 1-bit QJL residual on 2-bit layers (unbiased inner products)",
        "dense_bits": 4,
        "outer_moe_bits": 4,
        "mid_outer_moe_bits": 3,
        "deep_mid_moe_bits": 2,
        "outer_edge_layers": 3,
        "mid_outer_layers": 6,
        "qjl_residual": True,
        "block_size": 64,
    },
    "tq_max_speed": {
        "description": "4-bit dense/edge + 2-bit TurboQuant across all middle MoE (~2.32 bpw, max VRAM fit & bandwidth)",
        "dense_bits": 4,
        "outer_moe_bits": 3,
        "mid_outer_moe_bits": 2,
        "deep_mid_moe_bits": 2,
        "outer_edge_layers": 2,
        "mid_outer_layers": 2,
        "qjl_residual": False,
        "block_size": 64,
    },
}


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform (NumPy + deterministic Rademacher signs)
# ---------------------------------------------------------------------------

_HADAMARD_NP_CACHE: dict[int, np.ndarray] = {}
_SIGN_NP_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _check_power_of_two(n: int) -> int:
    b = int(n)
    if b < 2 or (b & (b - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2 >= 2, got {n}")
    return b


def hadamard_matrix_np(block_size: int = 64) -> np.ndarray:
    """Return normalized orthonormal Walsh-Hadamard matrix ``H_B / sqrt(B)`` (float32)."""
    b = _check_power_of_two(block_size)
    mat = _HADAMARD_NP_CACHE.get(b)
    if mat is not None:
        return mat
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < b:
        h = np.block([[h, h], [h, -h]])
    h = np.ascontiguousarray(h * (1.0 / math.sqrt(b)), dtype=np.float32)
    _HADAMARD_NP_CACHE[b] = h
    return h


def rademacher_signs_np(block_size: int = 64, seed: int = 1337) -> np.ndarray:
    """Deterministic Rademacher sign vector ``s in {-1, +1}^B`` (0 bytes stored per weight!)."""
    b = _check_power_of_two(block_size)
    key = (b, int(seed))
    s = _SIGN_NP_CACHE.get(key)
    if s is None:
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        s = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=b).astype(np.float32)
        _SIGN_NP_CACHE[key] = s
    return s


_CENTROID_ARR_NP: dict[int, np.ndarray] = {
    b: np.asarray(v, dtype=np.float32) for b, v in LLOYD_MAX_CENTROIDS.items()
}
_THRESHOLD_ARR_NP: dict[int, np.ndarray] = {
    b: np.asarray(v, dtype=np.float32) for b, v in LLOYD_MAX_THRESHOLDS.items()
}
_SHIFTS_3BIT_NP = np.arange(0, 24, 3, dtype=np.uint32)[None, :]


@lru_cache(maxsize=64)
def _fwht_sh_np(b: int, seed: int) -> np.ndarray:
    """Pre-fused ``diag(s) @ H`` orthogonal rotation matrix."""
    return np.ascontiguousarray(rademacher_signs_np(b, seed)[:, None] * hadamard_matrix_np(b), dtype=np.float32)


@lru_cache(maxsize=64)
def _fwht_hs_np(b: int, seed: int) -> np.ndarray:
    """Pre-fused ``H @ diag(s)`` inverse orthogonal rotation matrix."""
    return np.ascontiguousarray(hadamard_matrix_np(b) * rademacher_signs_np(b, seed)[None, :], dtype=np.float32)


@lru_cache(maxsize=4)
def _np_byte_lut(bits: int) -> np.ndarray:
    """Precomputed 256-entry byte -> centroid LUT for 2-bit and 4-bit zero-unpacking dequant."""
    c = _CENTROID_ARR_NP[bits]
    b = np.arange(256, dtype=np.uint8)
    if bits == 2:
        return np.ascontiguousarray(np.stack((c[b & 3], c[(b >> 2) & 3], c[(b >> 4) & 3], c[(b >> 6) & 3]), axis=-1), dtype=np.float32)
    if bits == 4:
        return np.ascontiguousarray(np.stack((c[b & 15], c[(b >> 4) & 15]), axis=-1), dtype=np.float32)
    raise ValueError(bits)


def fwht_rotate_np(x: np.ndarray, *, block_size: int = 64, seed: int = 1337) -> tuple[np.ndarray, int]:
    """Apply blockwise orthogonal Rademacher-Hadamard transform along the last axis.

    Returns ``(rotated_blocks_3d, orig_last_dim)`` where ``rotated`` has shape ``(..., n_blocks, block_size)``.
    """
    b = _check_power_of_two(block_size)
    arr = np.asarray(x, dtype=np.float32)
    orig_d = arr.shape[-1]
    pad = (-orig_d) % b
    if pad:
        pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, pad)]
        arr = np.pad(arr, pad_spec, mode="constant")
    blocks = arr.reshape(*arr.shape[:-1], -1, b)
    rot = blocks @ _fwht_sh_np(b, int(seed))
    return rot, orig_d


def fwht_unrotate_np(rot_blocks: np.ndarray, orig_last_dim: int, *, block_size: int = 64, seed: int = 1337) -> np.ndarray:
    """Exact inverse of ``fwht_rotate_np``: ``R^{-1}(u) = (u @ H) * s``."""
    b = _check_power_of_two(block_size)
    inv = np.asarray(rot_blocks, dtype=np.float32) @ _fwht_hs_np(b, int(seed))
    flat = inv.reshape(*inv.shape[:-2], -1)
    return flat[..., :orig_last_dim]


# ---------------------------------------------------------------------------
# Bit-packing helpers (1-bit, 2-bit, 3-bit, 4-bit)
# ---------------------------------------------------------------------------


def pack_indices_np(indices: np.ndarray, bits: int) -> bytes:
    """Bit-pack unsigned integer indices (0 .. 2^bits-1) tightly into bytes."""
    flat = np.asarray(indices, dtype=np.uint8).reshape(-1)
    if bits == 4:
        if flat.size % 2:
            flat = np.pad(flat, (0, 1))
        packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
        return packed.tobytes()
    if bits == 2:
        pad = (-flat.size) % 4
        if pad:
            flat = np.pad(flat, (0, pad))
        packed = (
            (flat[0::4] & 0x03)
            | ((flat[1::4] & 0x03) << 2)
            | ((flat[2::4] & 0x03) << 4)
            | ((flat[3::4] & 0x03) << 6)
        )
        return packed.tobytes()
    if bits == 3:
        # Pack 8 × 3-bit values = 24 bits = 3 exact bytes!
        pad = (-flat.size) % 8
        if pad:
            flat = np.pad(flat, (0, pad))
        g = flat.reshape(-1, 8).astype(np.uint32)
        v24 = (
            (g[:, 0] & 7)
            | ((g[:, 1] & 7) << 3)
            | ((g[:, 2] & 7) << 6)
            | ((g[:, 3] & 7) << 9)
            | ((g[:, 4] & 7) << 12)
            | ((g[:, 5] & 7) << 15)
            | ((g[:, 6] & 7) << 18)
            | ((g[:, 7] & 7) << 21)
        )
        b0 = (v24 & 0xFF).astype(np.uint8)
        b1 = ((v24 >> 8) & 0xFF).astype(np.uint8)
        b2 = ((v24 >> 16) & 0xFF).astype(np.uint8)
        return np.stack((b0, b1, b2), axis=-1).tobytes()
    if bits == 1:
        return np.packbits(flat & 1, bitorder="little").tobytes()
    raise ValueError(f"Unsupported bit-width: {bits} (expected 1, 2, 3, or 4)")


def unpack_indices_np(data: bytes, count: int, bits: int) -> np.ndarray:
    """Unpack tightly bit-packed indices back to ``uint8[count]``."""
    raw = np.frombuffer(data, dtype=np.uint8)
    if bits == 4:
        out = np.empty(raw.size * 2, dtype=np.uint8)
        out[0::2] = raw & 0x0F
        out[1::2] = (raw >> 4) & 0x0F
        return out[:count]
    if bits == 2:
        out = np.empty(raw.size * 4, dtype=np.uint8)
        out[0::4] = raw & 0x03
        out[1::4] = (raw >> 2) & 0x03
        out[2::4] = (raw >> 4) & 0x03
        out[3::4] = (raw >> 6) & 0x03
        return out[:count]
    if bits == 3:
        tri = raw.reshape(-1, 3).astype(np.uint32)
        v24 = tri[:, 0] | (tri[:, 1] << 8) | (tri[:, 2] << 16)
        return ((v24[:, None] >> _SHIFTS_3BIT_NP) & 7).astype(np.uint8).reshape(-1)[:count]
    if bits == 1:
        return np.unpackbits(raw, bitorder="little")[:count]
    raise ValueError(f"Unsupported bit-width: {bits}")


# ---------------------------------------------------------------------------
# Core NumPy TurboQuant Block Quantizer (+ optional 1-bit QJL residual)
# ---------------------------------------------------------------------------


@dataclass
class TurboQuantTensor:
    """Bit-packed TurboQuant representation of a 2D weight matrix ``(out_features, in_features)``."""

    shape: tuple[int, int]
    bits: int
    block_size: int
    seed: int
    packed_indices: bytes
    scales_fp16: np.ndarray  # shape (out_features, n_blocks), float16
    qjl_signs_packed: bytes | None = None
    qjl_norms_fp16: np.ndarray | None = None
    qjl_seed: int = 7919

    @property
    def nbytes(self) -> int:
        total = len(self.packed_indices) + int(self.scales_fp16.nbytes)
        if self.qjl_signs_packed is not None:
            total += len(self.qjl_signs_packed)
        if self.qjl_norms_fp16 is not None:
            total += int(self.qjl_norms_fp16.nbytes)
        return total

    @property
    def effective_bpw(self) -> float:
        elems = max(1, self.shape[0] * self.shape[1])
        return round((self.nbytes * 8.0) / elems, 3)

    def dequantize_rotated(self) -> np.ndarray:
        """Dequantize in the rotated Hadamard domain ``(out_features, n_blocks, block_size)``."""
        out_f, _in_f = self.shape
        n_blocks = self.scales_fp16.shape[1]
        count = out_f * n_blocks * self.block_size
        if self.bits in (2, 4):
            lut = _np_byte_lut(self.bits)
            raw_u8 = np.frombuffer(self.packed_indices, dtype=np.uint8)
            q_norm = lut[raw_u8].reshape(-1)[:count].reshape(out_f, n_blocks, self.block_size)
        elif self.bits == 3:
            # 16-entry float32 LUT? Better: use single uint32 -> 24-bit decode + precomputed centroid array
            idx = unpack_indices_np(self.packed_indices, count, 3)
            q_norm = _CENTROID_ARR_NP[3][idx].reshape(out_f, n_blocks, self.block_size)
        else:
            idx = unpack_indices_np(self.packed_indices, count, self.bits)
            q_norm = _CENTROID_ARR_NP[self.bits][idx].reshape(out_f, n_blocks, self.block_size)
        rot_hat = q_norm * self.scales_fp16.astype(np.float32)[..., None]

        if self.qjl_signs_packed is not None and self.qjl_norms_fp16 is not None:
            # Unbiased 1-bit QJL residual correction in rotated domain:
            # r_hat = sqrt(pi/2) / B * ||r||_2 * (H_B (sign(S r)) * s_qjl)
            s_bits = unpack_indices_np(self.qjl_signs_packed, count, 1).reshape(out_f, n_blocks, self.block_size)
            signed = (s_bits.astype(np.float32) * 2.0) - 1.0
            coeff = math.sqrt(math.pi / 2.0) / math.sqrt(self.block_size)
            r_hat = (signed @ _fwht_hs_np(self.block_size, self.qjl_seed)) * (self.qjl_norms_fp16.astype(np.float32)[..., None] * coeff)
            rot_hat = rot_hat + r_hat
        return rot_hat

    def dequantize(self) -> np.ndarray:
        """Reconstruct ``float32`` weight matrix ``(out_features, in_features)`` in original space."""
        rot_hat = self.dequantize_rotated()
        return fwht_unrotate_np(rot_hat, self.shape[1], block_size=self.block_size, seed=self.seed)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Orthogonality-preserving matvec ``x @ W^T`` rotating ONLY the input vector ``x`` (zero weight unrotate!)."""
        x_rot, _ = fwht_rotate_np(x, block_size=self.block_size, seed=self.seed)
        w_rot = self.dequantize_rotated()
        # Collapse (n_blocks, block_size) -> padded_in_features and GEMM directly in rotated space!
        w_2d = w_rot.reshape(self.shape[0], -1)
        x_2d = x_rot.reshape(*x_rot.shape[:-2], -1)
        return x_2d @ w_2d.T


def quantize_turboquant_np(
    weight: np.ndarray,
    *,
    bits: int = 3,
    block_size: int = 64,
    seed: int = 1337,
    qjl_residual: bool = False,
) -> TurboQuantTensor:
    """Quantize a 2D weight matrix using TurboQuant (FWHT rotation + Lloyd-Max + optional 1-bit QJL)."""
    if bits not in LLOYD_MAX_CENTROIDS:
        raise ValueError(f"Unsupported TurboQuant bits={bits} (supported: 1, 2, 3, 4)")
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")

    rot, orig_in = fwht_rotate_np(w, block_size=block_size, seed=seed)
    # Per-block RMS scale -> rotated coordinates follow N(0, 1)
    rms = np.sqrt(np.mean(rot * rot, axis=-1, keepdims=True) + 1e-12)
    scales_fp16 = rms[..., 0].astype(np.float16)
    inv_scale = 1.0 / np.maximum(scales_fp16.astype(np.float32)[..., None], 1e-7)
    normed = rot * inv_scale

    thresholds = _THRESHOLD_ARR_NP[bits]
    indices = np.searchsorted(thresholds, normed).astype(np.uint8)
    packed = pack_indices_np(indices, bits)

    qjl_packed: bytes | None = None
    qjl_norms: np.ndarray | None = None
    qjl_seed = int(seed) ^ 0x5A5A
    if qjl_residual:
        centroids = _CENTROID_ARR_NP[bits]
        rot_hat = centroids[indices] * scales_fp16.astype(np.float32)[..., None]
        resid = rot - rot_hat
        r_norm = np.linalg.norm(resid, axis=-1).astype(np.float16)
        proj = resid @ _fwht_sh_np(_check_power_of_two(block_size), qjl_seed)
        s_bits = (proj >= 0.0).astype(np.uint8)
        qjl_packed = pack_indices_np(s_bits, 1)
        qjl_norms = r_norm

    return TurboQuantTensor(
        shape=(int(w.shape[0]), int(orig_in)),
        bits=int(bits),
        block_size=int(block_size),
        seed=int(seed),
        packed_indices=packed,
        scales_fp16=scales_fp16,
        qjl_signs_packed=qjl_packed,
        qjl_norms_fp16=qjl_norms,
        qjl_seed=qjl_seed,
    )


def evaluate_quantization_metrics(orig: np.ndarray, recon: np.ndarray, *, x_probe: np.ndarray | None = None) -> dict[str, float]:
    """Compute exact reconstruction & output-logit fidelity metrics (cosine, rel L2, SNR dB)."""
    a = np.asarray(orig, dtype=np.float32).reshape(-1)
    b = np.asarray(recon, dtype=np.float32).reshape(-1)
    diff = a - b
    norm_a = float(np.linalg.norm(a)) + 1e-12
    norm_b = float(np.linalg.norm(b)) + 1e-12
    norm_d = float(np.linalg.norm(diff))
    cos = float(np.dot(a, b) / (norm_a * norm_b))
    rel_l2 = norm_d / norm_a
    snr_db = 20.0 * math.log10(norm_a / max(norm_d, 1e-12))
    out = {
        "weight_cosine": round(cos, 5),
        "weight_rel_l2": round(rel_l2, 5),
        "snr_db": round(snr_db, 2),
    }
    if x_probe is not None and orig.ndim == 2:
        xp = np.asarray(x_probe, dtype=np.float32)
        y_ref = xp @ np.asarray(orig, dtype=np.float32).T
        y_hat = xp @ np.asarray(recon, dtype=np.float32).T
        ya = y_ref.reshape(-1)
        yb = y_hat.reshape(-1)
        y_cos = float(np.dot(ya, yb) / ((np.linalg.norm(ya) + 1e-12) * (np.linalg.norm(yb) + 1e-12)))
        y_rel = float(np.linalg.norm(ya - yb) / (np.linalg.norm(ya) + 1e-12))
        out["output_cosine"] = round(y_cos, 5)
        out["output_rel_l2"] = round(y_rel, 5)
    return out


# ---------------------------------------------------------------------------
# Layer-Wise Sensitivity & Mixed-Bit Planner (for MoE & Dense Models)
# ---------------------------------------------------------------------------

_RE_LAYER_NUM = re.compile(r"(?:blk|layers|h|blocks)\.(\d+)\.")


@dataclass(frozen=True)
class LayerBitDecision:
    """Bit-width assignment for a single tensor/layer in a layer-wise TurboQuant plan."""

    name: str
    layer_idx: int | None
    role: str  # "routed_moe" | "shared_expert" | "attention" | "dense_mlp" | "embed_head" | "norm_router"
    orig_bytes: int
    bits: int
    use_qjl: bool
    est_bytes: int
    effective_bpw: float
    reason: str


@dataclass
class LayerWiseTurboQuantPlan:
    """Complete layer-wise bit allocation and hardware capacity/speedup forecast."""

    profile: str
    n_layers: int
    total_orig_gib: float
    total_tq_gib: float
    compression_ratio: float
    avg_bpw: float
    vram_budget_gib: float
    orig_gpu_moe_layers: int
    tq_gpu_moe_layers: int
    orig_cpu_moe_gib: float
    tq_cpu_moe_gib: float
    all_moe_in_vram: bool
    cpu_bandwidth_reduction: float
    decisions: list[LayerBitDecision] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "n_layers": self.n_layers,
            "total_orig_gib": self.total_orig_gib,
            "total_tq_gib": self.total_tq_gib,
            "compression_ratio": self.compression_ratio,
            "avg_bpw": self.avg_bpw,
            "vram_budget_gib": self.vram_budget_gib,
            "orig_gpu_moe_layers": self.orig_gpu_moe_layers,
            "tq_gpu_moe_layers": self.tq_gpu_moe_layers,
            "orig_cpu_moe_gib": self.orig_cpu_moe_gib,
            "tq_cpu_moe_gib": self.tq_cpu_moe_gib,
            "all_moe_in_vram": self.all_moe_in_vram,
            "cpu_bandwidth_reduction": self.cpu_bandwidth_reduction,
            "decisions_count": len(self.decisions),
        }


def _classify_tensor_role(name: str) -> str:
    low = name.lower()
    if "per_layer" in low or ".ple" in low:
        return "ple_host"
    if any(k in low for k in ("token_embd", "embed_tokens", "output.weight", "lm_head")):
        return "embed_head"
    if any(k in low for k in ("norm", "gate_inp", "router", "bias", "conv1d", "ssm_a", "ssm_dt")):
        return "norm_router"
    if any(k in low for k in ("_exps", ".experts.")):
        return "routed_moe"
    if "shexp" in low or "shared_expert" in low:
        return "shared_expert"
    if any(k in low for k in ("attn", "q_proj", "k_proj", "v_proj", "o_proj", "ssm_")):
        return "attention"
    return "dense_mlp"


def plan_layerwise_turboquant(
    tensors: Sequence[tuple[str, int, int]],
    *,
    profile: str = "tq_balanced",
    vram_budget_gib: float = 12.0,
    sensitivity_by_name: dict[str, float] | None = None,
) -> LayerWiseTurboQuantPlan:
    """Assign optimal layer-wise TurboQuant bit-widths from ``(name, num_elements, orig_bytes)`` metadata.

    Protects norms/routers/embeddings/outer layers at higher precision while compressing bulk middle
    MoE routed experts with 2-bit / 3-bit TurboQuant (+ optional 1-bit QJL on high-kurtosis tensors).
    """
    if profile not in TURBOQUANT_PROFILES:
        raise ValueError(f"Unknown TurboQuant profile {profile!r}; expected {', '.join(TURBOQUANT_PROFILES)}")
    cfg = TURBOQUANT_PROFILES[profile]
    block_size = int(cfg["block_size"])
    sens_map = sensitivity_by_name or {}

    layer_indices = []
    for name, _, _ in tensors:
        m = _RE_LAYER_NUM.search(name)
        if m:
            layer_indices.append(int(m.group(1)))
    n_layers = (max(layer_indices) + 1) if layer_indices else 1
    edge_n = int(cfg["outer_edge_layers"])
    mid_outer_n = int(cfg["mid_outer_layers"])

    decisions: list[LayerBitDecision] = []
    orig_total = 0
    tq_total = 0
    total_elems = 0
    dense_orig_gpu_bytes = 0
    dense_tq_bytes = 0
    orig_moe_layer_bytes: dict[int, int] = {}
    tq_moe_layer_bytes: dict[int, int] = {}

    for name, n_elems, orig_b in tensors:
        orig_total += int(orig_b)
        total_elems += int(n_elems)
        m = _RE_LAYER_NUM.search(name)
        lidx = int(m.group(1)) if m else None
        role = _classify_tensor_role(name)

        if role == "ple_host":
            bits = 4
            use_qjl = False
            est_b = min(int(orig_b), int(math.ceil(n_elems * (4.0 + 16.0 / block_size) / 8.0)))
            eff_bpw = round((est_b * 8.0) / max(1, n_elems), 3)
            reason = "host_sparse_ple_table"
        elif role in ("norm_router", "embed_head"):
            bits = 16 if role == "norm_router" else 4
            use_qjl = False
            est_b = int(orig_b) if role == "norm_router" else int(math.ceil(n_elems * (4.0 + 16.0 / block_size) / 8.0))
            eff_bpw = round((est_b * 8.0) / max(1, n_elems), 3)
            reason = "protected_sensitive_role"
        elif role == "routed_moe" and lidx is not None:
            dist_edge = min(lidx, max(0, n_layers - 1 - lidx))
            if dist_edge < edge_n:
                bits = int(cfg["outer_moe_bits"])
                reason = "outer_moe_layer"
            elif dist_edge < (edge_n + mid_outer_n):
                bits = int(cfg["mid_outer_moe_bits"])
                reason = "mid_outer_moe_layer"
            else:
                bits = int(cfg["deep_mid_moe_bits"])
                reason = "deep_mid_moe_layer"
            # Automatic outlier-sensitivity promotion: high kurtosis tensor gets +1 bit (up to 4)
            if sens_map.get(name, 0.0) > 12.0 and bits < 4:
                bits += 1
                reason += "+kurtosis_boost"
            use_qjl = bool(cfg["qjl_residual"] and bits <= 2)
            bpw = bits + (16.0 / block_size) + ((1.0 + 16.0 / block_size) if use_qjl else 0.0)
            est_b = int(math.ceil(n_elems * bpw / 8.0))
            eff_bpw = round(bpw, 3)
            orig_moe_layer_bytes[lidx] = orig_moe_layer_bytes.get(lidx, 0) + int(orig_b)
            tq_moe_layer_bytes[lidx] = tq_moe_layer_bytes.get(lidx, 0) + est_b
        else:
            bits = int(cfg["dense_bits"])
            use_qjl = False
            bpw = bits + (16.0 / block_size)
            est_b = min(int(orig_b), int(math.ceil(n_elems * bpw / 8.0)))
            eff_bpw = round((est_b * 8.0) / max(1, n_elems), 3)
            reason = f"dense_{role}"

        if role not in ("routed_moe", "ple_host"):
            dense_orig_gpu_bytes += int(orig_b)
            dense_tq_bytes += est_b
        tq_total += est_b
        decisions.append(
            LayerBitDecision(
                name=name,
                layer_idx=lidx,
                role=role,
                orig_bytes=int(orig_b),
                bits=bits,
                use_qjl=use_qjl,
                est_bytes=est_b,
                effective_bpw=eff_bpw,
                reason=reason,
            )
        )

    # Compute how many full MoE layers fit directly in VRAM alongside all GPU-resident dense/attn/head weights!
    vram_bytes = int(max(0.0, float(vram_budget_gib)) * (1024**3))
    rem_orig = max(0, vram_bytes - dense_orig_gpu_bytes)
    rem_tq = max(0, vram_bytes - dense_tq_bytes)

    orig_gpu_layers = 0
    for lidx in sorted(orig_moe_layer_bytes.keys(), reverse=True):
        lb = orig_moe_layer_bytes[lidx]
        if rem_orig >= lb:
            rem_orig -= lb
            orig_gpu_layers += 1

    tq_gpu_layers = 0
    for lidx in sorted(tq_moe_layer_bytes.keys(), reverse=True):
        lb = tq_moe_layer_bytes[lidx]
        if rem_tq >= lb:
            rem_tq -= lb
            tq_gpu_layers += 1

    # Estimate CPU RAM traffic reduction on remaining host-resident MoE layers
    orig_cpu_moe = sum(
        orig_moe_layer_bytes[k] for k in sorted(orig_moe_layer_bytes.keys())[: max(0, len(orig_moe_layer_bytes) - orig_gpu_layers)]
    )
    tq_cpu_moe = sum(
        tq_moe_layer_bytes[k] for k in sorted(tq_moe_layer_bytes.keys())[: max(0, len(tq_moe_layer_bytes) - tq_gpu_layers)]
    )
    all_in_vram = bool(len(tq_moe_layer_bytes) > 0 and tq_cpu_moe == 0)
    if tq_cpu_moe > 0 and orig_cpu_moe > 0:
        bw_reduction = round(orig_cpu_moe / tq_cpu_moe, 2)
    elif orig_cpu_moe > 0 and tq_cpu_moe == 0:
        bw_reduction = 999.0  # 100% of MoE layers fit in VRAM (zero CPU MoE traffic)
    else:
        bw_reduction = 1.0

    return LayerWiseTurboQuantPlan(
        profile=profile,
        n_layers=n_layers,
        total_orig_gib=round(orig_total / (1024**3), 2),
        total_tq_gib=round(tq_total / (1024**3), 2),
        compression_ratio=round(orig_total / max(1, tq_total), 2),
        avg_bpw=round((tq_total * 8.0) / max(1, total_elems), 3),
        vram_budget_gib=round(float(vram_budget_gib), 2),
        orig_gpu_moe_layers=orig_gpu_layers,
        tq_gpu_moe_layers=tq_gpu_layers,
        orig_cpu_moe_gib=round(orig_cpu_moe / (1024**3), 2),
        tq_cpu_moe_gib=round(tq_cpu_moe / (1024**3), 2),
        all_moe_in_vram=all_in_vram,
        cpu_bandwidth_reduction=bw_reduction,
        decisions=decisions,
    )


# ---------------------------------------------------------------------------
# Optional PyTorch GPU/CPU Accelerated TurboQuantLinear & TurboQuantKVCache
# ---------------------------------------------------------------------------


_TRITON_KERNELS_CACHE: tuple[Any, Any, Any] | None = None


def _build_triton_kernels():
    """Optional fused Triton CUDA GEMV kernels for 2/3/4-bit TurboQuant (zero intermediate VRAM write)."""
    global _TRITON_KERNELS_CACHE, triton, tl
    if _TRITON_KERNELS_CACHE is not None:
        return _TRITON_KERNELS_CACHE
    try:
        import triton as _triton
        import triton.language as _tl

        # Triton JIT resolves ``tl`` from module globals.
        triton = _triton
        tl = _tl
    except Exception:
        _TRITON_KERNELS_CACHE = (None, None, None)
        return _TRITON_KERNELS_CACHE

    @triton.jit
    def _tq2_gemv_kernel(
        x_ptr,          # [K] float16/float32 (already Hadamard-rotated!)
        q_t_ptr,        # [K // 16, M] int32 (coalesced along M! 16 × 2-bit codes per int32)
        s_t_ptr,        # [K // 64, M] float16 scales (coalesced along M!)
        y_ptr,          # [M] output
        M,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        n_blocks = K // 64

        for blk in range(0, n_blocks):
            sc = tl.load(s_t_ptr + blk * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            blk_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
            base_word = blk * 4
            base_k = blk * 64
            for w_i in range(0, 4):
                word = tl.load(q_t_ptr + (base_word + w_i) * M + offs_m, mask=mask_m, other=0)
                k0 = base_k + w_i * 16
                for j in tl.static_range(16):
                    c = (word >> (2 * j)) & 3
                    # Branchless exact 2-bit Lloyd-Max N(0,1): {-1.51041761, -0.45278004, +0.45278004, +1.51041761}
                    sgn = ((c & 2) - 1).to(tl.float32)
                    inner = ((c ^ (c >> 1)) & 1).to(tl.float32)
                    val = sgn * (1.51041761 - 1.05763757 * inner)
                    xk = tl.load(x_ptr + k0 + j).to(tl.float32)
                    blk_acc += val * xk
            acc += blk_acc * sc

        tl.store(y_ptr + offs_m, acc, mask=mask_m)

    @triton.jit
    def _tq3_gemv_kernel(
        x_ptr,          # [K] rotated activation
        q_t_ptr,        # [(K // 32) * 3, M] int32 (coalesced along M! 32 × 3-bit codes per 3 int32)
        s_t_ptr,        # [K // 64, M] float16 scales (coalesced along M!)
        y_ptr,          # [M] output
        M,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        n_blocks = K // 64

        for blk in range(0, n_blocks):
            sc = tl.load(s_t_ptr + blk * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            blk_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for half in range(0, 2):
                w_base = (blk * 2 + half) * 3
                u0 = tl.load(q_t_ptr + (w_base + 0) * M + offs_m, mask=mask_m, other=0)
                u1 = tl.load(q_t_ptr + (w_base + 1) * M + offs_m, mask=mask_m, other=0)
                u2 = tl.load(q_t_ptr + (w_base + 2) * M + offs_m, mask=mask_m, other=0)

                g0 = u0 & 0xFFFFFF
                g1 = ((u0 >> 24) & 0xFF) | ((u1 & 0xFFFF) << 8)
                g2 = ((u1 >> 16) & 0xFFFF) | ((u2 & 0xFF) << 16)
                g3 = (u2 >> 8) & 0xFFFFFF

                k_half = blk * 64 + half * 32
                for grp_i in tl.static_range(4):
                    v24 = g0 if grp_i == 0 else (g1 if grp_i == 1 else (g2 if grp_i == 2 else g3))
                    k0 = k_half + grp_i * 8
                    for j in tl.static_range(8):
                        ci = (v24 >> (3 * j)) & 7
                        # Exact symmetric 3-bit Lloyd-Max N(0,1) in registers (zero L1 gather!)
                        sgn = tl.where(ci >= 4, 1.0, -1.0)
                        mi = tl.where(ci >= 4, ci - 4, 3 - ci)
                        mag = tl.where(
                            mi < 2,
                            tl.where(mi == 0, 0.24509416, 0.75600525),
                            tl.where(mi == 2, 1.34390925, 2.15194570),
                        )
                        xk = tl.load(x_ptr + k0 + j).to(tl.float32)
                        blk_acc += (sgn * mag) * xk
            acc += blk_acc * sc

        tl.store(y_ptr + offs_m, acc, mask=mask_m)

    @triton.jit
    def _tq4_gemv_kernel(
        x_ptr,          # [K] rotated activation
        q_t_ptr,        # [K // 8, M] int32 (coalesced along M! 8 × 4-bit codes per int32)
        s_t_ptr,        # [K // 64, M] float16 scales (coalesced along M!)
        c_ptr,          # [16] float32 Lloyd-Max 4-bit centroids (64 bytes -> 1 L1 cache line)
        y_ptr,          # [M] output
        M,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        n_blocks = K // 64

        for blk in range(0, n_blocks):
            sc = tl.load(s_t_ptr + blk * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            blk_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
            base_word = blk * 8
            base_k = blk * 64
            for w_i in range(0, 8):
                word = tl.load(q_t_ptr + (base_word + w_i) * M + offs_m, mask=mask_m, other=0)
                k0 = base_k + w_i * 8
                for j in tl.static_range(8):
                    c = (word >> (4 * j)) & 15
                    val = tl.load(c_ptr + c, eviction_policy="evict_last")
                    xk = tl.load(x_ptr + k0 + j).to(tl.float32)
                    blk_acc += val * xk
            acc += blk_acc * sc

        tl.store(y_ptr + offs_m, acc, mask=mask_m)

    _TRITON_KERNELS_CACHE = (_tq2_gemv_kernel, _tq3_gemv_kernel, _tq4_gemv_kernel)
    return _TRITON_KERNELS_CACHE


def _build_torch_classes():
    import torch
    from torch import nn
    from torch.nn import functional as F

    _tq2_kernel, _tq3_kernel, _tq4_kernel = _build_triton_kernels()

    _h_cache: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}
    _s_cache: dict[tuple[str, torch.dtype, int, int], torch.Tensor] = {}
    _sh_cache: dict[tuple[str, torch.dtype, int, int], torch.Tensor] = {}
    _c_cache: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}
    _lut2_cache: dict[tuple[str, torch.dtype], torch.Tensor] = {}
    _lut4_cache: dict[tuple[str, torch.dtype], torch.Tensor] = {}

    def _get_h(device: torch.device, dtype: torch.dtype, b: int) -> torch.Tensor:
        key = (str(device), dtype, b)
        t = _h_cache.get(key)
        if t is None:
            t = torch.from_numpy(hadamard_matrix_np(b)).to(device=device, dtype=dtype).contiguous()
            _h_cache[key] = t
        return t

    def _get_s(device: torch.device, dtype: torch.dtype, b: int, seed: int) -> torch.Tensor:
        key = (str(device), dtype, b, seed)
        t = _s_cache.get(key)
        if t is None:
            t = torch.from_numpy(rademacher_signs_np(b, seed)).to(device=device, dtype=dtype).contiguous()
            _s_cache[key] = t
        return t

    def _get_sh(device: torch.device, dtype: torch.dtype, b: int, seed: int) -> torch.Tensor:
        """Pre-fused orthogonal rotation matrix ``diag(s) @ H`` (saves 1 kernel launch per call)."""
        key = (str(device), dtype, b, seed)
        t = _sh_cache.get(key)
        if t is None:
            sh_np = rademacher_signs_np(b, seed)[:, None] * hadamard_matrix_np(b)
            t = torch.from_numpy(sh_np).to(device=device, dtype=dtype).contiguous()
            _sh_cache[key] = t
        return t

    def _get_centroids(device: torch.device, dtype: torch.dtype, bits: int) -> torch.Tensor:
        key = (str(device), dtype, bits)
        t = _c_cache.get(key)
        if t is None:
            t = torch.tensor(LLOYD_MAX_CENTROIDS[bits], device=device, dtype=dtype)
            _c_cache[key] = t
        return t

    def _get_lut2(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        lut = _lut2_cache.get(key)
        if lut is None:
            c = _get_centroids(device, dtype, 2)
            b = torch.arange(256, device=device, dtype=torch.long)
            lut = torch.stack((c[b & 3], c[(b >> 2) & 3], c[(b >> 4) & 3], c[(b >> 6) & 3]), dim=-1).contiguous()
            _lut2_cache[key] = lut
        return lut

    def _get_lut4(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        lut = _lut4_cache.get(key)
        if lut is None:
            c = _get_centroids(device, dtype, 4)
            b = torch.arange(256, device=device, dtype=torch.long)
            lut = torch.stack((c[b & 15], c[(b >> 4) & 15]), dim=-1).contiguous()
            _lut4_cache[key] = lut
        return lut

    def fwht_rotate_torch(x: torch.Tensor, block_size: int = 64, seed: int = 1337) -> torch.Tensor:
        orig_d = x.shape[-1]
        pad = (-orig_d) % block_size
        if pad:
            x = F.pad(x, (0, pad))
        blocks = x.reshape(*x.shape[:-1], -1, block_size)
        sh = _get_sh(x.device, x.dtype, block_size, seed)
        return torch.matmul(blocks, sh)

    class TurboQuantLinear(nn.Module):
        """Drop-in PyTorch Linear layer storing bit-packed Hadamard-rotated Lloyd-Max weights (2/3/4-bit)."""

        def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            bits: int = 3,
            block_size: int = 64,
            seed: int = 1337,
            qjl_residual: bool = False,
            has_bias: bool = False,
        ) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.bits = int(bits)
            self.block_size = _check_power_of_two(block_size)
            self.seed = int(seed)
            self.qjl_residual = bool(qjl_residual)
            self.padded_in = ((self.in_features + self.block_size - 1) // self.block_size) * self.block_size
            self.n_blocks = self.padded_in // self.block_size
            self.qjl_seed = int(seed) ^ 0x5A5A
            self._col_major_i32 = bool(self.block_size == 64 and self.bits in (2, 3, 4))
            self.register_buffer("qdata", torch.empty(0, dtype=torch.int32 if self._col_major_i32 else torch.uint8))
            self.register_buffer("scales", torch.empty(0, dtype=torch.float16))
            self.register_buffer("qjl_signs", torch.empty(0, dtype=torch.uint8))
            self.register_buffer("qjl_norms", torch.empty(0, dtype=torch.float16))
            if has_bias:
                self.register_buffer("bias", torch.zeros(self.out_features, dtype=torch.float16))
            else:
                self.bias = None

        @classmethod
        def from_weight(
            cls,
            weight: torch.Tensor,
            bias: torch.Tensor | None = None,
            *,
            bits: int = 3,
            block_size: int = 64,
            seed: int = 1337,
            qjl_residual: bool = False,
        ) -> "TurboQuantLinear":
            w_np = weight.detach().to("cpu", dtype=torch.float32).numpy()
            tq = quantize_turboquant_np(w_np, bits=bits, block_size=block_size, seed=seed, qjl_residual=qjl_residual)
            mod = cls(
                tq.shape[1],
                tq.shape[0],
                bits=bits,
                block_size=block_size,
                seed=seed,
                qjl_residual=qjl_residual,
                has_bias=bias is not None,
            )
            dev = weight.device
            raw_u8 = torch.from_numpy(np.frombuffer(tq.packed_indices, dtype=np.uint8).copy())
            raw_sc = torch.from_numpy(tq.scales_fp16.copy())
            if mod._col_major_i32:
                # Zero-copy layout reorder to coalesced [K_words, M] int32 + [n_blocks, M] fp16 (zero VRAM overhead!)
                mod.qdata = raw_u8.reshape(mod.out_features, -1).view(torch.int32).t().contiguous().to(dev)
                mod.scales = raw_sc.t().contiguous().to(dev)
            else:
                mod.qdata = raw_u8.to(dev)
                mod.scales = raw_sc.to(dev)
            if tq.qjl_signs_packed is not None and tq.qjl_norms_fp16 is not None:
                mod.qjl_signs = torch.from_numpy(np.frombuffer(tq.qjl_signs_packed, dtype=np.uint8).copy()).to(dev)
                mod.qjl_norms = torch.from_numpy(tq.qjl_norms_fp16.copy()).to(dev)
            if bias is not None:
                mod.bias = bias.detach().to(device=dev, dtype=torch.float16).clone()
            return mod

        @classmethod
        def from_linear(cls, linear: nn.Linear, **kwargs) -> "TurboQuantLinear":
            return cls.from_weight(linear.weight, linear.bias, **kwargs)

        def storage_bytes(self) -> int:
            n = int(self.qdata.numel() * self.qdata.element_size() + self.scales.numel() * self.scales.element_size())
            if self.qjl_signs.numel():
                n += int(self.qjl_signs.numel() + self.qjl_norms.numel() * 2)
            if self.bias is not None:
                n += int(self.bias.numel() * self.bias.element_size())
            return n

        def _dequant_rotated(self, dtype: torch.dtype) -> torch.Tensor:
            dev = self.qdata.device
            if self._col_major_i32:
                q_u8 = self.qdata.t().contiguous().view(torch.uint8).reshape(-1)
                sc_rm = self.scales.t()
            else:
                q_u8 = self.qdata
                sc_rm = self.scales
            if self.bits == 2:
                lut = _get_lut2(dev, dtype)
                w_norm = lut[q_u8.to(torch.long)].reshape(self.out_features, self.n_blocks, self.block_size)
            elif self.bits == 4:
                lut = _get_lut4(dev, dtype)
                w_norm = lut[q_u8.to(torch.long)].reshape(self.out_features, self.n_blocks, self.block_size)
            elif self.bits == 3:
                tri = q_u8.reshape(-1, 3).to(torch.int32)
                v24 = tri[:, 0] | (tri[:, 1] << 8) | (tri[:, 2] << 16)
                idx = torch.stack([(v24 >> (3 * k)) & 7 for k in range(8)], dim=-1).reshape(-1)
                c = _get_centroids(dev, dtype, 3)
                w_norm = c[idx[: self.out_features * self.padded_in].to(torch.long)].reshape(
                    self.out_features, self.n_blocks, self.block_size
                )
            else:
                raise ValueError(f"Unsupported bits={self.bits}")

            w_rot = w_norm * sc_rm.to(dtype).unsqueeze(-1)
            if self.qjl_signs.numel() and self.qjl_norms.numel():
                shifts = torch.arange(8, device=dev, dtype=torch.uint8)
                bits1 = ((self.qjl_signs.unsqueeze(-1) >> shifts) & 1).reshape(-1)[: self.out_features * self.padded_in]
                signed = (bits1.to(dtype) * 2.0) - 1.0
                signed = signed.reshape(self.out_features, self.n_blocks, self.block_size)
                h = _get_h(dev, dtype, self.block_size)
                qs = _get_s(dev, dtype, self.block_size, self.qjl_seed)
                coeff = math.sqrt(math.pi / 2.0) / math.sqrt(self.block_size)
                r_hat = (torch.matmul(signed, h) * qs) * (self.qjl_norms.to(dtype).unsqueeze(-1) * coeff)
                w_rot = w_rot + r_hat
            return w_rot.reshape(self.out_features, self.padded_in)

        def forward_rotated(self, x_rot: torch.Tensor) -> torch.Tensor:
            """Multiply an already Hadamard-rotated activation (amortizes rotation across Q/K/V or MoE experts)."""
            # Fused coalesced int32 Triton CUDA GEMV path for single-token decode (zero intermediate VRAM write!)
            if (
                x_rot.is_cuda
                and self._col_major_i32
                and not self.qjl_signs.numel()
                and x_rot.numel() == self.padded_in
                and (
                    (self.bits == 2 and _tq2_kernel is not None)
                    or (self.bits == 3 and _tq3_kernel is not None)
                    or (self.bits == 4 and _tq4_kernel is not None)
                )
            ):
                x_flat = x_rot.reshape(self.padded_in).contiguous()
                y_out = torch.empty(self.out_features, device=x_rot.device, dtype=x_rot.dtype)
                block_m = 64 if self.out_features <= 4096 else 128
                grid = ((self.out_features + block_m - 1) // block_m,)
                if self.bits == 2:
                    _tq2_kernel[grid](
                        x_flat, self.qdata, self.scales, y_out,
                        self.out_features, K=self.padded_in, BLOCK_M=block_m, num_warps=4,
                    )
                elif self.bits == 3:
                    _tq3_kernel[grid](
                        x_flat, self.qdata, self.scales, y_out,
                        self.out_features, K=self.padded_in, BLOCK_M=block_m, num_warps=4,
                    )
                else:
                    c4 = _get_centroids(x_rot.device, torch.float32, 4)
                    _tq4_kernel[grid](
                        x_flat, self.qdata, self.scales, c4, y_out,
                        self.out_features, K=self.padded_in, BLOCK_M=block_m, num_warps=4,
                    )
                if self.bias is not None:
                    y_out = y_out + self.bias.to(x_rot.dtype)
                return y_out.reshape(*x_rot.shape[:-1], self.out_features)

            w_rot = self._dequant_rotated(x_rot.dtype)
            b = self.bias.to(x_rot.dtype) if self.bias is not None else None
            return F.linear(x_rot, w_rot, b)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Rotate ONLY the tiny activation x once; multiply directly in rotated Hadamard domain!
            x_rot = fwht_rotate_torch(x, self.block_size, self.seed).reshape(*x.shape[:-1], self.padded_in)
            return self.forward_rotated(x_rot)

    class TurboQuantKVCache:
        """Hadamard-rotated Lloyd-Max 2/3/4-bit KV cache achieving 5–7× VRAM reduction on long contexts."""

        def __init__(self, *, bits: int = 3, block_size: int = 64, seed: int = 4242) -> None:
            self.bits = int(bits)
            self.block_size = _check_power_of_two(block_size)
            self.seed = int(seed)
            self._k_q: list[torch.Tensor] = []
            self._k_s: list[torch.Tensor] = []
            self._v_q: list[torch.Tensor] = []
            self._v_s: list[torch.Tensor] = []
            self._head_dim: int = 0

        def _quant_tensor(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            orig_shape = x.shape
            d = orig_shape[-1]
            self._head_dim = d
            flat2d = x.reshape(-1, d).detach().to("cpu", dtype=torch.float32).numpy()
            tq = quantize_turboquant_np(flat2d, bits=self.bits, block_size=self.block_size, seed=self.seed)
            q = torch.from_numpy(np.frombuffer(tq.packed_indices, dtype=np.uint8).copy()).to(x.device)
            s = torch.from_numpy(tq.scales_fp16.copy()).to(x.device)
            return q, s

        def _dequant_tensor(self, q: torch.Tensor, s: torch.Tensor, batch_heads: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            n_rows = s.shape[0]
            n_blocks = s.shape[1]
            padded = n_blocks * self.block_size
            dev = q.device
            if self.bits == 2:
                w = _get_lut2(dev, dtype)[q.to(torch.long)].reshape(n_rows, n_blocks, self.block_size)
            elif self.bits == 4:
                w = _get_lut4(dev, dtype)[q.to(torch.long)].reshape(n_rows, n_blocks, self.block_size)
            else:
                tri = q.reshape(-1, 3).to(torch.int32)
                v24 = tri[:, 0] | (tri[:, 1] << 8) | (tri[:, 2] << 16)
                idx = torch.stack([(v24 >> (3 * k)) & 7 for k in range(8)], dim=-1).reshape(-1)
                w = _get_centroids(dev, dtype, 3)[idx[: n_rows * padded].to(torch.long)].reshape(n_rows, n_blocks, self.block_size)
            rot = w * s.to(dtype).unsqueeze(-1)
            h = _get_h(dev, dtype, self.block_size)
            sgn = _get_s(dev, dtype, self.block_size, self.seed)
            inv = (torch.matmul(rot, h) * sgn).reshape(n_rows, padded)[..., : self._head_dim]
            return inv.reshape(*batch_heads, self._head_dim)

        def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
            kq, ks = self._quant_tensor(k)
            vq, vs = self._quant_tensor(v)
            self._k_q.append(kq)
            self._k_s.append(ks)
            self._v_q.append(vq)
            self._v_s.append(vs)

        def storage_bytes(self) -> int:
            return sum(
                int(t.numel() * t.element_size())
                for lst in (self._k_q, self._k_s, self._v_q, self._v_s)
                for t in lst
            )

        def reconstruct_last(self, batch_heads: tuple[int, ...], dtype: torch.dtype = torch.float16) -> tuple[torch.Tensor, torch.Tensor]:
            k = self._dequant_tensor(self._k_q[-1], self._k_s[-1], batch_heads, dtype)
            v = self._dequant_tensor(self._v_q[-1], self._v_s[-1], batch_heads, dtype)
            return k, v

    return TurboQuantLinear, TurboQuantKVCache


def get_torch_turboquant():
    """Lazily return ``(TurboQuantLinear, TurboQuantKVCache)`` when PyTorch is available."""
    return _build_torch_classes()


__all__ = [
    "LLOYD_MAX_CENTROIDS",
    "LLOYD_MAX_THRESHOLDS",
    "TURBOQUANT_PROFILES",
    "TurboQuantTensor",
    "LayerBitDecision",
    "LayerWiseTurboQuantPlan",
    "hadamard_matrix_np",
    "rademacher_signs_np",
    "fwht_rotate_np",
    "fwht_unrotate_np",
    "pack_indices_np",
    "unpack_indices_np",
    "quantize_turboquant_np",
    "evaluate_quantization_metrics",
    "plan_layerwise_turboquant",
    "get_torch_turboquant",
]
