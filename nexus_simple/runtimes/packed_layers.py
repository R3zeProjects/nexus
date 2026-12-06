"""Runtime packed 4-bit / 8-bit PyTorch layers for actual RAM/VRAM weight reduction.

Uses group-wise asymmetric 4-bit quantization (all 16 levels [0..15] per 64 weights)
or per-row 8-bit quantization, plus FP16 scales/mins and FP16 bias.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_GROUP_SIZE = 64


def _quantize_rows(
    weight: torch.Tensor, bits: int, group_size: int = DEFAULT_GROUP_SIZE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Quantize a 2D weight tensor into packed 4-bit nibbles or 8-bit int8."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    w = weight.detach().to(torch.float32)
    rows, orig_cols = w.shape
    if bits == 8:
        max_abs = w.abs().amax(dim=1, keepdim=True)
        scale = torch.where(max_abs > 1e-12, max_abs / 127.0, torch.ones_like(max_abs))
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0).to(torch.int8)
        zeros = torch.zeros_like(scale, dtype=torch.float16)
        return q, scale.to(torch.float16), zeros, orig_cols, orig_cols

    gs = max(2, min(group_size, orig_cols))
    if gs % 2 != 0:
        gs += 1
    pad_cols = (gs - (orig_cols % gs)) % gs
    if pad_cols:
        w = F.pad(w, (0, pad_cols), value=0.0)
    num_groups = w.shape[1] // gs
    wg = w.view(rows, num_groups, gs)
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
    zeros: torch.Tensor,
    bits: int,
    orig_cols: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize packed weight rows back to ``dtype`` on the target device."""
    if bits == 8:
        if dtype in (torch.bfloat16, torch.float16):
            return packed.to(dtype) * scale.to(dtype)
        return (packed.to(torch.float32) * scale.to(torch.float32)).to(dtype)
    rows = packed.shape[0]
    hi = (packed >> 4) & 0x0F
    lo = packed & 0x0F
    unpacked = torch.stack((hi, lo), dim=-1).reshape(rows, -1).to(torch.float32)
    num_groups = scale.shape[1]
    ug = unpacked.view(rows, num_groups, group_size)
    deq = ug * scale.unsqueeze(-1).to(torch.float32) + zeros.unsqueeze(-1).to(torch.float32)
    return deq.view(rows, -1)[:, :orig_cols].to(dtype)


class PackedLinear(nn.Module):
    """Drop-in inference replacement for ``nn.Linear`` storing 4-bit or 8-bit weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int = 4,
        bias: bool = True,
        group_size: int = DEFAULT_GROUP_SIZE,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        if bits == 8:
            self.group_size = in_features
            packed_cols = in_features
            num_groups = 1
            q_dtype = torch.int8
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
        self.register_buffer("zeros", torch.zeros((out_features, num_groups), dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, bits: int = 4, group_size: int = DEFAULT_GROUP_SIZE) -> "PackedLinear":
        """Quantize an ``nn.Linear`` into a ``PackedLinear``."""
        mod = cls(
            linear.in_features,
            linear.out_features,
            bits=bits,
            bias=linear.bias is not None,
            group_size=group_size,
        )
        q, scale, zeros, _, _ = _quantize_rows(linear.weight, bits, group_size)
        dev = linear.weight.device
        mod.qweight.copy_(q.to(dev))
        mod.scale.copy_(scale.to(dev))
        mod.zeros.copy_(zeros.to(dev))
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(torch.float32))
        return mod.to(dev)

    @property
    def weight(self) -> torch.Tensor:
        """On-the-fly dequantized weight for modules (e.g. MultiheadAttention) reading .weight directly."""
        return _dequantize_rows(
            self.qweight, self.scale, self.zeros, self.bits, self.in_features, self.group_size, torch.float32
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _dequantize_rows(
            self.qweight, self.scale, self.zeros, self.bits, self.in_features, self.group_size, x.dtype
        )
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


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
        self.register_buffer("zeros", torch.zeros((num_embeddings, num_groups), dtype=torch.float16))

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
        q, scale, zeros, _, _ = _quantize_rows(emb.weight, bits, group_size)
        dev = emb.weight.device
        mod.qweight.copy_(q.to(dev))
        mod.scale.copy_(scale.to(dev))
        mod.zeros.copy_(zeros.to(dev))
        return mod.to(dev)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        flat = indices.reshape(-1)
        q_rows = self.qweight.index_select(0, flat)
        s_rows = self.scale.index_select(0, flat)
        z_rows = self.zeros.index_select(0, flat)
        deq = _dequantize_rows(q_rows, s_rows, z_rows, self.bits, self.embedding_dim, self.group_size, torch.float32)
        if self.padding_idx is not None:
            deq = deq.masked_fill(flat.unsqueeze(-1) == self.padding_idx, 0.0)
        return deq.reshape(*indices.shape, self.embedding_dim)


def pack_module(
    module: nn.Module, *, bits: int = 4, min_numel: int = 128, group_size: int = DEFAULT_GROUP_SIZE
) -> nn.Module:
    """Recursively replace ``nn.Linear`` and ``nn.Embedding`` with packed equivalents in-place."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.weight.numel() >= min_numel:
            setattr(module, name, PackedLinear.from_linear(child, bits=bits, group_size=group_size))
        elif isinstance(child, nn.Embedding) and child.weight.numel() >= min_numel:
            setattr(module, name, PackedEmbedding.from_embedding(child, bits=bits, group_size=group_size))
        else:
            pack_module(child, bits=bits, min_numel=min_numel, group_size=group_size)
    return module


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
