"""Optional coalesced Triton fused dequant kernels for NF3/NF4 (BF16/FP16 & direct FP8_E4M3FN)."""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _nf3_dequant_kernel(
        q_ptr,
        s_ptr,
        lvl_ptr,
        o_ptr,
        n_oct,
        padded_cols,
        num_groups,
        GS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Coalesced contiguous column stores (zero strided writes), supports BF16/FP16 and direct FP8_E4M3FN.
        row = tl.program_id(1)
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = col < padded_cols
        oc = col >> 3
        j = col & 7
        base = row * n_oct * 3 + oc * 3
        b0 = tl.load(q_ptr + base, mask=m, other=0).to(tl.int32)
        b1 = tl.load(q_ptr + base + 1, mask=m, other=0).to(tl.int32)
        b2 = tl.load(q_ptr + base + 2, mask=m, other=0).to(tl.int32)
        w = b0 | (b1 << 8) | (b2 << 16)
        idx = (w >> (j * 3)) & 7
        v = tl.load(lvl_ptr + idx, mask=m, other=0.0)
        sc = tl.load(s_ptr + row * num_groups + (col // GS), mask=m, other=0.0)
        val = v * sc
        tl.store(o_ptr + row * padded_cols + col, val.to(o_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _nf4_dequant_kernel(
        q_ptr,
        s_ptr,
        lvl_ptr,
        o_ptr,
        packed_cols,
        padded_cols,
        num_groups,
        GS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Coalesced NF4 unpack: even col in high nibble (>> 4), odd col in low nibble (& 15).
        row = tl.program_id(1)
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = col < padded_cols
        byte_idx = col >> 1
        shift = (1 - (col & 1)) << 2
        b = tl.load(q_ptr + row * packed_cols + byte_idx, mask=m, other=0).to(tl.int32)
        idx = (b >> shift) & 15
        v = tl.load(lvl_ptr + idx, mask=m, other=0.0)
        sc = tl.load(s_ptr + row * num_groups + (col // GS), mask=m, other=0.0)
        val = v * sc
        tl.store(o_ptr + row * padded_cols + col, val.to(o_ptr.dtype.element_ty), mask=m)


def nf3_dequant(
    packed: torch.Tensor,
    scale: torch.Tensor,
    levels: torch.Tensor,
    rows: int,
    padded_cols: int,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    n_oct = padded_cols // 8
    out = torch.empty((rows, padded_cols), device=packed.device, dtype=out_dtype)
    BLOCK = 256
    grid = (triton.cdiv(padded_cols, BLOCK), rows)
    _nf3_dequant_kernel[grid](
        packed, scale, levels, out, n_oct, padded_cols, scale.shape[1], GS=group_size, BLOCK=BLOCK
    )
    return out


def nf4_dequant(
    packed: torch.Tensor,
    scale: torch.Tensor,
    levels: torch.Tensor,
    rows: int,
    padded_cols: int,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    packed_cols = padded_cols // 2
    out = torch.empty((rows, padded_cols), device=packed.device, dtype=out_dtype)
    BLOCK = 256
    grid = (triton.cdiv(padded_cols, BLOCK), rows)
    _nf4_dequant_kernel[grid](
        packed, scale, levels, out, packed_cols, padded_cols, scale.shape[1], GS=group_size, BLOCK=BLOCK
    )
    return out
