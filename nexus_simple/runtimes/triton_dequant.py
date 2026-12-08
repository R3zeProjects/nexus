
"""Optional Triton fused dequant kernels for NF3/NF4 (bit-exact with _dequantize_rows)."""
import torch
try:
    import triton, triton.language as tl
    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False

if HAS_TRITON:
    @triton.jit
    def _nf3_dequant_kernel(q_ptr, s_ptr, lvl_ptr, o_ptr, n_oct, num_groups, GS: tl.constexpr,
                            BLOCK: tl.constexpr):
        # one program handles BLOCK octets (8 weights = 3 bytes) of one row
        row = tl.program_id(1)
        oc = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = oc < n_oct
        base = row * n_oct * 3 + oc * 3
        b0 = tl.load(q_ptr + base, mask=m, other=0).to(tl.int32)
        b1 = tl.load(q_ptr + base + 1, mask=m, other=0).to(tl.int32)
        b2 = tl.load(q_ptr + base + 2, mask=m, other=0).to(tl.int32)
        w = b0 | (b1 << 8) | (b2 << 16)
        col0 = oc * 8
        grp = col0 // GS                      # GS is a multiple of 8 -> all 8 weights share a group
        sc = tl.load(s_ptr + row * num_groups + grp, mask=m, other=0.0)
        obase = row * n_oct * 8 + col0
        for j in tl.static_range(8):
            idx = (w >> (3 * j)) & 7
            v = tl.load(lvl_ptr + idx)
            tl.store(o_ptr + obase + j, (v * sc).to(o_ptr.dtype.element_ty), mask=m)

def nf3_dequant(packed, scale, levels, rows, padded_cols, group_size, out_dtype):
    n_oct = padded_cols // 8
    out = torch.empty((rows, padded_cols), device=packed.device, dtype=out_dtype)
    BLOCK = 128
    grid = (triton.cdiv(n_oct, BLOCK), rows)
    _nf3_dequant_kernel[grid](packed, scale, levels, out, n_oct, scale.shape[1], GS=group_size, BLOCK=BLOCK)
    return out
