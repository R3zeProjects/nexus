from __future__ import annotations

from pathlib import Path
import struct

import pytest

from nexus_simple.runtimes.erpack import (
    GGML_BLOCK_SPECS,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_1,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
)
from nexus_simple.runtimes.gguf_layerwise import (
    LAYERWISE_GGUF_PROFILES,
    build_layerwise_gguf,
    plan_layerwise_gguf,
)


def _write_minimal_synthetic_gguf(path: Path, n_layers: int = 16) -> Path:
    """Write a structurally valid minimal GGUF v3 file with realistic MoE + PLE + dense tensors."""
    tensors: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (256, 32), GGML_TYPE_Q5_K),
        ("per_layer_token_embd.weight", (128, 256), GGML_TYPE_Q5_1),
        ("output.weight", (256, 32), GGML_TYPE_Q6_K),
    ]
    for i in range(n_layers):
        tensors.append((f"blk.{i}.attn_norm.weight", (256,), GGML_TYPE_F32))
        tensors.append((f"blk.{i}.ffn_gate_inp.weight", (256, 4), GGML_TYPE_F32))
        tensors.append((f"blk.{i}.attn_q.weight", (256, 16), GGML_TYPE_Q4_K))
        tensors.append((f"blk.{i}.ffn_gate_shexp.weight", (256, 16), GGML_TYPE_Q5_K))
        tensors.append((f"blk.{i}.ffn_gate_exps.weight", (256, 64, 4), GGML_TYPE_Q5_K))
        tensors.append((f"blk.{i}.ffn_up_exps.weight", (256, 64, 4), GGML_TYPE_Q5_K))
        tensors.append((f"blk.{i}.ffn_down_exps.weight", (256, 64, 4), GGML_TYPE_Q6_K))

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    alignment = 32
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), 1)  # version=3, n_tensors, n_kv=1
    # KV: general.alignment = 32 (u32 -> type 4)
    buf += _pack_str("general.alignment") + struct.pack("<II", 4, alignment)

    rel_off = 0
    payload_chunks: list[bytes] = []
    for name, dims, gtype in tensors:
        spec = GGML_BLOCK_SPECS[gtype]
        n_elems = 1
        for d in dims:
            n_elems *= d
        n_bytes = (n_elems // spec.block_elems) * spec.block_bytes
        buf += _pack_str(name)
        buf += struct.pack("<I", len(dims))
        buf += struct.pack(f"<{len(dims)}Q", *dims)
        buf += struct.pack("<IQ", gtype, rel_off)
        payload_chunks.append(b"\x00" * n_bytes)
        pad = (-n_bytes) % alignment
        if pad:
            payload_chunks.append(b"\x00" * pad)
        rel_off += n_bytes + pad

    hdr_pad = (-len(buf)) % alignment
    buf += b"\x00" * hdr_pad
    for ch in payload_chunks:
        buf += ch
    path.write_bytes(buf)
    return path


def test_plan_layerwise_gguf_protects_sensitive_and_compresses_middle_moe(tmp_path: Path) -> None:
    gguf = _write_minimal_synthetic_gguf(tmp_path / "mini_moe.gguf", n_layers=24)

    for prof in LAYERWISE_GGUF_PROFILES:
        plan = plan_layerwise_gguf(gguf, profile=prof, vram_budget_gib=0.001)
        by_name = {r.name: r for r in plan.rules}

        # Protected roles MUST NEVER be changed or up-cast!
        assert by_name["token_embd.weight"].changed is False
        assert by_name["per_layer_token_embd.weight"].changed is False
        assert by_name["per_layer_token_embd.weight"].target_type == "q5_1"
        assert by_name["output.weight"].changed is False
        assert by_name["blk.0.attn_q.weight"].changed is False
        assert by_name["blk.0.attn_q.weight"].target_type == "q4_k"
        assert by_name["blk.12.attn_q.weight"].changed is False
        assert by_name["blk.12.ffn_gate_shexp.weight"].changed is False
        assert by_name["blk.0.ffn_gate_exps.weight"].changed is False  # outer edge protected
        assert by_name["blk.23.ffn_down_exps.weight"].changed is False  # outer edge protected

        # Deep middle routed MoE MUST be compressed
        assert by_name["blk.12.ffn_gate_exps.weight"].changed is True
        assert by_name["blk.12.ffn_gate_exps.weight"].target_type == "q2_k"
        if prof == "lw_quality":
            assert by_name["blk.12.ffn_down_exps.weight"].target_type == "q3_k"
        else:
            assert by_name["blk.12.ffn_down_exps.weight"].target_type == "q2_k"

        assert plan.est_gpu_weights_gib <= plan.orig_gpu_weights_gib
        assert plan.changed_tensors > 0

        rules_txt = plan.render_tensor_type_file()
        assert r"^blk\.12\.ffn_gate_exps\.weight$=q2_K" in rules_txt
        assert r"^blk\.12\.attn_q\.weight$=q4_K" in rules_txt


def test_build_layerwise_gguf_refuses_in_place_overwrite(tmp_path: Path) -> None:
    gguf = _write_minimal_synthetic_gguf(tmp_path / "mini.gguf", n_layers=6)
    with pytest.raises(ValueError, match="overwrite"):
        build_layerwise_gguf(gguf, gguf, profile="lw_max_speed", dry_run=True)
