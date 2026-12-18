from __future__ import annotations

import numpy as np
import pytest

from nexus_simple.runtimes.turboquant import (
    TURBOQUANT_PROFILES,
    evaluate_quantization_metrics,
    fwht_rotate_np,
    fwht_unrotate_np,
    get_torch_turboquant,
    pack_indices_np,
    plan_layerwise_turboquant,
    quantize_turboquant_np,
    unpack_indices_np,
)


def _naive_rtn_quant(w: np.ndarray, bits: int, block_size: int = 64) -> np.ndarray:
    orig_in = w.shape[-1]
    pad = (-orig_in) % block_size
    wp = np.pad(w, ((0, 0), (0, pad))) if pad else w
    blk = wp.reshape(w.shape[0], -1, block_size)
    levels = (1 << bits) - 1
    lo = np.min(blk, axis=-1, keepdims=True)
    hi = np.max(blk, axis=-1, keepdims=True)
    scale = np.maximum(hi - lo, 1e-8) / levels
    q = np.clip(np.round((blk - lo) / scale), 0, levels)
    return (lo + q * scale).reshape(w.shape[0], -1)[:, :orig_in]


def test_fwht_orthogonality_and_inner_product_invariance() -> None:
    rng = np.random.default_rng(7)
    w = rng.standard_normal((16, 150)).astype(np.float32)
    x = rng.standard_normal((5, 150)).astype(np.float32)

    w_rot, orig_d = fwht_rotate_np(w, block_size=64, seed=1337)
    w_rec = fwht_unrotate_np(w_rot, orig_d, block_size=64, seed=1337)
    assert np.max(np.abs(w - w_rec)) < 1e-4

    x_rot, _ = fwht_rotate_np(x, block_size=64, seed=1337)
    y_ref = x @ w.T
    y_rot = x_rot.reshape(x.shape[0], -1) @ w_rot.reshape(w.shape[0], -1).T
    assert np.max(np.abs(y_ref - y_rot)) < 1e-3


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
@pytest.mark.parametrize("n_elems", [1, 7, 16, 64, 131])
def test_bit_pack_unpack_roundtrip(bits: int, n_elems: int) -> None:
    rng = np.random.default_rng(100 + bits * 17 + n_elems)
    idx = rng.integers(0, 1 << bits, size=n_elems, dtype=np.uint8)
    packed = pack_indices_np(idx, bits)
    unpacked = unpack_indices_np(packed, n_elems, bits)
    assert np.array_equal(idx, unpacked)


def test_turboquant_beats_naive_rtn_on_heavy_tailed_weights() -> None:
    rng = np.random.default_rng(42)
    w = rng.standard_normal((64, 256)).astype(np.float32) * 0.05
    # Inject strong LLM-like channel outliers (kurtosis >> 30)
    w[:, 0] *= 18.0
    w[:, 17] *= 15.0
    x = rng.standard_normal((8, 256)).astype(np.float32)

    for bits in (2, 3):
        tq = quantize_turboquant_np(w, bits=bits, block_size=64, qjl_residual=False)
        m_tq = evaluate_quantization_metrics(w, tq.dequantize(), x_probe=x)
        m_rtn = evaluate_quantization_metrics(w, _naive_rtn_quant(w, bits, 64), x_probe=x)
        assert m_tq["snr_db"] > m_rtn["snr_db"] + 3.0
        assert m_tq["output_cosine"] > m_rtn["output_cosine"]

        # Verify rotated-domain matvec matches explicit dequantize matmul
        y_fast = tq.matvec(x)
        y_deq = x @ tq.dequantize().T
        assert np.max(np.abs(y_fast - y_deq)) < 1e-3

    # Verify optional 1-bit QJL residual improves 2-bit accuracy
    tq2 = quantize_turboquant_np(w, bits=2, block_size=64, qjl_residual=False)
    tq2_qjl = quantize_turboquant_np(w, bits=2, block_size=64, qjl_residual=True)
    m2 = evaluate_quantization_metrics(w, tq2.dequantize(), x_probe=x)
    m2_qjl = evaluate_quantization_metrics(w, tq2_qjl.dequantize(), x_probe=x)
    assert m2_qjl["output_cosine"] > m2["output_cosine"]
    assert m2_qjl["snr_db"] > m2["snr_db"] + 1.5
    assert np.max(np.abs(tq2_qjl.matvec(x) - (x @ tq2_qjl.dequantize().T))) < 1e-3


def test_plan_layerwise_turboquant_protects_roles_and_fits_more_moe_layers() -> None:
    # Synthetic 24-layer MoE manifest mirroring Qwen4 structure (PLE host table + dense + routed MoE)
    tensors: list[tuple[str, int, int]] = [
        ("token_embd.weight", 256_000_000, 180_000_000),
        ("per_layer_token_embd.weight", 1_500_000_000, 1_000_000_000),
        ("output.weight", 256_000_000, 180_000_000),
    ]
    for i in range(24):
        tensors.append((f"blk.{i}.attn_norm.weight", 4096, 16384))
        tensors.append((f"blk.{i}.ffn_gate_inp.weight", 65536, 131072))
        tensors.append((f"blk.{i}.attn_q.weight", 16_000_000, 11_000_000))
        tensors.append((f"blk.{i}.ffn_gate_exps.weight", 400_000_000, 280_000_000))

    sens = {"blk.12.ffn_gate_exps.weight": 42.0}
    plan = plan_layerwise_turboquant(tensors, profile="tq_balanced", vram_budget_gib=3.5, sensitivity_by_name=sens)

    by_name = {d.name: d for d in plan.decisions}
    assert by_name["per_layer_token_embd.weight"].role == "ple_host"
    assert by_name["blk.0.attn_norm.weight"].bits == 16
    assert by_name["blk.0.ffn_gate_inp.weight"].bits == 16
    assert by_name["blk.0.ffn_gate_exps.weight"].bits == 4  # outer edge protected
    assert by_name["blk.11.ffn_gate_exps.weight"].bits == 2  # deep middle compressed to 2-bit
    assert by_name["blk.12.ffn_gate_exps.weight"].bits == 3  # promoted by high kurtosis!
    assert "kurtosis_boost" in by_name["blk.12.ffn_gate_exps.weight"].reason

    assert plan.compression_ratio > 1.5
    assert plan.tq_gpu_moe_layers > plan.orig_gpu_moe_layers
    assert plan.to_dict()["profile"] == "tq_balanced"

    # When VRAM budget is large enough for all layers, all_moe_in_vram is True with clean JSON-safe float
    plan_all = plan_layerwise_turboquant(tensors, profile="tq_max_speed", vram_budget_gib=12.0)
    assert plan_all.all_moe_in_vram is True
    assert plan_all.tq_cpu_moe_gib == 0.0
    assert plan_all.cpu_bandwidth_reduction <= 999.0

    for prof in TURBOQUANT_PROFILES:
        p = plan_layerwise_turboquant(tensors, profile=prof, vram_budget_gib=3.5)
        assert p.total_tq_gib < p.total_orig_gib


def test_torch_turboquant_linear_and_kv_cache() -> None:
    torch = pytest.importorskip("torch")
    TurboQuantLinear, TurboQuantKVCache = get_torch_turboquant()

    torch.manual_seed(11)
    w = torch.randn((128, 256), dtype=torch.float32) * 0.05
    b = torch.randn((128,), dtype=torch.float32) * 0.01
    x = torch.randn((2, 256), dtype=torch.float32)
    fp16_bytes = w.numel() * 2

    for bits, qjl in ((4, False), (3, False), (2, False), (2, True)):
        mod = TurboQuantLinear.from_weight(w, b, bits=bits, block_size=64, qjl_residual=qjl)
        y_torch = mod(x)
        tq_np = quantize_turboquant_np(w.numpy(), bits=bits, block_size=64, qjl_residual=qjl)
        y_np = torch.from_numpy(tq_np.matvec(x.numpy())) + b
        cos = float(torch.nn.functional.cosine_similarity(y_torch.flatten(), y_np.flatten(), dim=0))
        assert cos > 0.999
        assert mod.storage_bytes() < fp16_bytes / 3.0

    # KV cache compression & reconstruction
    k = torch.randn((1, 4, 32, 128), dtype=torch.float32)
    v = torch.randn((1, 4, 32, 128), dtype=torch.float32)
    kv_fp16 = (k.numel() + v.numel()) * 2
    for bits, min_cos in ((4, 0.99), (3, 0.97), (2, 0.92)):
        kv = TurboQuantKVCache(bits=bits, block_size=64)
        kv.append(k, v)
        k_rec, v_rec = kv.reconstruct_last((1, 4, 32), dtype=torch.float32)
        k_cos = float(torch.nn.functional.cosine_similarity(k.flatten(), k_rec.flatten(), dim=0))
        v_cos = float(torch.nn.functional.cosine_similarity(v.flatten(), v_rec.flatten(), dim=0))
        assert k_cos > min_cos
        assert v_cos > min_cos
        assert kv.storage_bytes() < kv_fp16 / 3.5
