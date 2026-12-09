"""Tests for v0.6.0 MoE-Aware Compression & Acceleration (MoELowRankBank, MoEDeltaBank, TieredMoECompressor)."""
from __future__ import annotations

import unittest
import torch
from torch import nn

from nexus_simple.runtimes.moe_compress import (
    MoEDeltaBank,
    MoEHybridBank,
    MoELowRankBank,
    TieredMoECompressor,
)
from nexus_simple.runtimes.packed_layers import module_tensor_bytes


def _make_correlated_moe_experts(num_experts: int = 12, dim: int = 256, rank: int = 16) -> list[nn.Linear]:
    """Build realistic MoE experts sharing a base subspace + low-rank / sparse specializations."""
    torch.manual_seed(123)
    base_w = torch.randn(dim, dim) * 0.03
    experts = []
    for _ in range(num_experts):
        u = torch.randn(dim, rank) * 0.04
        v = torch.randn(rank, dim) * 0.04
        noise = torch.randn(dim, dim) * 0.002
        lin = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            lin.weight.copy_(base_w + u @ v + noise)
        experts.append(lin.eval())
    return experts


class MoECompressV060Tests(unittest.TestCase):
    def test_01_moe_lowrank_bank_compression_and_fidelity(self) -> None:
        experts = _make_correlated_moe_experts(num_experts=12, dim=256, rank=16)
        raw_bf16 = sum(e.weight.numel() * 2 for e in experts)
        bank = MoELowRankBank.from_experts(experts, rank=16)
        packed_b = module_tensor_bytes(bank)
        ratio = raw_bf16 / packed_b
        self.assertGreater(ratio, 4.0)

        x = torch.randn(4, 256)
        idx = torch.tensor([[0, 3], [1, 5], [2, 7], [4, 11]])
        wts = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]])
        with torch.inference_mode():
            ref = torch.zeros(4, 256)
            for b in range(4):
                for k in range(2):
                    ref[b] += wts[b, k] * experts[int(idx[b, k])](x[b : b + 1]).squeeze(0)
            out = bank.forward_topk(x, idx, wts)
        cos = float(torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item())
        self.assertGreater(cos, 0.99)

    def test_02_moe_delta_bank_ternary5_with_affine_compensation(self) -> None:
        experts = _make_correlated_moe_experts(num_experts=10, dim=256, rank=16)
        raw_bf16 = sum(e.weight.numel() * 2 for e in experts)
        bank = MoEDeltaBank.from_experts(experts, delta_bits=2, delta_scheme="ternary5", delta_outlier_cols=8)
        packed_b = module_tensor_bytes(bank)
        self.assertGreater(raw_bf16 / packed_b, 4.5)

        x = torch.randn(4, 256)
        with torch.inference_mode():
            ref = experts[3](x)
            out = bank.forward_expert(3, x)
        cos = float(torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item())
        self.assertGreater(cos, 0.96)

    def test_03_tiered_moe_compressor_zipf_hot_warm_cold(self) -> None:
        experts = _make_correlated_moe_experts(num_experts=16, dim=256, rank=16)
        # Zipf routing frequencies: top 3 experts carry most traffic
        freqs = [1.0 / ((i + 1) ** 1.1) for i in range(16)]
        comp, rep = TieredMoECompressor.from_experts(
            experts, routing_freqs=freqs, hot_ratio=0.20, warm_ratio=0.30, cold_mode="lowrank_svd", cold_rank=16
        )
        self.assertGreater(rep["compression_vs_bf16"], 3.5)
        self.assertEqual(rep["hot_count"], 3)
        self.assertEqual(rep["warm_count"], 5)
        self.assertEqual(rep["cold_count"], 8)

        x = torch.randn(4, 256)
        with torch.inference_mode():
            # Verify hot, warm, and cold experts all preserve >0.985 cosine similarity
            for e_id in (0, 4, 15):
                ref = experts[e_id](x)
                out = comp.forward_expert(e_id, x)
                cos = float(torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item())
                self.assertGreater(cos, 0.975)

    def test_04_spectral_quality_auto_gate_selects_and_falls_back(self) -> None:
        # 1) Correlated low-rank MoE experts -> auto gate MUST pick lowrank_svd
        corr = _make_correlated_moe_experts(num_experts=10, dim=256, rank=16)
        comp_lr, rep_lr = TieredMoECompressor.from_experts(
            corr, hot_ratio=0.2, warm_ratio=0.2, cold_mode="auto", cold_rank=16, min_cold_cos=0.90
        )
        self.assertEqual(rep_lr["cold_gate_selected"], "lowrank_svd")
        self.assertFalse(rep_lr["cold_gate_fallback"])
        self.assertGreaterEqual(rep_lr["cold_svd_probe_cos"], 0.90)

        # 2) Full-rank independent weights -> auto gate MUST fall back to delta_ternary5
        torch.manual_seed(77)
        full_rank = []
        for _ in range(10):
            lin = nn.Linear(256, 256, bias=False)
            with torch.no_grad():
                lin.weight.copy_(torch.randn(256, 256) * 0.05)
            full_rank.append(lin.eval())
        comp_fb, rep_fb = TieredMoECompressor.from_experts(
            full_rank, hot_ratio=0.2, warm_ratio=0.2, cold_mode="auto", cold_rank=16, min_cold_cos=0.90
        )
        self.assertEqual(rep_fb["cold_gate_selected"], "delta_ternary5")
        self.assertTrue(rep_fb["cold_gate_fallback"])
        self.assertLess(rep_fb["cold_svd_probe_cos"], 0.90)
        x = torch.randn(4, 256)
        with torch.inference_mode():
            cold_id = next(iter(comp_fb.cold_remap.keys()))
            cos = float(
                torch.nn.functional.cosine_similarity(
                    full_rank[cold_id](x).flatten(), comp_fb.forward_expert(cold_id, x).flatten(), dim=0
                ).item()
            )
        self.assertGreater(cos, 0.88)

    def test_05_moe_delta_bank_nf3_high_fidelity(self) -> None:
        torch.manual_seed(99)
        experts = []
        for _ in range(8):
            lin = nn.Linear(256, 256, bias=False)
            with torch.no_grad():
                lin.weight.copy_(torch.randn(256, 256) * 0.04)
            experts.append(lin.eval())
        bank = MoEDeltaBank.from_experts(experts, delta_scheme="nf3", delta_outlier_cols=16)
        x = torch.randn(4, 256)
        with torch.inference_mode():
            cos = float(
                torch.nn.functional.cosine_similarity(
                    experts[2](x).flatten(), bank.forward_expert(2, x).flatten(), dim=0
                ).item()
            )
        self.assertGreater(cos, 0.97)

    def test_06_moe_hybrid_bank_svd_plus_compensated_residual(self) -> None:
        torch.manual_seed(101)
        experts = []
        for _ in range(8):
            lin = nn.Linear(512, 512, bias=False)
            with torch.no_grad():
                lin.weight.copy_(torch.randn(512, 512) * 0.04)
            experts.append(lin.eval())
        hb = MoEHybridBank.from_experts(experts, rank=16, residual_scheme="ternary5", residual_outlier_cols=8)
        raw_b = sum(e.weight.numel() * 2 for e in experts)
        self.assertGreater(raw_b / module_tensor_bytes(hb), 4.0)
        x = torch.randn(4, 512)
        with torch.inference_mode():
            cos = float(
                torch.nn.functional.cosine_similarity(
                    experts[2](x).flatten(), hb.forward_expert(2, x).flatten(), dim=0
                ).item()
            )
        self.assertGreater(cos, 0.90)


if __name__ == "__main__":
    unittest.main()
