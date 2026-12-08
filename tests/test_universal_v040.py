"""Tests for nexus-simple v0.4.0 Salient-Channel Outlier HQ Quantization & Universal Multi-Modal Accelerator."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from nexus_simple import (
    accelerate_neural_model,
    detect_repeating_blocks,
    format_spec,
    load_universal_slab,
    pack_profile_bits,
    parse_spec,
    save_universal_slab,
)
from nexus_simple.runtimes.packed_layers import PackedLinear, module_tensor_bytes


class _MultiModalBlock(nn.Module):
    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp_up = nn.Linear(dim, dim * 4, bias=False)
        self.mlp_down = nn.Linear(dim * 4, dim, bias=False)
        self.router = nn.Linear(dim, 8, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn = self.to_out(self.to_q(h) + self.to_k(h) + self.to_v(h)) / 3.0
        x = x + attn
        gate_score = torch.sigmoid(self.router(x).mean(dim=-1, keepdim=True))
        ff = self.mlp_down(nn.functional.silu(self.mlp_up(self.norm2(x))))
        return x + gate_score * ff


class _MultiModalModel(nn.Module):
    def __init__(self, dim: int = 256, depth: int = 6) -> None:
        super().__init__()
        self.stem_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([_MultiModalBlock(dim) for _ in range(depth)])
        self.final_head = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        dt = self.stem_conv.weight.dtype
        x_w = x.to(dtype=dt)
        h = self.stem_conv(x_w.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        return self.final_head(h)


class UniversalAcceleratorV040Tests(unittest.TestCase):
    def test_salient_outlier_protection_dramatically_improves_2bit_and_3bit_fidelity(self) -> None:
        torch.manual_seed(2026)
        lin = nn.Linear(512, 256, bias=True)
        with torch.no_grad():
            lin.weight.normal_(0.0, 0.02)
            # Realistic heavy-tailed activation/weight outlier channels (~1.5% columns)
            outlier_channels = [3, 41, 129, 257, 388, 499]
            for c in outlier_channels:
                lin.weight[:, c] *= 18.0
        x = torch.randn(16, 512)
        with torch.no_grad():
            ref = lin(x)

        raw_b = module_tensor_bytes(lin)
        for bits, scheme in ((2, "nf2"), (2, "ternary"), (3, "nf3")):
            p_base = PackedLinear.from_linear(
                lin, bits=bits, group_size=128, scheme=scheme, double_quant=True, outlier_cols=0
            )
            p_hq = PackedLinear.from_linear(
                lin, bits=bits, group_size=128, scheme=scheme, double_quant=True, outlier_cols=16
            )
            mse_base = (p_base.weight - lin.weight.detach()).square().mean().item()
            mse_hq = (p_hq.weight - lin.weight.detach()).square().mean().item()
            with torch.no_grad():
                cos_base = nn.functional.cosine_similarity(ref.flatten(), p_base(x).flatten(), dim=0).item()
                cos_hq = nn.functional.cosine_similarity(ref.flatten(), p_hq(x).flatten(), dim=0).item()

            min_cos = 0.980 if scheme == "ternary" else (0.987 if scheme == "nf2" else 0.994)
            self.assertLess(mse_hq, mse_base * 0.35, f"Expected >=65% MSE drop for {scheme} with outlier_cols=16")
            self.assertGreater(cos_hq, cos_base)
            self.assertGreater(cos_hq, min_cos, f"Expected near-baseline cosine >{min_cos} for {scheme}, got {cos_hq:.4f}")
            self.assertGreater(raw_b / module_tensor_bytes(p_hq), 8.5)

    def test_spec_dsl_hq_tokens_and_roundtrip(self) -> None:
        cfg_eco_hq = parse_spec("eco:hq")
        self.assertEqual(cfg_eco_hq.outlier_cols, 16)
        s = format_spec(cfg_eco_hq)
        self.assertEqual(parse_spec(s), cfg_eco_hq)

        cfg_ultra_nohq = parse_spec("ultra:nohq")
        self.assertEqual(cfg_ultra_nohq.outlier_cols, 0)
        self.assertEqual(parse_spec(format_spec(cfg_ultra_nohq)), cfg_ultra_nohq)

        cfg_oc24 = parse_spec("titan_120b:oc24")
        self.assertEqual(cfg_oc24.outlier_cols, 24)
        self.assertEqual(parse_spec(format_spec(cfg_oc24)), cfg_oc24)
        self.assertLess(pack_profile_bits(cfg_oc24), 1 << 32)

    def test_universal_accelerator_compresses_and_streams_multimodal_model(self) -> None:
        torch.manual_seed(42)
        base = _MultiModalModel(dim=256, depth=6).eval()
        with torch.no_grad():
            for mod in base.modules():
                if isinstance(mod, nn.Linear) and mod.out_features >= 256:
                    mod.weight[:, 7] *= 10.0

        x_cpu = torch.randn(2, 16, 256)
        with torch.no_grad():
            ref = base(x_cpu).float()

        detected = detect_repeating_blocks(base)
        self.assertEqual(detected[0][0], "blocks")

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        # Force hybrid streaming on CUDA with a tight 0.001 GB VRAM cap
        model_acc, report = accelerate_neural_model(
            base,
            "ultra:hq",
            max_vram_gb=0.001 if dev == "cuda" else None,
            device=dev,
        )

        self.assertGreater(report["compression_ratio"], 3.5)
        self.assertEqual(report["outlier_cols"], 16)
        self.assertGreaterEqual(report["skipped_fragile_layers"], 6)  # 6 tiny router heads kept intact
        self.assertIsInstance(model_acc.blocks[0].router, nn.Linear)
        self.assertIsInstance(model_acc.blocks[0].mlp_up, PackedLinear)

        with torch.no_grad():
            out = model_acc(x_cpu.to(report["device"])).float().cpu()
        cos = nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.985)
        if dev == "cuda":
            self.assertTrue(report["streaming"])
            self.assertGreater(model_acc._nexus_streamer.stats["stream_loads"], 0)

    def test_universal_slab_roundtrip_preserves_outlier_protected_weights(self) -> None:
        torch.manual_seed(101)
        m1 = _MultiModalModel(dim=128, depth=3).eval()
        accelerate_neural_model(m1, "ultra:oc16", device="cpu", attach_streamer=False)
        x = torch.randn(2, 8, 128)
        with torch.no_grad():
            y1 = m1(x).float()

        with tempfile.TemporaryDirectory() as tmp:
            slab_p = Path(tmp) / "multimodal_v040.nxsb"
            s_info = save_universal_slab(m1, slab_p, extra_meta={"modality": "audio_video_3d"})
            self.assertGreater(s_info["packed_layers"], 0)

            m2 = _MultiModalModel(dim=128, depth=3).eval()
            l_info = load_universal_slab(m2, slab_p, device="cpu")
            self.assertEqual(l_info["packed_layers"], s_info["packed_layers"])
            with torch.no_grad():
                y2 = m2(x).float()
            max_diff = (y1 - y2).abs().max().item()
            self.assertLess(max_diff, 1e-5)

    def test_ternary5_base3_achieves_9_7x_vs_bf16_and_19_5x_vs_fp32(self) -> None:
        torch.manual_seed(303)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        # 1. Quantization-compatible ternary/QAT linear layer (4000 x 4000)
        lin_qat = nn.Linear(4000, 4000, bias=False).to(dev)
        with torch.no_grad():
            trits = torch.randint(-1, 2, (4000, 4000), device=dev, dtype=torch.float32)
            row_scales = torch.empty((4000, 1), device=dev).uniform_(0.01, 0.04)
            lin_qat.weight.copy_(trits * row_scales)

        fp32_b = module_tensor_bytes(lin_qat)
        bf16_b = fp32_b // 2
        cfg = parse_spec("titan_ternary5")
        self.assertEqual(cfg.quant_scheme, "ternary5")
        self.assertEqual(parse_spec(format_spec(cfg)), cfg)

        p_t5 = PackedLinear.from_linear(
            lin_qat, bits=2, group_size=250, scheme="ternary5", double_quant=True, outlier_cols=0
        )
        t5_b = module_tensor_bytes(p_t5)
        ratio_bf16 = bf16_b / t5_b
        ratio_fp32 = fp32_b / t5_b
        self.assertGreater(ratio_bf16, 9.65, f"Expected >9.65x vs BF16, got {ratio_bf16:.3f}x")
        self.assertGreater(ratio_fp32, 19.30, f"Expected >19.30x vs FP32, got {ratio_fp32:.3f}x")

        # Test both generic path (batch=16) and Ada FP8 Tensor Core path (batch=256)
        for batch in (16, 256):
            x = torch.randn(batch, 4000, device=dev, dtype=torch.bfloat16)
            with torch.no_grad():
                ref = lin_qat.to(torch.bfloat16)(x).float()
                out = p_t5(x).float()
            cos = nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
            self.assertGreater(cos, 0.999, f"Expected >0.999 cosine on QAT ternary weights (batch={batch}), got {cos:.5f}")


if __name__ == "__main__":
    unittest.main()
