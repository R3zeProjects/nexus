"""Tests for v0.5.4 500B-1T 3-Tier NVMe Streaming (VRAM + Pinned RAM + NVMe .nxsb Disk Overflow)."""
from __future__ import annotations

import unittest
import torch
from torch import nn

from nexus_simple.runtimes.titan_120b import (
    HybridResidentStreamer,
    MoEExpertCache,
    estimate_giant_model_plan,
)


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.relu(self.fc1(x)))


class Titan500BTests(unittest.TestCase):
    def test_01_three_tier_nvme_streamer_bit_exact_and_zero_ram_for_disk_layers(self) -> None:
        torch.manual_seed(42)
        layers = nn.ModuleList([_TinyBlock(128) for _ in range(6)]).eval()
        x = torch.randn(2, 8, 128)
        with torch.inference_mode():
            ref = x
            for lyr in layers:
                ref = lyr(ref)

        # Tiny VRAM & RAM caps force Tier-1 (GPU) + Tier-2 (RAM) + Tier-3 (NVMe .nxsb disk overflow)
        # Each _TinyBlock(128) is ~263 KB -> max_vram_gb=0.0005 (~524 KB), max_ram_gb=0.0005 (~524 KB)
        streamer = HybridResidentStreamer(
            layers,
            device="cuda" if torch.cuda.is_available() else "cpu",
            max_vram_gb=0.0005,
            max_ram_gb=0.0005,
            pin_host_memory=False,
        )
        try:
            self.assertGreater(streamer.plan.disk_overflow_layers, 0)
            # Disk-spilled layers MUST have 0 bytes in _cpu_snapshots RAM!
            for idx in streamer._disk_indices:
                self.assertNotIn(idx, streamer._cpu_snapshots)

            with torch.inference_mode():
                y = x.to(streamer.device)
                for lyr in layers:
                    y = lyr(y)
            max_diff = float((y.cpu() - ref).abs().max().item())
            self.assertLess(max_diff, 1e-4)
            self.assertGreater(streamer.stats["disk_loads"], 0)
        finally:
            streamer.detach()

    def test_02_three_tier_moe_expert_cache_disk_spill(self) -> None:
        torch.manual_seed(7)
        cache = MoEExpertCache(
            device="cuda" if torch.cuda.is_available() else "cpu",
            max_vram_gb=0.0004,
            max_ram_gb=0.0004,
        )
        try:
            experts = [_TinyBlock(96).eval() for _ in range(5)]
            x = torch.randn(4, 96)
            with torch.inference_mode():
                ref_outs = [e(x) for e in experts]
            for i, e in enumerate(experts):
                cache.register_expert(0, i, e)
            st0 = cache.stats()
            self.assertGreater(st0["disk_experts"], 0)

            with torch.inference_mode():
                for i in range(5):
                    mod = cache.get_expert(0, i)
                    out = mod(x.to(cache.device)).cpu()
                    self.assertLess(float((out - ref_outs[i]).abs().max().item()), 1e-4)
            self.assertGreater(cache.stats()["disk_loads"], 0)
        finally:
            cache.close()

    def test_03_estimate_500b_671b_1t_plans_respect_4gb_ram_2gb_vram_reserve(self) -> None:
        for name, total_b, active_b in [
            ("500B Dense", 500.0, 500.0),
            ("671B DeepSeek-V3/R1 MoE", 671.0, 37.0),
            ("1000B (1T) MoE", 1000.0, 32.0),
        ]:
            plan = estimate_giant_model_plan(
                total_params_b=total_b,
                active_params_b=active_b,
                bits=1.65,
                vram_total_gb=16.0,
                ram_total_gb=32.0,
                reserve_vram_gb=2.0,
                reserve_ram_gb=4.0,
            )
            self.assertTrue(plan["fits_safely"], name)
            self.assertLessEqual(plan["tier1_vram_gb"], 12.5, name)
            self.assertLessEqual(plan["tier2_pinned_ram_gb"], 26.0, name)
            self.assertGreater(plan["tier3_nvme_slab_gb"], 50.0, name)
            self.assertGreater(plan["est_speculative_tok_s"], plan["est_base_tok_s"], name)

    def test_04_zimage_style_llm_acceleration_head_offload_and_layer_skipper(self) -> None:
        from nexus_simple.runtimes.titan_120b import (
            AdaptiveLayerSkipper,
            OnDemandHeadOffload,
            accelerate_llm_zimage_style,
        )

        class _MiniLLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_TinyBlock(128) for _ in range(4)])
                self.lm_head = nn.Linear(128, 256)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for lyr in self.layers:
                    x = lyr(x)
                return self.lm_head(x)

        torch.manual_seed(11)
        m = _MiniLLM().eval()
        acc, info = accelerate_llm_zimage_style(m, spec="ultra:hq", offload_lm_head=True, device="cpu")
        self.assertTrue(info["head_offloaded"])
        self.assertIsInstance(acc.lm_head, OnDemandHeadOffload)
        self.assertGreater(info["compression_ratio"], 2.0)
        with torch.inference_mode():
            out = acc(torch.randn(1, 4, 128))
        self.assertEqual(tuple(out.shape), (1, 4, 256))
        self.assertEqual(acc.lm_head.calls, 1)

        # AdaptiveLayerSkipper (TaylorSeer port) skips when consecutive hidden drift < threshold
        skipper = AdaptiveLayerSkipper(acc.layers, threshold=0.15, start_idx=1, end_idx=3)
        x0 = torch.randn(1, 4, 128)
        with torch.inference_mode():
            y1 = skipper.run_layers(x0)
            y2 = skipper.run_layers(x0 + 1e-3 * torch.randn_like(x0))
        self.assertEqual(tuple(y1.shape), tuple(y2.shape))
        self.assertEqual(skipper.stats["skipped_passes"], 1)


if __name__ == "__main__":
    unittest.main()
