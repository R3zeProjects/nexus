"""Tests for nexus-image v0.4.0 HQ Outlier-Protected Slabs and C^1 Raised-Cosine Seamless Transitions."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

import nexus_image
from nexus_image import (
    edit_image_region,
    load_packed_module_slab,
    quantize_module_to_device,
    raised_cosine_feather_np,
    save_packed_module_slab,
)


class _ToyDiT(nn.Module):
    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.ff_in = nn.Linear(dim, dim * 2)
        self.ff_out = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = self.norm.weight.dtype
        h = self.norm(x.to(dt))
        return self.ff_out(nn.functional.gelu(self.ff_in(self.to_q(h))))


class NexusImageV040Tests(unittest.TestCase):
    def test_version_is_050(self) -> None:
        self.assertEqual(nexus_image.__version__, "0.6.6")

    def test_hq_outlier_slab_roundtrip_and_v2_backwards_compat(self) -> None:
        torch.manual_seed(404)
        m1 = _ToyDiT(dim=256).eval()
        with torch.no_grad():
            m1.ff_in.weight[:, 5] *= 14.0
            m1.ff_out.weight[:, 19] *= 14.0

        x = torch.randn(4, 256)
        with torch.no_grad():
            ref = m1(x).float()

        stats = quantize_module_to_device(
            m1,
            bits=3,
            quant_mode="mixed",
            quant_scheme="nf3",
            sensitive_bits=4,
            min_numel=1024,
            group_size=128,
            double_quant=True,
            outlier_cols=16,
            quant_device="cpu",
            target_device="cpu",
            keep_dtype="float32",
        )
        self.assertEqual(stats["outlier_cols"], 16)
        self.assertGreater(stats["compression_ratio"], 5.0)
        # Compare against outlier_cols=0 baseline to prove outlier protection improves end-to-end 3-bit DiT block accuracy
        m_no_oc = _ToyDiT(dim=256).eval()
        m_no_oc.load_state_dict(_ToyDiT(dim=256).state_dict())
        torch.manual_seed(404)
        m_no_oc = _ToyDiT(dim=256).eval()
        with torch.no_grad():
            m_no_oc.ff_in.weight[:, 5] *= 14.0
            m_no_oc.ff_out.weight[:, 19] *= 14.0
        quantize_module_to_device(
            m_no_oc,
            bits=3,
            quant_mode="mixed",
            quant_scheme="nf3",
            sensitive_bits=4,
            min_numel=1024,
            group_size=128,
            double_quant=True,
            outlier_cols=0,
            quant_device="cpu",
            target_device="cpu",
            keep_dtype="float32",
        )
        with torch.no_grad():
            y1 = m1(x).float()
            y_no_oc = m_no_oc(x).float()
        cos_hq = nn.functional.cosine_similarity(ref.flatten(), y1.flatten(), dim=0).item()
        cos_no_oc = nn.functional.cosine_similarity(ref.flatten(), y_no_oc.flatten(), dim=0).item()
        self.assertGreater(cos_hq, cos_no_oc)
        self.assertGreater(cos_hq, 0.985)

        with tempfile.TemporaryDirectory() as tmp:
            slab_p = Path(tmp) / "dit_hq.nxsb"
            save_packed_module_slab(m1, slab_p)

            m2 = _ToyDiT(dim=256).eval()
            load_packed_module_slab(m2, slab_p, target_device="cpu", use_pinned_bus=False)
            with torch.no_grad():
                y2 = m2(x).float()
            self.assertLess((y1 - y2).abs().max().item(), 1e-5)

            # Verify legacy v2 metadata without 'outlier_cols' key still loads cleanly when outlier_cols=0
            m_leg = _ToyDiT(dim=256).eval()
            quantize_module_to_device(
                m_leg,
                bits=4,
                quant_mode="int4",
                quant_scheme="nf4",
                min_numel=1024,
                outlier_cols=0,
                quant_device="cpu",
                target_device="cpu",
                keep_dtype="float32",
            )
            leg_p = Path(tmp) / "dit_legacy.nxsb"
            save_packed_module_slab(m_leg, leg_p)
            meta_p = leg_p.with_suffix(".nxsb.meta.json")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            for item in meta["packed_layers"]:
                item.pop("outlier_cols", None)
            meta_p.write_text(json.dumps(meta), encoding="utf-8")

            m_leg_loaded = _ToyDiT(dim=256).eval()
            load_packed_module_slab(m_leg_loaded, leg_p, target_device="cpu", use_pinned_bus=False)
            with torch.no_grad():
                self.assertLess((m_leg(x).float() - m_leg_loaded(x).float()).abs().max().item(), 1e-5)

    def test_raised_cosine_feather_is_c1_smooth_and_zero_outside_drift(self) -> None:
        t = np.linspace(0.0, 1.0, 1001, dtype=np.float32)
        w = raised_cosine_feather_np(t)
        self.assertAlmostEqual(float(w[0]), 0.0, places=6)
        self.assertAlmostEqual(float(w[-1]), 1.0, places=6)
        # C^1 zero-derivative endpoints: finite difference near 0 and 1 is tiny (< 1e-5 vs 1e-3 linear)
        self.assertLess(float(w[1] - w[0]), 2e-5)
        self.assertLess(float(w[-1] - w[-2]), 2e-5)

        base = np.full((128, 128, 3), 0.35, dtype=np.float32)
        res = edit_image_region(
            base,
            prompt="glowing lantern",
            bbox=(0.25, 0.25, 0.75, 0.75),
            seed=7,
        )
        out_rgb = res["rgb"]
        self.assertIsNotNone(out_rgb)
        # Strict zero drift outside bbox (0.25..0.75 -> pixels 32..96)
        outside = np.ones((128, 128), dtype=bool)
        outside[32:96, 32:96] = False
        max_outside_diff = float(np.max(np.abs(out_rgb[outside] - base[outside])))
        self.assertEqual(max_outside_diff, 0.0)
        self.assertGreater(res["locked_preservation_ratio"], 0.70)


if __name__ == "__main__":
    unittest.main()
