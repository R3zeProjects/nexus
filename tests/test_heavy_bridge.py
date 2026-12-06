"""Tests for NexusSimple <-> Heavy Diffusion Model Bridge (PackedLinear + MappedSlab + NexusMemory)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from nexus_image.heavy_bridge import (
    NexusPromptEmbedCache,
    load_packed_module_slab,
    quantize_module_to_device,
    recommended_quant_bits,
    save_packed_module_slab,
    vae_micro_latent_delta,
)
from nexus_image.z_image_backend import HeavyZImageSession, _round_dim16


if nn is not None:

    class _TinyDiTBlock(nn.Module):
        def __init__(self, dim: int = 128) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim * 2)
            self.fc2 = nn.Linear(dim * 2, dim)
            self.tiny = nn.Linear(8, 8)  # below min_numel, remains dense

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x))))
            return x + h


    class _MockVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.ones(1))

        def encode(self, x: torch.Tensor):
            lat = torch.nn.functional.avg_pool2d(x, kernel_size=4, stride=4) * self.scale

            class _Dist:
                def __init__(self, m):
                    self.mean = m

            class _Out:
                def __init__(self, m):
                    self.latent_dist = _Dist(m)

            return _Out(lat)

        def decode(self, z: torch.Tensor):
            rec = torch.nn.functional.interpolate(z, scale_factor=4, mode="bilinear", align_corners=False)

            class _Out:
                def __init__(self, s):
                    self.sample = s

            return _Out(rec)


class HeavyBridgeTests(unittest.TestCase):
    def test_recommended_quant_bits_thresholds(self) -> None:
        self.assertEqual(recommended_quant_bits(6.0), 4)
        self.assertEqual(recommended_quant_bits(8.0), 4)
        self.assertEqual(recommended_quant_bits(12.0), 8)
        self.assertEqual(recommended_quant_bits(16.0), 8)

    def test_round_dim16_and_session_slab_path(self) -> None:
        self.assertEqual(_round_dim16(100), 256)
        self.assertEqual(_round_dim16(770), 768)
        self.assertEqual(_round_dim16(1024), 1024)
        with tempfile.TemporaryDirectory() as td:
            sess = HeavyZImageSession(Path(td) / "Z-Image-Turbo", quant_bits=8, cache_dir=td)
            try:
                self.assertTrue(str(sess.transformer_slab_path).endswith("Z-Image-Turbo_transformer_int8.nxsb"))
            finally:
                sess.prompt_cache.close()

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_quantize_and_mapped_slab_roundtrip_on_meta_skeleton(self) -> None:
        torch.manual_seed(7)
        mod = _TinyDiTBlock(128).eval()
        x = torch.randn(2, 6, 128, dtype=torch.float32)
        with torch.no_grad():
            ref = mod(x)

        stats = quantize_module_to_device(
            mod,
            bits=8,
            min_numel=1024,
            quant_device="cpu",
            target_device="cpu",
            keep_dtype="bfloat16",
        )
        self.assertEqual(stats["bits"], 8)
        self.assertEqual(stats["quantized_layers"], 2)
        self.assertGreater(stats["compression_ratio"], 2.5)

        x_bf16 = x.to(torch.bfloat16)
        with torch.no_grad():
            q_out = mod(x_bf16).float()
        cos = nn.functional.cosine_similarity(ref.flatten(), q_out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.99)

        with tempfile.TemporaryDirectory() as td:
            slab_p = Path(td) / "tiny_dit_int8.nxsb"
            save_info = save_packed_module_slab(mod, slab_p, extra_meta={"test": True})
            self.assertEqual(save_info["packed_layers"], 2)
            self.assertTrue(slab_p.is_file())

            with torch.device("meta"):
                empty = _TinyDiTBlock(128)
            load_info = load_packed_module_slab(empty, slab_p, target_device="cpu", use_pinned_bus=False)
            self.assertEqual(load_info["packed_layers"], 2)
            for p in empty.parameters():
                self.assertFalse(p.is_meta)
            for b in empty.buffers():
                self.assertFalse(b.is_meta)

            with torch.no_grad():
                reloaded_out = empty(x_bf16).float()
            max_diff = float((q_out - reloaded_out).abs().max().item())
            self.assertEqual(max_diff, 0.0)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_quantize_4bit_compression(self) -> None:
        torch.manual_seed(11)
        mod = _TinyDiTBlock(128).eval()
        stats = quantize_module_to_device(
            mod,
            bits=4,
            min_numel=1024,
            quant_device="cpu",
            target_device="cpu",
            keep_dtype="float32",
        )
        self.assertEqual(stats["bits"], 4)
        self.assertGreater(stats["compression_ratio"], 4.5)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_nexus_prompt_embed_cache_roundtrip_and_memory_index(self) -> None:
        torch.manual_seed(3)
        with tempfile.TemporaryDirectory() as td:
            cache = NexusPromptEmbedCache(td)
            try:
                prompt = "Photorealistic fluffy orange tabby cat in sunlight"
                self.assertFalse(cache.has("Z-Image-Turbo", prompt))
                self.assertIsNone(cache.get("Z-Image-Turbo", prompt))

                emb = [torch.randn(32, 64, dtype=torch.bfloat16)]
                put_info = cache.put("Z-Image-Turbo", prompt, emb)
                self.assertTrue(Path(put_info["slab_path"]).is_file())
                self.assertTrue(cache.has("Z-Image-Turbo", prompt))

                restored = cache.get("Z-Image-Turbo", prompt)
                self.assertIsNotNone(restored)
                assert restored is not None
                self.assertEqual(len(restored), 1)
                self.assertEqual(restored[0].dtype, torch.bfloat16)
                self.assertTrue(torch.equal(emb[0], restored[0]))
            finally:
                cache.close()

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_vae_micro_latent_delta_strict_outside_lock(self) -> None:
        vae = _MockVAE().eval()
        rng = np.random.default_rng(42)
        base = rng.uniform(0.1, 0.9, size=(64, 64, 3)).astype(np.float32)
        mask = np.zeros((64, 64), dtype=np.float32)
        mask[16:48, 16:48] = 1.0
        res = vae_micro_latent_delta(vae, base, mask, hue_shift_rgb=(-0.1, 0.05, 0.2), contrast_boost=1.1)
        self.assertEqual(res["max_outside_diff"], 0.0)
        self.assertEqual(res["shape"], [64, 64, 3])
        self.assertGreater(float(np.abs(res["image_rgb"][24:40, 24:40] - base[24:40, 24:40]).mean()), 0.02)


if __name__ == "__main__":
    unittest.main()
