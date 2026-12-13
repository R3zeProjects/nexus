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
    def test_quantize_mixed_and_profiles(self) -> None:
        torch.manual_seed(13)

        class _MixedDiT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn_qkv = nn.Linear(128, 128)
                self.mlp_w1 = nn.Linear(128, 256)
                self.mlp_w2 = nn.Linear(256, 128)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.mlp_w2(torch.nn.functional.gelu(self.mlp_w1(self.attn_qkv(x))))

        mod = _MixedDiT().eval()
        stats = quantize_module_to_device(
            mod,
            bits=4,
            quant_mode="mixed",
            sensitive_bits=8,
            min_numel=1024,
            group_size=64,
            quant_device="cpu",
            target_device="cpu",
            keep_dtype="bfloat16",
        )
        self.assertEqual(stats["quant_mode"], "mixed")
        self.assertEqual(stats["quantized_8bit"], 1)
        self.assertEqual(stats["quantized_4bit"], 2)
        self.assertGreater(stats["compression_ratio"], 2.8)
        with tempfile.TemporaryDirectory() as td:
            sess = HeavyZImageSession(Path(td) / "Z-Image-Turbo", profile="zero-regym", cache_dir=td)
            try:
                self.assertEqual(sess.resource_profile.name, "zero")
                self.assertEqual(sess.quant_bits, 8)
                self.assertTrue(str(sess.transformer_slab_path).endswith("Z-Image-Turbo_transformer_int8.nxsb"))
            finally:
                sess.prompt_cache.close()

    def test_simple_api_facade_and_profile_switching(self) -> None:
        from nexus_image import NexusImage

        img = NexusImage()  # default zero-regym
        self.assertEqual(img.config.name, "zero")
        self.assertEqual(img.config.quant_bits, 8)

        img.use("eco", group_size=128)
        self.assertEqual(img.config.name, "eco")
        self.assertEqual(img.config.quant_scheme, "nf4")
        self.assertEqual(img.config.group_size, 128)
        self.assertTrue(img.config.vae_offload)

        img.use("ultra")
        self.assertEqual(img.config.quant_bits, 3)
        self.assertEqual(img.config.sensitive_bits, 4)

    def test_scene_context_persistence_for_localized_edits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = NexusPromptEmbedCache(td)
            try:
                img_p = Path(td) / "cat.png"
                cache.save_scene_context(img_p, "Fluffy orange tabby cat on sunlit windowsill")
                recalled = cache.get_scene_context(img_p)
                self.assertEqual(recalled, "Fluffy orange tabby cat on sunlit windowsill")
            finally:
                cache.close()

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

    def test_image_modes_and_reference_bank_array_and_folder(self) -> None:
        from PIL import Image
        from nexus_image import IMAGE_MODES, analyze_references, harmonize_image_with_references, resolve_image_mode

        self.assertGreaterEqual(len(IMAGE_MODES), 11)
        self.assertEqual(resolve_image_mode("cinema").name, "cinema")
        self.assertEqual(resolve_image_mode("detail_swap").mask_shape, "ellipse")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            im1 = Image.fromarray(np.full((64, 64, 3), [20, 180, 60], dtype=np.uint8), mode="RGB")
            im2 = Image.fromarray(np.full((64, 64, 3), [30, 150, 50], dtype=np.uint8), mode="RGB")
            p1, p2 = d / "ref1.png", d / "ref2.png"
            im1.save(p1)
            im2.save(p2)

            st_arr = analyze_references([p1, p2])
            st_dir = analyze_references(d)
            self.assertEqual(st_arr["count"], 2)
            self.assertEqual(st_dir["count"], 2)
            self.assertIn("emerald-green", st_dir["prompt_suffix"])

            base = Image.fromarray(np.full((64, 64, 3), [180, 40, 40], dtype=np.uint8), mode="RGB")
            mask = np.zeros((64, 64), dtype=np.float32)
            mask[16:48, 16:48] = 1.0
            harm = harmonize_image_with_references(base, st_dir, mask_arr=mask, blend=0.5)
            h_arr = np.asarray(harm)
            self.assertTrue(np.array_equal(h_arr[0, 0], np.array([180, 40, 40], dtype=np.uint8)))
            self.assertGreater(int(h_arr[32, 32, 1]), 40)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_v015_double_quant_slab_roundtrip_and_adaptive_sensitivity(self) -> None:
        torch.manual_seed(101)

        class _SpikeDiT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mlp_smooth = nn.Linear(128, 256)
                self.mlp_spiky = nn.Linear(256, 128)
                with torch.no_grad():
                    self.mlp_smooth.weight.normal_(0.0, 0.02)
                    self.mlp_spiky.weight.normal_(0.0, 0.02)
                    self.mlp_spiky.weight[0, 0] = 2.0

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.mlp_spiky(torch.nn.functional.gelu(self.mlp_smooth(x)))

        mod = _SpikeDiT().eval()
        x = torch.randn(2, 128, dtype=torch.bfloat16)
        stats = quantize_module_to_device(
            mod,
            bits=3,
            quant_mode="mixed",
            quant_scheme="nf3",
            sensitive_bits=4,
            min_numel=1024,
            group_size=64,
            double_quant=True,
            adaptive_sensitivity=True,
            sensitivity_threshold=12.0,
            quant_device="cpu",
            target_device="cpu",
            keep_dtype="bfloat16",
        )
        self.assertTrue(stats["double_quant"])
        self.assertEqual(stats["adaptive_promoted"], 1)
        self.assertEqual(stats["quantized_3bit"], 1)
        self.assertEqual(stats["quantized_4bit"], 1)
        with torch.no_grad():
            ref_out = mod(x).float()

        with tempfile.TemporaryDirectory() as td:
            slab_p = Path(td) / "spiky_dq.nxsb"
            save_packed_module_slab(mod, slab_p)
            with torch.device("meta"):
                empty = _SpikeDiT()
            load_packed_module_slab(empty, slab_p, target_device="cpu", use_pinned_bus=False)
            self.assertTrue(empty.mlp_smooth.double_quant)
            self.assertTrue(empty.mlp_spiky.double_quant)
            with torch.no_grad():
                restored_out = empty(x).float()
            self.assertTrue(torch.allclose(ref_out, restored_out, atol=1e-4))

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_v017_fp8_slab_roundtrip_and_dual_scale_detail(self) -> None:
        from nexus_image import apply_detail_micro_enhance_np

        torch.manual_seed(202)
        mod = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128)).eval()
        x = torch.randn(16, 128, dtype=torch.bfloat16)
        stats = quantize_module_to_device(
            mod,
            bits=8,
            quant_mode="fp8",
            quant_scheme="fp8",
            min_numel=1024,
            quant_device="cpu",
            target_device="cpu",
            keep_dtype="bfloat16",
        )
        self.assertEqual(stats["quant_mode"], "fp8")
        self.assertEqual(stats["quantized_8bit"], 2)
        with torch.no_grad():
            ref_out = mod(x).float()

        with tempfile.TemporaryDirectory() as td:
            slab_p = Path(td) / "fp8_model.nxsb"
            save_packed_module_slab(mod, slab_p)
            with torch.device("meta"):
                empty = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
            load_packed_module_slab(empty, slab_p, target_device="cpu", use_pinned_bus=False)
            with torch.no_grad():
                restored_out = empty(x).float()
            self.assertTrue(torch.allclose(ref_out, restored_out, atol=1e-4))

        # Verify dual-scale edge-preserving micro-detail boost increases texture sharpness cleanly
        rng = np.random.default_rng(7)
        img = np.clip(0.5 + rng.normal(0.0, 0.08, size=(64, 64, 3)).astype(np.float32), 0.0, 1.0)
        enh = apply_detail_micro_enhance_np(img, strength=0.25)
        self.assertEqual(enh.shape, img.shape)
        self.assertGreater(float(np.abs(np.diff(enh, axis=1)).mean()), float(np.abs(np.diff(img, axis=1)).mean()))

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_v018_dit_first_block_residual_cache(self) -> None:
        from nexus_image.z_image_backend import _dit_first_block_cache

        class _ToyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.calls += 1
                return x + 0.1

        class _ToyDiT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_ToyBlock() for _ in range(6)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = layer(x)
                return x

        dit = _ToyDiT()
        x = torch.ones(2, 16)
        with _dit_first_block_cache(dit, threshold=0.25, total_steps=6) as stats:
            for _ in range(6):
                out = dit(x)
                self.assertTrue(torch.allclose(out, torch.full_like(x, 1.6), atol=1e-5))
        self.assertEqual(stats["steps_total"], 6)
        self.assertGreaterEqual(stats["steps_cached"], 1)
        # Deep blocks ran fewer times than block 0
        self.assertLess(dit.layers[3].calls, dit.layers[0].calls)
        self.assertIsInstance(dit.layers, nn.ModuleList)

        # Verify v0.1.10 O(1)-VRAM streaming profiles resolve cleanly
        from nexus_simple import profile

        nano = profile("nano")
        self.assertTrue(nano.stream_blocks)
        self.assertEqual(nano.quant_bits, 3)
        self.assertTrue(nano.double_quant)
        sfp8 = profile("stream_fp8")
        self.assertTrue(sfp8.stream_blocks)
        self.assertEqual(sfp8.quant_mode, "fp8")

    def test_v020_compact_spec_api_post_hooks_and_compact_meta(self) -> None:
        from nexus_image import NexusImage, register_post_hook
        from nexus_image.z_image_backend import _apply_native_postprocess

        # 1. One-line compact spec DSL in NexusImage
        img = NexusImage(spec="3b:dq:stream:4g:5s")
        self.assertEqual(img.config.quant_bits, 3)
        self.assertTrue(img.config.double_quant)
        self.assertTrue(img.config.stream_blocks)
        self.assertEqual(img.config.max_vram_gb, 4.0)
        self.assertEqual(img.config.default_steps, 5)

        # 2. Extensible post-processing hook registry
        register_post_hook("invert_demo", lambda arr: 1.0 - arr)
        arr = np.full((16, 16, 3), 0.25, dtype=np.float32)
        out = _apply_native_postprocess(arr, post_hooks=["invert_demo"])
        self.assertAlmostEqual(float(out.mean()), 0.75, places=4)

        # 3. Independent configurable VRAM & RAM limits via DSL and explicit kwargs (v0.2.3)
        img_dsl = NexusImage(spec="fp8:vram3.5g:ram4g")
        self.assertEqual(img_dsl.config.max_vram_gb, 3.5)
        self.assertEqual(img_dsl.config.max_ram_gb, 4.0)
        self.assertTrue(img_dsl.config.stream_blocks)
        self.assertFalse(img_dsl.config.cudnn_benchmark)

        img_kw = NexusImage(profile="fp8", max_vram_gb=4.0, max_ram_gb=3.0)
        self.assertEqual(img_kw.config.max_vram_gb, 4.0)
        self.assertEqual(img_kw.config.max_ram_gb, 3.0)
        self.assertTrue(img_kw.config.stream_blocks)


if __name__ == "__main__":
    unittest.main()
