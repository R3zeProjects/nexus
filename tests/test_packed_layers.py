"""Tests for runtime 4-bit / 8-bit packed PyTorch layers and RAM/VRAM reduction."""
import unittest

import torch
from torch import nn

from nexus_simple.bpcn.qa import QuestionTransformer
from nexus_simple.memory_core.neural import Router
from nexus_simple.runtimes.packed_layers import (
    PackedEmbedding,
    PackedLinear,
    module_tensor_bytes,
    pack_module,
)


class PackedLayersTests(unittest.TestCase):
    def test_packed_linear_4bit_and_8bit_memory_and_accuracy(self):
        torch.manual_seed(0)
        lin = nn.Linear(512, 256)
        x = torch.randn(4, 512)
        with torch.no_grad():
            ref = lin(x)

        raw_bytes = module_tensor_bytes(lin)
        p8 = PackedLinear.from_linear(lin, bits=8)
        p4 = PackedLinear.from_linear(lin, bits=4)

        self.assertGreater(raw_bytes / module_tensor_bytes(p8), 3.5)
        self.assertGreater(raw_bytes / module_tensor_bytes(p4), 6.5)

        with torch.no_grad():
            out8 = p8(x)
            out4 = p4(x)
        cos8 = nn.functional.cosine_similarity(ref.flatten(), out8.flatten(), dim=0).item()
        cos4 = nn.functional.cosine_similarity(ref.flatten(), out4.flatten(), dim=0).item()
        self.assertGreater(cos8, 0.999)
        self.assertGreater(cos4, 0.97)

    def test_packed_embedding_preserves_padding_and_reduces_memory(self):
        torch.manual_seed(1)
        emb = nn.Embedding(4096, 64, padding_idx=0)
        with torch.no_grad():
            emb.weight[0].zero_()
        raw_bytes = module_tensor_bytes(emb)

        p4 = PackedEmbedding.from_embedding(emb, bits=4)
        self.assertGreater(raw_bytes / module_tensor_bytes(p4), 6.5)

        idx = torch.tensor([[0, 5, 123], [4095, 0, 7]], dtype=torch.long)
        with torch.no_grad():
            ref = emb(idx)
            out = p4(idx)
        self.assertTrue(torch.all(out[0, 0] == 0))
        self.assertTrue(torch.all(out[1, 1] == 0))
        cos = nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.97)

    def test_pack_module_on_router_and_question_transformer(self):
        router = Router().eval()
        raw_router_bytes = module_tensor_bytes(router)
        x = torch.randint(0, 4096, (2, 12, 10), dtype=torch.long)
        with torch.no_grad():
            ref_out = router(x)

        pack_module(router, bits=4)
        packed_router_bytes = module_tensor_bytes(router)
        self.assertGreater(raw_router_bytes / packed_router_bytes, 2.0)
        with torch.no_grad():
            packed_out = router(x)
        self.assertEqual(packed_out[0].shape, ref_out[0].shape)

        qt = QuestionTransformer(d=64, layers=2, mode="base").eval()
        raw_qt_bytes = module_tensor_bytes(qt)
        q = torch.randint(1, 256, (2, qt.max_query), dtype=torch.long)
        facts = torch.zeros((2, 1, qt.max_value), dtype=torch.long)
        with torch.no_grad():
            qt_ref, _ = qt(q, facts)
        pack_module(qt, bits=4)
        packed_qt_bytes = module_tensor_bytes(qt)
        self.assertGreater(raw_qt_bytes / packed_qt_bytes, 3.0)
        with torch.no_grad():
            qt_out, _ = qt(q, facts)
        self.assertEqual(qt_out.shape, qt_ref.shape)

    def test_lazy_export_and_bpcn_packed_bits_via_nexus_config(self):
        import nexus_simple.runtimes as runtimes
        from nexus_simple import BPCNSettings, NexusConfig, NexusEngine, RetrievalSettings

        self.assertIs(runtimes.PackedLinear, PackedLinear)
        dense_cfg = NexusConfig(
            retrieval=RetrievalSettings(embed_provider="hash_offline"),
            bpcn=BPCNSettings(use_bpcn=True),
        )
        packed_cfg = NexusConfig(
            retrieval=RetrievalSettings(embed_provider="hash_offline"),
            bpcn=BPCNSettings(use_bpcn=True, bpcn_compact_recurrence=True, bpcn_packed_bits=4),
        )
        with NexusEngine(config=dense_cfg) as e_dense, NexusEngine(config=packed_cfg) as e_packed:
            e_packed.memory.ingest("The status of Core-1 is NOMINAL.")
            ctx = e_packed.memory.ask_context_dynamic("What is the status of Core-1?")
            self.assertEqual(ctx["context"].retrieved_value, "NOMINAL")
            dense_bytes = e_dense.memory.bpcn_status()["weight_bytes"]
            packed_bytes = e_packed.memory.bpcn_status()["weight_bytes"]
            self.assertLess(packed_bytes, dense_bytes)

    def test_pack_module_mixed_and_bfloat16_dequant(self):
        from nexus_simple.runtimes import pack_module_mixed

        class _Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Linear(256, 256)
                self.mlp_fc1 = nn.Linear(256, 512)
                self.mlp_fc2 = nn.Linear(512, 256)

            def forward(self, x):
                return self.mlp_fc2(nn.functional.gelu(self.mlp_fc1(self.attn(x))))

        torch.manual_seed(5)
        blk = _Block().eval()
        raw_bytes = module_tensor_bytes(blk)
        x = torch.randn(2, 8, 256, dtype=torch.bfloat16)
        with torch.no_grad():
            ref = blk.to(torch.bfloat16)(x).float()

        pack_module_mixed(blk, sensitive_bits=8, default_bits=4, min_numel=128)
        self.assertEqual(blk.attn.bits, 8)
        self.assertEqual(blk.mlp_fc1.bits, 4)
        self.assertEqual(blk.mlp_fc2.bits, 4)
        self.assertGreater(raw_bytes / module_tensor_bytes(blk), 3.0)
        with torch.no_grad():
            out = blk(x).float()
        cos = nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.98)

    def test_resource_profiles_and_zero_regym_default(self):
        from nexus_simple.runtimes import resolve_resource_profile

        z0 = resolve_resource_profile()
        z1 = resolve_resource_profile("zero-regym")
        self.assertEqual(z0, z1)
        self.assertEqual(z0.quant_mode, "int8")
        self.assertEqual(z0.quant_bits, 8)
        self.assertEqual(z0.group_size, 64)
        self.assertFalse(z0.vae_offload)

        eco = resolve_resource_profile("eco", io_chunk_bytes=2 * 1024 * 1024)
        self.assertEqual(eco.quant_mode, "int4")
        self.assertEqual(eco.quant_bits, 4)
        self.assertTrue(eco.vae_offload)
        self.assertEqual(eco.io_chunk_bytes, 2 * 1024 * 1024)

    def test_nf4_higher_compression_and_quality_plus_one_line_api(self):
        from nexus_simple import pack, profile

        torch.manual_seed(42)
        lin = nn.Linear(512, 256, bias=False)
        with torch.no_grad():
            lin.weight.normal_(0.0, 0.02)
        x = torch.randn(4, 512)
        with torch.no_grad():
            ref = lin(x)

        p_nf4 = PackedLinear.from_linear(lin, bits=4, group_size=128, scheme="nf4")
        p_mm = PackedLinear.from_linear(lin, bits=4, group_size=128, scheme="minmax")
        self.assertLess(module_tensor_bytes(p_nf4), module_tensor_bytes(p_mm))
        self.assertIsNone(p_nf4.zeros)

        with torch.no_grad():
            cos_nf4 = nn.functional.cosine_similarity(ref.flatten(), p_nf4(x).flatten(), dim=0).item()
            cos_mm = nn.functional.cosine_similarity(ref.flatten(), p_mm(x).flatten(), dim=0).item()
        self.assertGreater(cos_nf4, 0.99)
        self.assertGreater(cos_nf4, cos_mm)

        cfg = profile("eco", group_size=128)
        self.assertEqual(cfg.quant_scheme, "nf4")
        mod = nn.Sequential(nn.Linear(256, 256))
        pack(mod, "eco", min_numel=128)
        self.assertIsInstance(mod[0], PackedLinear)
        self.assertEqual(mod[0].scheme, "nf4")

    def test_nf3_3bit_ultra_compression_and_accuracy(self):
        from nexus_simple import pack, profile

        torch.manual_seed(99)
        lin = nn.Linear(512, 256, bias=False)
        with torch.no_grad():
            lin.weight.normal_(0.0, 0.02)
        x = torch.randn(4, 512)
        with torch.no_grad():
            ref = lin(x)

        raw_b = module_tensor_bytes(lin)
        p3 = PackedLinear.from_linear(lin, bits=3, group_size=128, scheme="nf3")
        p4 = PackedLinear.from_linear(lin, bits=4, group_size=128, scheme="nf4")
        self.assertLess(module_tensor_bytes(p3), module_tensor_bytes(p4))
        self.assertGreater(raw_b / module_tensor_bytes(p3), 9.5)  # vs FP32 (>4.75x vs BF16)

        with torch.no_grad():
            cos3 = nn.functional.cosine_similarity(ref.flatten(), p3(x).flatten(), dim=0).item()
        self.assertGreater(cos3, 0.96)

        u = profile("ultra")
        self.assertEqual(u.quant_bits, 3)
        self.assertEqual(u.sensitive_bits, 4)
        self.assertTrue(u.double_quant)
        self.assertTrue(u.adaptive_sensitivity)
        mod = nn.Sequential(nn.Linear(256, 256))
        pack(mod, "extreme", min_numel=128)
        self.assertEqual(mod[0].bits, 3)
        self.assertEqual(mod[0].scheme, "nf3")
        self.assertTrue(mod[0].double_quant)

    def test_v015_als_mse_refinement_double_quant_and_adaptive_sensitivity(self):
        from nexus_simple.runtimes.packed_layers import pack_module_mixed, weight_outlier_ratio

        torch.manual_seed(77)
        lin = nn.Linear(512, 256, bias=False)
        with torch.no_grad():
            lin.weight.normal_(0.0, 0.02)
            # Inject heavy-tailed outliers per row to test ALS MSE clipping & refinement
            lin.weight[:, 0] *= 15.0
            lin.weight[:, 17] *= 12.0

        # 1. ALS MSE scale opt strictly beats naive absmax on INT8, NF4, and NF3
        for bits, scheme in ((8, "int8"), (4, "nf4"), (3, "nf3")):
            p_naive = PackedLinear.from_linear(lin, bits=bits, group_size=64, scheme=scheme, mse_scale_opt=False)
            p_opt = PackedLinear.from_linear(lin, bits=bits, group_size=64, scheme=scheme, mse_scale_opt=True)
            mse_naive = (p_naive.weight - lin.weight.detach()).square().mean().item()
            mse_opt = (p_opt.weight - lin.weight.detach()).square().mean().item()
            self.assertLessEqual(mse_opt, mse_naive, f"Expected ALS MSE <= naive for {scheme}")

        # 2. Double quantization strictly reduces byte footprint while preserving accuracy
        p4_fp16s = PackedLinear.from_linear(lin, bits=4, group_size=64, scheme="nf4", double_quant=False)
        p4_dq = PackedLinear.from_linear(lin, bits=4, group_size=64, scheme="nf4", double_quant=True)
        self.assertLess(module_tensor_bytes(p4_dq), module_tensor_bytes(p4_fp16s))
        self.assertEqual(p4_dq.scale.dtype, torch.uint8)
        self.assertIsNotNone(p4_dq.scale_factor)
        x = torch.randn(4, 512, dtype=torch.bfloat16)
        with torch.no_grad():
            ref = lin.to(torch.bfloat16)(x).float()
            out_dq = p4_dq(x).float()
        cos_dq = nn.functional.cosine_similarity(ref.flatten(), out_dq.flatten(), dim=0).item()
        self.assertGreater(cos_dq, 0.99)

        # 3. Adaptive weight-sensitivity promotes heavy-tailed layers even when name is generic MLP
        class _TwoMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.smooth_mlp = nn.Linear(256, 256, bias=False)
                self.spiky_mlp = nn.Linear(256, 256, bias=False)
                with torch.no_grad():
                    self.smooth_mlp.weight.normal_(0.0, 0.02)
                    self.spiky_mlp.weight.normal_(0.0, 0.02)
                    self.spiky_mlp.weight[0, 0] = 2.5  # high peak/RMS outlier ratio

        m = _TwoMLP()
        self.assertLess(weight_outlier_ratio(m.smooth_mlp.weight), 12.0)
        self.assertGreater(weight_outlier_ratio(m.spiky_mlp.weight), 12.0)
        pack_module_mixed(
            m,
            sensitive_bits=8,
            default_bits=4,
            min_numel=128,
            adaptive_sensitivity=True,
            sensitivity_threshold=12.0,
        )
        self.assertEqual(m.smooth_mlp.bits, 4)
        self.assertEqual(m.spiky_mlp.bits, 8)

    def test_v017_fp8_e4m3_profile_and_accuracy(self):
        from nexus_simple import profile

        cfg = profile("fp8")
        self.assertEqual(cfg.quant_mode, "fp8")
        self.assertEqual(cfg.quant_scheme, "fp8")
        self.assertEqual(cfg.quant_bits, 8)
        self.assertTrue(cfg.fp8_compute)

        torch.manual_seed(17)
        lin = nn.Linear(256, 128, bias=True)
        with torch.no_grad():
            lin.weight.normal_(0.0, 0.03)
        x = torch.randn(16, 256)
        with torch.no_grad():
            ref = lin(x)

        p8 = PackedLinear.from_linear(lin, bits=8, scheme="fp8")
        if hasattr(torch, "float8_e4m3fn"):
            self.assertEqual(p8.scheme, "fp8")
            self.assertEqual(p8.qweight.dtype, torch.uint8)
        with torch.no_grad():
            out = p8(x)
        cos = nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.995)

    def test_v020_compact_spec_bitpack_codec_and_fp16_bias(self):
        from nexus_simple import format_spec, list_codecs, pack_profile_bits, parse_spec, register_codec

        # 1. Compact spec DSL replaces verbose 14-kwarg JSON configs (~15-25 bytes vs ~450 bytes JSON)
        cfg = parse_spec("fp8:5s:fb0.3:4g")
        self.assertEqual(cfg.quant_mode, "fp8")
        self.assertEqual(cfg.default_steps, 5)
        self.assertAlmostEqual(cfg.step_cache_threshold, 0.3, places=4)
        self.assertEqual(cfg.max_vram_gb, 4.0)
        self.assertEqual(cfg.max_ram_gb, 4.0)
        self.assertFalse(cfg.cudnn_benchmark)
        compact = format_spec(cfg)
        self.assertLess(len(compact), 40)
        self.assertEqual(parse_spec(compact), cfg)

        # 2. 32-bit bit-packed flags (4 bytes)
        b_nano = pack_profile_bits(parse_spec("nano"))
        b_fp8 = pack_profile_bits(parse_spec("fp8"))
        self.assertIsInstance(b_nano, int)
        self.assertNotEqual(b_nano, b_fp8)
        self.assertLess(b_nano, 1 << 32)

        # 3. Compact bf16/fp16 bias storage (50% smaller than fp32)
        lin = nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
        pl = PackedLinear.from_linear(lin, bits=4, group_size=64, scheme="nf4")
        self.assertEqual(pl.bias.dtype, torch.bfloat16)

        # 4. Extensible codec registry
        register_codec("demo_q", lambda w: w, lambda w: w)
        self.assertIn("demo_q", list_codecs())

    def test_v022_fuse_fp8_qkv(self):
        from nexus_simple.runtimes.packed_layers import FusedFP8QKVSlot, fuse_fp8_qkv

        class _Attn(nn.Module):
            def __init__(self):
                super().__init__()
                self.to_q = nn.Linear(128, 128, bias=True)
                self.to_k = nn.Linear(128, 128, bias=True)
                self.to_v = nn.Linear(128, 128, bias=True)

            def forward(self, x):
                return self.to_q(x) + self.to_k(x) + self.to_v(x)

        torch.manual_seed(22)
        m = _Attn().eval()
        x = torch.randn(16, 128)
        with torch.no_grad():
            ref = m(x)
        pack_module(m, bits=8, scheme="fp8", min_numel=128)
        fused = fuse_fp8_qkv(m)
        if hasattr(torch, "float8_e4m3fn"):
            self.assertEqual(fused, 1)
            self.assertIsInstance(m.to_q, FusedFP8QKVSlot)
            self.assertIsInstance(m.to_k, FusedFP8QKVSlot)
            self.assertIsInstance(m.to_v, FusedFP8QKVSlot)
        with torch.no_grad():
            out = m(x)
        cos = nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.995)

        mod = nn.Sequential(nn.Linear(128, 128))
        from nexus_simple import pack
        pack(mod, "fp8", min_numel=128)
        self.assertIsInstance(mod[0], PackedLinear)

    def test_v019_fuse_fp8_swiglu(self):
        from nexus_simple.runtimes.packed_layers import FusedFP8SwiGLU, fuse_fp8_swiglu

        class _SwiGLU(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Linear(128, 256, bias=False)
                self.w3 = nn.Linear(128, 256, bias=False)
                self.w2 = nn.Linear(256, 128, bias=False)

            def forward(self, x):
                return self.w2(nn.functional.silu(self.w1(x)) * self.w3(x))

        class _Host(nn.Module):
            def __init__(self):
                super().__init__()
                self.ff = _SwiGLU()

            def forward(self, x):
                return self.ff(x)

        torch.manual_seed(19)
        m = _Host().eval()
        x = torch.randn(16, 128)
        with torch.no_grad():
            ref = m(x)
        pack_module(m, bits=8, scheme="fp8", min_numel=128)
        fused = fuse_fp8_swiglu(m)
        if hasattr(torch, "float8_e4m3fn"):
            self.assertEqual(fused, 1)
            self.assertIsInstance(m.ff, FusedFP8SwiGLU)
        with torch.no_grad():
            out = m(x)
        cos = nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.995)

    def test_v020_compact_spec_bitpack_codec_and_fp16_bias_alt(self):
        from nexus_simple import format_spec, list_codecs, pack_profile_bits, parse_spec, register_codec

        # 1. Compact spec DSL replaces verbose 14-kwarg JSON configs (~15-25 bytes vs ~450 bytes JSON)
        cfg = parse_spec("fp8:5s:fb0.3:4g")
        self.assertEqual(cfg.quant_mode, "fp8")
        self.assertEqual(cfg.default_steps, 5)
        self.assertAlmostEqual(cfg.step_cache_threshold, 0.3, places=4)
        self.assertEqual(cfg.max_vram_gb, 4.0)
        self.assertEqual(cfg.max_ram_gb, 4.0)
        self.assertFalse(cfg.cudnn_benchmark)
        compact = format_spec(cfg)
        self.assertLess(len(compact), 40)
        self.assertEqual(parse_spec(compact), cfg)

        # 2. 32-bit bit-packed flags (4 bytes)
        b_nano = pack_profile_bits(parse_spec("nano"))
        b_fp8 = pack_profile_bits(parse_spec("fp8"))
        self.assertIsInstance(b_nano, int)
        self.assertNotEqual(b_nano, b_fp8)
        self.assertLess(b_nano, 1 << 32)

        # 3. Compact bf16/fp16 bias storage (50% smaller than fp32)
        lin = nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
        pl = PackedLinear.from_linear(lin, bits=4, group_size=64, scheme="nf4")
        self.assertEqual(pl.bias.dtype, torch.bfloat16)

        # 4. Extensible codec registry
        register_codec("demo_q", lambda w: w, lambda w: w)
        self.assertIn("demo_q", list_codecs())

    def test_v022_fuse_fp8_qkv_alt(self):
        from nexus_simple.runtimes.packed_layers import FusedFP8QKVSlot, fuse_fp8_qkv

        class _Attn(nn.Module):
            def __init__(self):
                super().__init__()
                self.to_q = nn.Linear(128, 128, bias=True)
                self.to_k = nn.Linear(128, 128, bias=True)
                self.to_v = nn.Linear(128, 128, bias=True)

            def forward(self, x):
                return self.to_q(x) + self.to_k(x) + self.to_v(x)

        torch.manual_seed(22)
        m = _Attn().eval()
        x = torch.randn(16, 128)
        with torch.no_grad():
            ref = m(x)
        pack_module(m, bits=8, scheme="fp8", min_numel=128)
        fused = fuse_fp8_qkv(m)
        if hasattr(torch, "float8_e4m3fn"):
            self.assertEqual(fused, 1)
            self.assertIsInstance(m.to_q, FusedFP8QKVSlot)
            self.assertIsInstance(m.to_k, FusedFP8QKVSlot)
            self.assertIsInstance(m.to_v, FusedFP8QKVSlot)
        with torch.no_grad():
            out = m(x)
        cos = nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.995)


if __name__ == "__main__":
    unittest.main()
