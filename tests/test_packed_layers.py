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
        mod = nn.Sequential(nn.Linear(256, 256))
        pack(mod, "extreme", min_numel=128)
        self.assertEqual(mod[0].bits, 3)
        self.assertEqual(mod[0].scheme, "nf3")

    def test_weightopt_ternary_2bit_and_sparse_outlier_correction(self):
        torch.manual_seed(7)
        lin = nn.Linear(512, 256, bias=False)
        with torch.no_grad():
            lin.weight.normal_(0.0, 0.02)
            # Inject 0.5% strong outliers (realistic LLM/DiT heavy tails)
            lin.weight.view(-1)[:600].mul_(12.0)
        x = torch.randn(4, 512)
        with torch.no_grad():
            ref = lin(x)

        raw_b = module_tensor_bytes(lin)
        p2_plain = PackedLinear.from_linear(lin, bits=2, group_size=128, scheme="ternary", outlier_pct=0.0)
        p2_opt = PackedLinear.from_linear(lin, bits=2, group_size=128, scheme="ternary", outlier_pct=0.005)
        self.assertGreater(raw_b / module_tensor_bytes(p2_plain), 14.0)  # >7x vs BF16, >14x vs FP32!

        with torch.no_grad():
            cos_plain = nn.functional.cosine_similarity(ref.flatten(), p2_plain(x).flatten(), dim=0).item()
            cos_opt = nn.functional.cosine_similarity(ref.flatten(), p2_opt(x).flatten(), dim=0).item()
        self.assertGreater(cos_opt, cos_plain + 0.02)
        self.assertGreater(cos_opt, 0.96)

    def test_acsoe_paged_attention_matches_exact_dense_softmax(self):
        import tempfile
        import numpy as np
        from nexus_simple import DiskPagedKVStore, paged_attention_np

        rng = np.random.default_rng(123)
        K = rng.standard_normal((241, 32)).astype(np.float32)
        V = rng.standard_normal((241, 16)).astype(np.float32)
        q = rng.standard_normal(32).astype(np.float32)

        # Exact dense reference
        logits = (K.astype(np.float64) @ q.astype(np.float64)) / np.sqrt(32.0)
        w = np.exp(logits - logits.max())
        ref = (w / w.sum()) @ V.astype(np.float64)

        with tempfile.TemporaryDirectory() as td:
            kv = DiskPagedKVStore(td, key_dim=32, value_dim=16)
            kv.append(K[:100], V[:100])
            kv.append(K[100:], V[100:])
            for page in (1, 7, 64, 241):
                out = paged_attention_np(kv, q, page_rows=page)
                max_err = float(np.max(np.abs(out - ref)))
                self.assertLess(max_err, 1e-5)
            digest = kv.checkpoint_digest()
            self.assertEqual(digest["rows"], 241)
            self.assertEqual(len(digest["keys_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
