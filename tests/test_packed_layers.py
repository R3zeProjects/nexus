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


if __name__ == "__main__":
    unittest.main()
