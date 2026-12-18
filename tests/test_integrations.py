import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from nexus_simple import ACSOEClient, NexusMemory
from nexus_simple.bpcn.bridge import BPCNEngine
from nexus_simple.weight_compression import WeightOptClient, compress_weights, restore_weights


class FakeRuntime:
    def __call__(self, tokens):
        logits = torch.zeros((tokens.shape[0], tokens.shape[1], 256))
        logits[..., 65] = 1
        return logits


class IntegrationTests(unittest.TestCase):
    def test_rnc_matrix_compress_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / "weights.npz"
            compressed = folder / "weights.rnc"
            restored = folder / "restored.npz"
            np.savez(source, projection=np.arange(128, dtype=np.float32).reshape(8, 16))
            metrics = compress_weights(source, compressed, bpw=8, mode="base", refine=0)
            shapes = restore_weights(compressed, restored)
            with np.load(restored) as data:
                self.assertEqual(data["projection"].shape, (8, 16))
            self.assertEqual(shapes["projection"], (8, 16))
            self.assertGreater(metrics["bytes"], 0)

    def test_weightopt_client_sliding_window(self):
        client = WeightOptClient.__new__(WeightOptClient)
        client.runtime = FakeRuntime()
        client.max_new_bytes = 2
        self.assertEqual(client.generate("prompt"), "AA")

    def test_acsoe_adapter_restores_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = folder / "fake.gguf"
            model.write_bytes(b"mock model")
            executable = folder / "acsoe-mock.py"
            executable.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "work = Path(args[args.index('--work') + 1]); work.mkdir()\n"
                "checkpoint = Path(args[args.index('--checkpoint') + 1]); checkpoint.mkdir()\n"
                "assert '--restore' not in args or Path(args[args.index('--restore') + 1]).is_dir()\n"
                "print('generated_pieces=ok')\n"
                "print('tokens=3 layers=2 vocab=10 trained_context=32 kv_bytes=64 kv_read_bytes=0 kv_write_bytes=64 cache_hits=0 cache_misses=2 peak_page_bytes=32')\n",
                encoding="utf-8",
            )
            client = ACSOEClient(model, work_dir=folder / "sessions", executable=executable)
            first = client.generate("hello", max_new_tokens=2)
            second = client.generate("again", max_new_tokens=2)
            self.assertEqual(first["text"], "ok")
            self.assertEqual(second["stats"]["tokens"], 3)
            self.assertTrue(Path(first["checkpoint"]).is_dir())
            self.assertTrue(Path(second["checkpoint"]).is_dir())

    def test_compressed_core_matches_budget_gate(self):
        archive = Path(__file__).parents[1] / "src" / "nexus_simple" / "bpcn" / "weights" / "svyaz_11_rnc.zip"
        engine = BPCNEngine(seed=11, compressed_path=archive)
        engine.step("Reactor A is online", write=True)
        recommendation = engine.recommend_budget("Reactor A status?")
        self.assertIn(recommendation["bpcn_gate"], {"tight", "balanced", "expand"})

    def test_memory_accepts_weightopt_generator(self):
        client = WeightOptClient.__new__(WeightOptClient)
        client.runtime = FakeRuntime()
        client.max_new_bytes = 2
        with tempfile.TemporaryDirectory() as folder:
            with NexusMemory(save_dir=folder, embed_provider="hash_offline", use_bpcn=False) as memory:
                memory.ingest("Unit A is active.")
                result = memory.ask_weightopt("Unit A?", client)
                self.assertLessEqual(result["prompt_bytes"], 64)
                self.assertIn("answer", result)


if __name__ == "__main__":
    unittest.main()
