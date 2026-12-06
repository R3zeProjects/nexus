"""Tests for full entity deletion, compaction, normalization, and CLI."""
import io
from contextlib import redirect_stdout
import json
import tempfile
import unittest

from nexus_simple import EmbedderConfig, NexusMemory, VectorDBConfig, VectorMemoryIndex
from nexus_simple.cli import main as cli_main


class ForgetEntityTests(unittest.TestCase):
    def test_forget_entity_clears_fact_vector_evidence_and_dedup(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("The code of Unit-C9 is Z8Q2.")
            mem.ingest("The status of Unit-C9 is ACTIVE.")
            mem.ingest("Unit-C9 was inspected near Sector-7.")  # unstructured vector/BM25-only turn
            mem.ingest("The status of Reactor Alpha is GREEN.")

            self.assertEqual(mem.stats()["vector_items"], 4)
            self.assertIn("Z8Q2", mem.ask_context("What is the code of Unit-C9?").prompt_context)

            deleted = mem.forget_entity("Unit-C9")
            self.assertEqual(deleted, 2)
            self.assertEqual(
                mem.list_facts(),
                [{"entity": "Reactor Alpha", "relation": "status", "value": "GREEN", "revision": 3}],
            )
            self.assertEqual(mem.stats()["vector_items"], 1)

            # Neither FactStore, vector, nor BM25 evidence should return Unit-C9
            ctx = mem.ask_context("What is the code of Unit-C9?")
            self.assertNotIn("Z8Q2", ctx.prompt_context)
            self.assertNotIn("Unit-C9", ctx.prompt_context)
            ev_hits = mem.ctrl.svyaz.search_evidence("Unit-C9 Sector-7", top_k=3)
            self.assertEqual(ev_hits, [])

            # Compact tombstones physically
            purged = mem.compact()
            self.assertEqual(purged["vector_purged"], 3)
            self.assertEqual(purged["evidence_purged"], 3)
            self.assertEqual(mem.stats()["vector_items"], 1)

            # Reactor Alpha remains intact after compaction
            alpha_ctx = mem.ask_context("What is the status of Reactor Alpha?")
            self.assertIn("GREEN", alpha_ctx.prompt_context)

            # Re-ingesting forgotten text must not be blocked by dedup
            status = mem.ingest("The code of Unit-C9 is Z8Q2.")
            self.assertNotEqual(status, "dedup_skipped")
            self.assertIn("Z8Q2", mem.ask_context("What is the code of Unit-C9?").prompt_context)

    def test_forget_entity_persists_across_sqlite_reopen_and_restores_fact_turns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with NexusMemory(save_dir=tmpdir, namespace="persist", embed_provider="hash_offline", use_bpcn=False) as mem:
                mem.ingest("The frequency of Sensor Zorb is 91MHz.")
                mem.ingest("The status of Backup Pump B is ONLINE.")
                self.assertEqual(mem.forget_entity("Sensor Zorb"), 1)
                self.assertEqual(mem.stats()["vector_items"], 1)

            with NexusMemory(save_dir=tmpdir, namespace="persist", embed_provider="hash_offline", use_bpcn=False) as mem2:
                self.assertEqual(mem2.stats()["vector_items"], 1)
                ctx = mem2.ask_context("What is the frequency of Sensor Zorb?")
                self.assertNotIn("91MHz", ctx.prompt_context)
                pump_ctx = mem2.ask_context("What is the status of Backup Pump B?")
                self.assertIn("ONLINE", pump_ctx.prompt_context)
                self.assertEqual(pump_ctx.mode, "exact_fact")

    def test_forget_empty_or_missing_entity_is_safe(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("The status of Reactor Alpha is GREEN.")
            self.assertEqual(mem.forget_entity(""), 0)
            self.assertEqual(mem.forget_entity("NonExistent"), 0)
            self.assertEqual(mem.stats()["vector_items"], 1)

    def test_forget_entity_matches_sub_token_in_fact_store_and_compacts_after_search(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("The code of Reactor AURORA-731 is X9K2.")
            mem.ingest("The status of Reactor BETA-2 is GREEN.")
            # Warm _mat via search before forgetting and compacting
            self.assertIn("X9K2", mem.ask_context("AURORA-731").prompt_context)
            deleted = mem.forget_entity("AURORA-731")
            self.assertEqual(deleted, 1)
            purged = mem.compact()
            self.assertEqual(purged["vector_purged"], 1)
            self.assertNotIn("X9K2", mem.ask_context("What is the code of Reactor AURORA-731?").prompt_context)
            self.assertIn("GREEN", mem.ask_context("What is the status of Reactor BETA-2?").prompt_context)

    def test_dynamic_fusion_scales_beyond_four_chunks_when_top_k_exceeds_four(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False, min_score=0.0) as mem:
            for i in range(1, 8):
                mem.ingest(f"Spec item {i}: VSCode-UI parameter_{i} is value_{i}.")
            ctx = mem.ask_context("VSCode-UI parameter", top_k=7, min_score=0.0, max_chars=4000)
            found = sum(1 for i in range(1, 8) if f"value_{i}" in ctx.prompt_context)
            self.assertGreater(found, 4)

    def test_vector_normalize_vectors_opt_in(self):
        def unnormalized(texts: list[str]) -> list[list[float]]:
            return [[100.0, 0.0, 0.0, 0.0] for _ in texts]

        idx = VectorMemoryIndex(
            VectorDBConfig(backend="memory", normalize_vectors=True),
            EmbedderConfig(provider="callable", custom_fn=unnormalized, dim=4),
        )
        try:
            idx.add_many([(1, "turn_1", "alpha")])
            hits = idx.search("alpha", top_k=1)
            self.assertEqual(len(hits), 1)
            self.assertAlmostEqual(hits[0].score, 1.0, places=5)
        finally:
            idx.close()

    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--save-dir", tmpdir, "--no-bpcn", "ingest", "--text", "The code of Unit-X is A1B2."])
            self.assertEqual(rc, 0)
            out1 = json.loads(buf.getvalue())
            self.assertEqual(out1["stats"]["vector_items"], 1)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--save-dir", tmpdir, "--no-bpcn", "forget", "Unit-X"])
            self.assertEqual(rc, 0)
            out2 = json.loads(buf.getvalue())
            self.assertEqual(out2["deleted_facts"], 1)
            self.assertEqual(out2["stats"]["vector_items"], 0)


if __name__ == "__main__":
    unittest.main()
