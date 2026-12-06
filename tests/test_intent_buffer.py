"""Tests for persistent, query-adaptive IntentBuffer in NexusMemory."""
import tempfile
import unittest
from unittest.mock import patch

from nexus_simple import NexusMemory
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply


class IntentBufferTests(unittest.TestCase):
    def test_pinned_wishes_survive_heavy_noise_and_adapt_to_query(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            id1 = mem.pin_intent("Always use VS Code Dark+ palette (#1e1e1e, #007acc).", priority=2.0)
            id2 = mem.pin_intent("Telemetry Port is 8443.", priority=2.0)
            mem.pin_intent("Prefer concise Python 3.12 examples.", priority=1.0)
            self.assertEqual(len(mem.list_intents()), 3)

            # Flood memory with 100 noisy turns
            mem.ingest_many([f"Heartbeat #{i}: cpu_ok=true, temp={20 + (i % 10)}C." for i in range(100)])

            ctx = mem.ask_context("Build VS Code Dark+ UI with Telemetry Port")
            self.assertIn("[USER INTENT BUFFER", ctx.prompt_context)
            self.assertIn("#1e1e1e", ctx.prompt_context)
            self.assertIn("8443", ctx.prompt_context)

            # Query-adaptive selection under tight intent budget prefers matching wish
            chosen = mem.intents.select_for_query("Python 3.12 code", max_chars=75)
            self.assertTrue(any("Python 3.12" in c.text or "#1e1e1e" in c.text for c in chosen))

            self.assertTrue(mem.forget_intent(id1))
            self.assertEqual(len(mem.list_intents()), 2)
            self.assertEqual(mem.clear_intents(), 2)
            self.assertEqual(mem.list_intents(), [])
            self.assertNotIn("[USER INTENT BUFFER", mem.ask_context("anything").prompt_context)
            _ = id2

    def test_intent_buffer_persists_across_sqlite_reopen(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with NexusMemory(save_dir=tmpdir, namespace="prefs", embed_provider="hash_offline", use_bpcn=False) as mem:
                mem.pin_intent("Never omit footer version v0.0.1-alpha.")
                self.assertEqual(mem.stats()["user_intents"], 1)

            with NexusMemory(save_dir=tmpdir, namespace="prefs", embed_provider="hash_offline", use_bpcn=False) as mem2:
                self.assertEqual(mem2.stats()["user_intents"], 1)
                ctx = mem2.ask_context("Generate footer")
                self.assertIn("v0.0.1-alpha", ctx.prompt_context)

    def test_chat_auto_pins_standing_user_wishes(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            with patch.object(LocalLLMClient, "chat", return_value=LocalLLMReply("OK", 10, 1, 1.0)):
                mem.chat("Always keep responses concise and use port 8443.")
                mem.chat("What is the status?")
            intents = mem.list_intents()
            self.assertEqual(len(intents), 1)
            self.assertIn("8443", intents[0]["text"])

    def test_adaptive_budget_scales_up_for_multi_clause_queries(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            for i in range(1, 10):
                mem.ingest(f"Component C-{i} port is {8000 + i}.")
            simple = mem.ask_context_dynamic("What is the port of C-1?")
            multi = mem.ask_context_dynamic(
                "Build a dashboard using C-1, C-2, C-3, C-4, and C-5; include all ports, statuses, and layout rules."
            )
            self.assertEqual(simple["dynamic_top_k"], 2)
            self.assertGreaterEqual(multi["dynamic_top_k"], 8)
            self.assertLess(multi["dynamic_min_score"], simple["dynamic_min_score"])

    def test_ask_refined_zero_repairs_when_valid_and_repairs_when_incomplete(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.pin_intent("Palette #0077ff and #edeef0; footer must say: VSeti 2026.", priority=2.0)

            # Case 1: Clean first draft -> 0 repair rounds
            with patch.object(
                LocalLLMClient,
                "chat",
                return_value=LocalLLMReply(
                    "<!DOCTYPE html><html><body style='background:#edeef0;color:#0077ff'>VSeti 2026</body></html>",
                    20,
                    15,
                    1.0,
                ),
            ) as mock_chat:
                r1 = mem.ask_refined("Build page")
                self.assertEqual(r1["repair_rounds"], 0)
                self.assertEqual(r1["issues_remaining"], [])
                self.assertEqual(mock_chat.call_count, 1)

            # Case 2: Truncated draft missing footer & closing tag -> 1 micro-iteration repairs it
            drafts = [
                LocalLLMReply("<!DOCTYPE html><html><body style='color:#0077ff'>...", 20, 10, 1.0),
                LocalLLMReply(
                    "<!DOCTYPE html><html><body style='background:#edeef0;color:#0077ff'>VSeti 2026</body></html>",
                    25,
                    18,
                    1.5,
                ),
            ]
            with patch.object(LocalLLMClient, "chat", side_effect=drafts) as mock_chat:
                r2 = mem.ask_refined("Build page", max_repairs=1)
                self.assertEqual(r2["repair_rounds"], 1)
                self.assertGreaterEqual(len(r2["issues_initial"]), 2)
                self.assertEqual(r2["issues_remaining"], [])
                self.assertEqual(mock_chat.call_count, 2)
                self.assertEqual(r2["prompt_tokens"], 45)


if __name__ == "__main__":
    unittest.main()
