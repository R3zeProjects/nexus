"""Tests for persistent WorkingMemory, coreference expansion, bilingual bridging, and dialogue continuity."""
import tempfile
import unittest
from unittest.mock import patch

from nexus_simple import NexusMemory
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply


class WorkingMemoryTests(unittest.TestCase):
    def test_anaphoric_followup_resolves_active_entity_fact(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("The frequency of Sensor Zorb is 91 MHz.")
            # Pronominal follow-up without repeating "Sensor Zorb"
            ctx = mem.ask_context("What is its frequency?")
            self.assertEqual(ctx.mode, "exact_fact")
            self.assertEqual(ctx.retrieved_value, "91 MHz")

            mem.ingest("The port of Gateway-A is 8443.")
            mem.ingest("The protocol of Gateway-A is mTLS.")
            # Russian oblique pronoun "него" + pure Russian nouns ("порт и протокол")
            ctx2 = mem.ask_context("Какой у него порт и протокол?")
            self.assertIn("8443", ctx2.prompt_context)
            self.assertIn("mTLS", ctx2.prompt_context)

    def test_entity_filter_ignores_chrome_and_keeps_topic_across_noise(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("The primary frequency of Sensor Zorb is 91 MHz.")
            mem.working.record_turn("user", "Now switch focus to Sensor Zorb.")
            mem.working.record_turn("user", "Always keep it below 100 MHz.")
            mem.working.record_turn("user", "Okay, noted.")
            mem.working.record_turn("assistant", "Yes, it complies with the limit. It uses mTLS.")

            wc = mem.working_context()
            self.assertEqual(wc["active_topic"], "Sensor Zorb")
            for noisy in ("Now", "Always", "MHz", "Okay", "Yes", "It", "TLS"):
                self.assertNotIn(noisy, wc["active_entities"])

            # Query introducing a new explicit entity must NOT inherit stale Sensor Zorb
            search_q, is_canon = mem.pipeline.prepare_search_query(
                "Let us check Reactor Alpha. Какая у него температура охлаждения?"
            )
            self.assertFalse(is_canon)
            self.assertNotIn("Sensor Zorb", search_q)
            self.assertIn("temperature", search_q)

    def test_chat_persists_dialogue_context_across_reopen_and_forgets_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with NexusMemory(save_dir=tmpdir, namespace="dialog", embed_provider="hash_offline", use_bpcn=False) as mem:
                with patch.object(LocalLLMClient, "chat", return_value=LocalLLMReply("Using VSeti #0077ff.", 12, 5, 1.0)):
                    mem.chat("Let's build VSeti with blue #0077ff.")
                wc = mem.working_context()
                self.assertIn("VSeti", wc["active_entities"])
                self.assertEqual(len(wc["recent_turns"]), 2)

            # Reopen in a fresh NexusMemory instance
            with NexusMemory(save_dir=tmpdir, namespace="dialog", embed_provider="hash_offline", use_bpcn=False) as mem2:
                wc2 = mem2.working_context()
                self.assertIn("VSeti", wc2["active_entities"])
                self.assertEqual(len(wc2["recent_turns"]), 2)
                ctx = mem2.ask_context("Add a music page for it.")
                self.assertIn("[ACTIVE CONVERSATION CONTEXT]", ctx.prompt_context)
                self.assertIn("VSeti", ctx.prompt_context)

                # Forgetting entity also clears it from WorkingMemory
                mem2.forget_entity("VSeti")
                wc_after = mem2.working_context()
                self.assertNotIn("VSeti", wc_after["active_entities"])
                self.assertEqual(wc_after["recent_turns"], [])

    def test_cyrillic_entity_tracking_and_cold_pronoun_escalation(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("Проект Кристалл-774 работает на порту 9443 в кластере Байкал.")
            mem.pipeline.record_turn("user", "Разбираем проект Кристалл-774 и его порт 9443.", turn_id=1)
            mem.pipeline.record_turn("assistant", "Принял, Кристалл-774 использует порт 9443.", turn_id=1)

            # Add intervening turns so hot vector window gets crowded, while topic stays Кристалл-774
            for i in range(12):
                mem.ingest(f"Обычный системный лог номер {i}: проверка датчика влажности {40 + i}%.")

            wc = mem.working_context()
            self.assertIn("Кристалл-774", wc["active_entities"])
            for chrome in ("Разбираем", "Принял", "Обычный"):
                self.assertNotIn(chrome, wc["active_entities"])

            # Pure Russian pronoun follow-up without naming Кристалл-774 must expand AND escalate from Cold Archive!
            ctx = mem.ask_context("Какой у него порт и продолжай настройку?", top_k=2)
            self.assertIn("9443", ctx.prompt_context)
            self.assertIn("Кристалл-774", ctx.prompt_context)

    def test_cold_search_cache_invalidation_and_url_scheme_guard(self):
        from nexus_simple.retrieval.embeddings import EmbedderConfig, OpenAIHTTPEmbedder
        from nexus_simple.runtimes.local_llm import LocalLLMClient, LocalLLMConfig

        # Non-http(s) schemes must be rejected before urllib.request.urlopen (SSRF/local file read guard)
        with self.assertRaises(ValueError):
            OpenAIHTTPEmbedder(EmbedderConfig(endpoint_url="file:///etc/passwd")).embed(["hello"])
        with self.assertRaises(ValueError):
            LocalLLMClient(LocalLLMConfig(endpoint_url="file:///C:/Windows/win.ini"))._open_with_retry({}, stream=False)

        # Cold search LRU cache returns identical results and invalidates on new writes / clear
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("Сектор Альфа-1 использует частоту 1420 МГц.")
            h1 = mem.search_cold("Альфа-1 частота", top_k=2)
            h2 = mem.search_cold("Альфа-1 частота", top_k=2)
            self.assertEqual(len(h1), 1)
            self.assertEqual(h1, h2)
            mem.ingest("Сектор Альфа-1 обновлён: новая частота 1665 МГц.")
            h3 = mem.search_cold("Альфа-1 1665", top_k=2)
            self.assertTrue(any("1665" in x["excerpt"] for x in h3))


if __name__ == "__main__":
    unittest.main()
