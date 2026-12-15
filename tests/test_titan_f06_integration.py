"""Public host integration of the opt-in budget gate on local synthetic data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nexus_simple import ComponentFactories, NexusEngine, NexusMemory
from nexus_simple.context.bpcn_budget import BPCNBudgetProvider
from nexus_simple.local_llm import LocalLLMReply


class PromptClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self.prompts = []

    def chat(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        return LocalLLMReply("Q7-verified" if "Q7-verified" in prompt else "UNKNOWN", 20, 2, 1.0)


class PublicBudgetIntegration(unittest.TestCase):
    def test_public_context_generation_revocation_and_reopen(self):
        for host in (NexusMemory, NexusEngine):
            with self.subTest(host=host), TemporaryDirectory() as tmp:
                drive = [1.0]
                queries = []
                def probe(question):
                    queries.append(question)
                    return drive[0]
                components = ComponentFactories(text_client=PromptClient, retrieval_budget_provider=BPCNBudgetProvider(probe))
                opts = dict(components=components, use_bpcn=False, embed_provider="hash_offline", save_dir=Path(tmp))
                question = "What is Sensor Zorb primary code?"
                with host(**opts) as engine:
                    mem = engine if host is NexusMemory else engine.memory
                    mem.ingest("Sensor Zorb | primary code = Q7-verified")
                    mem.ingest("Sensor Zorb primary code is Q7-verified.")
                    ctx = mem.ask_context_dynamic(question)
                    self.assertIn("Q7-verified", ctx["context"].prompt_context)
                    first = mem.ask(question)
                    self.assertEqual(first["answer"], "Q7-verified")
                    self.assertEqual(first["retrieval_budget"]["gate"]["bpcn_gate"], "tight")
                    drive[0] = 1.4
                    again = mem.ask(question, use_cache=True)
                    self.assertFalse(again["cache_hit"])
                    self.assertEqual(again["answer"], "Q7-verified")
                    self.assertGreater(again["retrieval_budget"]["mem_token_budget"],
                                       first["retrieval_budget"]["mem_token_budget"])
                    self.assertEqual(queries, [question] * 3)
                with host(**opts) as engine:
                    mem = engine if host is NexusMemory else engine.memory
                    self.assertEqual(mem.ask(question)["answer"], "Q7-verified")
                    mem.forget_entity("Sensor Zorb")
                    self.assertNotIn("Q7-verified", mem.ask_context_dynamic(question)["context"].prompt_context)
                    self.assertEqual(mem.ask(question, use_cache=True)["answer"], "UNKNOWN")
                    self.assertTrue(all("Q7-verified" not in p for p in mem.llm.prompts[1:]))
                with host(**opts) as engine:
                    mem = engine if host is NexusMemory else engine.memory
                    self.assertEqual(mem.ask(question)["answer"], "UNKNOWN")
                    self.assertNotIn("Q7-verified", mem.llm.prompts[-1])

    def test_default_answer_cache_and_result_shape_unchanged(self):
        factories = ComponentFactories(text_client=PromptClient)
        with NexusMemory(components=factories, use_bpcn=False, use_vector_db=False) as mem:
            first = mem.ask("sensor", enable_cold_fallback=False)
            again = mem.ask("sensor", enable_cold_fallback=False)
            self.assertNotIn("retrieval_budget", first)
            self.assertTrue(again["cache_hit"])
            self.assertEqual(len(mem.llm.prompts), 1)

    def test_tight_budget_changes_context_and_retrieval_depth(self):
        question = "Atlas sensor calibration"
        texts = [
            "Atlas sensor calibration " + "readings specification " * 22 + f" item-{i}"
            for i in range(40)
        ]
        snapshots = []
        for ratio in (1.0, 1.4):
            provider = BPCNBudgetProvider(lambda _: ratio)
            factories = ComponentFactories(retrieval_budget_provider=provider)
            with NexusMemory(components=factories, use_bpcn=False, embed_provider="hash_offline") as mem:
                mem.ingest_many(texts)
                result = mem.ask_context_dynamic(question, min_mem_tokens=64, max_mem_tokens=200)
                snapshots.append(result)
        tight, expanded = snapshots
        self.assertEqual((tight["dynamic_top_k"], expanded["dynamic_top_k"]), (2, 4))
        self.assertLess(len(tight["context"].prompt_context), len(expanded["context"].prompt_context))
        self.assertIn(question, tight["context"].prompt_context)

    def test_probe_failure_does_not_send_prompt_and_next_request_recovers(self):
        drive = [float("nan")]
        factories = ComponentFactories(text_client=PromptClient, retrieval_budget_provider=BPCNBudgetProvider(
            lambda _: drive[0]
        ))
        with NexusMemory(components=factories, use_bpcn=False, use_vector_db=False) as mem:
            with self.assertRaises(ValueError):
                mem.ask("sensor")
            self.assertEqual(mem.llm.prompts, [])
            drive[0] = 1.0
            self.assertEqual(mem.ask("sensor")["retrieval_budget"]["gate"]["bpcn_gate"], "tight")
            self.assertEqual(len(mem.llm.prompts), 1)
