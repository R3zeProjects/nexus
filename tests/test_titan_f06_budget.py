"""Public dynamic-context budget selection without a model or optional dependency."""

import os
import subprocess
import sys
import unittest

from nexus_simple import ComponentFactories, NexusMemory
from nexus_simple.context.bpcn_budget import BPCNBudgetProvider


class LegacyBackend:
    def step(self, text, *, write=False):
        return {}

    def recommend_budget(self, question):
        return dict(bpcn_gate="legacy", budget_scale=0.8, top_k_delta=-1, min_score_delta=0.02)

    def telemetry(self):
        return {"enabled": True}


class BudgetProviderTests(unittest.TestCase):
    def test_select_provider_and_return_to_legacy(self):
        legacy = LegacyBackend()
        provider = BPCNBudgetProvider(lambda _: 1.0)
        for override, gate, tokens in [(provider, "tight", 780), (None, "legacy", 960)]:
            factories = ComponentFactories(budget=lambda _: legacy, retrieval_budget_provider=override)
            with NexusMemory(components=factories, use_vector_db=False) as mem:
                result = mem.ask_context_dynamic("sensor")
                self.assertEqual(result["bpcn_gate"]["bpcn_gate"], gate)
                self.assertEqual(result["mem_token_budget"], tokens)
                self.assertIs(mem.ctrl.bpcn, legacy)

    def test_tiers_and_invalid_signals(self):
        for ratio, mode in [(0, "tight"), (1.04999, "tight"), (1.05, "balanced"), (1.35, "expand")]:
            with self.subTest(ratio=ratio):
                self.assertEqual(BPCNBudgetProvider(lambda _: ratio).recommend_budget("status")["bpcn_gate"], mode)
        for ratio in [float("nan"), float("inf"), -0.5, 10**400]:
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                BPCNBudgetProvider(lambda _: ratio).recommend_budget("status")
        for ratio in [True, "1.0", None]:
            with self.subTest(ratio=ratio), self.assertRaises(TypeError):
                BPCNBudgetProvider(lambda _: ratio).recommend_budget("status")

    def test_python_without_site_packages_uses_only_budget_probe(self):
        cmd = """
import sys
from nexus_simple import ComponentFactories, NexusMemory
from nexus_simple.context.bpcn_budget import BPCNBudgetProvider
with NexusMemory(use_bpcn=False, use_vector_db=False, components=ComponentFactories(
        retrieval_budget_provider=BPCNBudgetProvider(lambda _: 1.2))) as mem:
    assert mem.ask_context_dynamic('sensor')['mem_token_budget'] == 960
    assert mem.bpcn_status() == {'enabled': False}
assert not any(x == 'torch' or x.startswith(('torch.', 'nexus_simple.bpcn')) for x in sys.modules)
"""
        result = subprocess.run([sys.executable, "-S", "-c", cmd], env=os.environ.copy(),
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
