"""Tests for real runtime speedups (batched BPCN, AnswerCache, fast_exact_reply) and Plan/Goal/Tool modes."""
from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

from nexus_simple import (
    ConsoleThinkingObserver,
    NexusMemory,
)
from nexus_simple.bpcn.bridge import BPCNEngine
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply
from nexus_simple.runtimes.agent_modes import safe_math_eval


class PerformanceAndAgentModeTests(unittest.TestCase):
    def test_bpcn_step_many_matches_single_step_state(self):
        items = [
            ("The primary frequency of Sensor Zorb is 91 MHz.", True),
            ("What is its primary frequency?", False),
            ("The port of Gateway-A is 8443.", True),
            ("Ambient log entry without structured fact.", False),
        ]
        seq = BPCNEngine(seed=11, compact_recurrence=True, packed_bits=4)
        for text, wr in items:
            t_seq = seq.step(text, write=wr)

        batched = BPCNEngine(seed=11, compact_recurrence=True, packed_bits=4)
        t_bat = batched.step_many(items)

        self.assertEqual(t_bat["steps"], t_seq["steps"])
        self.assertEqual(t_bat["writes"], t_seq["writes"])
        self.assertEqual(t_bat["reads"], t_seq["reads"])
        self.assertAlmostEqual(t_bat["fast_norm"], t_seq["fast_norm"], places=5)
        self.assertAlmostEqual(t_bat["long_norm"], t_seq["long_norm"], places=5)

    def test_answer_cache_and_fast_exact_reply(self):
        with NexusMemory(
            embed_provider="hash_offline",
            use_bpcn=False,
            enable_answer_cache=True,
        ) as mem:
            mem.ingest("The frequency of Sensor Zorb is 91 MHz.")
            calls = []

            def fake_chat(*args, **kwargs):
                calls.append(args)
                return LocalLLMReply("91 MHz", 15, 3, 5.0)

            with patch.object(LocalLLMClient, "chat", side_effect=fake_chat):
                r1 = mem.ask("What is the frequency of Sensor Zorb?")
                r2 = mem.ask("What is the frequency of Sensor Zorb?")
                self.assertFalse(r1["cache_hit"])
                self.assertTrue(r2["cache_hit"])
                self.assertEqual(len(calls), 1)
                self.assertEqual(mem.stats()["answer_cache"]["hits"], 1)

                # Mutating memory invalidates cached answer automatically
                mem.ingest("The frequency of Sensor Zorb is 95 MHz.")
                r3 = mem.ask("What is the frequency of Sensor Zorb?")
                self.assertFalse(r3["cache_hit"])
                self.assertEqual(len(calls), 2)

                # Opt-in NL exact_fact fast path avoids LLM call completely
                r_fast = mem.ask("What is its frequency?", fast_exact_reply=True)
                self.assertEqual(r_fast["answer"], "95 MHz")
                self.assertEqual(r_fast["prompt_tokens"], 0)
                self.assertEqual(len(calls), 2)

    def test_safe_math_eval_and_tool_calling(self):
        self.assertTrue(safe_math_eval("91 < 100"))
        self.assertEqual(safe_math_eval("(12 + 8) * 3"), 60)
        with self.assertRaises(ValueError):
            safe_math_eval("__import__('os').system('echo x')")

        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("The primary frequency of Sensor Zorb is 91 MHz.")
            replies = [
                LocalLLMReply('{"tool": "calculator", "arguments": {"expression": "91 < 100"}}', 20, 12, 2.0),
                LocalLLMReply("Verified: 91 < 100 is True.", 25, 8, 2.0),
            ]
            events = []
            with patch.object(LocalLLMClient, "chat", side_effect=lambda *a, **k: replies.pop(0)):
                res = mem.ask_with_tools("Is 91 MHz under 100 MHz?", tools=True, on_event=events.append)
            self.assertIn("True", res["answer"])
            self.assertEqual(len(res["tool_calls"]), 1)
            self.assertEqual(res["tool_calls"][0]["output"], "True")
            self.assertTrue(any(e.stage == "tool" for e in events))

    def test_plan_mode_and_stream_plan(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("The port of Gateway-A is 8443.")
            plan_json = json.dumps({
                "steps": [
                    {"title": "Fetch port", "action": "Read port of Gateway-A", "verify": "8443"},
                    {"title": "Summarize", "action": "Format final summary", "verify": "contains 8443"},
                ]
            })
            with patch.object(
                LocalLLMClient,
                "chat",
                return_value=LocalLLMReply(plan_json, 20, 15, 2.0, thinking="Plan reasoning."),
            ):
                planned = mem.plan("Inspect Gateway-A", execute=False, reasoning_mode="thinking")
            self.assertEqual(planned["status"], "planned")
            self.assertEqual(len(planned["plan"]["steps"]), 2)

            exec_replies = [
                LocalLLMReply(plan_json, 20, 15, 2.0, thinking="Plan thoughts"),
                LocalLLMReply("Gateway-A port is 8443.", 18, 8, 1.5, thinking="Step 1 thoughts"),
                LocalLLMReply("Ready summary for 8443.", 19, 8, 1.5, thinking="Step 2 thoughts"),
                LocalLLMReply("Final: Gateway-A uses port 8443.", 22, 9, 1.5, thinking="Merge thoughts"),
            ]
            buf = io.StringIO()
            obs = ConsoleThinkingObserver(buf)
            streamed = []
            with patch.object(LocalLLMClient, "chat", side_effect=lambda *a, **k: exec_replies.pop(0)):
                for ev in mem.stream_plan("Inspect Gateway-A", execute=True, reasoning_mode="thinking"):
                    streamed.append(ev)
                    obs(ev)
            final_res = streamed[-1].meta["result"]
            self.assertEqual(final_res["status"], "completed")
            self.assertIn("8443", final_res["answer"])
            self.assertTrue(all(s["status"] == "done" for s in final_res["plan"]["steps"]))
            self.assertIn("[PLAN", buf.getvalue())
            self.assertIn("[STEP", buf.getvalue())

    def test_goal_mode_iterates_until_verifier_passes(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("The frequency of Sensor Zorb is 91 MHz.")
            # Iteration 1 misses "91 MHz", triggers verifier failure; iteration 2 fixes it.
            model_replies = [
                LocalLLMReply('{"steps": [{"title": "Draft", "action": "Draft status"}]}', 10, 8, 1.0),
                LocalLLMReply("Sensor status ok.", 12, 5, 1.0, thinking="Draft without value"),
                LocalLLMReply('{"steps": [{"title": "Fix", "action": "Include exact MHz"}]}', 14, 8, 1.0),
                LocalLLMReply("Sensor Zorb is at 91 MHz (< 100 MHz).", 16, 10, 1.0, thinking="Fixed draft"),
            ]

            def custom_verifier(ans, _ctx):
                return ("91 MHz" in ans, "Must include exact '91 MHz' reading." if "91 MHz" not in ans else "ok")

            events = []
            with patch.object(LocalLLMClient, "chat", side_effect=lambda *a, **k: model_replies.pop(0)):
                for ev in mem.stream_goal(
                    "Report Sensor Zorb status with exact frequency",
                    max_iterations=3,
                    verifier_fn=custom_verifier,
                    reasoning_mode="thinking",
                ):
                    events.append(ev)

            report = events[-1].meta["result"]
            self.assertTrue(report["achieved"])
            self.assertEqual(report["status"], "achieved")
            self.assertEqual(report["iterations_used"], 2)
            self.assertIn("91 MHz", report["answer"])
            self.assertTrue(any(e.stage == "goal" for e in events))
            self.assertTrue(any(e.stage == "verify" for e in events))


if __name__ == "__main__":
    unittest.main()
