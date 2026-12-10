"""Tests for Hot/Cold tiered context placement, cold escalation, hot memorization, and fixed Goal/Deploy modes."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from nexus_simple import NexusMemory
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply


class TieredHotColdAndModesTests(unittest.TestCase):
    def test_cold_archive_preflight_escalation_and_hot_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            with NexusMemory(
                save_dir=tmp,
                embed_provider="hash_offline",
                use_bpcn=False,
                max_context_chars=700,
                hot_memory_limit=8,
            ) as mem:
                # Overflow WorkingMemory past 16 turns so an early dialogue detail is evicted from rolling turns
                # AND absent from SVYAZ/Vector hot retrieval.
                mem.pipeline.record_turn("user", "Early rule: emergency_beacon_port is 9443 and purge_code is KRONOS-9.")
                for i in range(18):
                    mem.pipeline.record_turn("user", f"Chatter turn {i}: discussing coffee and weather.")

                self.assertFalse(any("9443" in t["text"] for t in mem.working_context()["recent_turns"]))

                # Also store a large un-chunked cold specification in Cold Archive simulating overflowed context.
                long_spec = (
                    "System Overview: Reactor Core telemetry pipeline.\n"
                    + ("Routine heartbeat log line without key metrics.\n" * 40)
                    + "CRITICAL_SPEC: Valve_Theta_Limit = 42.5 bar; emergency_purge_code = KRONOS-9.\n"
                    + ("Trailing appendix note for completeness.\n" * 10)
                )
                mem.tiered.record_cold(long_spec, source="doc:ops_manual", doc_id="ops_manual", rev=1)

                # Query missing detail -> pre-flight detects low coverage in Hot and escalates to Cold + promotes!
                ctx = mem.ask_context("What are Valve_Theta_Limit and emergency_purge_code?")
                self.assertIn("42.5 bar", ctx.prompt_context)
                self.assertIn("KRONOS-9", ctx.prompt_context)
                self.assertEqual(mem.pipeline.last_context_meta["tier"], "hot+cold_preflight")
                self.assertGreaterEqual(mem.pipeline.last_context_meta["cold_promoted"], 1)

                # Rolled-out dialogue rule is also recovered from Cold Archive and promoted into Hot Memory!
                ctx_turn = mem.ask_context("What is emergency_beacon_port?", check_cold=True, promote_cold=True)
                self.assertIn("9443", ctx_turn.prompt_context)

                # Subsequent query hits promoted Hot Memory directly without needing another cold check!
                hot_only_ctx = mem.ask_context(
                    "Check emergency_purge_code and Valve_Theta_Limit",
                    check_cold=False,
                )
                self.assertIn("[HOT MEMORY", hot_only_ctx.prompt_context)
                self.assertIn("KRONOS-9", hot_only_ctx.prompt_context)
                st = mem.stats()["tiered_context"]
                self.assertGreaterEqual(st["promotions"], 2)
                self.assertGreaterEqual(st["hot_hits"], 1)

    def test_post_generation_cold_fallback_on_unknown_and_no_extra_call_when_absent(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False, max_context_chars=500) as mem:
            # Record in Cold Archive only (hot retrieval misses it on pass 1 with check_cold=False)
            mem.tiered.record_cold("Vault Alpha cipher key is ORION-774.", source="doc:vault", doc_id="vault", rev=1)

            calls: list[str] = []

            def fake_chat(sys_p, user_p, **kw):
                calls.append(user_p)
                if len(calls) == 1:
                    return LocalLLMReply("UNKNOWN", 15, 2, 1.0)
                return LocalLLMReply("ORION-774", 22, 4, 1.0)

            events = []
            orig_build = mem.pipeline.build_context
            with patch.object(LocalLLMClient, "chat", side_effect=fake_chat), patch.object(
                mem.pipeline,
                "build_context",
                side_effect=lambda q, **kw: orig_build(q, check_cold=False, **{k: v for k, v in kw.items() if k != "check_cold"}),
            ):
                res = mem.ask("What is Vault Alpha cipher key?", on_event=events.append)

            self.assertEqual(res["answer"], "ORION-774")
            self.assertEqual(res["context_tier"], "hot+cold_fallback")
            self.assertEqual(len(calls), 2)
            self.assertIn("ORION-774", calls[1])
            self.assertTrue(any(e.stage == "memory" and "cold_fallback" in e.text for e in events))

            # Query truly non-existent entity -> Cold Archive has no match -> NO extra LLM call
            with patch.object(LocalLLMClient, "chat", return_value=LocalLLMReply("UNKNOWN", 10, 2, 1.0)) as single_mock:
                miss_res = mem.ask("What is Satellite Kestrel weight?")
            self.assertEqual(miss_res["answer"], "UNKNOWN")
            self.assertEqual(single_mock.call_count, 1)

    def test_hot_tier_eviction_preserves_cold_archive(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False, hot_memory_limit=3) as mem:
            for i in range(6):
                mem.tiered.record_cold(f"Cold secret #{i}: code=X{i}00.", source=f"doc_{i}")
                mem.promote_hot(f"Hot snippet #{i}: code=X{i}00.", source=f"hot_{i}", priority=1.0 + 0.01 * i)
            st = mem.stats()["tiered_context"]
            self.assertEqual(st["hot_entries"], 3)
            self.assertEqual(st["cold_records"], 6)
            self.assertGreaterEqual(st["hot_evictions"], 3)
            # Evicted item #0 is still searchable in Cold Archive!
            found = mem.search_cold("X000")
            self.assertTrue(any("X000" in item["excerpt"] for item in found))

    def test_goal_mode_auto_direct_repair_and_deploy_single_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            # No pyproject.toml / requirements.txt — pure Python script + test file!
            (app_dir / "calc.py").write_text("def mul(a, b):\n    return a * b\n", encoding="utf-8")
            (app_dir / "test_calc.py").write_text(
                "import unittest\nfrom calc import mul\n"
                "class T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(mul(3, 4), 12)\n",
                encoding="utf-8",
            )
            with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
                dep = mem.deploy(app_dir, use_llm_diagnosis=False)
                self.assertEqual(dep["stack"], "python")
                self.assertEqual(dep["status"], "passed")

                # Test Goal Mode execution_mode='auto' (direct cohesive draft -> verifier fails -> cold repair fixes it)
                mem.pin_intent("Class TaskBoard must expose close() method cleanly.", priority=3.0)
                replies = [
                    LocalLLMReply("class TaskBoard:\n    def add_task(self, t): pass", 20, 12, 1.0),
                    LocalLLMReply("class TaskBoard:\n    def add_task(self, t): pass\n    def close(self): pass", 30, 16, 1.0),
                ]

                def verify(ans, _ctx):
                    return ("def close" in ans, "Missing close() method" if "def close" not in ans else "ok")

                with patch.object(LocalLLMClient, "chat", side_effect=lambda *a, **k: replies.pop(0)):
                    rep = mem.run_goal(
                        "Implement taskboard.py defining class TaskBoard",
                        execution_mode="auto",
                        max_iterations=2,
                        verifier_fn=verify,
                    )
                self.assertTrue(rep["achieved"])
                self.assertEqual(rep["execution_mode"], "direct")
                self.assertEqual(rep["iterations_used"], 2)
                self.assertIn("def close", rep["answer"])

    def test_forget_entity_and_reset_clear_tiered_store(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            mem.ingest("Sensor Zorb primary code is Z-91.")
            mem.promote_hot("Sensor Zorb uses Z-91.", source="test")
            self.assertGreaterEqual(mem.search_cold("Sensor Zorb")[0]["score"], 0.1)
            mem.forget_entity("Sensor Zorb")
            self.assertEqual(mem.search_cold("Sensor Zorb"), [])
            mem.ingest("Temp entry alpha.")
            mem.reset()
            self.assertEqual(mem.stats()["tiered_context"]["cold_records"], 0)
            self.assertEqual(mem.stats()["tiered_context"]["hot_entries"], 0)

    def test_single_pass_sufficiency_to_escalation_and_multiform_recall(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False, max_context_chars=1800) as mem:
            mem.tiered.record_cold("Журнал запуска: приключения исследовательского модуля в архипелаге.", source="ru_doc")
            mem.tiered.record_cold("Файл модуля расчёта находится в calc_engine.py рядом с ядром.", source="file_doc")
            mem.tiered.record_cold("Спецификация: Valve_Theta_Limit и код ReactorCore=77B.", source="id_doc")
            for i in range(120):
                mem.tiered.record_cold(f"Routine synthetic telemetry heartbeat packet #{i} ok.", source=f"noise_{i}")

            # 1. Russian wordforms, filenames, and identifiers all match cleanly reading only candidate texts:
            ru_hits = mem.search_cold("Где описаны приключении исследовательского модуля?")
            self.assertTrue(any(rec["source"] == "ru_doc" for rec in ru_hits))
            self.assertLessEqual(mem.stats()["tiered_context"]["last_search_texts_read"], 16)

            fn_hits = mem.search_cold("Открой файл calc_engine.py")
            self.assertTrue(any(rec["source"] == "file_doc" for rec in fn_hits))

            id_hits = mem.search_cold("Покажи параметр Core и Valve_Theta_Limit")
            self.assertTrue(any(rec["source"] == "id_doc" for rec in id_hits))

            # 2. assess_sufficiency -> escalate_and_memorize increments cold_searches only ONCE:
            before_searches = mem.stats()["tiered_context"]["cold_searches"]
            cov = mem.tiered.assess_sufficiency(
                "Что задано для Valve_Theta_Limit и ReactorCore?",
                "",
                retrieval_mode="miss",
            )
            self.assertFalse(cov.sufficient)
            self.assertEqual(mem.stats()["tiered_context"]["cold_searches"], before_searches + 1)
            self.assertTrue(cov.prefetched_ids)

            esc = mem.tiered.escalate_and_memorize(
                "Что задано для Valve_Theta_Limit и ReactorCore?",
                "",
                missing_terms=cov.missing_terms,
                top_k=3,
                max_chars=1400,
                promote=False,
                coverage=cov,
            )
            self.assertTrue(esc["used"])
            self.assertIn("Valve_Theta_Limit", esc["block"])
            # Still +1 total search across assess_sufficiency + escalate_and_memorize!
            self.assertEqual(mem.stats()["tiered_context"]["cold_searches"], before_searches + 1)


if __name__ == "__main__":
    unittest.main()
