"""45 extra unit tests for IntentBuffer, WorkingMemory, HotColdContextManager, SVYAZContextController, and NexusMemory."""
from __future__ import annotations

import json
import tempfile
import unittest

from nexus_simple import (
    ComponentFactories,
    EmbedderConfig,
    HotColdContextManager,
    IntentBuffer,
    NexusConfig,
    NexusMemory,
    SVYAZContextController,
    SVYAZControllerConfig,
    ToolSpec,
    WorkingMemory,
)
from nexus_simple.context.intent_buffer import looks_like_user_intent


class _DummyExtension:
    name = "dummy_ext"
    version = "1.2.3"

    def __init__(self) -> None:
        self.attached = False
        self.detached = False

    def attach(self, memory) -> None:
        self.attached = True

    def detach(self) -> None:
        self.detached = True

    def tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="dummy_ping", description="Ping", fn=lambda: "pong")]


class TestIntentBufferExtra(unittest.TestCase):
    def test_01_pin_list_and_dedup_update_same_text(self) -> None:
        ib = IntentBuffer(":memory:")
        try:
            id1 = ib.pin("Always answer in Russian", priority=2.0, turn_id=1)
            id2 = ib.pin("Always answer in Russian", priority=4.0, turn_id=3)
            self.assertEqual(id1, id2)
            items = ib.list()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].priority, 4.0)
        finally:
            ib.close()

    def test_02_pin_empty_raises_value_error(self) -> None:
        ib = IntentBuffer(":memory:")
        try:
            with self.assertRaises(ValueError):
                ib.pin("   ")
        finally:
            ib.close()

    def test_03_remove_and_clear(self) -> None:
        ib = IntentBuffer(":memory:")
        try:
            i1 = ib.pin("Rule one")
            i2 = ib.pin("Rule two")
            self.assertTrue(ib.remove(i1))
            self.assertFalse(ib.remove(i1))
            self.assertEqual([e.intent_id for e in ib.list()], [i2])
            self.assertEqual(ib.clear(), 1)
            self.assertEqual(ib.list(), [])
        finally:
            ib.close()

    def test_04_select_for_query_with_overflow_respects_budget(self) -> None:
        ib = IntentBuffer(":memory:")
        try:
            for k in range(10):
                ib.pin(f"Constraint item {k} with enough padding length", priority=2.0)
            chosen, overflow = ib.select_for_query_with_overflow("padding", max_chars=95)
            self.assertGreaterEqual(len(chosen), 1)
            self.assertGreater(overflow, 0)
        finally:
            ib.close()

    def test_05_format_block_empty_returns_empty_string(self) -> None:
        ib = IntentBuffer(":memory:")
        try:
            self.assertEqual(ib.format_block("anything"), "")
            ib.pin("Use dark theme #112233")
            blk = ib.format_block("theme")
            self.assertIn("USER INTENT BUFFER", blk)
            self.assertIn("#112233", blk)
        finally:
            ib.close()

    def test_06_looks_like_user_intent_bilingual(self) -> None:
        self.assertTrue(looks_like_user_intent("Always respond in JSON format"))
        self.assertTrue(looks_like_user_intent("Запомни это правило навсегда"))
        self.assertFalse(looks_like_user_intent("x" * 700))

    def test_07_namespace_isolation_in_intent_buffer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = f"{td}/int.db"
            a = IntentBuffer(db, namespace="alpha")
            b = IntentBuffer(db, namespace="beta")
            try:
                a.pin("Alpha rule")
                b.pin("Beta rule")
                self.assertEqual([x.text for x in a.list()], ["Alpha rule"])
                self.assertEqual([x.text for x in b.list()], ["Beta rule"])
            finally:
                a.close()
                b.close()


class TestWorkingMemoryExtra(unittest.TestCase):
    def test_08_record_turn_trims_to_max_turns(self) -> None:
        wm = WorkingMemory(":memory:", max_turns=2)
        try:
            for i in range(6):
                wm.record_turn("user", f"Turn {i} about Apollo_{i}")
            turns = wm.recent_turns()
            self.assertLessEqual(len(turns), 4)  # max_turns * 2 stored window
        finally:
            wm.close()

    def test_09_touch_entities_sets_active_topic(self) -> None:
        wm = WorkingMemory(":memory:")
        try:
            wm.touch_entities("Project Falcon uses Titan Engine.")
            self.assertTrue(wm.active_topic())
            self.assertGreaterEqual(len(wm.active_entities()), 1)
        finally:
            wm.close()

    def test_10_expand_query_appends_active_topic_for_short_followup(self) -> None:
        wm = WorkingMemory(":memory:")
        try:
            wm.record_turn("user", "We inspected Project Falcon telemetry.")
            expanded = wm.expand_query("How fast is it?")
            self.assertIn("Project Falcon", expanded)
        finally:
            wm.close()

    def test_11_expand_query_leaves_self_contained_entity_query_alone(self) -> None:
        wm = WorkingMemory(":memory:")
        try:
            wm.record_turn("user", "ApolloRocket overview")
            q = "Compare SaturnV against AresX rockets today"
            self.assertEqual(wm.expand_query(q), q)
        finally:
            wm.close()

    def test_12_remove_entity_clears_entity_and_turns(self) -> None:
        wm = WorkingMemory(":memory:")
        try:
            wm.record_turn("user", "SecretBot configuration details")
            wm.record_turn("user", "PublicService endpoint config")
            wm.remove_entity("SecretBot")
            ents = [e.casefold() for e in wm.active_entities()]
            self.assertFalse(any("secretbot" in e for e in ents))
        finally:
            wm.close()

    def test_13_invalid_max_turns_raises(self) -> None:
        with self.assertRaises(ValueError):
            WorkingMemory(":memory:", max_turns=0)

    def test_14_working_memory_clear_empties_state(self) -> None:
        wm = WorkingMemory(":memory:")
        try:
            wm.record_turn("user", "Project Orion")
            wm.clear()
            self.assertEqual(wm.active_topic(), "")
            self.assertEqual(wm.active_entities(), [])
            self.assertEqual(wm.recent_turns(), [])
        finally:
            wm.close()


class TestHotColdTieredStoreExtra(unittest.TestCase):
    def test_15_record_cold_dedups_and_updates_rev(self) -> None:
        hc = HotColdContextManager(":memory:", hot_limit=4)
        try:
            r1 = hc.record_cold("Long archival fact alpha.", source="s", rev=1)
            r2 = hc.record_cold("Long archival fact alpha.", source="s", rev=5)
            self.assertEqual(r1, r2)
            self.assertEqual(hc.stats()["cold_records"], 1)
        finally:
            hc.close()

    def test_16_record_cold_many_batch_inserts(self) -> None:
        hc = HotColdContextManager(":memory:")
        try:
            n = hc.record_cold_many([("Alpha record one.", "s1", "d1"), ("Beta record two.", "s2", "d2")], rev=2)
            self.assertEqual(n, 2)
            self.assertEqual(hc.stats()["cold_records"], 2)
        finally:
            hc.close()

    def test_17_promote_to_hot_evicts_excess_beyond_limit(self) -> None:
        hc = HotColdContextManager(":memory:", hot_limit=2)
        try:
            hc.promote_to_hot("Item A", priority=1.0, rev=1)
            hc.promote_to_hot("Item B", priority=2.0, rev=2)
            hc.promote_to_hot("Item C", priority=3.0, rev=3)
            st = hc.stats()
            self.assertEqual(st["hot_entries"], 2)
            self.assertGreaterEqual(st["hot_evictions"], 1)
        finally:
            hc.close()

    def test_18_search_cold_finds_matching_archive(self) -> None:
        hc = HotColdContextManager(":memory:")
        try:
            hc.record_cold("Superconductor YBCO cools below 92 Kelvin.", source="lab", doc_id="ybco")
            hc.record_cold("Sourdough bread needs overnight fermentation.", source="kitchen", doc_id="bread")
            hits = hc.search_cold("YBCO superconductor kelvin", top_k=2)
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0][1].doc_id, "ybco")
        finally:
            hc.close()

    def test_19_invalid_hot_limit_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            HotColdContextManager(":memory:", hot_limit=0)

    def test_20_clear_wipes_both_hot_and_cold(self) -> None:
        hc = HotColdContextManager(":memory:")
        try:
            hc.record_cold("Archival text")
            hc.promote_to_hot("Hot text")
            hc.clear()
            st = hc.stats()
            self.assertEqual(st["cold_records"], 0)
            self.assertEqual(st["hot_entries"], 0)
        finally:
            hc.close()


class TestSVYAZControllerExtra(unittest.TestCase):
    def _cfg(self) -> SVYAZControllerConfig:
        return SVYAZControllerConfig(
            fact_db_path=":memory:",
            use_vector_db=True,
            use_bpcn=False,
            embedder=EmbedderConfig(provider="hash_offline", dim=64),
        )

    def test_21_ingest_and_ask_exact_fact_mode(self) -> None:
        ctrl = SVYAZContextController(self._cfg())
        try:
            status = ctrl.ingest_turn("OrbitalStation | altitude = 420km", trusted=True)
            self.assertTrue(status)
            ctx = ctrl.build_context("lookup OrbitalStation | altitude")
            self.assertIn("420km", ctx.prompt_context)
        finally:
            ctrl.close()

    def test_22_controller_rejects_compact_bpcn_without_bpcn(self) -> None:
        with self.assertRaises(ValueError):
            SVYAZContextController(SVYAZControllerConfig(use_bpcn=False, bpcn_compact_recurrence=True))

    def test_23_controller_ingest_many_and_compact(self) -> None:
        ctrl = SVYAZContextController(self._cfg())
        try:
            res = ctrl.ingest_many(["ServerA | port = 8080", "ServerB | port = 9090"], trusted=True)
            self.assertEqual(len(res), 2)
            rep = ctrl.compact()
            self.assertIsInstance(rep, dict)
        finally:
            ctrl.close()

    def test_24_controller_forget_entity_cleans_facts(self) -> None:
        ctrl = SVYAZContextController(self._cfg())
        try:
            ctrl.ingest_turn("GhostHost | ip = 10.1.2.3", trusted=True)
            deleted, _ = ctrl.forget_entity("GhostHost")
            self.assertGreaterEqual(deleted, 1)
            self.assertIsNone(ctrl.svyaz.store.get("GhostHost", "ip"))
        finally:
            ctrl.close()

    def test_25_controller_reset_restores_clean_state(self) -> None:
        ctrl = SVYAZContextController(self._cfg())
        try:
            ctrl.ingest_turn("NodeX | region = eu-west", trusted=True)
            ctrl.reset()
            self.assertIsNone(ctrl.svyaz.store.get("NodeX", "region"))
        finally:
            ctrl.close()


class TestNexusMemoryAndConfigExtra(unittest.TestCase):
    def test_26_ingest_deduplicates_exact_repeat_and_increments_counter(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            s1 = mem.ingest("Unique observation alpha-99")
            s2 = mem.ingest("Unique observation alpha-99")
            self.assertNotEqual(s1, "dedup_skipped")
            self.assertEqual(s2, "dedup_skipped")
            self.assertEqual(mem.dedup_skipped, 1)

    def test_27_ingest_empty_string_returns_empty(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            self.assertEqual(mem.ingest("   "), "empty")

    def test_28_ingest_chunks_large_text_automatically(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline", chunk_chars=80, chunk_overlap=10) as mem:
            big = " ".join(f"Paragraph {i} contains telemetry value {i * 7}." for i in range(15))
            status = mem.ingest(big)
            self.assertTrue(status.startswith("chunked:"))

    def test_29_ingest_document_stores_chunks_and_cold_archive(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline", chunk_chars=80, chunk_overlap=10) as mem:
            res = mem.ingest_document("manual_v1", "First section here. " * 10)
            self.assertEqual(res["doc_id"], "manual_v1")
            self.assertGreaterEqual(res["chunks"], 2)
            hits = mem.search_cold("First section")
            self.assertGreaterEqual(len(hits), 1)

    def test_30_ingest_many_batches_and_dedups(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            st = mem.ingest_many(["Item one.", "Item two.", "Item one."])
            self.assertEqual(len(st), 3)
            self.assertIn("dedup_skipped", st)

    def test_31_pin_list_and_forget_intent_via_facade(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            iid = mem.pin_intent("Always show units in SI")
            self.assertEqual(len(mem.list_intents()), 1)
            self.assertTrue(mem.forget_intent(iid))
            self.assertEqual(mem.list_intents(), [])

    def test_32_promote_hot_and_clear_intents_via_facade(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            mem.pin_intent("Wish A")
            mem.pin_intent("Wish B")
            eid = mem.promote_hot("Core API limit = 500 req/s", priority=4.0)
            self.assertGreater(eid, 0)
            self.assertEqual(mem.clear_intents(), 2)

    def test_33_extension_register_unregister_and_tools_collection(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            ext = _DummyExtension()
            mem.register_extension(ext)
            self.assertTrue(ext.attached)
            self.assertEqual(len(mem.list_extensions()), 1)
            self.assertIs(mem.get_extension("dummy_ext"), ext)
            tools = mem.extension_tools()
            self.assertEqual([t.name for t in tools], ["dummy_ping"])
            self.assertTrue(mem.unregister_extension("dummy_ext"))
            self.assertTrue(ext.detached)
            self.assertFalse(mem.unregister_extension("dummy_ext"))

    def test_34_extension_re_register_same_instance_idempotent(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            ext = _DummyExtension()
            mem.register_extension(ext)
            mem.register_extension(ext)
            self.assertFalse(ext.detached)

    def test_35_extension_replace_detaches_old_extension(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            e1 = _DummyExtension()
            e2 = _DummyExtension()
            mem.register_extension(e1)
            mem.register_extension(e2)
            self.assertTrue(e1.detached)
            self.assertTrue(e2.attached)

    def test_36_forget_entity_via_facade(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            mem.ingest("TempHost | owner = QA")
            mem.forget_entity("TempHost")
            self.assertIsNone(mem.ctrl.svyaz.store.get("TempHost", "owner"))

    def test_37_inspect_query_returns_expected_keys(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            mem.ingest("Reactor | coolant = Helium")
            info = mem.inspect_query("What coolant does Reactor use?")
            self.assertIn("mode", info)
            self.assertIn("context_chars", info)
            self.assertIn("vector_top", info)

    def test_38_stats_reports_all_subsystems(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            st = mem.stats()
            for key in ("namespace", "turns_indexed", "dedup_skipped", "fact_store", "tiered_context", "extensions", "bpcn"):
                self.assertIn(key, st)

    def test_39_reset_wipes_all_tiers_and_counters(self) -> None:
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline") as mem:
            mem.ingest("Fact | k = v")
            mem.pin_intent("Remember k")
            mem.reset()
            st = mem.stats()
            self.assertEqual(st["fact_store"]["count"], 0)
            self.assertEqual(st["user_intents"], 0)

    def test_40_nexus_config_from_mapping_and_from_config(self) -> None:
        cfg = NexusConfig.from_mapping({
            "storage": {"namespace": "unit_ns"},
            "retrieval": {"embed_provider": "hash_offline"},
            "context": {"chunk_chars": 250, "chunk_overlap": 25},
            "bpcn": {"use_bpcn": False},
        })
        with NexusMemory.from_config(cfg) as mem:
            self.assertEqual(mem.ctrl.config.namespace, "unit_ns")
            self.assertEqual(mem.chunk_chars, 250)

    def test_41_nexus_config_from_json_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = f"{td}/cfg.json"
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"storage": {"namespace": "json_ns"}, "bpcn": {"use_bpcn": False}}, f)
            cfg = NexusConfig.from_json(p)
            self.assertEqual(cfg.storage.namespace, "json_ns")

    def test_42_nexus_config_rejects_unknown_section(self) -> None:
        with self.assertRaises(ValueError):
            NexusConfig.from_mapping({"evil_plugin": {"cmd": "rm"}})

    def test_43_nexus_config_validates_chunk_and_llm_limits(self) -> None:
        with self.assertRaises(ValueError):
            NexusConfig.from_mapping({"context": {"chunk_chars": 50, "chunk_overlap": 60}})
        with self.assertRaises(ValueError):
            NexusConfig.from_mapping({"llm": {"reasoning_mode": "invalid_mode"}})

    def test_44_component_factories_custom_chunker_injection(self) -> None:
        called: list[str] = []

        def custom_chunker(text: str, max_chars: int = 600, overlap: int = 100) -> list[str]:
            called.append(text)
            return [text.strip()] if text.strip() else []

        comp = ComponentFactories(chunker=custom_chunker)
        with NexusMemory(use_bpcn=False, embed_provider="hash_offline", components=comp) as mem:
            mem.ingest("Custom chunker check")
            self.assertEqual(called, ["Custom chunker check"])

    def test_45_persistent_save_dir_survives_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with NexusMemory(save_dir=td, use_bpcn=False, embed_provider="hash_offline") as mem1:
                mem1.ingest("Satellite | status = Nominal")
                mem1.pin_intent("Keep telemetry exact")
            with NexusMemory(save_dir=td, use_bpcn=False, embed_provider="hash_offline") as mem2:
                fact = mem2.ctrl.svyaz.store.get("Satellite", "status")
                self.assertIsNotNone(fact)
                self.assertEqual(fact.value, "Nominal")
                self.assertEqual(len(mem2.list_intents()), 1)


if __name__ == "__main__":
    unittest.main()
