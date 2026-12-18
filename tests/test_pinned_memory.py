"""Tests for dedicated PinnedVectorMemory ('Important' permanent context Vector DB)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nexus_simple import NexusMemory, PinnedVectorMemory, classify_importance


class PinnedVectorMemoryTests(unittest.TestCase):
    def test_classify_importance_bilingual(self) -> None:
        imp1, prio1, cat1 = classify_importance("Запомни: никогда не пушить папку nexus_hermes в Git!")
        self.assertTrue(imp1)
        self.assertGreaterEqual(prio1, 2.4)
        self.assertIn(cat1, ("rule", "constraint"))

        imp2, prio2, cat2 = classify_importance("Always keep at least 2 GiB RAM and 1 GiB VRAM free as safety reserve.")
        self.assertTrue(imp2)
        self.assertGreaterEqual(prio2, 2.0)

        imp3, _, cat3 = classify_importance("Наш проект называется Nexus Titan, основная модель Qwen4-35B-A3B.")
        self.assertTrue(imp3)
        self.assertEqual(cat3, "architecture")

        # Pure questions & casual chatter must not pollute pinned DB
        self.assertFalse(classify_importance("Какая сегодня погода?")[0])
        self.assertFalse(classify_importance("Ок, спасибо")[0])
        self.assertFalse(classify_importance("Привет")[0])

    def test_dedicated_vector_db_persists_and_always_injects_into_context(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with NexusMemory(save_dir=td, namespace="pin_ns", embed_provider="hash_offline", use_bpcn=False) as mem:
                # Verify dedicated separate SQLite vector DB file exists!
                pinned_file = Path(td) / "pinned_important_pin_ns.sqlite"
                self.assertTrue(pinned_file.is_file())

                # 1) Auto-capture important rule from user turn & ingest
                mem.pipeline.record_turn(
                    "user",
                    "Запомни важное правило: всегда оставлять минимум 2 GiB RAM и 1 GiB VRAM свободными.",
                    auto_pin_intent=True,
                    turn_id=1,
                )
                mem.pin_important("Основной стек: Python 3.12 + Vulkan0 C++ движок Titan.", category="architecture", priority=3.5)

                # 2) Flood 30 unrelated turns so ordinary sliding window rolls completely past turn 1
                for i in range(30):
                    mem.ingest(f"Промежуточный лог #{i}: тест датчика давления {100 + i} кПа.")

                # 3) Unrelated question MUST STILL ALWAYS receive [PINNED IMPORTANT CONTEXT]!
                ctx = mem.ask_context("Расскажи про сортировку пузырьком", top_k=3)
                self.assertIn("[PINNED IMPORTANT CONTEXT]", ctx.prompt_context)
                self.assertIn("2 GiB RAM", ctx.prompt_context)
                self.assertIn("Vulkan0 C++", ctx.prompt_context)
                self.assertTrue(mem.pipeline.last_context_meta.get("pinned_used"))

                # 4) Semantic vector search inside the dedicated pinned DB works
                hits = mem.search_important("какой стек vulkan python", top_k=2)
                self.assertGreaterEqual(len(hits), 1)
                self.assertIn("Vulkan0", hits[0]["text"])

                # 5) Stats include pinned_important
                st = mem.stats()
                self.assertGreaterEqual(st["pinned_important"]["pinned_count"], 2)

            # 6) Re-open from disk: dedicated pinned vector DB persists across restarts!
            with NexusMemory(save_dir=td, namespace="pin_ns", embed_provider="hash_offline", use_bpcn=False) as mem2:
                listed = mem2.list_important()
                self.assertGreaterEqual(len(listed), 2)
                removed = mem2.unpin_important(query="Vulkan0")
                self.assertEqual(removed, 1)
                self.assertFalse(any("Vulkan0" in r["text"] for r in mem2.list_important()))

    def test_deduplication_and_capacity_bound(self) -> None:
        pm = PinnedVectorMemory(":memory:", namespace="dedup", max_records=8)
        try:
            r1 = pm.pin("Важно: порт сервера 8787.", priority=2.0)
            r2 = pm.pin("Важно: порт сервера 8787.", priority=3.5)
            self.assertIsNotNone(r1)
            self.assertIsNotNone(r2)
            self.assertEqual(r1.record_id, r2.record_id)
            self.assertEqual(pm.count(), 1)
            self.assertEqual(pm.list_records()[0].priority, 3.5)
        finally:
            pm.close()

    def test_high_perf_qwen4_presets_defaults(self) -> None:
        from nexus_simple.native_engine import NativeConfig

        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "worker.exe"
            mdl = Path(td) / "model.gguf"
            exe.write_bytes(b"x")
            mdl.write_bytes(b"y")

            cfg_perf = NativeConfig.for_qwen4_budget(exe, mdl, preset="performance", vram_mib=9000, ram_cap_mib=0)
            self.assertEqual(cfg_perf.mtp_draft, 2)
            self.assertEqual(cfg_perf.k_cache, "q8_0")
            self.assertEqual(cfg_perf.v_cache, "q8_0")
            self.assertEqual(cfg_perf.ram_cap_mib, 0)
            self.assertEqual(cfg_perf.gpu_mib, 9000)

            cfg_max = NativeConfig.for_qwen4_budget(exe, mdl, preset="max_speed", vram_mib=9000, ram_cap_mib=0)
            self.assertEqual(cfg_max.mtp_draft, 3)
            self.assertEqual(cfg_max.experts_active, 4)
            self.assertEqual(cfg_max.experts_active_mid, 3)
            self.assertEqual(cfg_max.k_cache, "q8_0")
            self.assertEqual(cfg_max.v_cache, "q8_0")

            # Explicit overrides still respected
            cfg_ovr = NativeConfig.for_qwen4_budget(exe, mdl, preset="performance", vram_mib=4096, ram_cap_mib=3072, mtp_draft=0)
            self.assertEqual(cfg_ovr.mtp_draft, 0)
            self.assertEqual(cfg_ovr.ram_cap_mib, 3072)
            self.assertEqual(cfg_ovr.gpu_mib, 4096)


if __name__ == "__main__":
    unittest.main()
