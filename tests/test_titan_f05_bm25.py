"""F05.S03: synthetic labels, standalone CPU ranking, and v0.7.4 differential checks."""

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from array import array
from dataclasses import FrozenInstanceError, astuple
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import nexus_f05
from nexus_f05 import BM25Evidence, BM25Hit, BM25Index, CapacityError, Fusion
from nexus_f05.lexical import LexicalAnalyzer
from nexus_simple import CapacityError as HostLimit
from nexus_simple import ComponentFactories, EvidenceIndex, NexusEngine, NexusMemory
from nexus_simple.lexical_data import LEXICAL_RULES
from nexus_simple.retrieval.evidence import Evidence


class HitTests(unittest.TestCase):
    def test_b01_source_offsets_are_immutable(self):
        text = "🍎 Лампа.  Signal amber."
        hit = BM25Hit("ru/en", 10, len(text), "Signal amber.", 0.125)
        self.assertEqual(text[hit.start : hit.end], hit.text)
        with self.assertRaises(FrozenInstanceError):
            hit.score = 0.0


class IndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = LexicalAnalyzer(LEXICAL_RULES)

    def test_b02_budgets_and_duplicates(self):
        text = "🍎 Лампа.  Signal amber."
        charge = len(("ru/en" + text).encode())
        index = BM25Index(self.analyzer, max_bytes=charge, max_sentences=2)
        self.assertEqual(index.profile, self.analyzer.profile)
        self.assertEqual(index.add("ru/en", text), 2)
        self.assertEqual(index.used, charge)
        self.assertEqual(
            index.docs, (BM25Hit("ru/en", 0, 8, "🍎 Лампа."), BM25Hit("ru/en", 10, 23, "Signal amber."))
        )
        with self.assertRaises(ValueError):
            index.add("ru/en", "copy")
        with patch.object(LexicalAnalyzer, "tokens", side_effect=AssertionError):
            with self.assertRaises(CapacityError):
                index.add("extra", "text")
            for limits in ({"max_bytes": charge - 1}, {"max_sentences": 1}):
                empty = BM25Index(self.analyzer, **limits)
                with self.assertRaises(CapacityError):
                    empty.add("ru/en", text)
                self.assertEqual((empty.used, empty.docs), (0, ()))
        self.assertEqual(index.used, charge)

    def test_b03_late_token_failure_rolls_back(self):
        index = BM25Index(self.analyzer)
        self.assertEqual(index.add("first", "green"), 1)
        before = index.docs, index.used
        with (
            patch.object(LexicalAnalyzer, "tokens", side_effect=[("green", "red"), MemoryError]),
            self.assertRaises(MemoryError),
        ):
            index.add("new", "green red. fail.")
        self.assertEqual((index.docs, index.used), before)
        self.assertEqual(index.add("new", "blue"), 1)
        self.assertEqual(index.search("red"), [])
        self.assertEqual([h.source for h in index.search("green")], ["first"])

    def test_b04_bad_inputs(self):
        for bad in (-1, 0, True, 1.0, None, 2**63):
            with self.assertRaises((TypeError, ValueError)):
                BM25Index(self.analyzer, max_bytes=bad)
            with self.assertRaises((TypeError, ValueError)):
                BM25Index(self.analyzer, max_sentences=bad)
        with self.assertRaises(TypeError):
            BM25Index(None)
        index = BM25Index(self.analyzer)
        for source, text in [("", "ok"), (False, "x"), ("key", b""), ("key", "\ud800")]:
            with self.assertRaises((TypeError, ValueError)):
                index.add(source, text)
        self.assertEqual((index.used, index.docs), (0, ()))
        self.assertEqual(index.add("key", "  "), 0)
        self.assertEqual(index.used, 5)
        with self.assertRaises(ValueError):
            index.add("key", "no reuse")

    def test_b05_labeled_offsets_and_ties(self):
        path = Path(__file__).parent / "fixtures" / "titan_f05" / "bm25.json"
        corpus = json.loads(path.read_text(encoding="utf-8"))
        sources = dict(corpus["sources"])
        legacy = EvidenceIndex()
        index = BM25Index(self.analyzer)
        for name, text in sources.items():
            self.assertEqual(index.add(name, text), legacy.add(name, text))
        for query, want in corpus["labels"].items():
            hits = index.search(query, 100)
            self.assertEqual(
                [(h.source, h.start) for h in hits], [(f"turn_{tid}", start) for tid, start in want]
            )
            self.assertEqual(list(map(astuple, hits)), list(map(astuple, legacy.search(query, 100))))
            for hit in hits:
                self.assertEqual(sources[hit.source][hit.start : hit.end], hit.text)
            self.assertEqual(index.search(query, 1), hits[:1])
            self.assertEqual(index.search(query + " " + query), hits[:3])

    def test_b06_orders_and_limits(self):
        stable = BM25Index(self.analyzer)
        compat = BM25Index(self.analyzer, order="compat")
        legacy = EvidenceIndex()
        text = "\n".join(f"amber {'blue ' * (i % 3)}jade brass salt fox {i}." for i in range(120))
        for idx in (stable, compat, legacy):
            idx.add("src", text)
        words = "amber blue jade brass salt fox"
        for q in (words, " ".join(reversed(words.split())), words + " " + words, ""):
            for k in (1, 3, 100):
                self.assertEqual(
                    list(map(astuple, compat.search(q, k))), list(map(astuple, legacy.search(q, k)))
                )
                if q:
                    self.assertEqual(stable.search(q, k), stable.search(words, k))
        for bad in (0, -1, True, 1.0, 101):
            with self.assertRaises((ValueError, TypeError)):
                stable.search("amber", bad)
        with self.assertRaises(ValueError):
            BM25Index(self.analyzer, order="typo")
        with self.assertRaises(TypeError):
            stable.search(None)
        self.assertEqual(BM25Index(self.analyzer).search("nothing"), [])

    def test_b07_delete_whole_source_and_fill_top_k(self):
        index = BM25Index(self.analyzer)
        legacy = EvidenceIndex()
        for idx in (index, legacy):
            idx.add("t3", "Signal green green.\nSignal green.")
            idx.add("t2", "Signal amber.")
            idx.add("t1", "Signal amber.")
            self.assertEqual(idx.delete_sources(["t3", "t3", "missing"]), 1)
            self.assertEqual(idx.delete_sources(["t3"]), 0)
        self.assertEqual([h.source for h in index.docs], ["t2", "t1"])
        self.assertEqual(index.search("green"), [])
        self.assertEqual([h.source for h in index.search("signal", 1)], ["t2"])
        self.assertEqual(
            list(map(astuple, index.search("signal"))), list(map(astuple, legacy.search("signal")))
        )
        with self.assertRaises(ValueError):
            index.add("t3", "premature reuse")
        index.add("new", "Signal blue.")
        self.assertEqual([h.source for h in index.search("signal", 100)], ["t2", "t1", "new"])

    def test_b08_delete_is_all_or_nothing(self):
        index = BM25Index(self.analyzer)
        index.add("old", "Photon amber.")
        original = index.search("photon")

        def broken():
            yield "old"
            raise OSError("read failed")

        for bad in ("old", ["old", None], ["old", ""], broken()):
            with self.assertRaises((ValueError, TypeError, OSError)):
                index.delete_sources(bad)
            self.assertEqual(index.search("photon"), original)
        self.assertEqual(index.delete_sources(iter(["old"])), 1)
        self.assertEqual(index.search("photon"), [])
        self.assertEqual(index.docs, ())

    def test_b09_compaction_preserves_source_budgets_and_ties(self):
        survivor = "🍎 Signal amber.\n\nSignal amber."
        charge = len(("t1" + survivor).encode())
        index = BM25Index(self.analyzer, max_sentences=4)
        index.add("t3", "Signal green.")
        index.add("t1", survivor)
        index.add("t2", "Signal amber.")
        index.add("blank", "  ")
        index.delete_sources(["t3", "blank"])
        with self.assertRaises(CapacityError):
            index.add("new", "test")
        with patch.object(LexicalAnalyzer, "tokens", side_effect=AssertionError):
            self.assertEqual(index.compact(), 1)
        self.assertEqual(index.compact(), 0)
        self.assertEqual(index.used, charge + len("t2Signal amber."))
        rebuilt = BM25Index(self.analyzer)
        for idx in (rebuilt, index):
            if idx is rebuilt:
                idx.add("t1", survivor)
                idx.add("t2", "Signal amber.")
            idx.add("t3", "Signal amber.")
        self.assertEqual(index.search("green"), [])
        self.assertEqual(index.search("signal", 100), rebuilt.search("signal", 100))
        self.assertEqual([h.source for h in index.search("signal", 100)], ["t1", "t1", "t2", "t3"])
        self.assertEqual(index.delete_sources(["t1", "t2", "t3"]), 3)
        self.assertEqual(index.compact(), 4)
        self.assertEqual((index.used, index.docs, index.search("amber")), (0, (), []))
        self.assertEqual(index.add("blank", ""), 0)
        self.assertEqual(index.delete_sources(["blank"]), 1)
        self.assertEqual(index.compact(), 0)
        self.assertEqual(index.used, 0)

    def test_b10_failed_compaction_keeps_tombstones_and_live_rows(self):
        index = BM25Index(self.analyzer)
        index.add("old", "Photon amber.")
        index.add("fresh", "Photon blue.")
        index.delete_sources(["old"])
        before = index.docs, index.used, index.search("photon")
        with (
            patch("nexus_f05.bm25.array", side_effect=[array("I"), MemoryError]),
            self.assertRaises(MemoryError),
        ):
            index.compact()
        self.assertEqual((index.docs, index.used, index.search("photon")), before)
        self.assertEqual(index.search("amber"), [])
        self.assertEqual(index.compact(), 1)
        self.assertEqual(index.search("amber"), [])

    @unittest.skipUnless(find_spec("numpy"), "NumPy optional")
    def test_b11_dense_boundary_and_cache_invalidation(self):
        for size in (2**25, 2**35):
            indexes = [
                BM25Index(self.analyzer, max_bytes=size, scorer=scorer, order="compat")
                for scorer in ("python", "auto", "numpy")
            ]
            legacy = EvidenceIndex(max_bytes=size)
            cases = [*indexes, legacy]

            def compare(legacy=legacy, indexes=indexes):
                for query in ("signal", "signal sensor red", "amber blue green", "absent", "marker"):
                    for k in (1, 5, 100):
                        want = list(map(astuple, legacy.search(query, k)))
                        for idx in indexes:
                            self.assertEqual(list(map(astuple, idx.search(query, k))), want)

            rng = random.Random(50503)
            text = "\n".join(f"Signal sensor {rng.choice(('amber', 'green', 'blue'))}." for _ in range(2100))
            for idx in cases:
                idx.add("erase", "Signal sensor red. Marker.")
                idx.add("keep", text)
            compare()
            for idx in cases:
                idx.delete_sources(["erase"])
            compare()
            for idx in cases:
                idx.add("extra", "Amber amber amber.")
            compare()
            for idx in cases:
                self.assertEqual(idx.compact(), 2)
            compare()
            for idx in cases:
                idx.delete_sources(["keep", "extra"])
            compare()

    def test_b12_numpy_selection(self):
        with self.assertRaises(ValueError):
            BM25Index(self.analyzer, scorer="gpu")
        with patch("nexus_f05.bm25.find_spec", return_value=None):
            with self.assertRaises(ImportError):
                BM25Index(self.analyzer, scorer="numpy")
            index = BM25Index(self.analyzer, scorer="auto")
            index.add("large", " ".join(["Amber."] * 2050))
            self.assertEqual([x.start for x in index.search("amber")], [0, 7, 14])


class HostTests(unittest.TestCase):
    def test_b13_exact_host_types_and_limits(self):
        backend = BM25Evidence(max_sentences=1)
        self.assertEqual(backend.add("s", "Amber."), 1)
        with self.assertRaises(HostLimit):
            backend.add("q", "Indigo.")
        (hit,) = backend.search("amber")
        self.assertIs(type(hit), Evidence)
        self.assertEqual((hit.source, hit.start, hit.end, hit.text), ("s", 0, 6, "Amber."))
        self.assertEqual(backend.used, 7)
        self.assertEqual(backend.delete_sources(["s"]), 1)
        self.assertEqual(backend.compact(), 1)
        self.assertEqual(backend.used, 0)

    def test_b14_hosts_with_and_without_vectors(self):
        def run(host, vectors, components):
            with host(
                components=components,
                use_vector_db=vectors,
                embed_provider="hash_offline",
                use_bpcn=False,
                enable_answer_cache=False,
            ) as obj:
                memory = obj if host is NexusMemory else obj.memory
                memory.ingest_many(["Beacon omega. Photon marker.", "Lantern amber.", "Lamp | color = blue"])
                initial = memory.ask_context("Photon marker", min_score=1)
                self.assertIn("Photon marker.", initial.prompt_context)
                lookup = memory.ask_context("lookup Lamp | color")
                self.assertEqual(lookup.retrieved_value, "blue")
                memory.forget_entity("Beacon")
                self.assertEqual(memory.ask_context("Photon marker", min_score=1).mode, "miss")
                purged = memory.compact()
                self.assertEqual(purged["evidence_purged"], 2)
                self.assertEqual(memory.ask_context("Photon marker", min_score=1).mode, "miss")
                survivor = memory.ask_context("Lantern", min_score=1)
                self.assertIn("Lantern amber.", survivor.prompt_context)
                return initial, lookup, purged, survivor

        for host in (NexusMemory, NexusEngine):
            for vectors in (False, True):
                expected = run(host, vectors, ComponentFactories())
                with (
                    patch.object(EvidenceIndex, "add", side_effect=AssertionError),
                    patch.object(EvidenceIndex, "search", side_effect=AssertionError),
                ):
                    actual = run(host, vectors, ComponentFactories(evidence=BM25Evidence, fusion=Fusion()))
                self.assertEqual(actual, expected)
                self.assertEqual(run(host, vectors, ComponentFactories()), expected)

    def test_b15_stable_across_hash_seeds(self):
        code = """
import sys
from nexus_f05 import BM25Evidence
assert not {'nexus_simple','numpy','nltk'} & sys.modules.keys()
idx = BM25Evidence(backend="fallback", scorer="python")
for i in range(37):
    idx.add(f"doc-{i}", f"amber jade {'opal ' * (i%4)} silver brass gold mineral{i}.")
idx.delete_sources(["doc-1","doc-2"])
for _ in range(2):
    print([(h.source,h.score.hex()) for h in idx.search("opal amber gold brass jade silver mineral7", 25)])
    idx.compact()
"""
        outputs = [
            subprocess.check_output(
                [sys.executable, "-B", "-S", "-c", code],
                cwd=Path(nexus_f05.__file__).resolve().parents[1],
                env={**os.environ, "PYTHONHASHSEED": seed},
                text=True,
            )
            for seed in ("0", "1", "42", "50503")
        ]
        self.assertEqual(len(set(outputs)), 1)
        self.assertNotIn("[]", outputs[0])

    def test_b16_reopen_deleted_source_and_restore_default(self):
        with tempfile.TemporaryDirectory() as folder:
            opts = {"save_dir": folder, "embed_provider": "hash_offline", "use_bpcn": False}
            factory = ComponentFactories(evidence=BM25Evidence)
            with NexusMemory(**opts, components=factory) as memory:
                memory.ingest_many(["Beacon omega. Photon marker.", "Lantern amber."])
                self.assertIn(
                    "Photon marker.", memory.ask_context("Photon marker", min_score=1).prompt_context
                )
                memory.forget_entity("Beacon")
            for components in (factory, ComponentFactories()):
                with NexusMemory(**opts, components=components) as memory:
                    self.assertEqual(memory.ask_context("Photon marker", min_score=1).mode, "miss")
                    self.assertIn("Lantern amber.", memory.ask_context("Lantern", min_score=1).prompt_context)
