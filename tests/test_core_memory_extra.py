"""48 extra unit tests for FactStore, EvidenceIndex, VectorMemoryIndex, vector_codec, chunk_text, and language."""
from __future__ import annotations

from array import array
import json
import struct
import tempfile
import unittest

from nexus_simple.context.chunking import chunk_text
from nexus_simple.memory_core.language import (
    canonical,
    entity_terms,
    relation_id,
    relation_score,
    stem,
    terms,
    unsafe_write,
)
from nexus_simple.memory_core.store import CapacityError, ConflictError, FactStore, normalize
from nexus_simple.retrieval.evidence import EvidenceIndex
from nexus_simple.retrieval.vector_codec import _decode_sqlite_blob, _encode_sqlite_blob
from nexus_simple.retrieval.vector_store import EmbedderConfig, VectorDBConfig, VectorMemoryIndex


class TestFactStoreExtra(unittest.TestCase):
    def test_01_put_and_get_nfkc_casefold_match(self) -> None:
        fs = FactStore(":memory:")
        try:
            fs.put("Project X", "Status", "Active")
            got = fs.get("  project   x ", "STATUS")
            self.assertIsNotNone(got)
            self.assertEqual(got.value, "Active")
        finally:
            fs.close()

    def test_02_put_increments_revision_and_cas_succeeds(self) -> None:
        fs = FactStore(":memory:")
        try:
            f1 = fs.put("Alpha", "owner", "Alice")
            self.assertEqual(f1.revision, 1)
            f2 = fs.put("Alpha", "owner", "Bob", expected_revision=1)
            self.assertEqual(f2.revision, 2)
            self.assertEqual(fs.get("Alpha", "owner").value, "Bob")
        finally:
            fs.close()

    def test_03_put_stale_expected_revision_raises_conflict_error(self) -> None:
        fs = FactStore(":memory:")
        try:
            fs.put("Alpha", "owner", "Alice")
            fs.put("Alpha", "owner", "Bob")
            with self.assertRaises(ConflictError):
                fs.put("Alpha", "owner", "Charlie", expected_revision=1)
        finally:
            fs.close()

    def test_04_capacity_limit_raises_and_rolls_back(self) -> None:
        fs = FactStore(":memory:", capacity=2)
        try:
            fs.put("E1", "r", "v1")
            fs.put("E2", "r", "v2")
            with self.assertRaises(CapacityError):
                fs.put("E3", "r", "v3")
            self.assertIsNone(fs.get("E3", "r"))
            self.assertEqual(fs.stats()["count"], 2)
        finally:
            fs.close()

    def test_05_payload_budget_raises_capacity_error(self) -> None:
        fs = FactStore(":memory:", payload_budget=64)
        try:
            with self.assertRaises(CapacityError):
                fs.put("Entity", "rel", "x" * 100)
        finally:
            fs.close()

    def test_06_namespace_isolation(self) -> None:
        fs = FactStore(":memory:")
        try:
            fs.put("Key", "val", "ns1_val", namespace="ns1")
            fs.put("Key", "val", "ns2_val", namespace="ns2")
            self.assertEqual(fs.get("Key", "val", namespace="ns1").value, "ns1_val")
            self.assertEqual(fs.get("Key", "val", namespace="ns2").value, "ns2_val")
            self.assertIsNone(fs.get("Key", "val", namespace="default"))
        finally:
            fs.close()

    def test_07_delete_removes_fact_and_returns_revision(self) -> None:
        fs = FactStore(":memory:")
        try:
            fs.put("Box", "color", "red")
            removed = fs.delete("Box", "color")
            self.assertIsNotNone(removed)
            self.assertIsNone(fs.get("Box", "color"))
        finally:
            fs.close()

    def test_08_closed_store_raises_runtime_error(self) -> None:
        fs = FactStore(":memory:")
        fs.close()
        with self.assertRaises(RuntimeError):
            fs.put("A", "b", "c")

    def test_09_confidence_out_of_range_raises_value_error(self) -> None:
        fs = FactStore(":memory:")
        try:
            with self.assertRaises(ValueError):
                fs.put("A", "b", "c", confidence=1.5)
        finally:
            fs.close()

    def test_10_null_byte_in_value_raises_value_error(self) -> None:
        fs = FactStore(":memory:")
        try:
            with self.assertRaises(ValueError):
                fs.put("A", "b", "bad\x00val")
        finally:
            fs.close()

    def test_11_normalize_collapses_whitespace_and_case(self) -> None:
        self.assertEqual(normalize("  Hello\t\nWORLD  "), "hello world")

    def test_12_normalize_non_str_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            normalize(123)  # type: ignore[arg-type]


class TestEvidenceIndexExtra(unittest.TestCase):
    def test_13_add_splits_sentences_and_tracks_spans(self) -> None:
        ev = EvidenceIndex()
        cnt = ev.add("doc1", "First sentence here. Second sentence follows!")
        self.assertEqual(cnt, 2)
        self.assertEqual(len(ev.docs), 2)
        self.assertEqual(ev.docs[0].text, "First sentence here.")

    def test_14_duplicate_source_rejected(self) -> None:
        ev = EvidenceIndex()
        ev.add("doc1", "Alpha beta gamma.")
        with self.assertRaises(ValueError):
            ev.add("doc1", "Another text.")

    def test_15_search_ranks_relevant_document_first(self) -> None:
        ev = EvidenceIndex()
        ev.add("d1", "Apples and bananas are sweet fruits.")
        ev.add("d2", "Quantum turbines operate under cryogenic helium pressure.")
        hits = ev.search("cryogenic helium turbine", top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].source, "d2")

    def test_16_delete_sources_hides_hits_and_compact_reclaims(self) -> None:
        ev = EvidenceIndex()
        ev.add("d1", "Alpha photon emitter calibrated.")
        ev.add("d2", "Beta photon detector online.")
        self.assertEqual(ev.delete_sources(["d1"]), 1)
        hits = ev.search("photon", top_k=5)
        self.assertEqual([h.source for h in hits], ["d2"])
        purged = ev.compact()
        self.assertEqual(purged, 1)
        self.assertEqual(len(ev.docs), 1)

    def test_17_capacity_max_bytes_raises(self) -> None:
        ev = EvidenceIndex(max_bytes=20)
        with self.assertRaises(CapacityError):
            ev.add("s1", "A" * 50)

    def test_18_capacity_max_sentences_raises(self) -> None:
        ev = EvidenceIndex(max_sentences=1)
        with self.assertRaises(CapacityError):
            ev.add("s1", "One sentence. Two sentences.")

    def test_19_empty_query_returns_empty_list(self) -> None:
        ev = EvidenceIndex()
        ev.add("s1", "Valid sentence.")
        self.assertEqual(ev.search("   "), [])

    def test_20_invalid_limits_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            EvidenceIndex(max_bytes=0)


class TestVectorCodecAndIndexExtra(unittest.TestCase):
    def test_21_codec_roundtrip_uncompressed_fp32(self) -> None:
        vec = array("f", [1.0, 2.5, -3.25, 0.0])
        blob = _encode_sqlite_blob(vec.tobytes(), compress=False)
        out = _decode_sqlite_blob(blob)
        self.assertEqual(list(out), list(vec))

    def test_22_codec_roundtrip_compressed_repetitive_fp32(self) -> None:
        vec = array("f", [0.25] * 256)
        blob = _encode_sqlite_blob(vec.tobytes(), compress=True)
        self.assertLess(len(blob), len(vec.tobytes()))
        out = _decode_sqlite_blob(blob)
        self.assertEqual(list(out), list(vec))

    def test_23_codec_decodes_legacy_json_list(self) -> None:
        raw = json.dumps([0.5, -0.5, 1.25]).encode("utf-8")
        out = _decode_sqlite_blob(raw)
        self.assertEqual(out, [0.5, -0.5, 1.25])

    def test_24_codec_corrupt_header_raises_value_error(self) -> None:
        bad = b"NSZ1" + struct.pack("<I", 12) + b"\x00"  # mod 4 == 1 (9 bytes), invalid zlib
        with self.assertRaises(ValueError):
            _decode_sqlite_blob(bad)

    def test_25_vector_index_memory_backend_add_and_search(self) -> None:
        idx = VectorMemoryIndex(
            VectorDBConfig(backend="memory", min_score=0.0, top_k=3),
            EmbedderConfig(provider="hash_offline", dim=64),
        )
        try:
            idx.add_many([(1, "user", "blue aurora sky at midnight"), (2, "user", "espresso coffee ceramic mug")])
            hits = idx.search("midnight aurora sky")
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0].turn_id, 1)
        finally:
            idx.close()

    def test_26_vector_index_sqlite_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dbp = f"{td}/vec.db"
            ecfg = EmbedderConfig(provider="hash_offline", dim=64)
            idx1 = VectorMemoryIndex(VectorDBConfig(backend="sqlite", db_path=dbp, min_score=0.0), ecfg)
            try:
                idx1.add_many([(10, "doc", "neural micro expert architecture")])
            finally:
                idx1.close()

            idx2 = VectorMemoryIndex(VectorDBConfig(backend="sqlite", db_path=dbp, min_score=0.0), ecfg)
            try:
                hits = idx2.search("neural micro expert")
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0].turn_id, 10)
            finally:
                idx2.close()

    def test_27_vector_index_compressed_sqlite_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dbp = f"{td}/vec_cmp.db"
            ecfg = EmbedderConfig(provider="hash_offline", dim=128)
            idx1 = VectorMemoryIndex(VectorDBConfig(backend="sqlite", db_path=dbp, min_score=0.0, sqlite_compression=True), ecfg)
            try:
                idx1.add_many([(1, "doc", "repeated vector compression check")])
            finally:
                idx1.close()
            idx2 = VectorMemoryIndex(VectorDBConfig(backend="sqlite", db_path=dbp, min_score=0.0, sqlite_compression=True), ecfg)
            try:
                hits = idx2.search("vector compression")
                self.assertEqual(len(hits), 1)
            finally:
                idx2.close()

    def test_28_vector_index_delete_turns_excludes_results(self) -> None:
        idx = VectorMemoryIndex(
            VectorDBConfig(backend="memory", min_score=0.0),
            EmbedderConfig(provider="hash_offline", dim=64),
        )
        try:
            idx.add_many([(1, "u", "cobalt satellite orbit"), (2, "u", "emerald forest moss")])
            idx.delete_turns([1])
            hits = idx.search("cobalt satellite")
            self.assertTrue(all(h.turn_id != 1 for h in hits))
        finally:
            idx.close()

    def test_29_vector_index_query_cache_grows(self) -> None:
        idx = VectorMemoryIndex(
            VectorDBConfig(backend="memory", min_score=0.0),
            EmbedderConfig(provider="hash_offline", dim=32),
        )
        try:
            idx.add_many([(1, "u", "hello world")])
            self.assertEqual(idx.query_cache_size(), 0)
            idx.search("hello")
            self.assertEqual(idx.query_cache_size(), 1)
        finally:
            idx.close()

    def test_30_vector_index_cosine_scores_matching_above_unrelated(self) -> None:
        idx = VectorMemoryIndex(
            VectorDBConfig(backend="memory", min_score=0.0),
            EmbedderConfig(provider="hash_offline", dim=64),
        )
        try:
            idx.add_many([
                (1, "u", "completely unrelated banana"),
                (2, "u", "quantum entanglement telescope"),
            ])
            hits = idx.search("quantum entanglement telescope", top_k=2)
            self.assertEqual(hits[0].turn_id, 2)
            self.assertGreater(hits[0].score, hits[1].score)
        finally:
            idx.close()


class TestChunkingAndLanguageExtra(unittest.TestCase):
    def test_31_chunk_text_empty_and_whitespace(self) -> None:
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\t "), [])

    def test_32_chunk_text_short_single_chunk(self) -> None:
        self.assertEqual(chunk_text("Short text.", max_chars=100, overlap=10), ["Short text."])

    def test_33_chunk_text_invalid_bounds_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("abc", max_chars=0, overlap=0)
        with self.assertRaises(ValueError):
            chunk_text("abc", max_chars=10, overlap=10)

    def test_34_chunk_text_splits_long_document_with_bounded_chunks(self) -> None:
        text = " ".join(f"Sentence number {i} contains unique token_{i}." for i in range(40))
        chunks = chunk_text(text, max_chars=120, overlap=20)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 120 for c in chunks))

    def test_35_chunk_text_hard_slices_unsplittable_token(self) -> None:
        chunks = chunk_text("A" * 100, max_chars=30, overlap=5)
        self.assertGreaterEqual(len(chunks), 4)
        self.assertTrue(all(len(c) <= 30 for c in chunks))

    def test_36_canonical_pipe_syntax_write(self) -> None:
        p = canonical("Alice | role = Architect")
        self.assertIsNotNone(p)
        self.assertEqual(p.intent, "write")
        self.assertEqual(p.entity, "Alice")
        self.assertEqual(p.value, "Architect")

    def test_37_canonical_remember_command(self) -> None:
        p = canonical("remember Bob | city | Tokyo")
        self.assertIsNotNone(p)
        self.assertEqual((p.intent, p.entity, p.value), ("write", "Bob", "Tokyo"))

    def test_38_canonical_rejects_uncertain_maybe_write(self) -> None:
        p = canonical("Alice | status = maybe offline")
        self.assertIsNotNone(p)
        self.assertEqual(p.intent, "reject")

    def test_39_canonical_rejects_question_mark_in_write(self) -> None:
        p = canonical("Alice | status = active?")
        self.assertIsNotNone(p)
        self.assertEqual(p.intent, "reject")

    def test_40_canonical_lookup_read(self) -> None:
        p = canonical("lookup Alice | role")
        self.assertIsNotNone(p)
        self.assertEqual((p.intent, p.entity), ("read", "Alice"))

    def test_41_canonical_ignores_empty_or_oversized(self) -> None:
        self.assertIsNone(canonical(""))
        self.assertIsNone(canonical("x" * 5000))

    def test_42_unsafe_write_detects_negation_and_disjunction(self) -> None:
        self.assertTrue(unsafe_write("never deploy? or maybe later"))
        self.assertFalse(unsafe_write("deploy target production"))

    def test_43_relation_id_normalizes_whitespace_and_aliases(self) -> None:
        self.assertEqual(relation_id("  Primary   Color "), "primary color")

    def test_44_terms_extracts_unicode_stems(self) -> None:
        t = terms("Running systems fast! Система работает.")
        self.assertGreaterEqual(len(t), 4)

    def test_45_entity_terms_drops_leading_article(self) -> None:
        et = entity_terms("The White House")
        self.assertNotEqual(et[0], "the")

    def test_46_stem_handles_russian_and_english_words(self) -> None:
        self.assertTrue(stem("генерация"))
        self.assertTrue(stem("generators"))

    def test_47_relation_score_nonzero_on_matching_phrase(self) -> None:
        s = relation_score("what is the primary role of alice", "role")
        self.assertGreater(s, 0)

    def test_48_relation_score_zero_on_unrelated_question(self) -> None:
        self.assertEqual(relation_score("completely unrelated sentence", "xyzzy_rel"), 0)


if __name__ == "__main__":
    unittest.main()
