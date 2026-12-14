"""Integration checks for the F04 S01 splitter, including its legacy imports."""
import unittest

from nexus_f04 import Limits, QuotaError, chunk_text, split_source
from nexus_simple import ComponentFactories, NexusMemory
from nexus_simple import chunk_text as public_chunk
from nexus_simple.context import chunk_text as context_chunk
from nexus_simple.context.chunking import chunk_text as direct_chunk
from nexus_simple.memory import chunk_text as memory_chunk


class SplitterIntegration(unittest.TestCase):
    def test_existing_paths_and_factory_use_one_implementation(self):
        for entry in (public_chunk, memory_chunk, context_chunk, direct_chunk, ComponentFactories().chunker):
            self.assertIs(entry, chunk_text)
        self.assertEqual(public_chunk("abcdefgh", 5, 2), ["abcde", "defgh", "gh"])

    def test_literal_slices_preserve_unicode_and_whitespace(self):
        text = " \r\nСвет! 🧊 e\u0301\t "
        parts = split_source(text, max_chars=6, overlap=2)
        self.assertEqual("".join(p.text[p.overlap:] for p in parts), text)
        for part in parts:
            self.assertEqual(part.text, text[part.start:part.end])
            self.assertLessEqual(len(part.text), 6)

    def test_limit_is_an_error_not_a_partial_result(self):
        with self.assertRaises(QuotaError) as caught:
            split_source("abcdefgh", 5, 2, limits=Limits(max_windows=1))
        self.assertEqual(caught.exception.resource, "max_windows")

    def test_memory_rejects_excessive_overlap_before_indexing(self):
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False, chunk_chars=2, chunk_overlap=1) as mem:
            before = mem.stats()["vector_items"]
            with self.assertRaises(QuotaError) as caught:
                mem.ingest("a" * 100_001)
            self.assertEqual(caught.exception.resource, "max_windows")
            self.assertEqual(mem.stats()["vector_items"], before)
            self.assertEqual(mem.ingest("  "), "empty")
