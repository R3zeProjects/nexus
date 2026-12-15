"""F05.S03: synthetic labels, standalone CPU ranking, and v0.7.4 differential checks."""

import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

from nexus_f05 import BM25Hit, BM25Index, CapacityError
from nexus_f05.lexical import LexicalAnalyzer
from nexus_simple.lexical_data import LEXICAL_RULES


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
        self.assertEqual(index.docs, (BM25Hit("ru/en", 0, 8, "🍎 Лампа."), BM25Hit("ru/en", 10, 23, "Signal amber.")))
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
        with patch.object(LexicalAnalyzer, "tokens", side_effect=[("green", "red"), MemoryError]):
            with self.assertRaises(MemoryError):
                index.add("new", "green red. fail.")
        self.assertEqual((index.docs, index.used), before)
        self.assertEqual(index.add("new", "blue"), 1)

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
