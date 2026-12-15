"""F05.S03: synthetic labels, standalone CPU ranking, and v0.7.4 differential checks."""

import unittest
from dataclasses import FrozenInstanceError

from nexus_f05.bm25 import BM25Hit


class HitTests(unittest.TestCase):
    def test_b01_source_offsets_are_immutable(self):
        text = "🍎 Лампа.  Signal amber."
        hit = BM25Hit("ru/en", 10, len(text), "Signal amber.", 0.125)
        self.assertEqual(text[hit.start : hit.end], hit.text)
        with self.assertRaises(FrozenInstanceError):
            hit.score = 0.0
