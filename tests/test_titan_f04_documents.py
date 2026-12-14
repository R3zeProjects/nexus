"""Public, in-memory F04 S02 checks; no dependency on a database or prebuilt archive."""
from dataclasses import replace
import unittest

from nexus_f04.documents import (
    Key, Material, Page, ReferenceMismatch, RestoreMismatch, Seal, Snapshot, VersionConflict, restore,
)

TEXT = "Эхо.\r\nЭхо.\r\n🧊 "
A = Material(Key("lab", "one", "notes", 1), "doc:one", TEXT)
B = Material(Key("lab", "two", "notes", 1), "doc:two", TEXT)
INPUTS = (A, A, B)
# Fixed outside the implementation from the v1 length-prefixed UTF-8 records, including the repeat.
CONTROL = Seal("f04-doc-v1", "d67ccaa70222a85ecf2b030f8e72a7995c647261ef8b16f42c1f2a3ad2f11161")


class DocumentIdentityTests(unittest.TestCase):
    def test_equal_bodies_keep_owners_and_input_positions(self):
        snap = Snapshot(INPUTS)
        self.assertEqual(snap.positions, (0, 0, 1))
        self.assertEqual(snap.body_for, (0, 0))
        self.assertEqual(snap.body_count, 1)
        self.assertEqual(tuple(ref.key for ref in snap.references), (A.key, B.key))
        for ref in snap.references:
            self.assertEqual(snap.read(ref), TEXT)

    def test_equal_quotes_keep_offsets_and_exact_reference(self):
        snap = Snapshot(INPUTS)
        left, right = (Page(snap, ref, 6, 0) for ref in snap.references)
        first, second, last = left.citations
        self.assertEqual(left.quote(first), left.quote(second))
        self.assertEqual([(c.start, c.end) for c in (first, second, last)], [(0, 6), (6, 12), (12, 14)])
        with self.assertRaises(ReferenceMismatch):
            right.quote(first)
        page = Page(snap, right.reference, max_chars=6, overlap=1)
        self.assertEqual("".join(page.quote(c)[c.overlap:] for c in page.citations), TEXT)

    def test_changed_body_or_label_needs_an_explicit_new_version(self):
        old = Snapshot(INPUTS)
        for changed in (replace(A, text=TEXT.rstrip()), replace(A, source="other")):
            with self.assertRaises(VersionConflict):
                old.extend((changed,))
        revision = replace(A, key=replace(A.key, version=2), text="new")
        new = old.extend((revision,))
        self.assertEqual(new.references[:-1], old.references)
        self.assertEqual(new.read(new.references[-1]), "new")
        self.assertEqual(old.seal, CONTROL)
        with self.assertRaises(ReferenceMismatch):
            old.read(new.references[-1])

    def test_replay_needs_complete_ordered_originals_and_independent_control(self):
        self.assertEqual(restore(INPUTS, CONTROL), Snapshot(INPUTS))
        for bad in ((A, B), (A, B, A), (A, A, replace(B, text=TEXT.rstrip()))):
            with self.assertRaises(RestoreMismatch):
                restore(bad, CONTROL)
        with self.assertRaises(RestoreMismatch):
            restore(INPUTS, replace(CONTROL, digest="0" * 64))
