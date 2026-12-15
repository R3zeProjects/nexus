"""F04 P4: full-set checks on real, disposable local P2 and S04 stores."""

from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from nexus_f04.archive import ArchiveCounts, ArchiveFormatError, ArchiveMismatch, ColdArchive
from nexus_f04.bridge import ArchiveBridge
from nexus_f04.documents import Key, Material
from nexus_f04.inventory import InventoryRequest, _observe, _request
from nexus_f04.prepared import PreparedError, PreparedStore
from nexus_f04.transfer import Omission, Scope, TransferPlan

SCOPE = Scope("local", "private-owner", "g-7", "retained")
TEXT = "  Синяя линия\r\n🌒 e\u0301\0  "


def allow(q):
    return q.scope == SCOPE


def plan(op, name):
    material = Material(Key(SCOPE.namespace, SCOPE.owner, name, 1), "fixture", TEXT)
    original = TransferPlan(SCOPE, op, (material, material))
    return original.omit((Omission(original.parts[1].key, "verified-skip"),))


class InventoryChecks(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "plans"
        self.path = self.root / "archive.db"
        self.p2 = PreparedStore.create(self.source, SCOPE)
        self.cold = ColdArchive.create(self.path, SCOPE.namespace)
        self.revision = 8
        self.bridge = ArchiveBridge(
            self.p2,
            self.cold,
            expected_archive_id=self.cold.store_id,
            authority_revision=lambda: self.revision,
        )

    def save(self, p):
        receipt = self.p2.prepare(p, retain=True, check=allow)
        return p.operation_id, self.bridge.save(p.operation_id, receipt, retain=True, check=allow)

    def series(self):
        return (
            self.save(plan("first", "a")),
            self.save(TransferPlan(SCOPE, "empty", ())),
            self.save(plan("last", "b")),
        )

    def test_request_has_independent_identity_and_scope(self):
        entries = self.series()
        request = _request(self.bridge, entries)
        self.assertIs(type(request), InventoryRequest)
        self.assertEqual(request.entries, entries)
        self.assertEqual((request.scope, request.authority_revision), (SCOPE, 8))
        self.assertEqual((request.prepared_id, request.archive_id), (self.p2.store_id, self.cold.store_id))
        self.assertNotIn("private-owner", repr(request))
        self.assertNotIn("first", repr(request))

    def test_malformed_pairs_are_not_coerced(self):
        entry = self.save(plan("one", "a"))
        for bad in ([], [entry], ([],), ((entry[0],),), ((entry[0], None),), ((False, entry[1]),)):
            with self.subTest(bad=type(bad)), self.assertRaises(TypeError):
                _request(self.bridge, bad)

    def test_wrong_operation_duplicate_gap_and_permutation(self):
        a, b, c = self.series()
        for bad in ((("wrong", a[1]),), (a, a), (a, c), (b, a, c), (c, b, a)):
            with self.subTest(length=len(bad)), self.assertRaises(PreparedError):
                _request(self.bridge, bad)

    def test_independently_valid_ledgers_with_different_order(self):
        p = self.p2.prepare(plan("a", "first"), retain=True, check=allow)
        b = self.save(plan("b", "second"))
        a = ("a", self.bridge.save("a", p, retain=True, check=allow))
        for op, link in (a, b):
            self.assertEqual(self.bridge.load(op, link, check=allow).operation_id, op)
        with self.assertRaises(ArchiveMismatch):
            _request(self.bridge, (a, b))

    def observe(self, entries):
        return _observe(self.bridge, _request(self.bridge, entries))

    def test_exact_originals_repeated_positions_empty_plan_and_omissions(self):
        self.assertEqual(self.observe(()), ArchiveCounts(0, 0, 0, 0, 0))
        entries = self.series()
        self.assertEqual(self.observe(entries), ArchiveCounts(3, 4, 2, 1, len(TEXT.encode())))
        self.assertEqual(self.observe(entries), self.cold.audit(allowed=True))

    def test_trailing_pair_cannot_disappear(self):
        entries = self.series()
        for subset in ((), entries[:1], entries[:-1]):
            with self.subTest(length=len(subset)), self.assertRaises(PreparedError):
                self.observe(subset)

    def test_extra_preparation_without_archive_is_not_ignored(self):
        entries = self.series()
        self.p2.prepare(plan("new", "c"), retain=True, check=allow)
        with self.assertRaises(PreparedError):
            self.observe(entries)

    def test_unconfirmed_file_is_not_accepted_or_removed(self):
        entries = self.series()
        pending = self.source / ("a" * 64 + "-" + "b" * 64 + ".frame")
        pending.write_bytes(b"interrupted")
        with self.assertRaises(PreparedError):
            self.observe(entries)
        self.assertEqual(pending.read_bytes(), b"interrupted")

    def test_extra_archive_batch_in_selected_namespace_only(self):
        entries = self.series()
        other = ColdArchive.open(self.path, "other")
        other.write("separate", TransferPlan(Scope("other", "a", "g", "p"), "one", ()).snapshot, retain=True)
        self.assertEqual(self.observe(entries).batches, 3)
        self.cold.write("manual", plan("x", "c").snapshot, retain=True)
        with self.assertRaises(ArchiveMismatch):
            self.observe(entries)

    def test_wrong_archive_material_even_with_valid_receipt(self):
        from nexus_f04.bridge import ArchiveLink, _batch

        receipt = self.p2.prepare(plan("a", "first"), retain=True, check=allow)
        batch = _batch(receipt, SCOPE.namespace, self.cold.store_id)
        archived = self.cold.write(batch, plan("b", "second").snapshot, retain=True)
        link = ArchiveLink(receipt, archived)
        with self.assertRaises(ArchiveMismatch):
            self.observe((("a", link),))

    def test_orphan_archive_version_is_not_a_complete_set(self):
        entries = self.series()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                "INSERT INTO f04_versions SELECT ns,owner,'orphan',version,source,digest FROM f04_versions LIMIT 1"
            )
            db.commit()
        with self.assertRaises(ArchiveMismatch):
            self.observe(entries)

    def test_unreadable_original_at_end_prevents_partial_result(self):
        entries = self.series()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                "DELETE FROM f04_positions WHERE batch_id=? AND ordinal=1",
                (entries[-1][1].archived.batch_id,),
            )
            db.commit()
        with self.assertRaises(ArchiveFormatError):
            self.observe(entries)

    def test_corrupt_last_prepared_file_no_archive_fallback(self):
        entries = self.series()
        (self.source / entries[-1][1].prepared.filename).write_bytes(b"broken")
        with self.assertRaises(PreparedError):
            self.observe(entries)
