"""F04 P4: full-set checks on real, disposable local P2 and S04 stores."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from nexus_f04.archive import ArchiveMismatch, ColdArchive
from nexus_f04.bridge import ArchiveBridge
from nexus_f04.documents import Key, Material
from nexus_f04.inventory import InventoryRequest, _request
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
