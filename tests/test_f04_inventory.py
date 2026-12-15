"""F04 P4: full-set checks on real, disposable local P2 and S04 stores."""

from __future__ import annotations

import hashlib
import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from nexus_f04.archive import ArchiveCounts, ArchiveFormatError, ArchiveMismatch, ColdArchive
from nexus_f04.bridge import ArchiveBridge
from nexus_f04.documents import Key, Material
from nexus_f04.inventory import InventoryRequest, _request, verify_inventory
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
        return verify_inventory(self.bridge, entries, check=allow)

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

    def test_reopen_and_verify_is_read_only_without_policy_locks(self):
        entries = self.series()
        calls = []

        def files():
            return {
                p.relative_to(self.root): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.root.rglob("*")
                if p.is_file()
            }

        def owner(q):
            self.assertIs(type(q), InventoryRequest)
            self.assertEqual(q.action, "verify_inventory")
            self.assertEqual(q.entries, entries)
            self.assertEqual(q.authority_revision, 8)
            calls.append((q.phase, q.permission))
            for p in (self.path, self.source / "catalog.sqlite"):
                with closing(sqlite3.connect(p, timeout=0)) as db:
                    db.execute("BEGIN EXCLUSIVE")
                    db.rollback()
            return True

        before = files()
        reopened = ArchiveBridge(
            PreparedStore.open(self.source, SCOPE, expected_store_id=self.p2.store_id),
            ColdArchive.open(self.path, SCOPE.namespace),
            expected_archive_id=self.cold.store_id,
            authority_revision=lambda: self.revision,
        )
        with (
            patch.object(ColdArchive, "write", side_effect=AssertionError),
            patch.object(PreparedStore, "prepare", side_effect=AssertionError),
            patch.object(ArchiveBridge, "save", side_effect=AssertionError),
        ):
            self.assertEqual(verify_inventory(reopened, entries, check=owner), self.cold.audit(allowed=True))
        self.assertEqual(
            calls,
            [
                (phase, permission)
                for phase in ("access", "release")
                for permission in ("read_prepared_inventory", "read_archive_inventory")
            ],
        )
        self.assertEqual(files(), before)

    def test_empty_files_still_need_both_permissions_before_access(self):
        for permission in ("read_prepared_inventory", "read_archive_inventory"):
            with (
                self.subTest(permission=permission),
                patch("nexus_f04.inventory._observe", side_effect=AssertionError),
                self.assertRaises(PermissionError),
            ):
                verify_inventory(self.bridge, (), check=lambda q, p=permission: q.permission != p)

    def test_invalid_authority_and_implicit_truth_refused(self):
        entries = self.series()
        for bad in (True, -1, 2.5):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                verify_inventory(
                    replace(self.bridge, authority_revision=lambda bad=bad: bad), entries, check=allow
                )
        for check in (None, lambda _: 1, lambda _: "allow"):
            with self.assertRaises(TypeError):
                verify_inventory(self.bridge, entries, check=check)

    def test_release_denial_and_revision_change_have_no_result(self):
        entries = self.series()
        for phase in ("access", "release"):
            for permission in ("read_prepared_inventory", "read_archive_inventory"):

                def change(q, phase=phase, permission=permission):
                    if (q.phase, q.permission) == (phase, permission):
                        self.revision += 2
                    return True

                with self.subTest(phase=phase, permission=permission), self.assertRaises(PermissionError):
                    verify_inventory(self.bridge, entries, check=change)
        with self.assertRaises(PermissionError):
            verify_inventory(self.bridge, entries, check=lambda q: q.phase != "release")

    def test_revision_change_before_second_store(self):
        from nexus_f04 import _prepared_catalog

        original = _prepared_catalog._outstanding
        entries = self.series()

        def move(*args):
            result = original(*args)
            self.revision += 1
            return result

        with (
            patch.object(_prepared_catalog, "_outstanding", move),
            patch("nexus_f04.inventory._archive_io.access", side_effect=AssertionError),
            self.assertRaises(PermissionError),
        ):
            self.observe(entries)

    def test_revision_change_during_final_observation(self):
        from nexus_f04 import _archive_records

        entries = self.series()
        calls = 0
        original = _archive_records._restore

        def move(*args):
            nonlocal calls
            result = original(*args)
            calls += 1
            if calls == len(entries) * 2:
                self.revision += 1
            return result

        with patch.object(_archive_records, "_restore", move), self.assertRaises(PermissionError):
            self.observe(entries)

    def test_last_policy_callback_appending_preparation_is_rechecked(self):
        entries = self.series()

        def owner(q):
            if (q.phase, q.permission) == ("release", "read_archive_inventory"):
                self.p2.prepare(plan("new", "a"), retain=True, check=allow)
            return True

        with self.assertRaises(PreparedError):
            verify_inventory(self.bridge, entries, check=owner)

    def test_last_policy_callback_appending_archive_batch_is_rechecked(self):
        entries = self.series()

        def owner(q):
            if (q.phase, q.permission) == ("release", "read_archive_inventory"):
                self.cold.write("other", plan("x", "c").snapshot, retain=True)
            return True

        with self.assertRaises(ArchiveMismatch):
            verify_inventory(self.bridge, entries, check=owner)

    def test_foreign_generation_even_with_same_inputs(self):
        entries = self.series()
        fresh = PreparedStore.create(self.root / "other", SCOPE)
        archive = ColdArchive.create(self.root / "other.db", SCOPE.namespace)
        with self.assertRaises(PreparedError):
            verify_inventory(replace(self.bridge, prepared_store=fresh), entries, check=allow)
        with self.assertRaises(ArchiveMismatch):
            verify_inventory(
                replace(self.bridge, archive=archive, expected_archive_id=archive.store_id),
                entries,
                check=allow,
            )

    def test_locked_catalogue_or_archive_then_retry(self):
        entries = self.series()
        no_wait = ArchiveBridge(
            PreparedStore.open(self.source, SCOPE, expected_store_id=self.p2.store_id, timeout_ms=0),
            ColdArchive.open(self.path, SCOPE.namespace, timeout_ms=0),
            expected_archive_id=self.cold.store_id,
            authority_revision=lambda: self.revision,
        )
        for path in (self.source / "catalog.sqlite", self.path):
            with self.subTest(path=path.name), closing(sqlite3.connect(path)) as db:
                db.execute("BEGIN EXCLUSIVE")
                with self.assertRaises(sqlite3.OperationalError):
                    verify_inventory(no_wait, entries, check=allow)
                self.assertTrue(db.in_transaction)
                db.rollback()
                self.assertEqual(verify_inventory(no_wait, entries, check=allow).batches, 3)

    def test_archive_rollback_after_confirmation_is_not_repaired(self):
        # Both handles are closed between calls. Restore an older coherent copy.
        before = self.path.read_bytes()
        entries = self.series()
        self.path.write_bytes(before)
        with self.assertRaises(ArchiveMismatch):
            self.observe(entries)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.cold.audit(allowed=True).batches, 0)

    def test_source_rollback_after_confirmation_is_not_repaired(self):
        first = self.save(plan("first", "a"))
        index = self.source / "catalog.sqlite"
        before = index.read_bytes()
        last = self.save(plan("last", "b"))
        index.write_bytes(before)
        with self.assertRaises(PreparedError):
            self.observe((first, last))
        self.assertEqual(index.read_bytes(), before)
        self.assertEqual(self.cold.audit(allowed=True).batches, 2)

    def test_same_size_wrong_archive_ledger_is_not_a_match(self):
        # Keep the original generation and counts, but persist a different batch.
        before = self.path.read_bytes()
        first = self.save(plan("first", "a"))
        self.path.write_bytes(before)
        self.cold.write("other", plan("first", "a").snapshot, retain=True)
        self.assertEqual(self.cold.audit(allowed=True).positions, 2)
        with self.assertRaises(ArchiveMismatch):
            self.observe((first,))

    def test_maximum_plan_count_checked_before_policy_or_storage(self):
        from nexus_f04.bounds import QuotaError
        from nexus_f04.prepared import PreparedLimits

        source = PreparedStore.create(self.root / "empty", SCOPE, limits=PreparedLimits(max_plans=0))
        pair = replace(self.bridge, prepared_store=source)
        with self.assertRaises(QuotaError):
            verify_inventory(pair, self.series(), check=lambda _: self.fail("unexpected check"))

    def test_closed_policy_source_is_not_seen_as_an_empty_ledger(self):
        def unavailable():
            raise OSError("owner unavailable")

        with self.assertRaises(OSError):
            verify_inventory(replace(self.bridge, authority_revision=unavailable), (), check=allow)
