"""Opt-in pair of real local F04 stores. Only disposable synthetic materials."""

from __future__ import annotations

import hashlib
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from nexus_f04.archive import ArchiveFormatError, ArchiveLimits, ArchiveMismatch, ColdArchive
from nexus_f04.bounds import QuotaError
from nexus_f04.bridge import ArchiveBridge, ArchiveLink, BridgeRequest
from nexus_f04.documents import Key, Material, Snapshot, VersionConflict
from nexus_f04.prepared import PreparedError, PreparedStore
from nexus_f04.transfer import Omission, Scope, TransferPlan

SCOPE = Scope("local", "private-owner-871", "g-30", "read-and-retain")
OP = "private-operation-584"
TEXT = "  private-body-295 🌒\r\nСиний e\u0301\x00  "


def allow(q):
    return q.scope == SCOPE


def item(name="private-doc-394", text=TEXT, version=1):
    return Material(Key(SCOPE.namespace, SCOPE.owner, name, version), "private-source-742", text)


def plan():
    first = item()
    base = TransferPlan(SCOPE, OP, (first, first, item("blank", " \r\n "), item("last", "Aster")))
    return base.omit((Omission(base.parts[1].key, "hold"),))


def contents(path):
    # Used only with closed and stationary files in these tests.
    return {
        p.relative_to(path): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path.rglob("*")
        if p.is_file()
    }


def stable():
    return 7


def bridge(store, cold):
    return ArchiveBridge(store, cold, authority_revision=stable, expected_archive_id=cold.store_id)


def forbid(*_, **kw):
    raise AssertionError("unexpected durable write")


class ArchiveTransfer(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.source = self.root / "p2"
        self.path = self.root / "archive.db"
        self.p2 = PreparedStore.create(self.source, SCOPE)
        self.cold = ColdArchive.create(self.path, SCOPE.namespace)
        self.p = plan()
        self.r = self.p2.prepare(self.p, retain=True, check=allow)
        self.pair = bridge(self.p2, self.cold)

    def save(self, check=allow):
        return self.pair.save(OP, self.r, retain=True, check=check)

    def count(self):
        return self.cold.audit(allowed=True).batches

    def reopen(self):
        src = PreparedStore.open(self.source, SCOPE, expected_store_id=self.p2.store_id)
        dst = ColdArchive.open(self.path, SCOPE.namespace)
        return ArchiveBridge(src, dst, authority_revision=stable, expected_archive_id=self.cold.store_id)

    def test_exact_originals_and_recovery(self):
        before = contents(self.root)
        self.assertIsNone(self.pair.lookup(OP, self.r, check=allow))
        self.assertEqual(contents(self.root), before)
        evidence = self.save()
        self.assertIs(type(evidence), ArchiveLink)
        self.assertEqual(evidence.prepared, self.r)
        self.assertEqual(self.cold.load(evidence.archived, allowed=True), self.p.snapshot)
        self.assertEqual(self.cold.audit(allowed=True).positions, 4)
        after = contents(self.root)
        self.assertEqual(before.keys(), after.keys())
        reopened = self.reopen()
        with patch.object(ColdArchive, "write", forbid), patch.object(PreparedStore, "prepare", forbid):
            self.assertEqual(reopened.lookup(OP, self.r, check=allow), evidence)
            self.assertEqual(reopened.save(OP, self.r, retain=True, check=allow), evidence)
            actual = reopened.load(OP, evidence, check=allow)
        self.assertEqual(actual, self.p)
        self.assertEqual(actual.snapshot.positions, (0, 0, 1, 2))
        self.assertEqual(actual.snapshot.read(actual.snapshot.references[0]), TEXT)
        self.assertEqual(actual.omissions, self.p.omissions)
        self.assertEqual(contents(self.root), after)

    def test_empty_and_all_suppressed(self):
        u = TransferPlan(SCOPE, "omit", (item(),))
        for p in (
            TransferPlan(SCOPE, "zero", ()),
            u.omit(tuple(Omission(part.key, "skip" + str(i)) for i, part in enumerate(u.parts))),
        ):
            op = p.operation_id
            r = self.p2.prepare(p, retain=True, check=allow)
            e = self.pair.save(op, r, retain=True, check=allow)
            self.assertEqual(self.pair.load(op, e, check=allow), p)
            self.assertEqual(self.cold.load(e.archived, allowed=True), p.snapshot)
            self.assertFalse(p.tasks)

    def test_document_coordinates_and_tags(self):
        raw = "🌒абвгд" * 170
        p = TransferPlan(SCOPE, "doc", (item("D", raw),), form="document", max_chars=96, overlap=12)
        r = self.p2.prepare(p, retain=True, check=allow)
        link = self.pair.save("doc", r, retain=True, check=allow)
        restored = self.reopen().load("doc", link, check=allow)
        self.assertGreater(len(restored.parts), 1)
        for t in restored.tasks:
            part = restored.parts[t.position]
            self.assertGreater(part.prefix, 0)
            excerpt = restored.locate(t.link, t.payload, part.prefix, len(t.payload))
            self.assertEqual(excerpt.text, raw[part.start : part.end])

    def test_different_plans_with_identical_originals(self):
        a = self.save()
        other = TransferPlan(SCOPE, "other", (item(), item(), item("blank", " \r\n "), item("last", "Aster")))
        r = self.p2.prepare(other, retain=True, check=allow)
        b = self.pair.save("other", r, retain=True, check=allow)
        self.assertNotEqual(a.archived.batch_id, b.archived.batch_id)
        self.assertEqual(a.archived.seal, b.archived.seal)
        self.assertEqual(self.cold.audit(allowed=True).bodies, 3)
        self.assertEqual(self.count(), 2)
        with self.assertRaises(ArchiveMismatch):
            ArchiveLink(a.prepared, b.archived)
        with self.assertRaises(PreparedError):
            self.pair.load("other", a, check=allow)

    def test_newer_version_preserves_archive_history(self):
        a = self.save()
        p = TransferPlan(SCOPE, "next", (item(text="revised", version=2),))
        r = self.p2.prepare(p, retain=True, check=allow)
        b = self.pair.save("next", r, retain=True, check=allow)
        self.assertEqual(self.pair.load(OP, a, check=allow), self.p)
        self.assertEqual(self.pair.load("next", b, check=allow), p)
        self.assertEqual(self.count(), 2)

    def test_version_conflict_rolls_back_whole_batch(self):
        self.cold.write("prior", Snapshot((item("last", "different"),)), retain=True)
        before = self.cold.audit(allowed=True)
        with self.assertRaises(VersionConflict):
            self.save()
        self.assertEqual(self.cold.audit(allowed=True), before)
        self.assertIsNone(self.pair.lookup(OP, self.r, check=allow))

    def test_full_archive_no_partial_effect(self):
        for i, limits in enumerate(
            (
                ArchiveLimits(max_positions=3),
                ArchiveLimits(max_body_bytes=3),
                ArchiveLimits(max_versions=1),
                ArchiveLimits(max_batches=0),
            )
        ):
            cold = ColdArchive.create(self.root / ("quota" + str(i)), SCOPE.namespace, limits=limits)
            with self.assertRaises(QuotaError):
                bridge(self.p2, cold).save(OP, self.r, retain=True, check=allow)
            self.assertEqual(cold.audit(allowed=True).batches, 0)
            self.assertEqual(cold.audit(allowed=True).bodies, 0)
        self.assertEqual(self.p2.load(OP, self.r, check=allow), self.p)

    def test_generation_and_namespace(self):
        other = ColdArchive.create(self.root / "another.db", SCOPE.namespace)
        with self.assertRaises(ArchiveMismatch):
            ArchiveBridge(self.p2, other, authority_revision=stable, expected_archive_id=self.cold.store_id)
        alien = ColdArchive.open(self.path, "other")
        with self.assertRaises(ArchiveMismatch):
            bridge(self.p2, alien)
        e = self.save()
        with self.assertRaises(ArchiveMismatch):
            bridge(self.p2, other).load(OP, e, check=allow)
        self.assertEqual(other.audit(allowed=True).batches, 0)

    def test_foreign_prepared_even_if_same_text_and_id(self):
        other = PreparedStore.create(self.root / "other", SCOPE)
        same = other.prepare(self.p, retain=True, check=allow)
        with self.assertRaises(PreparedError):
            self.pair.save(OP, same, retain=True, check=allow)
        with self.assertRaises(PreparedError):
            self.pair.lookup(OP, same, check=allow)
        self.assertEqual(self.count(), 0)
        original = self.save()
        second = bridge(other, self.cold).save(OP, same, retain=True, check=allow)
        self.assertNotEqual(original.archived.batch_id, second.archived.batch_id)
        with self.assertRaises(PreparedError):
            self.pair.load(OP, second, check=allow)

    def test_stale_source_or_target_receipt(self):
        for r in (
            replace(self.r, revision=23),
            replace(self.r, payload_digest="0" * 64),
            replace(self.r, plan_digest="0" * 64),
            replace(self.r, scope_id="0" * 64),
        ):
            with self.assertRaises(PreparedError):
                self.pair.save(OP, r, retain=True, check=allow)
        self.assertEqual(self.count(), 0)
        e = self.save()
        bad = replace(e, archived=replace(e.archived, revision=2))
        with patch.object(ColdArchive, "write", forbid), self.assertRaises(ArchiveMismatch):
            self.pair.load(OP, bad, check=allow)

    def test_destination_replaced_after_binding(self):
        self.path.rename(self.root / "prior.db")
        replacement = ColdArchive.create(self.path, SCOPE.namespace)
        with self.assertRaises(ArchiveMismatch):
            self.save()
        self.assertEqual(replacement.audit(allowed=True).batches, 0)

    def test_source_replaced_after_binding(self):
        self.source.rename(self.root / "prior")
        replacement = PreparedStore.create(self.source, SCOPE)
        replacement.prepare(self.p, retain=True, check=allow)
        with self.assertRaises(PreparedError):
            self.save()
        self.assertEqual(self.count(), 0)

    def test_missing_expected_archive_is_not_recreated(self):
        previous = self.path.read_bytes()
        e = self.save()
        self.path.write_bytes(previous)
        with patch.object(ColdArchive, "write", forbid), patch.object(PreparedStore, "prepare", forbid):
            self.assertIsNone(self.pair.lookup(OP, self.r, check=allow))
            with self.assertRaises(ArchiveMismatch):
                self.reopen().load(OP, e, check=allow)
        self.assertEqual(self.count(), 0)

    def test_different_batch_under_reserved_id_not_adopted(self):
        before = self.path.read_bytes()
        link = self.save()
        self.path.write_bytes(before)
        self.cold.write(link.archived.batch_id, Snapshot((item("Z", "another"),)), retain=True)
        with patch.object(ColdArchive, "write", forbid):
            for call in (
                self.save,
                lambda: self.pair.lookup(OP, self.r, check=allow),
                lambda: self.pair.load(OP, link, check=allow),
            ):
                with self.assertRaises(ArchiveMismatch):
                    call()
        self.assertEqual(self.count(), 1)

    def test_damaged_prepared_no_fallback(self):
        e = self.save()
        path = self.source / self.r.filename
        path.write_bytes(path.read_bytes()[:-1])
        for call in (
            self.save,
            lambda: self.pair.lookup(OP, self.r, check=allow),
            lambda: self.pair.load(OP, e, check=allow),
        ):
            with self.assertRaises(PreparedError):
                call()
        self.assertEqual(self.count(), 1)

    def test_damaged_archive_no_fallback(self):
        e = self.save()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE f04_bodies SET body=zeroblob(octets) WHERE octets>0")
            db.commit()
        for call in (
            self.save,
            lambda: self.pair.lookup(OP, self.r, check=allow),
            lambda: self.pair.load(OP, e, check=allow),
        ):
            with self.assertRaises(ArchiveFormatError):
                call()

    def test_permissions_are_distinct(self):
        for denied in ("read_prepared", "read_archive", "retain_archive"):
            with self.assertRaises(PermissionError):
                self.save(lambda q, denied=denied: q.permission != denied)
            self.assertEqual(self.count(), 0)
        with self.assertRaises(PermissionError):
            self.pair.save(OP, self.r, check=allow)
        with self.assertRaises(TypeError):
            self.pair.save(OP, self.r, retain=1, check=allow)
        for bad in (None, 1, [], object()):
            with self.assertRaises(TypeError):
                self.save(lambda _, bad=bad: bad)
        self.assertEqual(self.count(), 0)
        e = self.save()

        def both(q):
            return q.permission in ("read_prepared", "read_archive")

        self.assertEqual(self.pair.load(OP, e, check=both), self.p)
        self.assertEqual(self.pair.lookup(OP, self.r, check=both), e)
        for denied in ("read_prepared", "read_archive"):
            with self.assertRaises(PermissionError):
                self.pair.load(OP, e, check=lambda q, denied=denied: q.permission != denied)

    def test_no_access_on_prior_denial(self):
        with patch.object(ColdArchive, "lookup", forbid), patch.object(PreparedStore, "load", forbid):
            with self.assertRaises(PermissionError):
                self.save(lambda q: q.permission != "retain_archive")
            with self.assertRaises(PermissionError):
                self.pair.lookup(OP, self.r, check=lambda q: q.permission != "read_archive")

    def test_change_in_another_permission_stops_before_write(self):
        version = 3
        pair = ArchiveBridge(
            self.p2, self.cold, expected_archive_id=self.cold.store_id, authority_revision=lambda: version
        )

        def change(q):
            nonlocal version
            if q.permission == "retain_archive":
                version += 1
            return True

        with self.assertRaises(PermissionError):
            pair.save(OP, self.r, retain=True, check=change)
        self.assertEqual(self.count(), 0)

    def test_change_in_other_permission_on_release_blocks_early_grant(self):
        link = self.save()
        version = 4
        pair = ArchiveBridge(
            self.p2, self.cold, expected_archive_id=self.cold.store_id, authority_revision=lambda: version
        )

        def change(q):
            nonlocal version
            if q.phase == "release" and q.permission == "read_archive":
                version += 1
            return True

        with self.assertRaises(PermissionError):
            pair.load(OP, link, check=change)

    def test_authority_revision_is_explicit(self):
        for bad in (lambda: True, lambda: -1, lambda: 0.5, None):
            with self.assertRaises((TypeError, ValueError)):
                pair = ArchiveBridge(
                    self.p2, self.cold, expected_archive_id=self.cold.store_id, authority_revision=bad
                )
                pair.lookup(OP, self.r, check=allow)

    def test_owner_failure_never_grants_access(self):
        def absent():
            raise PermissionError("test owner unavailable")

        pair = ArchiveBridge(
            self.p2, self.cold, expected_archive_id=self.cold.store_id, authority_revision=absent
        )
        with (
            patch.object(ColdArchive, "lookup", forbid),
            patch.object(PreparedStore, "load", forbid),
            self.assertRaises(PermissionError),
        ):
            pair.save(OP, self.r, retain=True, check=allow)
        self.assertEqual(self.count(), 0)

    def test_no_access_to_second_store_after_rights_changed(self):
        version = 17
        pair = ArchiveBridge(
            self.p2, self.cold, expected_archive_id=self.cold.store_id, authority_revision=lambda: version
        )
        original = PreparedStore.load

        def moved(*args, **kwargs):
            nonlocal version
            result = original(*args, **kwargs)
            version += 1
            return result

        with (
            patch.object(PreparedStore, "load", moved),
            patch.object(ColdArchive, "lookup", forbid),
            self.assertRaises(PermissionError),
        ):
            pair.lookup(OP, self.r, check=allow)

    def test_last_revision_read_blocks_revocation_and_regrant(self):
        link = self.save()
        version = 10
        pair = ArchiveBridge(
            self.p2, self.cold, expected_archive_id=self.cold.store_id, authority_revision=lambda: version
        )
        original = ColdArchive.load
        loads = 0

        def changed(*args, **kwargs):
            nonlocal version, loads
            restored = original(*args, **kwargs)
            loads += 1
            if loads == 2:
                version += 2
            return restored

        with patch.object(ColdArchive, "load", changed), self.assertRaises(PermissionError):
            pair.load(OP, link, check=allow)

    def test_reject_retain_on_read_and_wrong_argument_type(self):
        proof = self.save()
        for call in (
            lambda: self.pair.load(OP, self.r, check=allow),
            lambda: self.pair.save(OP, proof, retain=True, check=allow),
            lambda: self.pair.lookup(OP, self.r, retain=True, check=allow),
            lambda: self.pair.load(OP, proof, retain=True, check=allow),
        ):
            with self.assertRaises(TypeError):
                call()
        self.assertEqual(self.count(), 1)

    def test_return_denied_after_commit(self):
        with self.assertRaises(PermissionError):
            self.save(lambda q: q.phase != "release")
        self.assertEqual(self.count(), 1)
        with patch.object(ColdArchive, "write", forbid):
            e = self.pair.lookup(OP, self.r, check=allow)
            self.assertEqual(e, self.save())
            with self.assertRaises(PermissionError):
                self.pair.load(OP, e, check=lambda q: q.phase != "release")

    def test_final_source_check_after_last_callback(self):
        e = self.save()
        changed = False

        def verify(q):
            nonlocal changed
            if q.phase == "release" and not changed:
                path = self.source / self.r.filename
                path.write_bytes(path.read_bytes()[:-1])
                changed = True
            return True

        with self.assertRaises(PreparedError):
            self.pair.load(OP, e, check=verify)

    def test_final_archive_check_after_last_callback(self):
        old = self.path.read_bytes()
        e = self.save()
        changed = False

        def verify(q):
            nonlocal changed
            if q.phase == "release" and not changed:
                self.path.write_bytes(old)
                changed = True
            return True

        with patch.object(ColdArchive, "write", forbid), self.assertRaises(ArchiveMismatch):
            self.pair.load(OP, e, check=verify)
        self.assertEqual(self.count(), 0)

    def test_no_open_transaction_during_callback(self):
        calls = []

        def check(q):
            self.assertIs(type(q), BridgeRequest)
            self.assertEqual(
                (q.operation_id, q.scope, q.prepared, q.archive_id), (OP, SCOPE, self.r, self.cold.store_id)
            )
            calls.append(q)
            for dbfile in (self.path, self.source / "catalog.sqlite"):
                with closing(sqlite3.connect(dbfile, timeout=0)) as db:
                    db.execute("BEGIN EXCLUSIVE")
                    db.rollback()
            return True

        e = self.save(check)
        self.assertEqual({q.phase for q in calls}, {"access", "release"})
        self.assertEqual({q.action for q in calls}, {"save"})
        self.assertTrue(all(q.batch_id == e.archived.batch_id for q in calls))
        for marker in (OP, TEXT, SCOPE.owner, "private-doc-394", "private-source-742"):
            self.assertNotIn(marker, e.archived.batch_id)
            self.assertNotIn(marker, repr((self.pair, e, calls)))

    def test_busy_then_retry(self):
        cold = ColdArchive.open(self.path, SCOPE.namespace, timeout_ms=0)
        pair = bridge(self.p2, cold)
        with closing(sqlite3.connect(self.path, timeout=0)) as db:
            db.execute("BEGIN IMMEDIATE")
            with self.assertRaises(sqlite3.OperationalError):
                pair.save(OP, self.r, retain=True, check=allow)
            self.assertTrue(db.in_transaction)
            db.rollback()
        self.assertEqual(self.count(), 0)
        self.assertEqual(self.save().archived.revision, 1)

    def test_concurrent_idempotent_save(self):
        gate = Barrier(2, timeout=10)

        def run(_):
            gate.wait()
            return self.save()

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(run, (0, 1))
        self.assertEqual(first, second)
        self.assertEqual(self.count(), 1)


if __name__ == "__main__":
    unittest.main()
