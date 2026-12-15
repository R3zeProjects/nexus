"""F04 S06: independent handles, transaction boundaries and ordinary rollback failures."""

import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from nexus_f04.archive import ArchiveFormatError, ArchiveMismatch, ColdArchive
from nexus_f04.documents import Key, Material, Snapshot
from nexus_f04.intents import IntentStore, Origin


def allow(_):
    return True


class IntentRecovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "active.db"
        self.cold = ColdArchive.create(self.root / "c.db", "ns")
        snapshot = Snapshot(
            tuple(Material(Key("ns", "user", f"doc{i}", 1), "turn", f"always {i}") for i in range(8))
        )
        self.cold.write("batch", snapshot, retain=True)
        self.items = [Origin(r, i + 1, "user") for i, r in enumerate(snapshot.references)]
        self.store = IntentStore.create(self.path, self.cold, "user", timeout_ms=0)

    def pin(self, n=0):
        return self.store.pin(self.items[n], check=allow, retain=True)

    def reopen(self):
        return IntentStore.open(self.path, self.cold, "user")

    def change(self, sql):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(sql)

    def test_I21_concurrent_equal_and_different(self):
        def run(indices):
            barrier = threading.Barrier(len(indices))

            def worker(index):
                store = self.reopen()
                barrier.wait(timeout=10)
                return store.pin(self.items[index], check=allow, retain=True)

            with ThreadPoolExecutor(max_workers=len(indices)) as pool:
                return list(pool.map(worker, indices))

        self.assertEqual(run([0] * 8), [1] * 8)
        self.assertEqual(sorted(run(range(8))), list(range(1, 9)))
        self.assertEqual(len(self.reopen().list(check=allow)), 8)

    def test_I22_blocked_retry_retains_next_id(self):
        with closing(sqlite3.connect(self.path, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            with self.assertRaises(sqlite3.OperationalError):
                self.pin()
            db.rollback()
        self.assertEqual(self.pin(), 1)

    def test_I23_commit_error_rolls_back_id_and_turn(self):
        connect = sqlite3.connect

        class Failing(sqlite3.Connection):
            def commit(self):
                raise sqlite3.OperationalError("disk is full")

        def broken(*args, **kwargs):
            return connect(*args, **kwargs, factory=Failing)

        with patch("sqlite3.connect", side_effect=broken), self.assertRaises(sqlite3.OperationalError):
            self.store.auto_pin(self.items[0], retain=True, check=allow)
        self.assertEqual(self.reopen().list(check=allow), [])
        self.assertEqual(self.store.auto_pin(self.items[0], retain=True, check=allow), 1)

    def test_I24_recheck_error_rolls_back_clear(self):
        self.pin()
        self.pin(1)
        calls = []

        def check(req):
            if req in calls:
                raise RuntimeError("decision expired")
            calls.append(req)
            return True

        with self.assertRaisesRegex(RuntimeError, "decision expired"):
            self.store.clear(check=check)
        self.assertEqual([x.intent_id for x in self.reopen().list(check=allow)], [2, 1])

    def test_I25_invalid_schema_or_metadata(self):
        self.pin()
        self.change("PRAGMA user_version=9")
        with self.assertRaises(ArchiveFormatError):
            self.reopen()
        with self.assertRaises(ArchiveFormatError):
            self.store.clear(check=allow)
        self.change("PRAGMA user_version=1")
        self.change("UPDATE intent_entries SET priority=9")
        with self.assertRaises(ArchiveFormatError):
            self.store.list(check=allow)
        with self.assertRaises(ArchiveFormatError):
            self.reopen()

    def test_I26_bad_generation_or_store(self):
        self.pin()
        alien = ColdArchive.create(self.root / "second.db", "ns")
        with self.assertRaises(ArchiveMismatch):
            IntentStore.open(self.path, alien, "user")
        other = self.root / "other.db"
        IntentStore.create(other, self.cold, "user")
        other.replace(self.path)
        with self.assertRaises(ArchiveMismatch):
            self.store.list(check=allow)
        self.assertEqual(self.reopen().list(check=allow), [])

    def test_I27_open_and_create_never_overwrite(self):
        self.pin()
        missing = self.root / "gone"
        with self.assertRaises(FileNotFoundError):
            IntentStore.open(missing, self.cold, "user")
        self.assertFalse(missing.exists())
        with self.assertRaises(FileExistsError):
            IntentStore.create(self.path, self.cold, "user")
        with self.assertRaises(ArchiveFormatError):
            IntentStore.open(self.root / "c.db", self.cold, "user")
        self.assertEqual(len(self.reopen().list(check=allow)), 1)

    def test_I28_damaged_archive_never_serves_cached_rule(self):
        self.pin()
        self.assertEqual(len(self.store.list(check=allow)), 1)
        with closing(sqlite3.connect(self.root / "c.db")) as db, db:
            db.execute("UPDATE f04_bodies SET hint='invalid'")
        with self.assertRaises(ArchiveFormatError):
            self.store.list(check=allow)

    def test_I29_rollback_if_query_policy_raises(self):
        self.pin()

        def bad(*_args):
            raise OSError("ranking unavailable")

        with self.assertRaises(OSError):
            self.store.select_for_query("", rank=bad, check=allow)
        self.assertEqual(self.reopen().select_for_query("", check=allow)[0].intent_id, 1)

    def test_I30_batch_verified_once_per_selection(self):
        from nexus_f04 import _archive_records

        for n in range(8):
            self.pin(n)
        with patch.object(_archive_records, "load", wraps=_archive_records.load) as load:
            selected = self.store.select_for_query("", check=allow)
            self.assertEqual([e.intent_id for e in selected], list(range(1, 9)))
            self.assertEqual(load.call_count, 1)
            self.assertEqual(self.store.list(limit=0, check=allow), [])
            self.assertEqual(load.call_count, 1)
            self.assertEqual(self.store.list(limit=1, check=allow), [selected[-1]])
            self.assertEqual(load.call_count, 2)

    def test_I31_deny_before_reading_any_selected_body(self):
        self.pin()
        self.pin(1)
        with patch("nexus_f04._archive_records.load", side_effect=AssertionError):
            with self.assertRaises(PermissionError):
                self.store.list(check=lambda req: req.origin != self.items[1])
            self.assertTrue(self.store.remove(1, check=allow))
            self.assertEqual(self.store.clear(check=allow), 1)
