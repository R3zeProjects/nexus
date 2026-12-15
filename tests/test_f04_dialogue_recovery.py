"""F04 S07: transaction rollback, scope changes, concurrency and origin checks."""

import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from nexus_f04 import _archive_records
from nexus_f04.archive import ArchiveFormatError, ArchiveMismatch, ColdArchive
from nexus_f04.dialogue import DialogueStore, SequenceConflict
from nexus_f04.documents import Key, Material, Snapshot
from nexus_f04.intents import Origin


def grant(_):
    return True


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "d.db"
        self.cold = ColdArchive.create(self.root / "c.db", "ns")
        batch = Snapshot(
            tuple(Material(Key("ns", "owner", str(i), 1), "dialogue", f"We use Device{i}.") for i in range(8))
        )
        self.cold.write("b", batch, retain=True)
        self.origins = tuple(Origin(ref, i, "user") for i, ref in enumerate(batch.references))
        self.store = DialogueStore.create(self.path, self.cold, "owner", timeout_ms=0)

    def reopen(self):
        return DialogueStore.open(self.path, self.cold, "owner")

    def record(self, index=0, seq=1):
        return self.store.record_turn(self.origins[index], sequence=seq, retain=True, check=grant)

    def test_D21_competing_identical_writers(self):
        barrier = threading.Barrier(6)

        def run(_):
            store = self.reopen()
            barrier.wait(timeout=10)
            return store.record_turn(self.origins[0], sequence=10, retain=True, check=grant)

        with ThreadPoolExecutor(max_workers=6) as pool:
            self.assertEqual(list(pool.map(run, range(6))), [1] * 6)
        self.assertEqual(len(self.store.recent_turns(check=grant)), 1)
        with self.assertRaises(SequenceConflict):
            self.record(1, 10)

    def test_D22_blocking_and_retry(self):
        with closing(sqlite3.connect(self.path, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            with self.assertRaises(sqlite3.OperationalError):
                self.record()
            db.rollback()
        self.assertEqual(self.record(), 1)

    def test_D23_failure_before_commit(self):
        original = sqlite3.connect

        class Broken(sqlite3.Connection):
            def commit(self):
                raise sqlite3.OperationalError("disk is full")

        def broken(*args, **kwargs):
            return original(*args, **kwargs, factory=Broken)

        with patch("sqlite3.connect", side_effect=broken), self.assertRaises(sqlite3.OperationalError):
            self.record()
        self.assertEqual(self.reopen().active_topic(check=grant), "")
        self.assertEqual(self.record(1, 1), 1)
        self.assertEqual(self.reopen().active_topic(check=grant), "Device1")

    def test_D24_no_implicit_access(self):
        with self.assertRaises(PermissionError):
            self.store.record_turn(self.origins[0], sequence=1, retain=True)
        with self.assertRaises(PermissionError):
            self.store.record_turn(self.origins[0], sequence=1, check=grant)
        with self.assertRaises(PermissionError):
            self.store.snapshot()
        with self.assertRaises(TypeError):
            self.store.clear(check=lambda _: 1)
        with self.assertRaises(PermissionError):
            self.store.expand_query("What now?", check=lambda _: False)
        self.assertEqual(self.store.recent_turns(check=grant), [])

    def test_D25_denial_before_read_and_before_publication(self):
        self.record()
        self.record(1, 2)
        with (
            patch.object(_archive_records, "load", side_effect=AssertionError),
            self.assertRaises(PermissionError),
        ):
            self.store.snapshot(check=lambda req: req.origin != self.origins[1])
        seen = []

        def transient(req):
            if req in seen:
                raise RuntimeError("expired")
            seen.append(req)
            return True

        with self.assertRaisesRegex(RuntimeError, "expired"):
            self.store.clear(check=transient)
        self.assertEqual(len(self.reopen().recent_turns(check=grant)), 2)

    def test_D26_reopen_wrong_schema_and_damaged_state(self):
        self.record()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE dialogue_info SET guard='broken'")
        with self.assertRaises(ArchiveFormatError):
            self.reopen()
        with self.assertRaises(ArchiveFormatError):
            self.store.clear(check=grant)
        with self.assertRaises(ArchiveFormatError):
            DialogueStore.open(self.root / "c.db", self.cold, "owner")

    def test_D27_replacement_generation_and_missing(self):
        self.record()
        other = self.root / "new.db"
        with self.assertRaises(FileNotFoundError):
            DialogueStore.open(other, self.cold, "owner")
        with self.assertRaises(FileExistsError):
            DialogueStore.create(self.path, self.cold, "owner")
        DialogueStore.create(other, self.cold, "owner")
        other.replace(self.path)
        with self.assertRaises(ArchiveMismatch):
            self.store.recent_turns(check=grant)
        self.assertEqual(self.reopen().active_topic(check=grant), "")

    def test_D28_packet_checked_once_and_no_body_on_clear(self):
        for n in range(8):
            self.record(n, n + 1)
        with patch.object(_archive_records, "load", wraps=_archive_records.load) as load:
            snapshot = self.reopen().snapshot(check=grant)
            self.assertEqual(len(snapshot.recent_turns), 8)
            self.assertEqual(len(snapshot.focus), 8)
            self.assertEqual(load.call_count, 1)
            self.store.clear(check=grant)
            self.assertEqual(load.call_count, 1)

    def test_D29_archive_damage_does_not_leak_old_focus(self):
        self.record()
        self.assertTrue(self.store.active_topic(check=grant))
        with closing(sqlite3.connect(self.root / "c.db")) as db, db:
            db.execute("UPDATE f04_bodies SET hint='invalid'")
        with self.assertRaises(ArchiveFormatError):
            self.reopen().expand_query("Is it online?", check=grant)
