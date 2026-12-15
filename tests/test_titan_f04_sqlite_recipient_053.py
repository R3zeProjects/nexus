"""Local public SQLite inbox, including split-commit and lost-ACK recovery."""
from contextlib import closing
from dataclasses import replace
import multiprocessing
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from nexus_f04.archive import ColdArchive
from nexus_f04.batch import Link
from nexus_f04.bridge import ArchiveBridge
from nexus_f04.delivery import Delivery, DeliveryEntry, DeliveryJournal, DeliveryMismatch, LocalRecipient
from nexus_f04.documents import Key, Material
from nexus_f04.prepared import PreparedStore
from nexus_f04.sqlite_recipient import SQLiteRecipient
from nexus_f04.transfer import Scope, Task, TransferPlan


def observed_rows(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("SELECT delivery_id, body, receipt FROM received ORDER BY delivery_id").fetchall()


class SQLiteRecipient053Test(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "inbox.db"
        self.body = "  А 🟦\r\n B\x00 e\u0301"
        self.task = Task(Link("a" * 64, 0), 0, self.body)
        self.delivery = Delivery("processor-b", "operation-01", self.task)
        self.inbox = "generation-05"

    def sink(self):
        return SQLiteRecipient.create(self.path, "processor-b", inbox_id=self.inbox, retain=True)

    def test_exact_persisted_bytes_and_independent_receipt_reused_after_reopen(self):
        sink = self.sink()
        one = sink.receive(self.delivery)
        self.assertEqual(one.outcome.payload, self.body)
        self.assertEqual(one.outcome.status, "written")
        self.assertNotEqual(one.delivery_id, one.outcome.receipt_id)
        self.assertEqual(observed_rows(self.path), [(self.delivery.delivery_id, self.body.encode(), one.outcome.receipt_id)])
        reopened = SQLiteRecipient.open(self.path, "processor-b", inbox_id=self.inbox)
        self.assertEqual(reopened.receive(self.delivery), one)
        self.assertEqual(len(observed_rows(self.path)), 1)

    def test_explicit_retention_and_generation_no_adoption_or_creation(self):
        with self.assertRaises(PermissionError):
            SQLiteRecipient.create(self.path, "processor-b", inbox_id=self.inbox)
        self.assertFalse(self.path.exists())
        with self.assertRaises(FileNotFoundError):
            SQLiteRecipient.open(self.path, "processor-b", inbox_id=self.inbox)
        self.assertFalse(self.path.exists())
        sink = self.sink()
        with self.assertRaises(FileExistsError):
            self.sink()
        for recipient, generation in (("processor-a", self.inbox), ("processor-b", "other")):
            with self.subTest(recipient=recipient, generation=generation), self.assertRaises(DeliveryMismatch):
                SQLiteRecipient.open(self.path, recipient, inbox_id=generation)
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            sink.receive(self.delivery)
        self.assertFalse(self.path.exists())

    def test_wrong_recipient_or_mismatched_retry_never_creates_receipt(self):
        sink = self.sink()
        with self.assertRaises(DeliveryMismatch):
            sink.receive(replace(self.delivery, recipient="processor-a"))
        self.assertEqual(observed_rows(self.path), [])
        sink.receive(self.delivery)
        old = observed_rows(self.path)
        for kwargs in ({"payload": self.body.strip()}, {"position": 1}, {"link": Link("b" * 64, 0)}):
            with self.subTest(variant=tuple(kwargs)), self.assertRaises(DeliveryMismatch):
                sink.receive(replace(self.delivery, task=replace(self.task, **kwargs)))
        self.assertEqual(observed_rows(self.path), old)

    def test_tampered_receipt_refused_without_silent_repair(self):
        sink = self.sink()
        sink.receive(self.delivery)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE received SET receipt=?", ("wrong",))
        with self.assertRaises(DeliveryMismatch):
            sink.receive(self.delivery)
        self.assertEqual(observed_rows(self.path)[0][2], "wrong")


class ActualDispatch053Test(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scope = Scope("inbox-test", "owner", "generation", "policy")
        self.prepared = PreparedStore.create(self.root / "plans", self.scope)
        self.archive = ColdArchive.create(self.root / "cold.db", self.scope.namespace)
        self.rev = 8
        self.allowed = True
        self.body = "  Синяя линия 🌒\r\nСиний\x00 e\u0301  "
        self.entry_id = "explicit-local-plan"
        self.names = ("processor-a", "processor-b")
        self.journal_path = self.root / "journal.db"
        bridge = self.bridge()
        item = Material(Key(self.scope.namespace, "owner", "doc", 1), "source", self.body)
        plan = TransferPlan(self.scope, self.entry_id, (item,))
        stored = self.prepared.prepare(plan, retain=True, check=lambda q: q.scope == self.scope)
        self.link = bridge.save(self.entry_id, stored, retain=True, check=self.rights()["check_archive"])
        DeliveryJournal.create(
            self.journal_path, bridge, DeliveryEntry(self.entry_id, self.link), self.names,
            journal_id="journal-instance", retain=True, **self.rights(),
        )
        self.sinks = [SQLiteRecipient.create(
            self.root / f"{n}.db", n, inbox_id=f"inbox-{n}", retain=True,
        ) for n in self.names]

    def rights(self):
        return {
            "check_archive": lambda q: self.allowed and q.scope == self.scope and q.authority_revision == self.rev,
            "check_recipient": lambda q: self.allowed and q.authority_revision == self.rev and q.recipient in self.names,
        }

    def bridge(self, *, reopen=False):
        prepared, archive = self.prepared, self.archive
        if reopen:
            prepared = PreparedStore.open(self.root / "plans", self.scope, expected_store_id=prepared.store_id)
            archive = ColdArchive.open(self.root / "cold.db", self.scope.namespace)
        return ArchiveBridge(prepared, archive, expected_archive_id=self.archive.store_id,
                             authority_revision=lambda: self.rev)

    def reopen(self):
        return DeliveryJournal(
            self.journal_path, self.bridge(reopen=True), DeliveryEntry(self.entry_id, self.link), self.names,
            journal_id="journal-instance",
        )

    def test_actual_payload_lost_ack_revocation_and_idempotent_resume(self):
        a, b = self.sinks
        call_ids = []
        expected = self.reopen().pending(**self.rights())[1]

        def take_then_disconnect(d):
            call_ids.append(d.delivery_id)
            b.receive(d)
            raise RuntimeError("local acknowledgment lost after recipient commit")

        with self.assertRaisesRegex(RuntimeError, "acknowledgment lost"):
            self.reopen().dispatch_one(b.recipient, target=LocalRecipient(b.recipient, take_then_disconnect),
                                       **self.rights())
        first = observed_rows(b.path)
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0][:2], (expected.delivery_id, self.body.encode()))
        self.assertEqual(observed_rows(a.path), [])

        def take_then_revoke(d):
            call_ids.append(d.delivery_id)
            ack = SQLiteRecipient.open(b.path, b.recipient, inbox_id=b.inbox_id).receive(d)
            self.allowed = False
            self.rev += 1
            return ack

        with self.assertRaises(PermissionError):
            self.reopen().dispatch_one(b.recipient, target=LocalRecipient(b.recipient, take_then_revoke),
                                       **self.rights())
        with self.assertRaises(PermissionError):
            self.reopen().pending(**self.rights())
        self.assertEqual(observed_rows(b.path), first)
        self.allowed = True
        self.rev += 1
        self.assertIn(expected, self.reopen().pending(**self.rights()))

        def retry(d):
            call_ids.append(d.delivery_id)
            return SQLiteRecipient.open(b.path, b.recipient, inbox_id=b.inbox_id).receive(d)

        r = self.reopen().dispatch_one(b.recipient, target=LocalRecipient(b.recipient, retry), **self.rights())
        self.assertEqual(call_ids, [expected.delivery_id] * 3)
        self.assertEqual((r.outcome.payload, r.outcome.status, r.outcome.receipt_id),
                         (self.body, "written", first[0][2]))
        self.assertEqual(observed_rows(b.path), first)
        self.assertEqual(observed_rows(a.path), [])
        self.assertIsNone(self.reopen().dispatch_one(b.recipient, target=LocalRecipient(b.recipient, retry),
                                                    **self.rights()))
        self.assertEqual(len(call_ids), 3)
        self.assertEqual([x.recipient for x in self.reopen().pending(**self.rights())], [a.recipient])

    @unittest.skipUnless("fork" in multiprocessing.get_all_start_methods(), "Linux-style fork required")
    def test_abrupt_exit_after_inbox_commit_reopens_same_receipt(self):
        a, b = self.sinks
        expected = self.reopen().pending(**self.rights())[1]

        def crash(d):
            b.receive(d)
            os._exit(79)

        def run():
            self.reopen().dispatch_one(b.recipient, target=LocalRecipient(b.recipient, crash), **self.rights())

        child = multiprocessing.get_context("fork").Process(target=run)
        child.start()
        child.join(timeout=10)
        if child.is_alive():
            child.kill()
            child.join()
            self.fail("fixture child did not exit")
        self.assertEqual(child.exitcode, 79)
        stored = observed_rows(b.path)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0][0], expected.delivery_id)
        self.assertIn(expected, self.reopen().pending(**self.rights()))

        reopened = SQLiteRecipient.open(b.path, b.recipient, inbox_id=b.inbox_id)
        ack = self.reopen().dispatch_one(b.recipient, target=LocalRecipient(b.recipient, reopened.receive),
                                         **self.rights())
        self.assertEqual((ack.delivery_id, ack.outcome.receipt_id), (expected.delivery_id, stored[0][2]))
        self.assertEqual(observed_rows(b.path), stored)
        self.assertEqual(observed_rows(a.path), [])


if __name__ == "__main__":
    unittest.main()
