"""Public selected-entry S08 journal on the official P3, not the old verify_set."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nexus_f04.archive import ColdArchive
from nexus_f04.bridge import ArchiveBridge
from nexus_f04.delivery import DeliveryAck, DeliveryEntry, DeliveryJournal, DeliveryMismatch
from nexus_f04.documents import Key, Material
from nexus_f04.prepared import PreparedStore
from nexus_f04.transfer import Omission, Outcome, Scope, TransferPlan


class LocalJournalTest(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.scope = Scope("demo", "owner", "generation", "policy")
        self.prepare = PreparedStore.create(self.root / "plans", self.scope)
        self.archive = ColdArchive.create(self.root / "archive.db", self.scope.namespace)
        self.revision = 8
        self.bridge = ArchiveBridge(
            self.prepare, self.archive, expected_archive_id=self.archive.store_id,
            authority_revision=lambda: self.revision,
        )
        self.body = "  Синяя линия 🌒\r\nСиний\x00 e\u0301  "
        page = Material(Key("demo", "owner", "doc", 1), "source", self.body)
        complete = TransferPlan(self.scope, "work", (page, page, page))
        self.plan = complete.omit((Omission(complete.parts[0].key, "omit-proof"),))
        self.p3_requests = []

        def accept_archive(q):
            if getattr(q, "action", None) == "load" and hasattr(q, "authority_revision"):
                self.p3_requests.append((q.action, q.phase, q.permission, q.operation_id, q.authority_revision))
            return q.scope == self.scope

        self.rights = {"check_archive": accept_archive, "check_recipient": lambda q: True}
        receipt = self.prepare.prepare(self.plan, retain=True, check=accept_archive)
        link = self.bridge.save("work", receipt, retain=True, check=accept_archive)
        self.entry = DeliveryEntry("work", link)
        self.recipients = ("processor-a", "processor-b")
        self.path = self.root / "delivery.db"

    def journal(self):
        return DeliveryJournal.create(
            self.path, self.bridge, self.entry, self.recipients, journal_id="journal-instance", retain=True,
            **self.rights,
        )

    def reopen(self):
        return DeliveryJournal(
            self.path, self.bridge, self.entry, self.recipients, journal_id="journal-instance",
        )

    @staticmethod
    def outcome(d, receipt="receipt"):
        return DeliveryAck(d.delivery_id, d.recipient, Outcome(d.task.link, d.task.payload, "written", receipt))

    def test_exact_p3_load_no_unaccepted_verify_set(self):
        all_pending = self.journal().pending(**self.rights)
        self.assertEqual(len(all_pending), 4)
        self.assertEqual({d.task.payload for d in all_pending}, {self.body})
        self.assertTrue(self.p3_requests)
        self.assertEqual({r[1] for r in self.p3_requests}, {"access", "release"})
        self.assertEqual({r[2] for r in self.p3_requests}, {"read_prepared", "read_archive"})
        self.assertEqual({r[0] for r in self.p3_requests}, {"load"})
        self.assertEqual({(r[3], r[4]) for r in self.p3_requests}, {("work", 8)})
        self.assertNotEqual(all_pending[0].delivery_id, all_pending[2].delivery_id)
        self.assertEqual(all_pending[0].task, all_pending[2].task)

    def test_bound_receipt_restores_and_never_adopts_another_roster(self):
        journal = self.journal()
        first, *rest = journal.pending(**self.rights)
        o = self.outcome(first)
        self.assertTrue(journal.acknowledge(o, **self.rights))
        self.assertFalse(self.reopen().acknowledge(o, **self.rights))
        self.assertEqual(self.reopen().pending(**self.rights), tuple(rest))
        for modified in (replace(journal, journal_id="other"), replace(journal, recipients=self.recipients[::-1])):
            with self.assertRaises(DeliveryMismatch):
                modified.pending(**self.rights)
        with self.assertRaises(DeliveryMismatch):
            journal.acknowledge(replace(o, outcome=replace(o.outcome, payload="wrong")), **self.rights)

    def test_no_retain_or_new_revision_fails_closed(self):
        with self.assertRaises(PermissionError):
            DeliveryJournal.create(
                self.path, self.bridge, self.entry, self.recipients, journal_id="journal-instance",
                **self.rights,
            )
        self.assertFalse(self.path.exists())
        with self.assertRaises(FileNotFoundError):
            self.reopen().pending(**self.rights)
        self.assertFalse(self.path.exists())
        journal = self.journal()
        before = journal.pending(**self.rights)

        def revoke(q):
            if q.recipient == "processor-b" and q.phase == "release":
                self.revision += 1
            return True

        with self.assertRaises(PermissionError):
            journal.acknowledge(self.outcome(before[0]), **{**self.rights, "check_recipient": revoke})
        self.assertEqual(self.reopen().pending(**self.rights), before)


if __name__ == "__main__":
    unittest.main()
