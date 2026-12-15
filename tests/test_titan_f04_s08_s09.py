"""Opt-in F04 S08 multi-recipient delivery and S09 end-to-end logical revocation."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from nexus_f04.archive import ColdArchive
from nexus_f04.bridge import ArchiveBridge
from nexus_f04.delivery import DeliveryEntry, DeliveryJournal, DeliveryMismatch, LocalRecipient
from nexus_f04.documents import Key, Material
from nexus_f04.prepared import PreparedStore
from nexus_f04.revocation import RevocationJournal
from nexus_f04.sqlite_recipient import RevocationAck, SQLiteRecipient
from nexus_f04.transfer import Scope, TransferPlan


def observed_rows(path: Path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("SELECT delivery_id, body, receipt FROM received ORDER BY delivery_id").fetchall()


class MultiRecipientS08S09Test(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scope = Scope("s08-s09-test", "owner", "generation", "policy")
        self.prepared = PreparedStore.create(self.root / "plans", self.scope)
        self.archive = ColdArchive.create(self.root / "cold.db", self.scope.namespace)
        self.rev = 12
        self.allowed = True
        self.body = "  Точный оригинал S08/S09 \r\n\x00 e\u0301  "
        self.entry_id = "multi-recipient-plan"
        self.names = ("alpha", "beta", "gamma")
        self.journal_path = self.root / "journal.db"
        self.rev_path = self.root / "revocations.db"
        bridge = self._bridge()
        item = Material(Key(self.scope.namespace, "owner", "doc", 1), "source", self.body)
        plan = TransferPlan(self.scope, self.entry_id, (item,))
        stored = self.prepared.prepare(plan, retain=True, check=lambda q: q.scope == self.scope)
        self.link = bridge.save(self.entry_id, stored, retain=True, check=self._rights()["check_archive"])
        DeliveryJournal.create(
            self.journal_path,
            bridge,
            DeliveryEntry(self.entry_id, self.link),
            self.names,
            journal_id="s08-journal",
            retain=True,
            **self._rights(),
        )
        self.sinks = {
            name: SQLiteRecipient.create(
                self.root / f"{name}.db", name, inbox_id=f"inbox-{name}", retain=True
            )
            for name in self.names
        }

    def _rights(self):
        return {
            "check_archive": lambda q: self.allowed and q.scope == self.scope and q.authority_revision == self.rev,
            "check_recipient": lambda q: self.allowed and q.authority_revision == self.rev and q.recipient in self.names,
        }

    def _bridge(self, *, reopen: bool = False):
        prepared, archive = self.prepared, self.archive
        if reopen:
            prepared = PreparedStore.open(self.root / "plans", self.scope, expected_store_id=prepared.store_id)
            archive = ColdArchive.open(self.root / "cold.db", self.scope.namespace)
        return ArchiveBridge(
            prepared,
            archive,
            expected_archive_id=self.archive.store_id,
            authority_revision=lambda: self.rev,
        )

    def _journal(self):
        return DeliveryJournal(
            self.journal_path,
            self._bridge(reopen=True),
            DeliveryEntry(self.entry_id, self.link),
            self.names,
            journal_id="s08-journal",
        )

    def _targets(self):
        return {name: LocalRecipient(name, sink.receive) for name, sink in self.sinks.items()}

    def test_s08_multi_recipient_delivery_crash_resume_and_idempotency(self):
        fail_beta = True
        calls = []

        def flaky_beta(delivery):
            nonlocal fail_beta
            calls.append(delivery.recipient)
            if fail_beta:
                fail_beta = False
                raise RuntimeError("transient recipient fault")
            return self.sinks["beta"].receive(delivery)

        targets = self._targets()
        targets["beta"] = LocalRecipient("beta", flaky_beta)
        with self.assertRaises(RuntimeError):
            self._journal().dispatch_all(targets, **self._rights())

        # alpha succeeded and stays committed; beta and gamma remain pending.
        self.assertEqual(len(observed_rows(self.sinks["alpha"].path)), 1)
        self.assertEqual(len(observed_rows(self.sinks["beta"].path)), 0)
        self.assertEqual(len(observed_rows(self.sinks["gamma"].path)), 0)

        # Resume completes beta and gamma without re-delivering alpha.
        resumed = self._journal().dispatch_all(self._targets(), **self._rights())
        self.assertEqual([ack.recipient for ack in resumed], ["beta", "gamma"])
        self.assertEqual(self._journal().pending(**self._rights()), ())
        self.assertEqual(self._journal().dispatch_all(self._targets(), **self._rights()), ())

        acks = self._journal().acknowledged(**self._rights())
        self.assertEqual(len(acks), 3)
        self.assertEqual(len({ack.outcome.receipt_id for ack in acks}), 3)
        for name in self.names:
            rows = observed_rows(self.sinks[name].path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][1], self.body.encode("utf-8"))

    def test_s08_refuses_late_revocation_and_mismatched_roster(self):
        bad_targets = {"alpha": LocalRecipient("alpha", self.sinks["alpha"].receive)}
        with self.assertRaises(DeliveryMismatch):
            self._journal().dispatch_all(bad_targets, **self._rights())

        def revoke_mid_flight(delivery):
            self.rev += 1
            return self.sinks["alpha"].receive(delivery)

        targets = self._targets()
        targets["alpha"] = LocalRecipient("alpha", revoke_mid_flight)
        with self.assertRaises(PermissionError):
            self._journal().dispatch_all(targets, **self._rights())
        self.assertEqual(len(self._journal().acknowledged(**self._rights())), 0)

    def test_s09_end_to_end_logical_revocation_resume_and_replay_block(self):
        self._journal().dispatch_all(self._targets(), **self._rights())
        acks = self._journal().acknowledged(**self._rights())
        self.assertEqual(len(acks), 3)

        with self.assertRaises(PermissionError):
            RevocationJournal.create(self.rev_path, self._journal(), revocation_id="rev-01")
        rev_journal = RevocationJournal.create(
            self.rev_path, self._journal(), revocation_id="rev-01", retain=True
        )

        # Fail once on gamma to verify partial durability + resume.
        fail_gamma = True

        def revokers():
            def make_revoker(name):
                def _fn(delivery_id, revocation_id):
                    nonlocal fail_gamma
                    if name == "gamma" and fail_gamma:
                        fail_gamma = False
                        raise RuntimeError("gamma unreachable")
                    return self.sinks[name].revoke(delivery_id, revocation_id=revocation_id)
                return _fn
            return {name: make_revoker(name) for name in self.names}

        with self.assertRaises(RuntimeError):
            rev_journal.execute(revokers(), **self._rights())

        # alpha and beta are logically removed; gamma still has row until resume.
        self.assertEqual(observed_rows(self.sinks["alpha"].path), [])
        self.assertEqual(observed_rows(self.sinks["beta"].path), [])
        self.assertEqual(len(observed_rows(self.sinks["gamma"].path)), 1)

        report = rev_journal.execute(revokers(), **self._rights())
        self.assertTrue(report.complete)
        self.assertEqual(report.pending_delivery_ids, ())
        self.assertFalse(report.physical_erasure_proven)
        self.assertEqual(len(report.confirmed), 3)
        for item in report.confirmed:
            self.assertIsInstance(item, RevocationAck)
            self.assertFalse(item.physical_erasure_proven)

        for name in self.names:
            self.assertEqual(observed_rows(self.sinks[name].path), [])

        # Replaying a revoked delivery at a recipient is strictly refused.
        first_ack = acks[0]
        from nexus_f04.delivery import Delivery
        from nexus_f04.transfer import Task

        replayed = Delivery(first_ack.recipient, first_ack.delivery_id, Task(first_ack.outcome.link, 0, self.body))
        with self.assertRaises(PermissionError):
            self.sinks[first_ack.recipient].receive(replayed)

        # Re-running S09 with the same revocation_id is idempotent.
        again = rev_journal.execute(revokers(), **self._rights())
        self.assertTrue(again.complete)
        self.assertFalse(again.physical_erasure_proven)


if __name__ == "__main__":
    unittest.main()
