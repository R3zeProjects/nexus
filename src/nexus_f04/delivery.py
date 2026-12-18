"""Optional S08 local acknowledgement journal, not a network dispatcher."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import astuple, dataclass, field, replace
from pathlib import Path
import os
import sqlite3
import stat

from ._archive_types import guard
from ._document_types import _label
from ._prepared_types import permit
from .bounds import _check
from .bridge import ArchiveBridge, ArchiveLink
from .transfer import Outcome, Task

__all__ = [
    "Delivery", "DeliveryAck", "DeliveryEntry", "DeliveryJournal", "DeliveryMismatch", "DeliveryRequest",
    "LocalRecipient",
]


class DeliveryMismatch(ValueError):
    """The journal, sender context, or recipient acknowledgement disagrees."""


def _new_sqlite_file(path: Path) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)


def _connect_existing(path: Path, *, write: bool):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise DeliveryMismatch("expected a regular SQLite file")
    mode = "rw" if write else "ro"
    return closing(sqlite3.connect(path.as_uri() + f"?mode={mode}", uri=True))


@dataclass(frozen=True, slots=True, repr=False)
class DeliveryEntry:
    """One exact caller-held P3 link, not an inventory or an authorization."""

    operation_id: str
    link: ArchiveLink

    def __post_init__(self):
        _label("operation_id", self.operation_id, 128)
        if type(self.link) is not ArchiveLink:
            raise TypeError("expected an independently retained ArchiveLink")


@dataclass(frozen=True, slots=True, repr=False)
class Delivery:
    """The exact P1 payload and stable key that a recipient can make idempotent."""

    recipient: str
    delivery_id: str
    task: Task

    def __post_init__(self):
        _label("recipient", self.recipient, 128)
        _label("delivery_id", self.delivery_id, 128)
        if type(self.task) is not Task:
            raise TypeError("expected the exact P1 Task")


@dataclass(frozen=True, slots=True, repr=False)
class DeliveryAck:
    """Observed receiver and delivery ID, with its exact P1 outcome."""

    delivery_id: str
    recipient: str
    outcome: Outcome

    def __post_init__(self):
        _label("delivery_id", self.delivery_id, 128)
        _label("recipient", self.recipient, 128)
        if type(self.outcome) is not Outcome:
            raise TypeError("expected an independently observed Outcome")


@dataclass(frozen=True, slots=True, repr=False)
class LocalRecipient:
    """Trusted in-process handler bound to one recipient; no transport, retry or synthetic ACK."""

    recipient: str
    receive: Callable[[Delivery], DeliveryAck]

    def __post_init__(self):
        _label("recipient", self.recipient, 128)
        if not callable(self.receive):
            raise TypeError("expected a local receiver")

    def __call__(self, delivery: Delivery) -> DeliveryAck:
        if type(delivery) is not Delivery or type(delivery.task) is not Task:
            raise TypeError("expected a delivery with its exact task")
        if delivery.recipient != self.recipient:
            raise DeliveryMismatch("wrong local recipient")
        ack = self.receive(delivery)
        if type(ack) is not DeliveryAck:
            raise TypeError("expected an independently observed DeliveryAck")
        if (
            ack.delivery_id != delivery.delivery_id
            or ack.recipient != self.recipient
            or ack.outcome.link != delivery.task.link
            or ack.outcome.payload != delivery.task.payload
        ):
            raise DeliveryMismatch("recipient did not confirm the selected delivery exactly")
        return ack


@dataclass(frozen=True, slots=True, repr=False)
class DeliveryRequest:
    """The owner decides whether this recipient may participate at this revision."""

    action: str
    phase: str
    authority_revision: int
    entry: DeliveryEntry
    recipient: str


@dataclass(frozen=True, slots=True, repr=False)
class DeliveryJournal:
    """One local journal per trusted archive entry and ordered recipient list.

    The caller owns an access-controlled directory and a lease covering all
    reads and delivery rights, held until results are consumed. A durable ACK
    avoids redispatch; lost replies still require idempotency at the recipient.
    """

    path: Path
    bridge: ArchiveBridge
    entry: DeliveryEntry
    recipients: tuple[str, ...]
    journal_id: str = field(kw_only=True)

    def __post_init__(self):
        if type(self.bridge) is not ArchiveBridge or type(self.entry) is not DeliveryEntry:
            raise TypeError("expected an archive bridge and exact transfer entry")
        if type(self.recipients) is not tuple or not self.recipients:
            raise TypeError("expected a nonempty recipient tuple")
        _check("recipient_count", 128, len(self.recipients))
        for name in self.recipients:
            _label("recipient", name, 128)
        if len(set(self.recipients)) != len(self.recipients):
            raise DeliveryMismatch("duplicate recipient")
        _label("journal_id", self.journal_id, 128)
        object.__setattr__(self, "path", Path(self.path).absolute())

    def _binding(self):
        return guard(
            "f04-delivery-journal-v1", self.journal_id, self.entry.operation_id,
            *astuple(self.entry.link.prepared), *astuple(self.entry.link.archived), *self.recipients,
        )

    def _deliveries(self, plan):
        _check("delivery_count", 100_000, len(plan.tasks) * len(self.recipients))
        binding = self._binding()
        return tuple(
            Delivery(recipient, guard("f04-delivery-v1", binding, recipient, task.link.fingerprint, task.link.ordinal), task)
            for recipient in self.recipients
            for task in plan.tasks
        )

    def _revision(self):
        revision = self.bridge.authority_revision()
        if type(revision) is not int:
            raise TypeError("authority revision must be an integer")
        if revision < 0:
            raise ValueError("negative authority revision")
        return revision

    def _same(self, revision):
        if self._revision() != revision:
            raise PermissionError("authority changed during delivery")

    def _authorized(self, action, check_archive, check_recipient, *, revision=None):
        if revision is None:
            revision = self._revision()
        requests = tuple(DeliveryRequest(action, "access", revision, self.entry, r) for r in self.recipients)
        for q in requests:
            self._same(revision)
            permit(check_recipient, q)

        def check(q):
            self._same(revision)
            if q.authority_revision != revision:
                raise PermissionError("archive read uses another authority revision")
            return check_archive(q)

        # P3 already verifies both exact copies for this caller-pinned entry.
        # This is not a request about the complete P4 inventory.
        op, link = self.entry.operation_id, self.entry.link
        plan = self.bridge.load(op, link, check=check)
        for q in requests:
            self._same(revision)
            permit(check_recipient, replace(q, phase="release"))
        self._same(revision)
        # Re-read after the last recipient callback. Access/release decisions of
        # the bridge are still bound to the same owner revision.
        actual = self.bridge.load(op, link, check=check)
        if plan != actual:
            raise DeliveryMismatch("prepared delivery changed during authorization")
        self._same(revision)
        return revision, self._deliveries(actual)

    @classmethod
    def create(
        cls, path, bridge, entry, recipients, *, journal_id, retain=False,
        check_archive, check_recipient,
    ):
        """Create a fresh journal only with explicit retention permission."""
        if type(retain) is not bool:
            raise TypeError("expected explicit retention decision")
        if not retain:
            raise PermissionError("journal retention not authorized")
        obj = cls(path, bridge, entry, recipients, journal_id=journal_id)
        revision, _ = obj._authorized("create", check_archive, check_recipient)
        obj._same(revision)
        _new_sqlite_file(obj.path)
        with _connect_existing(obj.path, write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE binding (id TEXT PRIMARY KEY NOT NULL)")
            db.execute("INSERT INTO binding VALUES (?)", (obj._binding(),))
            db.execute(
                "CREATE TABLE acks (delivery TEXT PRIMARY KEY NOT NULL, "
                "recipient TEXT NOT NULL, receipt TEXT NOT NULL, status TEXT NOT NULL, "
                "UNIQUE(recipient, receipt))"
            )
            obj._same(revision)
        obj._same(revision)
        return obj

    def _read(self, db, deliveries):
        if db.execute("SELECT id FROM binding LIMIT 2").fetchall() != [(self._binding(),)]:
            raise DeliveryMismatch("wrong journal generation or delivery roster")
        known = {d.delivery_id: d for d in deliveries}
        rows = {}
        receipts = set()
        for key, recipient, receipt, status in db.execute("SELECT delivery, recipient, receipt, status FROM acks"):
            d = known.get(key)
            if d is None or d.recipient != recipient or key in rows or (recipient, receipt) in receipts:
                raise DeliveryMismatch("unrecognized or duplicate acknowledgement")
            Outcome(d.task.link, d.task.payload, status, receipt)
            rows[key] = (recipient, receipt, status)
            receipts.add((recipient, receipt))
        return rows

    def pending(self, *, check_archive: Callable, check_recipient: Callable) -> tuple[Delivery, ...]:
        """Resume from the journal, skipping only committed, matching acknowledgements."""
        return self._pending("pending", check_archive, check_recipient)[1]

    def _pending(self, action, check_archive, check_recipient):
        revision, deliveries = self._authorized(action, check_archive, check_recipient)
        with _connect_existing(self.path, write=False) as db, db:
            db.execute("BEGIN")
            acknowledged = self._read(db, deliveries)
        result = tuple(d for d in deliveries if d.delivery_id not in acknowledged)
        self._same(revision)
        return revision, result

    def dispatch_one(
        self,
        recipient: str,
        *,
        target: LocalRecipient,
        check_archive: Callable,
        check_recipient: Callable,
    ) -> DeliveryAck | None:
        """Call one named local handler once. None means this recipient has no pending tasks.

        The caller holds the shared authority lease through the entire operation.
        A lost acknowledgement requires an idempotent recipient, not an automatic retry.
        """
        _label("recipient", recipient, 128)
        if type(target) is not LocalRecipient:
            raise TypeError("expected an explicitly bound LocalRecipient")
        if recipient != target.recipient or recipient not in self.recipients:
            raise DeliveryMismatch("wrong or unknown local recipient")

        revision, pending = self._pending("dispatch", check_archive, check_recipient)
        selected = next((item for item in pending if item.recipient == recipient), None)
        self._same(revision)
        if selected is None:
            return None

        # No journal transaction spans receiver code. Re-check the original revision
        # and both archive copies before even an identical acknowledgement is accepted.
        observed = target(selected)
        self._same(revision)
        self._record(observed, check_archive, check_recipient, revision=revision)
        return observed

    def dispatch_all(
        self,
        targets: dict[str, LocalRecipient],
        *,
        check_archive: Callable,
        check_recipient: Callable,
    ) -> tuple[DeliveryAck, ...]:
        """Deliver all pending tasks across every configured recipient in order.

        Each recipient receives its own delivery and durable receipt independently.
        If a recipient fails or authority changes mid-run, prior committed receipts
        remain durable and a subsequent call resumes strictly from pending items.
        """
        if type(targets) is not dict:
            raise TypeError("expected a recipient-to-LocalRecipient mapping")
        if set(targets.keys()) != set(self.recipients):
            raise DeliveryMismatch("targets must match the exact journal recipient roster")
        for name, target in targets.items():
            if type(target) is not LocalRecipient or target.recipient != name:
                raise DeliveryMismatch("mismatched LocalRecipient in targets")

        confirmed: list[DeliveryAck] = []
        for recipient in self.recipients:
            target = targets[recipient]
            while True:
                ack = self.dispatch_one(
                    recipient,
                    target=target,
                    check_archive=check_archive,
                    check_recipient=check_recipient,
                )
                if ack is None:
                    break
                confirmed.append(ack)
        return tuple(confirmed)

    def acknowledged(self, *, check_archive: Callable, check_recipient: Callable) -> tuple[DeliveryAck, ...]:
        """Return all committed acknowledgements with verified payloads and receipts."""
        revision, deliveries = self._authorized("acknowledged", check_archive, check_recipient)
        by_id = {d.delivery_id: d for d in deliveries}
        with _connect_existing(self.path, write=False) as db, db:
            db.execute("BEGIN")
            rows = self._read(db, deliveries)
        result = tuple(
            DeliveryAck(
                key,
                rec,
                Outcome(by_id[key].task.link, by_id[key].task.payload, status, receipt),
            )
            for key, (rec, receipt, status) in rows.items()
        )
        self._same(revision)
        return result

    def acknowledge(self, ack: DeliveryAck, *, check_archive, check_recipient) -> bool:
        """Record one independently observed outcome; False is an identical replay."""
        return self._record(ack, check_archive, check_recipient)

    def _record(self, ack, check_archive, check_recipient, *, revision=None):
        if type(ack) is not DeliveryAck:
            raise TypeError("expected an independently observed DeliveryAck")
        delivery_id, observed = ack.delivery_id, ack.outcome
        revision, deliveries = self._authorized("acknowledge", check_archive, check_recipient, revision=revision)
        match = next((d for d in deliveries if d.delivery_id == delivery_id), None)
        if match is None or (match.recipient, match.task.link, match.task.payload) != (
            ack.recipient, observed.link, observed.payload
        ):
            raise DeliveryMismatch("wrong delivery or inexact observed payload")
        row = (match.recipient, observed.receipt_id, observed.status)
        with _connect_existing(self.path, write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            rows = self._read(db, deliveries)
            old = rows.get(delivery_id)
            if old is not None and old != row:
                raise DeliveryMismatch("conflicting acknowledgement")
            if old is None:
                if any(old[:2] == row[:2] for old in rows.values()):
                    raise DeliveryMismatch("reused recipient receipt")
                db.execute("INSERT INTO acks VALUES (?, ?, ?, ?)", (delivery_id, *row))
            self._same(revision)
        self._same(revision)
        return old is None
