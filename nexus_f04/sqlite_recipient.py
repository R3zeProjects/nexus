"""Opt-in local SQLite inbox for one named S08 recipient.

It stores the actual payload and its own receipt. It is not a network route,
authorization engine, retry scheduler, or an exactly-once transport.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from secrets import token_hex

from ._archive_types import guard
from ._document_types import _label, _number
from .batch import Link
from .bounds import DEFAULT, _check
from .delivery import Delivery, DeliveryAck, DeliveryMismatch, _connect_existing, _new_sqlite_file
from .transfer import Outcome

__all__ = ["SQLiteRecipient", "RevocationAck"]


@dataclass(frozen=True, slots=True, repr=False)
class RevocationAck:
    """Recipient confirmation of logical deletion. Never claims physical disk erasure."""

    delivery_id: str
    recipient: str
    revocation_id: str
    logical_removed: bool
    physical_erasure_proven: bool = False

    def __post_init__(self):
        _label("delivery_id", self.delivery_id, 128)
        _label("recipient", self.recipient, 128)
        _label("revocation_id", self.revocation_id, 128)
        if type(self.logical_removed) is not bool:
            raise TypeError("expected bool logical_removed")
        if self.physical_erasure_proven is not False:
            raise ValueError("logical SQLite deletion never proves physical erasure")


@dataclass(frozen=True, slots=True, repr=False)
class SQLiteRecipient:
    """One local inbox, bound to an owner-pinned generation and recipient."""

    path: Path
    recipient: str
    inbox_id: str = field(kw_only=True)

    def __post_init__(self):
        _label("recipient", self.recipient, 128)
        _label("inbox_id", self.inbox_id, 128)
        object.__setattr__(self, "path", Path(self.path).absolute())

    def _binding(self, db) -> None:
        actual = db.execute("SELECT id, recipient FROM inbox LIMIT 2").fetchall()
        if actual != [(self.inbox_id, self.recipient)]:
            raise DeliveryMismatch("wrong recipient inbox or generation")

    @classmethod
    def create(
        cls, path: str | Path, recipient: str, *, inbox_id: str, retain: bool = False,
    ) -> SQLiteRecipient:
        """Create a new inbox only after explicit consent to retain its payloads."""
        if type(retain) is not bool:
            raise TypeError("expected explicit retention decision")
        if not retain:
            raise PermissionError("recipient payload retention not authorized")
        sink = cls(path, recipient, inbox_id=inbox_id)
        _new_sqlite_file(sink.path)
        with _connect_existing(sink.path, write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE inbox (id TEXT PRIMARY KEY NOT NULL, recipient TEXT NOT NULL)")
            db.execute("INSERT INTO inbox VALUES (?, ?)", (sink.inbox_id, sink.recipient))
            db.execute(
                "CREATE TABLE received (delivery_id TEXT PRIMARY KEY NOT NULL, "
                "fingerprint TEXT NOT NULL, ordinal INTEGER NOT NULL, position INTEGER NOT NULL, "
                "body BLOB NOT NULL, receipt TEXT NOT NULL UNIQUE, seal TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE revocations (delivery_id TEXT PRIMARY KEY NOT NULL, "
                "revocation_id TEXT NOT NULL, seal TEXT NOT NULL)"
            )
        return cls.open(sink.path, sink.recipient, inbox_id=sink.inbox_id)

    @classmethod
    def open(cls, path: str | Path, recipient: str, *, inbox_id: str) -> SQLiteRecipient:
        """Require the caller's known generation, never silently create an inbox."""
        sink = cls(path, recipient, inbox_id=inbox_id)
        with _connect_existing(sink.path, write=False) as db, db:
            db.execute("BEGIN")
            sink._binding(db)
        return sink

    def _expected(self, delivery: Delivery) -> tuple[str, int, int, bytes]:
        if type(delivery) is not Delivery:
            raise TypeError("expected a Delivery from the selected journal entry")
        if delivery.recipient != self.recipient:
            raise DeliveryMismatch("delivery belongs to another recipient")
        task = delivery.task
        if type(task.link) is not Link or type(task.payload) is not str:
            raise TypeError("expected an exact task link and payload")
        _number("task position", task.position, 0, DEFAULT.max_windows - 1)
        _check("payload_chars", DEFAULT.max_window_chars, len(task.payload))
        body = task.payload.encode("utf-8")
        _check("payload_bytes", DEFAULT.max_output_bytes, len(body))
        return task.link.fingerprint, task.link.ordinal, task.position, body

    def _seal(self, delivery_id: str, values: tuple[str, int, int, bytes], receipt: str) -> str:
        fingerprint, ordinal, position, body = values
        return guard(
            "f04-sqlite-receipt-v1", self.inbox_id, self.recipient, delivery_id,
            fingerprint, ordinal, position, sha256(body).hexdigest(), receipt,
        )

    def _observed(
        self, db, delivery_id: str, expected: tuple[str, int, int, bytes],
    ) -> DeliveryAck | None:
        row = db.execute(
            "SELECT fingerprint, ordinal, position, body, receipt, seal "
            "FROM received WHERE delivery_id=?",
            (delivery_id,),
        ).fetchone()
        if row is None:
            return None
        fingerprint, ordinal, position, body, receipt, seal = row
        values = (fingerprint, ordinal, position, body)
        if values != expected or type(receipt) is not str or seal != self._seal(delivery_id, values, receipt):
            raise DeliveryMismatch("stored receipt is not for the exact delivery")
        outcome = Outcome(Link(fingerprint, ordinal), body.decode("utf-8"), "written", receipt)
        return DeliveryAck(delivery_id, self.recipient, outcome)

    def _revocation_seal(self, delivery_id: str, revocation_id: str) -> str:
        return guard("f04-sqlite-revoke-v1", self.inbox_id, self.recipient, delivery_id, revocation_id)

    def _has_revocations_table(self, db) -> bool:
        row = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='revocations'"
        ).fetchone()
        return row is not None

    def receive(self, delivery: Delivery) -> DeliveryAck:
        """Persist the exact item once per inbox/key, then return the read-back receipt."""
        expected = self._expected(delivery)
        key = delivery.delivery_id
        with _connect_existing(self.path, write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._binding(db)
            if self._has_revocations_table(db):
                rev = db.execute(
                    "SELECT revocation_id FROM revocations WHERE delivery_id=?", (key,)
                ).fetchone()
                if rev is not None:
                    raise PermissionError("delivery revoked at recipient")
            previous = self._observed(db, key, expected)
            if previous is None:
                receipt = token_hex(16)
                db.execute(
                    "INSERT INTO received VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (key, *expected, receipt, self._seal(key, expected, receipt)),
                )
            else:
                receipt = previous.outcome.receipt_id

        # A confirmation is derived from the committed recipient row, never from
        # the caller's proposed payload alone. Failed read-back is ambiguous.
        with _connect_existing(self.path, write=False) as db, db:
            db.execute("BEGIN")
            self._binding(db)
            result = self._observed(db, key, expected)
        if result is None or result.outcome.receipt_id != receipt:
            raise DeliveryMismatch("recipient receipt unavailable after commit; delivery is uncertain")
        return result

    def revoke(self, delivery_id: str, *, revocation_id: str) -> RevocationAck:
        """Logically delete one received delivery and block future replays of its key.

        Does NOT prove physical erasure of disk blocks, SQLite freelist pages, or backups.
        """
        _label("delivery_id", delivery_id, 128)
        _label("revocation_id", revocation_id, 128)
        seal = self._revocation_seal(delivery_id, revocation_id)
        removed = False
        with _connect_existing(self.path, write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._binding(db)
            db.execute(
                "CREATE TABLE IF NOT EXISTS revocations (delivery_id TEXT PRIMARY KEY NOT NULL, "
                "revocation_id TEXT NOT NULL, seal TEXT NOT NULL)"
            )
            existing = db.execute(
                "SELECT revocation_id, seal FROM revocations WHERE delivery_id=?",
                (delivery_id,),
            ).fetchone()
            if existing is not None:
                if existing != (revocation_id, seal):
                    raise DeliveryMismatch("conflicting revocation record")
            else:
                cur = db.execute("DELETE FROM received WHERE delivery_id=?", (delivery_id,))
                removed = cur.rowcount > 0
                db.execute(
                    "INSERT INTO revocations VALUES (?, ?, ?)",
                    (delivery_id, revocation_id, seal),
                )

        with _connect_existing(self.path, write=False) as db, db:
            db.execute("BEGIN")
            self._binding(db)
            still_present = db.execute(
                "SELECT 1 FROM received WHERE delivery_id=?", (delivery_id,)
            ).fetchone()
            recorded = db.execute(
                "SELECT revocation_id, seal FROM revocations WHERE delivery_id=?",
                (delivery_id,),
            ).fetchone()
        if still_present is not None or recorded != (revocation_id, seal):
            raise DeliveryMismatch("revocation verification failed after commit")
        return RevocationAck(
            delivery_id=delivery_id,
            recipient=self.recipient,
            revocation_id=revocation_id,
            logical_removed=removed,
            physical_erasure_proven=False,
        )
