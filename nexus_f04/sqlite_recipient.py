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

__all__ = ["SQLiteRecipient"]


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

    def receive(self, delivery: Delivery) -> DeliveryAck:
        """Persist the exact item once per inbox/key, then return the read-back receipt."""
        expected = self._expected(delivery)
        key = delivery.delivery_id
        with _connect_existing(self.path, write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._binding(db)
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
