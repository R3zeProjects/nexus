"""Opt-in S09 end-to-end logical revocation across confirmed S08 recipients.

Tracks per-recipient revocation confirmations durably and supports resume after
partial failure. Explicitly reports `physical_erasure_proven=False`: logical
SQLite deletion does not prove physical erasure of disk blocks or external backups.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ._archive_types import guard
from ._document_types import _label
from ._prepared_types import permit
from .delivery import (
    DeliveryJournal,
    DeliveryMismatch,
    DeliveryRequest,
    _connect_existing,
    _new_sqlite_file,
)
from .sqlite_recipient import RevocationAck

__all__ = ["RevocationReport", "RevocationJournal"]


@dataclass(frozen=True, slots=True, repr=False)
class RevocationReport:
    """Observed state of a multi-recipient S09 revocation."""

    revocation_id: str
    confirmed: tuple[RevocationAck, ...]
    pending_delivery_ids: tuple[str, ...]
    complete: bool
    physical_erasure_proven: bool = False

    def __post_init__(self):
        if self.physical_erasure_proven is not False:
            raise ValueError("logical revocation never proves physical erasure")


@dataclass(frozen=True, slots=True, repr=False)
class RevocationJournal:
    """Durable per-recipient S09 revocation tracker bound to one S08 DeliveryJournal."""

    path: Path
    delivery_journal: DeliveryJournal
    revocation_id: str

    def __post_init__(self):
        if type(self.delivery_journal) is not DeliveryJournal:
            raise TypeError("expected a DeliveryJournal")
        _label("revocation_id", self.revocation_id, 128)
        object.__setattr__(self, "path", Path(self.path).absolute())

    def _binding(self) -> str:
        return guard(
            "f04-revocation-journal-v1",
            self.revocation_id,
            self.delivery_journal._binding(),
        )

    @classmethod
    def create(
        cls,
        path: str | Path,
        delivery_journal: DeliveryJournal,
        *,
        revocation_id: str,
        retain: bool = False,
    ) -> RevocationJournal:
        if type(retain) is not bool:
            raise TypeError("expected explicit retention decision")
        if not retain:
            raise PermissionError("revocation journal retention not authorized")
        obj = cls(Path(path), delivery_journal, revocation_id)
        _new_sqlite_file(obj.path)
        with _connect_existing(obj.path, write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE binding (id TEXT PRIMARY KEY NOT NULL)")
            db.execute("INSERT INTO binding VALUES (?)", (obj._binding(),))
            db.execute(
                "CREATE TABLE revoked (delivery_id TEXT PRIMARY KEY NOT NULL, "
                "recipient TEXT NOT NULL, logical_removed INTEGER NOT NULL)"
            )
        return obj

    def _read_confirmed(self, db) -> dict[str, RevocationAck]:
        if db.execute("SELECT id FROM binding LIMIT 2").fetchall() != [(self._binding(),)]:
            raise DeliveryMismatch("wrong revocation journal binding")
        out: dict[str, RevocationAck] = {}
        for delivery_id, recipient, removed in db.execute(
            "SELECT delivery_id, recipient, logical_removed FROM revoked"
        ):
            out[delivery_id] = RevocationAck(
                delivery_id=delivery_id,
                recipient=recipient,
                revocation_id=self.revocation_id,
                logical_removed=bool(removed),
                physical_erasure_proven=False,
            )
        return out

    def execute(
        self,
        revokers: dict[str, Callable[[str, str], RevocationAck]],
        *,
        check_archive: Callable,
        check_recipient: Callable,
    ) -> RevocationReport:
        """Revoke all acknowledged S08 deliveries across all recipients with resume support."""
        if type(revokers) is not dict:
            raise TypeError("expected recipient-to-revoker mapping")
        if set(revokers.keys()) != set(self.delivery_journal.recipients):
            raise DeliveryMismatch("revokers must match the exact journal recipient roster")

        acks = self.delivery_journal.acknowledged(
            check_archive=check_archive,
            check_recipient=check_recipient,
        )
        revision = self.delivery_journal._revision()
        for recipient in self.delivery_journal.recipients:
            self.delivery_journal._same(revision)
            permit(
                check_recipient,
                DeliveryRequest("revoke", "access", revision, self.delivery_journal.entry, recipient),
            )

        with _connect_existing(self.path, write=False) as db, db:
            db.execute("BEGIN")
            confirmed = self._read_confirmed(db)

        for ack in acks:
            if ack.delivery_id in confirmed:
                continue
            self.delivery_journal._same(revision)
            rev_ack = revokers[ack.recipient](ack.delivery_id, self.revocation_id)
            if (
                type(rev_ack) is not RevocationAck
                or rev_ack.delivery_id != ack.delivery_id
                or rev_ack.recipient != ack.recipient
                or rev_ack.revocation_id != self.revocation_id
                or rev_ack.physical_erasure_proven is not False
            ):
                raise DeliveryMismatch("inexact recipient revocation acknowledgement")
            with _connect_existing(self.path, write=True) as db, db:
                db.execute("BEGIN IMMEDIATE")
                current = self._read_confirmed(db)
                if ack.delivery_id not in current:
                    db.execute(
                        "INSERT INTO revoked VALUES (?, ?, ?)",
                        (rev_ack.delivery_id, rev_ack.recipient, int(rev_ack.logical_removed)),
                    )
                confirmed[ack.delivery_id] = rev_ack

        pending = tuple(a.delivery_id for a in acks if a.delivery_id not in confirmed)
        return RevocationReport(
            revocation_id=self.revocation_id,
            confirmed=tuple(confirmed[a.delivery_id] for a in acks if a.delivery_id in confirmed),
            pending_delivery_ids=pending,
            complete=len(pending) == 0,
            physical_erasure_proven=False,
        )
