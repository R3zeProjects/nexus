"""Opt-in F04 S08-P3. Verify and archive a whole prepared plan, not external deliveries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import astuple, dataclass, field, replace

from ._archive_types import check_store, guard, permission
from ._prepared_types import permit, require
from .archive import ArchiveMismatch, ArchiveReceipt, ColdArchive
from .prepared import PreparedReceipt, PreparedRequest, PreparedStore
from .transfer import Scope, TransferPlan

__all__ = ["ArchiveBridge", "ArchiveLink", "BridgeRequest"]


def _batch(prepared: PreparedReceipt, namespace: str, archive_id: str) -> str:
    return "f04-p3:" + guard("prepared-archive-v1", namespace, archive_id, *astuple(prepared))


@dataclass(frozen=True, slots=True, repr=False)
class ArchiveLink:
    """Evidence for a particular pair of receipts; not a grant or an assertion of freshness."""

    prepared: PreparedReceipt
    archived: ArchiveReceipt

    def __post_init__(self):
        if type(self.prepared) is not PreparedReceipt or type(self.archived) is not ArchiveReceipt:
            raise TypeError("both exact receipts required")
        a = self.archived
        if a.batch_id != _batch(self.prepared, a.namespace, a.store_id):
            raise ArchiveMismatch("receipts describe different transfers")


@dataclass(frozen=True, slots=True, repr=False)
class BridgeRequest:
    """Authorize this operation on *all* original inputs, including suppressed positions."""

    action: str
    phase: str
    permission: str
    authority_revision: int
    scope: Scope
    operation_id: str
    prepared: PreparedReceipt
    archive_id: str
    batch_id: str


_Check = Callable[[BridgeRequest], bool]


@dataclass(frozen=True, slots=True, repr=False)
class ArchiveBridge:
    """One trusted pair. Hold the owner's authorization lease until the result is consumed."""

    prepared_store: PreparedStore
    archive: ColdArchive
    expected_archive_id: str = field(kw_only=True)
    authority_revision: Callable[[], int] = field(kw_only=True)

    def __post_init__(self):
        if type(self.prepared_store) is not PreparedStore or type(self.archive) is not ColdArchive:
            raise TypeError("PreparedStore and ColdArchive required")
        if not callable(self.authority_revision):
            raise TypeError("a common authorization revision is required")
        check_store(self.expected_archive_id)
        scope = self.prepared_store._handle.scope
        if (self.archive.store_id, self.archive.namespace) != (self.expected_archive_id, scope.namespace):
            raise ArchiveMismatch("unexpected archive generation or namespace")

    def _revision(self):
        revision = self.authority_revision()
        if type(revision) is not int:
            raise TypeError("authority revision must be an integer")
        if revision < 0:
            raise ValueError("negative authority revision")
        return revision

    def _same_authority(self, query):
        if self._revision() != query.authority_revision:
            raise PermissionError("authority changed during transfer")

    def _authorize(self, query, check):
        permit(check, query)
        permit(check, replace(query, permission="read_archive"))
        if query.action == "save":
            permit(check, replace(query, permission="retain_archive"))
        self._same_authority(query)

    def _observe(self, query, *, save=False):
        # No policy decision callbacks here; only the owner's read-only revision probe.
        approved = PreparedRequest(
            "load", query.prepared.store_id, query.scope, query.operation_id, query.prepared.plan_digest
        )
        plan = self.prepared_store.load(
            query.operation_id, query.prepared, check=lambda request: request == approved
        )
        self._same_authority(query)
        a = self.archive
        r = a.lookup(query.batch_id, allowed=True)
        if r is None and save:
            self._same_authority(query)
            r = a.write(query.batch_id, plan.snapshot, retain=True)
        if r is None:
            return None, plan
        evidence = ArchiveLink(query.prepared, r)
        self._same_authority(query)
        if a.load(r, allowed=True) != plan.snapshot:
            raise ArchiveMismatch("different archived originals or positions")
        return evidence, plan

    def _run(self, action, op, prepared, check, expected=None):
        if type(prepared) is not PreparedReceipt:
            raise TypeError("PreparedReceipt required")
        h = self.prepared_store._handle
        require(
            (prepared.store_id, prepared.scope_id, prepared.operation_key)
            == (h.store_id, h.scope_id, h.key(op)),
            "wrong prepared operation or generation",
        )
        target = self.expected_archive_id
        name = _batch(prepared, h.scope.namespace, target)
        if expected is not None and expected.archived.batch_id != name:
            raise ArchiveMismatch("foreign archive receipt")
        query = BridgeRequest(
            action, "access", "read_prepared", self._revision(), h.scope, op, prepared, target, name
        )
        self._authorize(query, check)
        link = self._observe(query, save=action == "save")[0]
        if expected is not None and link != expected:
            raise ArchiveMismatch("previously confirmed archive receipt is unavailable")
        self._authorize(replace(query, phase="release"), check)
        # Re-open both copies after the last external decision, never re-send.
        actual, plan = self._observe(query)
        if link != actual:
            raise ArchiveMismatch("archive receipt changed during authorization")
        self._same_authority(query)
        return actual, plan

    def save(
        self, operation_id: str, prepared: PreparedReceipt, *, check: _Check, retain: bool = False
    ) -> ArchiveLink:
        """Explicit retention. After a lost reply, lookup or retry the same preparation."""
        permission(retain)
        evidence, _ = self._run("save", operation_id, prepared, check)
        if evidence is None:
            raise ArchiveMismatch("archive receipt missing after save")
        return evidence

    def lookup(self, operation_id: str, prepared: PreparedReceipt, *, check: _Check) -> ArchiveLink | None:
        """No retention. None means a verified preparation but no matching archive batch."""
        return self._run("lookup", operation_id, prepared, check)[0]

    def load(self, operation_id: str, link: ArchiveLink, *, check: _Check) -> TransferPlan:
        """Read the exact plan after checking both current stores. Never repair on read."""
        if type(link) is not ArchiveLink:
            raise TypeError("ArchiveLink required")
        return self._run("load", operation_id, link.prepared, check, expected=link)[1]
