"""F04 P4: explicit read-only verification of one complete, ordered P2 and P3 ledger."""

from __future__ import annotations

from dataclasses import dataclass, field

from ._prepared_types import require
from .archive import ArchiveMismatch
from .bounds import _check
from .bridge import ArchiveBridge, ArchiveLink
from .transfer import Scope

__all__ = ["InventoryRequest"]


@dataclass(frozen=True, slots=True, repr=False)
class InventoryRequest:
    """Ask the owner about the entire dedicated scope, even when the expected set is empty."""

    phase: str
    permission: str
    authority_revision: int
    scope: Scope
    prepared_id: str
    archive_id: str
    entries: tuple[tuple[str, ArchiveLink], ...]
    action: str = field(default="verify_inventory", init=False)


def _request(bridge: ArchiveBridge, entries: tuple[tuple[str, ArchiveLink], ...]) -> InventoryRequest:
    """Check caller-held evidence and its order before opening either store."""
    if type(bridge) is not ArchiveBridge or type(entries) is not tuple:
        raise TypeError("an ArchiveBridge and a tuple of (operation_id, ArchiveLink) pairs are required")
    source = bridge.prepared_store._handle
    target = bridge.archive
    _check("max_plans", source.limits.max_plans, len(entries))
    _check("max_batches", target.limits.max_batches, len(entries))
    operations = set()
    for revision, entry in enumerate(entries, 1):
        if type(entry) is not tuple or len(entry) != 2 or type(entry[1]) is not ArchiveLink:
            raise TypeError("each entry must be an (operation_id, ArchiveLink) tuple")
        operation, link = entry
        prepared, archived = link.prepared, link.archived
        require(
            (prepared.store_id, prepared.scope_id, prepared.operation_key, prepared.revision)
            == (source.store_id, source.scope_id, source.key(operation), revision)
            and operation not in operations,
            "wrong prepared ledger, operation or order",
        )
        operations.add(operation)
        if (archived.store_id, archived.namespace, archived.revision) != (
            target.store_id,
            source.scope.namespace,
            revision,
        ):
            raise ArchiveMismatch("wrong archive ledger or order")
    return InventoryRequest(
        "access",
        "read_prepared_inventory",
        bridge._revision(),
        source.scope,
        source.store_id,
        target.store_id,
        entries,
    )
