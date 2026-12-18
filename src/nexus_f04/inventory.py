"""F04 P4: explicit read-only verification of one complete, ordered P2 and P3 ledger."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from . import _archive_io, _archive_records, _prepared_bytes, _prepared_catalog
from ._prepared_types import permit, require
from .archive import ArchiveCounts, ArchiveMismatch
from .bounds import _check
from .bridge import ArchiveBridge, ArchiveLink
from .transfer import Scope

__all__ = ["InventoryRequest", "verify_inventory"]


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


def _observe(bridge: ArchiveBridge, request: InventoryRequest) -> ArchiveCounts:
    """Hold overlapping query-only snapshots; only the owner's revision probe may run here."""
    source = bridge.prepared_store._handle
    target = bridge.archive._handle
    with _prepared_catalog._access(source) as (_, rows):
        require(
            rows == tuple(link.prepared for _, link in request.entries),
            "prepared catalogue does not match the complete inventory",
        )
        require(_prepared_catalog._outstanding(source.path, rows) is None, "pending prepared material")
        bridge._same_authority(request)
        with _archive_io.access(target) as db:
            stats = _archive_records.counts(db, target)
            if stats.batches != len(rows):
                raise ArchiveMismatch("archive batch count differs from the inventory")
            # Count reachable records only in this namespace. Avoid scanning the
            # whole P2 catalogue or recomputing the S04 ledger head per operation.
            positions = 0
            versions = set()
            bodies = set()
            for operation, link in request.entries:
                bridge._same_authority(request)
                raw = _prepared_bytes.get(source.path, link.prepared)
                snapshot = _prepared_bytes.unpack(source.scope, operation, link.prepared, raw).snapshot
                bridge._same_authority(request)
                batch = _archive_records._entry(db, target, link.archived.batch_id)
                if batch != (link.archived, link.prepared.materials):
                    raise ArchiveMismatch("archive receipt does not match the inventory")
                if _archive_records._restore(db, *batch) != snapshot:
                    raise ArchiveMismatch("different archived originals or positions")
                positions += len(snapshot.positions)
                for reference in snapshot.references:
                    versions.add(reference.key)
                    bodies.add(reference.sha256)
            if (positions, len(versions), len(bodies)) != (stats.positions, stats.versions, stats.bodies):
                raise ArchiveMismatch("unreferenced archive records")
            return stats


def verify_inventory(
    bridge: ArchiveBridge,
    entries: tuple[tuple[str, ArchiveLink], ...],
    *,
    check: Callable[[InventoryRequest], bool],
) -> ArchiveCounts:
    """Verify all operations in a dedicated P2 generation and S04 namespace, in order.

    Supply independent P3 links, not a list reconstructed from the stores under review.
    Hold the owner's authorization lease until consumption; the revision source must
    be a pure, monotonic read. The result is a count, not a delivery acknowledgment.
    """
    query = _request(bridge, entries)
    for phase in ("access", "release"):
        # Policy callbacks run without database locks. Recheck both copies after
        # the final callback rather than trusting a previously inspected prefix.
        for permission in ("read_prepared_inventory", "read_archive_inventory"):
            permit(check, replace(query, phase=phase, permission=permission))
            bridge._same_authority(query)
        observed = _observe(bridge, query)
        bridge._same_authority(query)
    return observed
