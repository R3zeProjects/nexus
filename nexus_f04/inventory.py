"""F04 P4: explicit read-only verification of one complete, ordered P2 and P3 ledger."""

from __future__ import annotations

from dataclasses import dataclass, field

from .bridge import ArchiveLink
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
