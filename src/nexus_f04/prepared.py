"""Opt-in S08-P2. Retain an exact P1 plan before delivery, without dispatching it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from . import _prepared_catalog as catalogue
from ._prepared_types import (
    Handle,
    PreparedError,
    PreparedLimits,
    PreparedReceipt,
    PreparedRequest,
    permit,
    require,
)
from .transfer import Scope, TransferPlan

__all__ = ["PreparedError", "PreparedLimits", "PreparedReceipt", "PreparedRequest", "PreparedStore"]
_Check = Callable[[PreparedRequest], bool]
_DEFAULT = PreparedLimits()


@dataclass(frozen=True, slots=True, repr=False)
class PreparedStore:
    """One protected local directory per scope. Contents are NOT encrypted."""

    _handle: Handle

    def __post_init__(self):
        if type(self._handle) is not Handle:
            raise TypeError("use PreparedStore.create or PreparedStore.open")

    @classmethod
    def create(
        cls,
        path: str | Path,
        scope: Scope,
        *,
        limits: PreparedLimits = _DEFAULT,
        timeout_ms: int = 5000,
    ) -> PreparedStore:
        """Create a new, empty store. Keep store_id separately for the next open."""
        return cls(catalogue.create(path, scope, limits, timeout_ms))

    @classmethod
    def open(
        cls, path: str | Path, scope: Scope, *, expected_store_id: str, timeout_ms: int = 5000
    ) -> PreparedStore:
        """Never implicitly create a missing store or adopt another generation."""
        return cls(catalogue.initialize(path, scope, expected_store_id, None, timeout_ms))

    @property
    def store_id(self) -> str:
        return self._handle.store_id

    @property
    def limits(self) -> PreparedLimits:
        return self._handle.limits

    def prepare(self, plan: TransferPlan, *, check: _Check, retain: bool = False) -> PreparedReceipt:
        """Persist the authorized originals and manifest; an identical retry is read-only."""
        if type(plan) is not TransferPlan:
            raise TypeError("TransferPlan required")
        if type(retain) is not bool:
            raise TypeError("explicit retention decision required")
        if not retain:
            raise PermissionError("retention was not authorized")
        h = self._handle
        require(plan.scope == h.scope, "scope mismatch")
        query = h.request("prepare", plan.operation_id, plan.digest)
        permit(check, query)
        receipt = catalogue.prepare(h, plan)
        permit(check, query)
        return receipt

    def lookup(self, operation_id: str, *, check: _Check) -> PreparedReceipt | None:
        """Check the complete file even when only a receipt is requested."""
        h = self._handle
        query = h.request("lookup", operation_id, None)
        permit(check, query)
        receipt, _ = catalogue.read(h, operation_id)
        permit(check, replace(query, plan_digest=receipt.plan_digest if receipt is not None else None))
        return receipt

    def load(self, operation_id: str, receipt: PreparedReceipt, *, check: _Check) -> TransferPlan:
        """Require current authority and exact receipt, not just a local row number."""
        if type(receipt) is not PreparedReceipt:
            raise TypeError("PreparedReceipt required")
        h = self._handle
        query = h.request("load", operation_id, receipt.plan_digest)
        permit(check, query)
        _, plan = catalogue.read(h, operation_id, receipt)
        require(plan is not None, "missing prepared plan")
        permit(check, query)
        return plan
