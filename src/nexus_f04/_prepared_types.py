"""Public values and private binding for S08-P2. Nothing here confirms delivery."""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields
from pathlib import Path

from ._archive_types import check_store, guard
from ._document_types import _label, _number, _sha
from .bounds import _check
from .transfer import Scope

MAX_PACKET = 96 * 1024**2


class PreparedError(ValueError):
    """The complete, committed and authorized plan could not be established."""


def require(ok, reason="invalid prepared catalogue"):
    if not ok:
        raise PreparedError(reason)


@dataclass(frozen=True, slots=True)
class PreparedLimits:
    """Aggregate limits, fixed for one generation. max_bytes measures encoded files."""

    max_plans: int = 1024
    max_materials: int = 65536
    max_parts: int = 100000
    max_bytes: int = 256 * 1024**2

    def __post_init__(self):
        for f in fields(self):
            _number(f.name, getattr(self, f.name), 0, f.default)

    def verify(self, rows):
        _check("max_plans", self.max_plans, len(rows))
        _check("max_materials", self.max_materials, sum(r.materials for r in rows))
        _check("max_parts", self.max_parts, sum(r.parts for r in rows))
        _check("max_bytes", self.max_bytes, sum(r.octets for r in rows))


@dataclass(frozen=True, slots=True, repr=False)
class PreparedRequest:
    """An authorization query, not an authorization. Digest is initially absent for lookup."""

    action: str
    store_id: str
    scope: Scope
    operation_id: str
    plan_digest: str | None


def permit(check, query):
    if not callable(check):
        raise TypeError("explicit authorization callback required")
    result = check(query)
    if type(result) is not bool:
        raise TypeError("authorization must return a boolean")
    if not result:
        raise PermissionError("prepared operation not authorized")


@dataclass(frozen=True, slots=True, repr=False)
class PreparedReceipt:
    """Identity and size of a stored source package; never a downstream ACK."""

    store_id: str
    scope_id: str
    operation_key: str
    revision: int
    plan_digest: str
    payload_digest: str
    materials: int
    parts: int
    octets: int

    def __post_init__(self):
        check_store(self.store_id)
        for key in (self.scope_id, self.operation_key, self.plan_digest, self.payload_digest):
            _sha(key)
        _number("revision", self.revision, 1, 1024)
        _number("materials", self.materials, 0, 4096)
        _number("parts", self.parts, 0, 100000)
        _number("octets", self.octets, 1, MAX_PACKET)

    @property
    def filename(self):
        return self.operation_key + "-" + guard("p2-file-v1", *astuple(self)) + ".frame"


def binding(store_id, scope):
    if type(scope) is not Scope:
        raise TypeError("transfer scope required")
    check_store(store_id)
    return guard("p2-scope-v1", store_id, *astuple(scope))


@dataclass(frozen=True, slots=True, repr=False)
class Handle:
    path: Path
    scope: Scope
    store_id: str
    limits: PreparedLimits
    timeout_ms: int

    @property
    def scope_id(self):
        return binding(self.store_id, self.scope)

    def key(self, op):
        _label("operation_id", op, 128)
        return guard("p2-op-v1", self.scope_id, op)

    def request(self, action, op, plan_digest):
        _label("operation_id", op, 128)
        return PreparedRequest(action, self.store_id, self.scope, op, plan_digest)
