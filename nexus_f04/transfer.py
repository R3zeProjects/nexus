"""Opt-in F04 S08-P1. No persistence, external calls, decisions or changes to the default writer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from ._document_types import _label, _sha
from ._transfer_values import FORMAT, MAX_BYTES, Excerpt, Omission, Outcome, Part, Scope, Task
from .batch import (
    Dispatch,
    Link,
    MappingError,
    Plan,
    Profile,
    Projection,
    Reply,
    prepare_document,
    prepare_many,
    prepare_one,
)
from .bounds import _check
from .documents import Material, Snapshot

__all__ = ["Excerpt", "Omission", "Outcome", "Part", "Scope", "Task", "TransferPlan", "restore_transfer"]


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True, slots=True, repr=False)
class _Capture:
    scope: Scope
    op: str
    materials: tuple[Material, ...]
    snapshot: Snapshot
    shape: Plan
    profile: Profile
    parts: tuple[Part, ...]
    seed: str

    def header(self):
        s = self.scope
        return [
            FORMAT,
            [s.namespace, s.owner, s.generation, s.policy],
            self.op,
            self.shape.form,
            self.profile.max_chars,
            self.profile.overlap,
            self.snapshot.seal.digest,
            self.shape.fingerprint,
        ]


def _capture(scope, op, items, form, profile):
    if type(scope) is not Scope or type(items) is not tuple or type(form) is not str:
        raise TypeError("scope, ordered material tuple and form required")
    _label("operation_id", op, 128)
    if form not in ("one", "many", "document") or (form != "many" and len(items) != 1):
        raise ValueError("invalid transfer form or input count")
    source = Snapshot(items)
    for ref in source.references:
        if (ref.key.namespace, ref.key.owner) != (scope.namespace, scope.owner):
            raise ValueError("material outside transfer scope")
    if form == "document":
        if any(c in items[0].key.doc_id for c in "[]#"):
            raise ValueError("ambiguous document tag")
        shape = prepare_document(source, source.references[0], profile)
    elif form == "one":
        shape = prepare_one(items[0].text, profile)
    else:
        shape = prepare_many([m.text for m in items], profile)

    base = _Capture(scope, op, items, source, shape, profile, (), "")
    seed = _digest(_canonical(base.header()))
    parts = []
    total = 0
    for i, chunk in enumerate(shape.parts):
        pos = chunk.input_index
        span = chunk.span
        if span is None or items[pos].text[span.start : span.end] != chunk.text:
            raise MappingError("inexact source projection")
        encoded = chunk.payload.encode("utf-8")
        total += len(encoded)
        _check("transfer_bytes", MAX_BYTES, total)
        ref = source.references[source.positions[pos]]
        parts.append(
            Part(
                Link(seed, i),
                pos,
                chunk.ordinal,
                ref,
                span.start,
                span.end,
                span.overlap,
                len(chunk.tag),
                _digest(encoded),
            )
        )
    return _Capture(scope, op, items, source, shape, profile, tuple(parts), seed)


def _omissions(base, values):
    if type(values) is not tuple:
        raise TypeError("omissions must be a tuple")
    if len(values) > len(base.parts):
        raise MappingError("too many omissions")
    positions = {}
    used = set()
    for item in values:
        if type(item) is not Omission:
            raise TypeError("invalid omission")
        i = item.key.ordinal
        if i >= len(base.parts) or item.key != base.parts[i].key:
            raise MappingError("unknown part")
        if i in positions or item.proof_id in used:
            raise MappingError("repeated suppression or proof")
        positions[i] = item
        used.add(item.proof_id)
    return tuple(positions[i] for i in sorted(positions))


def _bind(base, omissions):
    omitted = {x.key.ordinal for x in omissions}
    flags = tuple(i in omitted for i in range(len(base.parts)))
    proofs = [[x.key.ordinal, x.proof_id] for x in omissions]
    # The S03 shape alone cannot distinguish owners, origins and policy for untagged inputs.
    run = _digest(_canonical([FORMAT, "dispatch", base.seed, proofs]))
    dispatch = base.shape.dispatch(run, flags)
    tasks = tuple(
        Task(dispatch.tasks[slot].link, i, dispatch.tasks[slot].payload)
        for i, slot in enumerate(dispatch.slots)
        if slot is not None
    )
    positions = [
        [p.input_index, p.ordinal, p.start, p.end, p.overlap, p.prefix, p.payload_sha256, slot]
        for p, slot in zip(base.parts, dispatch.slots, strict=True)
    ]
    wire = _canonical(
        [base.header(), proofs, base.shape.ranges, base.snapshot.positions, positions, dispatch.fingerprint]
    )
    _check("manifest_bytes", MAX_BYTES, len(wire))
    return dispatch, tasks, wire


@dataclass(frozen=True, slots=True, init=False, repr=False)
class TransferPlan:
    """One ordered transfer profile with complete originals, stable links and optional omissions."""

    _base: _Capture
    _dispatch: Dispatch
    tasks: tuple[Task, ...]
    omissions: tuple[Omission, ...]
    manifest: bytes
    digest: str

    def __init__(
        self,
        scope: Scope,
        operation_id: str,
        materials: tuple[Material, ...],
        *,
        form: str = "many",
        max_chars: int = 600,
        overlap: int = 100,
    ):
        profile = Profile(max_chars=max_chars, overlap=overlap, source=True)
        self._initialize(_capture(scope, operation_id, materials, form, profile), ())

    def _initialize(self, base, omissions):
        dispatch, tasks, wire = _bind(base, omissions)
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_dispatch", dispatch)
        object.__setattr__(self, "tasks", tasks)
        object.__setattr__(self, "omissions", omissions)
        object.__setattr__(self, "manifest", wire)
        object.__setattr__(self, "digest", _digest(wire))

    @property
    def scope(self) -> Scope:
        return self._base.scope

    @property
    def operation_id(self) -> str:
        return self._base.op

    @property
    def snapshot(self) -> Snapshot:
        return self._base.snapshot

    @property
    def ranges(self) -> tuple[tuple[int, int], ...]:
        return self._base.shape.ranges

    @property
    def parts(self) -> tuple[Part, ...]:
        return self._base.parts

    @property
    def slots(self) -> tuple[int | None, ...]:
        return self._dispatch.slots

    def omit(self, omissions: tuple[Omission, ...]) -> TransferPlan:
        """Bind explicit caller decisions without another split or a new operation ID."""
        if self.omissions:
            raise MappingError("suppression already bound")
        ordered = _omissions(self._base, omissions)
        if not ordered:
            return self
        other = object.__new__(TransferPlan)
        other._initialize(self._base, ordered)
        return other

    def _verified(self, link, payload):
        if type(link) is not Link or type(payload) is not str:
            raise TypeError("link and observed payload required")
        if link.ordinal >= len(self.tasks):
            raise MappingError("unknown task")
        task = self.tasks[link.ordinal]
        if task.link != link or task.payload != payload:
            raise MappingError("wrong task or payload")
        return task

    def project(self, outcomes: tuple[Outcome, ...]) -> Projection:
        """Validate one observed outcome per task before producing any caller-facing view."""
        if type(outcomes) is not tuple:
            raise TypeError("outcomes must be a tuple")
        if len(outcomes) != len(self.tasks):
            raise MappingError("incomplete or oversized reply set")
        replies = []
        seen = {x.proof_id for x in self.omissions}
        for item in outcomes:
            if type(item) is not Outcome:
                raise TypeError("invalid outcome")
            self._verified(item.link, item.payload)
            if item.receipt_id in seen:
                raise MappingError("repeated receipt")
            seen.add(item.receipt_id)
            replies.append(Reply(item.link, item.status))
        return self._dispatch.project(tuple(replies))

    def locate(self, link: Link, payload: str, start: int, end: int) -> Excerpt:
        """Translate an exact interval, never by matching a repeated substring."""
        task = self._verified(link, payload)
        if type(start) is not int or type(end) is not int:
            raise TypeError("integer coordinates required")
        part = self.parts[task.position]
        if not part.prefix <= start < end <= len(payload):
            raise MappingError("empty, tagged or out-of-range interval")
        lo = part.start + start - part.prefix
        hi = part.start + end - part.prefix
        text = self._base.materials[part.input_index].text[lo:hi]
        if hi > part.end or text != payload[start:end]:
            raise MappingError("source coordinates disagree")
        return Excerpt(part.reference, part.input_index, part.ordinal, lo, hi, text)


def restore_transfer(
    materials: tuple[Material, ...], manifest: bytes, *, expected_digest: str
) -> TransferPlan:
    """Replay only the fixed precise profile. The caller must retain an independent expectation."""
    if type(manifest) is not bytes:
        raise TypeError("manifest must be bytes")
    _check("manifest_bytes", MAX_BYTES, len(manifest))
    _sha(expected_digest)
    if _digest(manifest) != expected_digest:
        raise MappingError("unexpected transfer digest")
    try:
        header, proofs, _, _, _, _ = json.loads(manifest.decode("utf-8"))
        version, scope, op, form, width, overlap, _, _ = header
        if version != FORMAT or type(scope) is not list or type(proofs) is not list:
            raise MappingError("unsupported transfer manifest")
        plan = TransferPlan(Scope(*scope), op, materials, form=form, max_chars=width, overlap=overlap)
        if len(proofs) > len(plan.parts):
            raise MappingError("too many suppressions")
        omissions = tuple(Omission(Link(plan._base.seed, index), proof) for index, proof in proofs)
        plan = plan.omit(omissions)
    except (ValueError, TypeError, RecursionError, OverflowError):
        raise MappingError("malformed transfer or changed inputs") from None
    if plan.manifest != manifest:
        raise MappingError("noncanonical or changed transfer")
    return plan
