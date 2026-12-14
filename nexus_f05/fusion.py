"""Opt-in FusionPolicy adapters. No fact lookup, embedding model or data store."""
from dataclasses import dataclass
import math
from numbers import Real

from .rank import CapacityError, Limits, _capture, _integer, merge_ids


def _number(score):
    if isinstance(score, bool) or not isinstance(score, Real):
        raise TypeError("a real score is required")
    try:
        ok = math.isfinite(score)
    except OverflowError as exc:
        raise ValueError("score cannot be represented as binary64") from exc
    if not ok:
        raise ValueError("non-finite score")


def _payload(hit, remaining):
    try:
        source, text, score = hit.source, hit.text, hit.score
    except AttributeError as exc:
        raise TypeError("incomplete search hit") from exc
    _number(score)
    if type(source) is not str or type(text) is not str:
        raise TypeError("source and text must be strings")
    if len(source) + len(text) > remaining:
        raise CapacityError("text exceeds logical budget")
    remaining -= len(source.encode("utf-8")) + len(text.encode("utf-8"))
    if remaining < 0:
        raise CapacityError("UTF-8 input exceeds logical budget")
    return (source, text), remaining


def _suffix(source, canonical):
    prefix, separator, label = source.rpartition("_")
    if canonical:
        if (prefix != "turn" or not label.isascii() or not label.isdecimal()
                or len(label) > 19 or label.startswith("0")):
            raise ValueError("canonical turn_N required")
        return _integer(int(label))
    if not separator or not label.isdigit():
        return None
    if not label.isdecimal():
        raise ValueError("digit suffix cannot be parsed as a decimal integer")
    try:
        tid = int(label)
    except ValueError as exc:
        raise ValueError("decimal turn suffix outside conversion limits") from exc
    return _integer(tid) if tid else None


@dataclass(frozen=True, slots=True)
class Fusion:
    """Pass an instance to ComponentFactories(fusion=...). No shared mutable state.

    canonical checks spelling and local consistency. It cannot grant permissions.
    compat retains v0.7.4 numeric-suffix aliases on already trusted inputs.
    """
    binding: str = "canonical"
    limits: Limits = Limits()

    def __post_init__(self):
        if type(self.binding) is not str or self.binding not in ("canonical","compat"):
            raise ValueError("choose canonical or compat binding")
        if type(self.limits) is not Limits:
            raise TypeError("a Limits value is required")

    def __call__(self, vector_hits, evidence_hits):
        vector, evidence = _capture(vector_hits, evidence_hits, self.limits)
        strict = self.binding == "canonical"
        left, right, payloads = [], [], {}
        remaining = self.limits.utf8_bytes
        for hit in vector:
            body, remaining = _payload(hit, remaining)
            try:
                tid = _integer(hit.turn_id)
            except AttributeError as exc:
                raise TypeError("missing vector turn ID") from exc
            if strict and (_suffix(body[0], True) != tid or tid in payloads):
                raise ValueError("inconsistent or duplicate vector ID")
            left.append(tid)
            payloads[tid] = body
        for span in evidence:
            body, remaining = _payload(span, remaining)
            try:
                start, end = _integer(span.start, 0), _integer(span.end, 0)
            except AttributeError as exc:
                raise TypeError("missing evidence offsets") from exc
            if end-start != len(body[1]):
                raise ValueError("evidence span must match the text in codepoints")
            tid = _suffix(body[0], strict)
            right.append(tid)
            if tid is not None:
                payloads.setdefault(tid, body)
        result = merge_ids(tuple(left), tuple(right), limits=self.limits)
        return [(row.turn_id, payloads[row.turn_id]) for row in result.rows]
