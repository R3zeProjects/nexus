"""Finite domain grammar. NOT an unrestricted language parser.

All accepted fields are observed spans, with documented domain normalizations.
No external facts, expected labels, or stored answers are used to parse writes.
"""
from __future__ import annotations

from functools import lru_cache
import re

from nexus_simple.lexical_data import LEXICAL_RULES
from nexus_simple.memory_core.language import ALIASES, Proposal, relation_id, unsafe_write
from nexus_simple.memory_core.store import normalize

# Template fields E/V are literal spans. The relation is implied by a fixed lexical cue.
# Generic transitions additionally expose an explicit R field from a finite alias set.
_DOMAIN = LEXICAL_RULES["domain"]
RULES = _DOMAIN["rules"]
STATUS_GROUPS = _DOMAIN["status_groups"]
DESIGNATORS = _DOMAIN["designators"]
FIELD = r"[^\n;!?|]{1,256}?"
UNITS = _DOMAIN["units"]


def _status_expr(d) -> str:
    return "(?:" + "|".join(re.escape(x) for x in sorted(d, key=len, reverse=True)) + ")"


def _compile(s: str) -> re.Pattern[str]:
    # Replace placeholders without touching regular-expression quantifiers.
    fields = {"E": f"(?P<entity>{FIELD})", "V": f"(?P<value>{FIELD})"}
    fields.update({key: f"(?P<value>{_status_expr(values)})" for key, values in STATUS_GROUPS.items()})
    fields.update({k: f"(?P<value>{v})" for k, v in UNITS.items()})
    compiled = re.sub(r"\{([A-Z_]+)\}", lambda m: fields[m[1]], s)
    return re.compile("^(?:" + compiled + ")$", re.I | re.U)


COMPILED = [(rel, _compile(s)) for rel, forms in RULES.items() for s in forms]

# Longer aliases first, so frequency and sampling frequency remain separate.
ALIASES_RX = "|".join(
    re.escape(a) for a in sorted({a for aa in ALIASES.values() for a in aa}, key=len, reverse=True)
)
GENERIC = [
    re.compile(
        r"^(?:the )?(?P<relation>"
        + ALIASES_RX
        + r") (?:of|for|at|assigned to) (?P<entity>"
        + FIELD
        + r") (?:has changed to|changed to|rose to|fell to|increased to|decreased to|was set to|is now|was updated to) (?P<value>"
        + FIELD
        + r")$",
        re.I | re.U,
    )
]


def _entity(s: str) -> str:
    cleaned = re.sub(r"^the\s+", "", s.strip(), flags=re.I)
    parts = cleaned.split(maxsplit=1)
    if len(parts) == 2 and parts[0].casefold() in DESIGNATORS:
        cleaned = DESIGNATORS[parts[0].casefold()] + " " + parts[1]
    return cleaned


def _value(s: str, rel: str) -> str:
    cleaned = s.strip()
    if rel in ("office", "owner", "manager", "location", "destination"):
        cleaned = re.sub(r"^the\s+", "", cleaned, flags=re.I)
    if rel == "status":
        key = normalize(cleaned)
        for group in STATUS_GROUPS.values():
            if key in group:
                return group[key]
    return cleaned


@lru_cache(maxsize=1024)
def _controlled_pattern_cached(body: str) -> Proposal | None:
    results: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    for rel, rx in COMPILED:
        m = rx.fullmatch(body)
        if m:
            e = _entity(m["entity"])
            v = _value(m["value"], rel)
            if not e or not v or len(e.split()) > 8 or len(v.split()) > 12:
                continue
            # Avoid ambiguous one-word subject made solely of punctuation/numbers.
            if not any(ch.isalpha() for ch in e):
                continue
            results[(normalize(e), rel, v)] = (e, rel, v)

    for rx in GENERIC:
        m = rx.fullmatch(body)
        if m:
            r = relation_id(m["relation"])
            e = _entity(m["entity"])
            v = _value(m["value"], r)
            if e and v and len(e.split()) <= 8 and len(v.split()) <= 12:
                results[(normalize(e), r, v)] = (e, r, v)

    if len(results) == 1:
        e, r, v = next(iter(results.values()))
        return Proposal("write", e, r, v, 1.0, "pattern")
    return None


def controlled_pattern(text: str) -> Proposal | None:
    """Return a unique, syntactically supported candidate; abstain on ambiguity.

    Confidence 1 here means syntax match, not calibrated truth probability.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 512 or unsafe_write(text):
        return None
    body = text.strip()
    if body.endswith("."):
        body = body[:-1].rstrip()
    # Long prose or clauses are not handled by this grammar.
    if any(c in body for c in (";", ":", "\n", "\r", "?", "!")) or len(body.split()) > 32:
        return None
    return _controlled_pattern_cached(body)
