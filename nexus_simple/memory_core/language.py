"""Controlled syntax, conservative write policy and lexical relation hints.

Not a truth detector. Only proposal/confirmation establishes authorization.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from nexus_simple.lexical_data import LEXICAL_RULES
from nexus_simple.memory_core.store import normalize

TOKEN = re.compile(r"[\w]+(?:[.'’\-][\w]+)*|[^\w\s]", re.UNICODE)


@dataclass(frozen=True, slots=True)
class Proposal:
    intent: str
    entity: str = ""
    relation: str = ""
    value: str = ""
    confidence: float = 0.0
    route: str = "none"
    reason: str = ""


# Canonical IDs, literal aliases and query clues. Unknown explicit relations are allowed.
ALIASES = {key: tuple(values) for key, values in LEXICAL_RULES["aliases"].items()}
REVERSE = {normalize(a): k for k, aa in ALIASES.items() for a in aa}


def relation_id(s: str) -> str:
    """Resolve an alias string to its canonical relation identifier."""
    return REVERSE.get(normalize(s), normalize(s))


def clean(s: str) -> str:
    return s.strip(" \t\r\n")


# Reject uncertain, quoted, conditional, negated, disjunctive or command-injection-like writes.
# Intentionally conservative; a human can review legitimate negative-valued facts.
BLOCK = re.compile(LEXICAL_RULES["write_policy"]["blocked"])
MULTI = re.compile(LEXICAL_RULES["write_policy"]["multiple"])


def unsafe_write(text: str) -> bool:
    """Return True if text contains uncertain, negated, or multi-clause write cues."""
    return bool(BLOCK.search(text) or MULTI.search(text) or "?" in text)


def canonical(text: str) -> Proposal | None:
    """Parse explicit canonical syntax (`remember`, `lookup`, `entity | rel = val`) into a Proposal."""
    if not isinstance(text, str) or not text.strip() or len(text) > 4096:
        return None
    t = text.strip()
    body = t.rstrip(".!?").strip()
    flags = re.I | re.U

    # Explicit machine-friendly language, arbitrary literal fields separated by pipes.
    m = re.fullmatch(LEXICAL_RULES["canonical"]["write"], t, flags)
    if m:
        if unsafe_write(t):
            return Proposal("reject", reason="uncertain/unsafe write")
        e, r, v = map(clean, m.groups())
        return Proposal("write", e, relation_id(r), v, 1.0, "canonical")

    m = re.fullmatch(LEXICAL_RULES["canonical"]["read"], body, flags)
    if m:
        e, r = map(clean, m.groups())
        return Proposal("read", e, relation_id(r), confidence=1.0, route="canonical")

    for pat in LEXICAL_RULES["canonical"]["queries"]:
        m = re.fullmatch(pat, body, flags)
        if m:
            r, e = map(clean, m.groups())
            return Proposal("read", e, relation_id(r), confidence=1.0, route="canonical")

    for pat in LEXICAL_RULES["canonical"]["writes"]:
        m = re.fullmatch(pat, body, flags)
        if m:
            if unsafe_write(t):
                return Proposal("reject", reason="uncertain/unsafe write")
            r, e, v = map(clean, m.groups())
            return Proposal("write", e, relation_id(r), v, 1.0, "canonical")

    # Explicit entity | relation = value without natural-language guessing.
    m = re.fullmatch(r"([^|=]+)\|([^|=]+)=(.+)", body, flags)
    if m:
        if unsafe_write(t):
            return Proposal("reject", reason="uncertain/unsafe write")
        e, r, v = map(clean, m.groups())
        return Proposal("write", e, relation_id(r), v, 1.0, "canonical")

    return None


_STEMMING = LEXICAL_RULES["stemmer"]
try:
    from nltk.stem.snowball import SnowballStemmer

    _DEFAULT_STEMMER = SnowballStemmer(_STEMMING["default"])
    _ALT_STEMMERS = tuple(
        (re.compile(rule["pattern"]), SnowballStemmer(rule["algorithm"])) for rule in _STEMMING["alternates"]
    )
except ImportError:

    class _FallbackStemmer:
        def stem(self, w: str) -> str:
            if len(w) <= 3:
                return w
            for suffix in _STEMMING["fallback_suffixes"]:
                if len(w) > len(suffix) + 2 and w.endswith(suffix):
                    return w[: -len(suffix)]
            return w

    _DEFAULT_STEMMER = _FallbackStemmer()
    _ALT_STEMMERS = tuple(
        (re.compile(rule["pattern"]), _FallbackStemmer()) for rule in _STEMMING["alternates"]
    )


@lru_cache(maxsize=16384)
def stem(w: str) -> str:
    for pattern, stemmer in _ALT_STEMMERS:
        if pattern.search(w):
            return stemmer.stem(w)
    return _DEFAULT_STEMMER.stem(w)


def terms(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[^\W_]+", normalize(text), re.UNICODE)]


@lru_cache(maxsize=4096)
def entity_terms(text: str) -> tuple[str, ...]:
    q = terms(text)
    if len(q) > 1 and q[0] in {"the", "a", "an"}:
        q = q[1:]
    return tuple(q)


@lru_cache(maxsize=1024)
def relation_phrases(r: str) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(terms(a)) for a in (r, *ALIASES.get(r, ())))


def contains(seq, sub) -> bool:
    return bool(sub) and any(
        tuple(seq[i : i + len(sub)]) == tuple(sub) for i in range(len(seq) - len(sub) + 1)
    )


def relation_score(question: str, rel: str) -> int:
    q = terms(question)
    return max((len(p) for p in relation_phrases(rel) if contains(q, p)), default=0)
