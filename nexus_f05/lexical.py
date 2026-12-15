"""F05.S02 lexical preparation. It holds no postings, facts, user text cache or model state."""
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.util import find_spec
import json
import unicodedata

_RULES = "09e557837bdde749d1118bd3c5a4231e3df7daccb36183ec6c339890d78c553c"
_MAX = (1 << 63)-1


class LexicalLimit(ValueError):
    """The whole document must fit before a result may be handed to the index."""


@dataclass(frozen=True, slots=True)
class LexicalProfile:
    algorithm: str
    rules_id: str
    unicode_version: str
    backend: str
    version: str


@dataclass(frozen=True, slots=True)
class Sentence:
    start: int
    end: int
    text: str
    frequencies: tuple[tuple[str,int], ...]
    length: int


@dataclass(frozen=True, slots=True)
class PreparedText:
    source: str
    profile: LexicalProfile
    input_bytes: int
    sentences: tuple[Sentence, ...]

    def require(self, profile):
        if type(profile) is not LexicalProfile or self.profile != profile:
            raise ValueError("lexical profiles differ; rebuild from authorised sources")
        return self


def _remaining(n):
    if type(n) is not int:
        raise TypeError("expected an integral remainder")
    if not 0 <= n <= _MAX:
        raise ValueError("invalid input budget")


def _text(value):
    if type(value) is not str:
        raise TypeError("expected text")


def sentence_ranges(text, *, available_sentences=_MAX):
    """Half-open offsets in the original Python string; no whitespace stripping."""
    _text(text)
    _remaining(available_sentences)
    spans = []

    def emit(a,b):
        if b > a and not text[a:b].isspace():
            if len(spans) == available_sentences:
                raise LexicalLimit("sentence allowance exhausted")
            spans.append((a,b))

    start = pos = 0
    size = len(text)
    while pos < size:
        after_stop = pos > 0 and text[pos-1] in ".!?" and text[pos].isspace()
        if not after_stop and text[pos] != "\n":
            pos += 1
            continue
        emit(start,pos)
        if after_stop:
            while pos < size and text[pos].isspace():
                pos += 1
        else:
            while pos < size and text[pos] == "\n":
                pos += 1
        start = pos
    emit(start,size)
    return tuple(spans)


def _words(text):
    # Runs of Unicode alphanumerics exclude underscores. Nonword separators,
    # including collapsed spaces, have no retained offsets in this derived view.
    norm = unicodedata.normalize("NFKC", text).casefold()
    start = None
    for pos, char in enumerate(norm):
        if char.isalnum():
            if start is None:
                start = pos
        elif start is not None:
            yield norm[start:pos]
            start = None
    if start is not None:
        yield norm[start:]


def _snapshot(rules):
    if type(rules) is not dict:
        raise TypeError("expected a rule catalogue")
    try:
        sections = {key:rules[key] for key in ("stop_words","stemmer")}
        payload = json.dumps(sections,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")
    except (KeyError,RecursionError) as err:
        raise ValueError("incomplete or cyclic lexical rule set") from err
    if sha256(payload).hexdigest() != _RULES:
        raise ValueError("unsupported lexical rules version")
    data = json.loads(payload)
    return frozenset(data["stop_words"]), tuple(data["stemmer"]["fallback_suffixes"])


def _snowball():
    import nltk
    from nltk.stem.snowball import SnowballStemmer
    return nltk.__version__, (SnowballStemmer("english"), SnowballStemmer("russian"))


@dataclass(frozen=True, slots=True, init=False)
class LexicalAnalyzer:
    """Standalone data-in, data-out analyser; choose one backend per index generation."""
    profile: LexicalProfile
    _stops: frozenset[str] = field(repr=False)
    _suffixes: tuple[str, ...] = field(repr=False)
    _processors: tuple = field(repr=False,compare=False)

    def __init__(self, rules, *, backend="auto"):
        if type(backend) is not str or backend not in ("auto","fallback","snowball"):
            raise ValueError("unsupported lexical backend")
        stops, suffixes = _snapshot(rules)
        if backend != "fallback":
            if find_spec("nltk") is None:
                if backend == "snowball":
                    raise ImportError("the explicitly requested NLTK package is unavailable")
                backend = "fallback"
            else:
                backend = "snowball"
        version, processors = _snowball() if backend == "snowball" else ("suffix-v1", ())
        profile = LexicalProfile("titan-lex-v1",_RULES,unicodedata.unidata_version,backend,version)
        object.__setattr__(self,"profile",profile)
        object.__setattr__(self,"_stops",stops)
        object.__setattr__(self,"_suffixes",suffixes)
        object.__setattr__(self,"_processors",processors)

    @classmethod
    def from_rules(cls, rules, *, backend="auto"):
        return cls(rules,backend=backend)

    def _stem(self, word):
        if self._processors:
            ru = any("а" <= c <= "я" or c == "ё" for c in word)
            return self._processors[int(ru)].stem(word)
        # Skip the ordered rule loop for words with no matching suffix.
        if len(word) >= 4 and word.endswith(self._suffixes):
            for suffix in self._suffixes:
                if len(word)-len(suffix) >= 3 and word.endswith(suffix):
                    return word[:-len(suffix)]
        return word

    def terms(self, text):
        _text(text)
        return tuple(self._stem(word) for word in _words(text))

    def tokens(self, text):
        return tuple(w for w in self.terms(text) if len(w) > 1 and w not in self._stops)

    def prepare(self, source, text, *, available_bytes=32*1024*1024, available_sentences=100_000):
        """Check raw UTF-8 bytes and codepoint spans before any lexical processing."""
        _text(source)
        _text(text)
        _remaining(available_bytes)
        _remaining(available_sentences)
        if not source:
            raise ValueError("a source name is required")
        if len(text)+len(source) > available_bytes:
            raise LexicalLimit("input allowance exhausted")
        charge = len(source.encode("utf-8")) + len(text.encode("utf-8"))
        if charge > available_bytes:
            raise LexicalLimit("UTF-8 input allowance exhausted")
        spans = sentence_ranges(text,available_sentences=available_sentences)
        parts = []
        for start,end in spans:
            body = text[start:end]
            words = self.tokens(body)
            parts.append(Sentence(start,end,body,tuple(Counter(words).items()),len(words)))
        return PreparedText(source, self.profile, charge, tuple(parts))
