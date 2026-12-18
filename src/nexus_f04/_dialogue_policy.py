"""Small deterministic RU/EN topic heuristic. No model calls, writes or authority."""

from __future__ import annotations

import re

from ._dialogue_values import MAX_NAME, MAX_ORIGINAL, MAX_QUERY, MAX_TOPIC, Entity, bounded, label
from ._document_types import _number

# 0.7.4 vocabulary, casefolded once, plus RU/EN question and continuation words.
_STOP_WORDS = """
the this that these those it its he his him she her they their them we our us you your there here
what where when which who whom whose how why now let yes no ok okay please wait right sure well note
noted keep check switch focus inspect return build make create generate include follow remember
always never does did do is are was were can could would should may might will answer question
unknown dr mr mrs ms prof html html5 css json sql mhz khz ghz hz kb mb gb tb что где когда как
почему какой какая какие сделай создай добавь запомни да нет ок ладно привет здравствуйте это эти
этот эта этом этого этой этих его её ее него нему ней нём нем им они он она оно ей их там тут
продолжи дальше измени теперь давай посмотри проверь покажи верни ответ вопрос пожалуйста хочу нужно
всегда никогда обязательно сколько который которое ли и а но после сравни при для через если затем
куда уточни
"""
_STOP = frozenset(_STOP_WORDS.split())
_GENERIC_WORDS = """
a an as at by for from in into of on or so to with without after before during until while then here
there good great fine sorry thanks thank hello hi hey got understood everything nothing something
anything someone anyone also only both each every many most some such very much more less just still
even often today tomorrow yesterday alright instead
"""
_GENERIC = frozenset(_GENERIC_WORDS.split())
_FOLLOW = re.compile(
    r"\b(it|its|this|that|they|their|them|there|same|above|previous|earlier|limit|rule|"
    r"он|она|оно|они|его|него|её|ее|неё|нее|нему|ней|ним|ними|них|им|их|"
    r"это|этот|эта|этого|этой|этих|этом|там|туда|тут|дальше|продолжи|добавь|измени)\b",
    re.IGNORECASE,
)
_NAME = re.compile(
    r"\b(?:[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9_-]+(?:[ \t]+[A-ZА-ЯЁ0-9][A-Za-zА-Яа-яЁё0-9_-]*)*"
    r"|[a-z]+_[a-z0-9_]+)\b"
)


def extract_entities(text: str, *, max_items: int = 6) -> list[str]:
    """Return bounded literal names in first-seen order, not a model's inferred labels."""
    bounded(text, "original", MAX_ORIGINAL)
    _number("max_items", max_items, 0, MAX_TOPIC)
    found = {}
    if not max_items:
        return []
    for match in _NAME.finditer(text):
        tokens = match.group().split()
        lo, hi = 0, len(tokens)
        while lo < hi and tokens[lo].casefold() in _STOP:
            lo += 1
        while hi > lo and tokens[hi - 1].casefold() in _STOP:
            hi -= 1
        if lo == hi:
            continue
        name = " ".join(tokens[lo:hi])
        if len(name) > MAX_NAME or len(name) < 2:
            continue
        folded = name.casefold()
        if folded in _GENERIC and not any(c.isupper() for c in name[1:]):
            continue
        found.setdefault(folded, name)
        if len(found) == max_items:
            break
    return list(found.values())


def needs_context_expansion(query: str) -> bool:
    bounded(query, "query", MAX_QUERY)
    text = query.strip()
    return bool(text and (_FOLLOW.search(text) or len(text.split(None, 5)) <= 5))


def expand(query, topic):
    text = query.strip()
    if not topic or not needs_context_expansion(text) or extract_entities(text, max_items=1):
        return text
    if topic.casefold() in text.casefold():
        return text
    return f"{text} ({topic})"


def merge(previous, origin, raw, extra):
    if origin.role in ("system", "tool") or (origin.role == "assistant" and previous and not extra):
        return previous
    fresh = [Entity(name, origin, True) for name in reversed(extra)]
    fresh.extend(Entity(name, origin, False) for name in extract_entities(raw))
    order = {}
    for item in (*fresh, *previous):
        order.setdefault(item.text.casefold(), item)
    return tuple(order.values())[:MAX_TOPIC]


def render(view, budget):
    head = "[ACTIVE CONVERSATION CONTEXT]"
    available = budget - len(head)
    lines = []
    names = view.active_entities[:4]
    while names:
        line = "Active topic/entities: " + ", ".join(names)
        if len(line) + 1 <= available:
            lines.append(line)
            available -= len(line) + 1
            break
        names = names[:-1]
    turns = []
    for turn in reversed(view.recent_turns[-4:]):
        text = turn.text if len(turn.text) <= 140 else turn.text[:137] + "..."
        line = f"- {turn.role}: {text}"
        if len(line) + 1 > available:
            break
        turns.append(line)
        available -= len(line) + 1
    if not lines and not turns:
        return ""
    return "\n".join([head, *lines, *reversed(turns)])


def target_pattern(target):
    bounded(target, "target", MAX_NAME)
    target = target.strip()
    if not target:
        return None
    label(target)
    return re.compile(r"(?<!\w)" + re.escape(target) + r"(?!\w)", re.IGNORECASE)
