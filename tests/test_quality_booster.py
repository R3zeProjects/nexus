"""Tests for universal test-time QualityBooster (constraints + Python AST check)."""
from __future__ import annotations

from nexus_simple.quality_booster import (
    build_repair_prompt,
    check_constraints,
    check_python_code_syntax,
    extract_verifiable_constraints,
    try_deterministic_polish,
)


def test_detects_and_verifies_multiple_ifeval_constraints() -> None:
    prompt = (
        "Write a resume summary of at least 20 words without using any commas. "
        "Highlight at least 2 sections in markdown like *this* and include exactly 2 bullet points."
    )
    cs = extract_verifiable_constraints(prompt)
    kinds = {c.kind for c in cs}
    assert {"no_comma", "min_words", "min_highlights", "exact_bullets"}.issubset(kinds)

    bad = "Short, draft.\n* only one bullet"
    v_bad = check_constraints(bad, cs)
    assert len(v_bad) >= 3

    good = (
        "Experienced software engineer delivering reliable distributed systems with *high throughput* "
        "and *strict latency budgets* across modern cloud infrastructure.\n"
        "* Designed low memory inference engines\n"
        "* Led automated benchmark verification"
    )
    assert check_constraints(good, cs) == []
    rep = build_repair_prompt(prompt, bad, v_bad)
    assert "strict requirements" in rep


def test_deterministic_polish_cleans_strict_json_and_case() -> None:
    cs_json = extract_verifiable_constraints("Your entire output should be wrapped in JSON format.")
    messy = 'Sure! Here is the JSON:\n```json\n{"ok": true, "score": 100}\n```\nHope this helps!'
    polished = try_deterministic_polish(messy, cs_json)
    assert check_constraints(polished, cs_json) == []

    cs_low = extract_verifiable_constraints("Respond in all lowercase without any commas.")
    polished_low = try_deterministic_polish("Hello, World!", cs_low)
    assert polished_low == "hello world!"
    assert check_constraints(polished_low, cs_low) == []


def test_python_ast_checker_catches_syntax_errors() -> None:
    assert check_python_code_syntax("```python\ndef add(a, b):\n    return a + b\n```") is None
    err = check_python_code_syntax("```python\ndef broken(a, b)\n    return a + b\n```")
    assert err is not None and "SyntaxError" in err


def test_detects_or_more_words_and_should_not_use_commas() -> None:
    cs = extract_verifiable_constraints("Write a post with 400 or more words and should not use any commas.")
    kinds = {c.kind for c in cs}
    assert {"min_words", "no_comma"}.issubset(kinds)
    assert any(c.kind == "min_words" and c.params["n"] == 400 for c in cs)
