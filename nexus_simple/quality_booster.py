"""Universal test-time quality booster: programmatic constraint verification & self-repair.

Pure stdlib (zero third-party imports). Parses explicit formatting/length/keyword/code
constraints from ANY natural-language prompt, verifies the model's draft deterministically,
and builds targeted repair instructions when a constraint is violated so Nexus consistently
elevates raw model quality on instruction-following, coding, and structured tasks.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class DetectedConstraint:
    kind: str
    params: dict[str, object]
    description: str


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fifteen": 15, "twenty": 20, "thirty": 30, "fifty": 50, "hundred": 100,
}


def _parse_int_token(tok: str) -> int | None:
    t = tok.strip().lower().replace(",", "")
    if t.isdigit():
        return int(t)
    return _NUMBER_WORDS.get(t)


def extract_verifiable_constraints(prompt: str) -> list[DetectedConstraint]:
    """Detect explicit verifiable output constraints directly from a prompt."""
    low = prompt.lower()
    constraints: list[DetectedConstraint] = []

    # 1. No commas (any standard English/Russian negation phrasing)
    if re.search(
        r"\b(?:no|without|not\s+use|never\s+use|avoid|refrain\s+from|don't\s+use|do\s+not\s+use)\b[^.\n]{0,24}\bcommas?\b",
        low,
    ) or "без запятых" in low:
        constraints.append(DetectedConstraint("no_comma", {}, "Remove ALL commas (',') from the entire response."))

    # 2. Strict JSON format
    if any(
        p in low
        for p in (
            "entire output should be wrapped in json",
            "entire output in json",
            "strict json",
            "valid json only",
            "json format only",
            "output only json",
            "markdown json",
        )
    ):
        constraints.append(
            DetectedConstraint(
                "json_format",
                {},
                "Output ONLY valid JSON (or a single ```json ... ``` block) with ZERO text before or after it.",
            )
        )

    # 3. Word count constraints (at least / N or more / more than / less than / fewer than / no more than / exactly)
    for m in re.finditer(
        r"\b(at least|minimum of|no fewer than|more than|over|less than|fewer than|no more than|at most|under|exactly)\s+"
        r"(\d[\d,]*|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|fifty)\s+words?\b",
        low,
    ):
        rel_raw, num_raw = m.group(1), m.group(2)
        n = _parse_int_token(num_raw)
        if n is None or n <= 0:
            continue
        if rel_raw in ("at least", "minimum of", "no fewer than", "more than", "over"):
            target_n = n + 1 if rel_raw in ("more than", "over") else n
            constraints.append(
                DetectedConstraint("min_words", {"n": target_n}, f"Response MUST contain at least {target_n} words.")
            )
        elif rel_raw in ("less than", "fewer than", "under"):
            constraints.append(
                DetectedConstraint("lt_words", {"n": n}, f"Response MUST contain strictly fewer than {n} words.")
            )
        elif rel_raw in ("no more than", "at most"):
            constraints.append(
                DetectedConstraint("max_words", {"n": n}, f"Response MUST contain at most {n} words.")
            )
        elif rel_raw == "exactly":
            constraints.append(
                DetectedConstraint("exact_words", {"n": n}, f"Response MUST contain EXACTLY {n} words.")
            )
    for m in re.finditer(r"\b(\d[\d,]*)\s+or\s+more\s+words?\b", low):
        n = _parse_int_token(m.group(1))
        if n and n > 0:
            constraints.append(
                DetectedConstraint("min_words", {"n": n}, f"Response MUST contain at least {n} words.")
            )

    # 4. Exact bullet count
    m_bul = re.search(
        r"\b(?:exactly|contain(?:ing)?|include|use|with)\s+"
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+bullet\s+points?\b",
        low,
    )
    if m_bul:
        n = _parse_int_token(m_bul.group(1))
        if n and n > 0:
            constraints.append(
                DetectedConstraint(
                    "exact_bullets",
                    {"n": n},
                    f"Include EXACTLY {n} bullet points, each on its own line starting with '* ' (no extra bullets).",
                )
            )

    # 5. Highlighted sections (*section*)
    m_hi = re.search(
        r"highlight\s+(?:at least\s+)?(\d+|one|two|three|four|five|six)\s+(?:sections?|parts?|phrases?|words?)",
        low,
    )
    if m_hi:
        n = _parse_int_token(m_hi.group(1))
        if n and n > 0:
            constraints.append(
                DetectedConstraint(
                    "min_highlights",
                    {"n": n},
                    f"Highlight AT LEAST {n} distinct sections wrapped in single asterisks like *highlighted section*.",
                )
            )

    # 6. Exact paragraph count
    m_para = re.search(
        r"\b(?:exactly|there should be|contain(?:ing)?|into|in)\s+"
        r"(\d+|one|two|three|four|five|six)\s+paragraphs?\b",
        low,
    )
    if m_para:
        n = _parse_int_token(m_para.group(1))
        if n and n > 0:
            sep = "***" if "***" in prompt else None
            desc = (
                f"Structure the response into EXACTLY {n} paragraphs separated by '***'."
                if sep
                else f"Structure the response into EXACTLY {n} paragraphs separated by blank lines."
            )
            constraints.append(DetectedConstraint("exact_paragraphs", {"n": n, "sep": sep}, desc))

    # 7. All lowercase / all uppercase
    if any(p in low for p in ("all lowercase", "entirely lowercase", "no capital letters", "only lowercase")):
        constraints.append(
            DetectedConstraint("all_lowercase", {}, "Convert the ENTIRE response to lowercase with ZERO capital letters.")
        )
    if any(p in low for p in ("all uppercase", "all capital letters", "entirely uppercase", "only uppercase")):
        constraints.append(
            DetectedConstraint("all_uppercase", {}, "Convert the ENTIRE response to ALL UPPERCASE letters.")
        )

    # 8. Postscript
    m_ps = re.search(r"postscript\s+starting\s+with\s+['\"]?(p\.s\.|p\.p\.s\.)['\"]?", low)
    if m_ps:
        marker = m_ps.group(1).upper()
        constraints.append(
            DetectedConstraint("postscript", {"marker": marker}, f"End with a postscript line starting with '{marker}'.")
        )

    return constraints


def _strip_json_fences(text: str) -> str:
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S | re.I)
    return m.group(1).strip() if m else t


def check_constraints(output: str, constraints: list[DetectedConstraint]) -> list[str]:
    """Return list of human-readable violation messages (empty list == ALL PASS)."""
    t = (output or "").strip()
    words = re.findall(r"\b\w+\b", t)
    violations: list[str] = []

    for c in constraints:
        k, p = c.kind, c.params
        if k == "no_comma":
            cnt = t.count(",")
            if cnt > 0:
                violations.append(f"Found {cnt} comma(s); {c.description}")
        elif k == "json_format":
            try:
                raw = _strip_json_fences(t)
                # Ensure no stray prose outside fenced JSON if not fenced
                if not (t.startswith("{") or t.startswith("[") or t.startswith("```")):
                    raise ValueError("stray prose before JSON")
                if t.startswith("```") and not t.rstrip().endswith("```"):
                    raise ValueError("stray prose after JSON fence")
                json.loads(raw)
            except Exception as exc:
                violations.append(f"Invalid strict JSON ({exc}); {c.description}")
        elif k == "min_words":
            n = int(p["n"])
            if len(words) < n:
                violations.append(f"Only {len(words)} words written, need AT LEAST {n} words (add ~{n - len(words) + 25} more words).")
        elif k == "lt_words":
            n = int(p["n"])
            if len(words) >= n:
                violations.append(f"Wrote {len(words)} words, must be STRICTLY FEWER than {n} words (trim to ~{max(10, n - 20)} words).")
        elif k == "max_words":
            n = int(p["n"])
            if len(words) > n:
                violations.append(f"Wrote {len(words)} words, must be AT MOST {n} words.")
        elif k == "exact_words":
            n = int(p["n"])
            if len(words) != n:
                violations.append(f"Wrote {len(words)} words, must be EXACTLY {n} words.")
        elif k == "exact_bullets":
            n = int(p["n"])
            bullets = [ln for ln in t.splitlines() if re.match(r"^\s*[\*\-]\s+", ln)]
            if len(bullets) != n:
                violations.append(f"Found {len(bullets)} bullet lines, need EXACTLY {n} lines starting with '* '.")
        elif k == "min_highlights":
            n = int(p["n"])
            found = re.findall(r"(?<!\*)\*[^*\n]+\*(?!\*)", t)
            if len(found) < n:
                violations.append(
                    f"Found only {len(found)} single-asterisk *highlighted* sections, need AT LEAST {n} (use single *...*, not **...**)."
                )
        elif k == "exact_paragraphs":
            n = int(p["n"])
            sep = p.get("sep")
            parts = [x for x in (t.split(str(sep)) if sep else re.split(r"\n\s*\n", t)) if x.strip()]
            if len(parts) != n:
                violations.append(f"Found {len(parts)} paragraph(s), need EXACTLY {n}. {c.description}")
        elif k == "all_lowercase":
            if t != t.lower():
                violations.append("Found uppercase letters; entire response must be lowercase.")
        elif k == "all_uppercase":
            if t != t.upper():
                violations.append("Found lowercase letters; entire response must be ALL UPPERCASE.")
        elif k == "postscript":
            marker = str(p["marker"]).lower()
            if marker not in t.lower():
                violations.append(f"Missing postscript starting with '{p['marker']}'.")
    return violations


def try_deterministic_polish(output: str, constraints: list[DetectedConstraint]) -> str:
    """Apply safe, meaning-preserving formatting fixes (zero LLM hallucination risk)."""
    t = (output or "").strip()
    kinds = {c.kind for c in constraints}
    if "json_format" in kinds:
        m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", t, flags=re.S | re.I)
        if m:
            try:
                json.loads(m.group(1))
                t = f"```json\n{m.group(1).strip()}\n```"
            except Exception:
                pass
        else:
            s = min((i for i in (t.find("{"), t.find("[")) if i != -1), default=-1)
            e = max(t.rfind("}"), t.rfind("]"))
            if s != -1 and e > s:
                cand = t[s : e + 1]
                try:
                    json.loads(cand)
                    t = cand
                except Exception:
                    pass
    if "all_lowercase" in kinds:
        t = t.lower()
    if "all_uppercase" in kinds:
        t = t.upper()
    if "no_comma" in kinds and "json_format" not in kinds:
        # Only strip commas safely if no other structural damage occurs
        t = re.sub(r",\s*", " ", t)
    return t


def check_python_code_syntax(output: str) -> str | None:
    """Safely verify Python code block syntax via stdlib ast.parse (never executes code)."""
    m = re.search(r"```python\s*(.*?)```", output or "", flags=re.S | re.I)
    if not m:
        return None
    src = m.group(1).strip()
    if not src:
        return "Empty Python code block."
    try:
        ast.parse(src)
        return None
    except SyntaxError as exc:
        return f"Python SyntaxError on line {exc.lineno}: {exc.msg}"


def build_repair_prompt(original_prompt: str, draft: str, violations: list[str]) -> str:
    """Build a concise targeted self-correction prompt listing exact violated constraints."""
    bullets = "\n".join(f"- {v}" for v in violations)
    return (
        f"Original request:\n{original_prompt}\n\n"
        f"Your previous draft:\n{draft}\n\n"
        f"Your draft failed these strict requirements:\n{bullets}\n\n"
        "Rewrite the response now so that EVERY single requirement above is 100% satisfied. "
        "Output ONLY the corrected final response with no preamble or commentary."
    )
