"""A/B test: Generate a ggsel-style digital marketplace HTML page (Original Qwen3-8B vs nexus_simple + IntentBuffer)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nexus_simple import NexusMemory

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO_ROOT / "scratch_ggsel")
OUT_DIR.mkdir(parents=True, exist_ok=True)

USER_WISHES = [
    "Brand must be GGMarket — Digital Game Keys & Accounts.",
    "Theme must be ggsel dark marketplace style: #0d0f14 background, #161a23 product cards, #00e676 neon green Buy buttons and price highlights.",
    "Include top search bar, category pills (Steam, Xbox, PlayStation, AI Subscriptions, Software), and seller rating badges (4.9★).",
    "Footer must strictly say: GGMarket Digital Store | 24/7 Support | Escrow Protected.",
]

CATALOG_FACTS = [
    "The price of Elden Ring Steam Key is 1890₽ (seller TopKeys, 4.9★, Instant Delivery).",
    "The price of ChatGPT Plus 1 Month is 1450₽ (seller ProSoft, 5.0★, Instant Delivery).",
    "The price of Xbox Game Pass Ultimate 3M is 990₽ (seller GameVault, 4.8★, Instant Delivery).",
    "The price of Windows 11 Pro OEM is 490₽ (seller KeyMaster, 4.9★, Instant Delivery).",
]

NOISE = [
    f"Audit event #{i}: gateway_ping={8 + (i % 11)}ms, session_sync=ok, worker={i % 6}."
    for i in range(80)
]

TASK_PROMPT = (
    "Generate a complete, modern, self-contained HTML5 marketplace storefront page (with inline <style>) "
    "strictly following all design wishes and catalog prices/ratings. "
    "Use CSS Grid for the 4 product cards with neon green Buy buttons, badges, header search bar, category tabs, and footer. "
    "Output ONLY raw HTML starting with <!DOCTYPE html> and nothing else."
)


def extract_html(text: str) -> str:
    m = re.search(r"<!DOCTYPE html.*</html>", text, re.S | re.I)
    if m:
        return m.group(0)
    return re.sub(r"^```html\s*|^```\s*|```$", "", text.strip(), flags=re.M).strip()


def call_raw(url: str, model: str, system: str, user: str, max_tokens: int = 1600) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    usage = data.get("usage") or {}
    return {
        "text": (msg.get("content") or "").strip(),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "wall_ms": wall_ms,
    }


def score_html(html: str) -> dict:
    low = html.lower()
    checks = {
        "has_brand": "ggmarket" in low,
        "has_neon_green": "#00e676" in low or "00e676" in low,
        "has_dark_bg": "#0d0f14" in low or "#161a23" in low,
        "has_elden_1890": "1890" in low,
        "has_chatgpt_1450": "1450" in low,
        "has_xbox_990": "990" in low,
        "has_win11_490": "490" in low,
        "has_escrow_footer": "escrow protected" in low,
    }
    return {"score": sum(checks.values()), "max_score": len(checks), "checks": checks}


def main() -> int:
    url = "http://127.0.0.1:1234/v1/chat/completions"
    model = "qwen3-8b"

    # Mode A: Original Qwen3-8B (wishes + catalog buried before 80 noise lines, realistic 8000-char sliding window)
    session = USER_WISHES + CATALOG_FACTS + NOISE
    sliding_prompt = "\n".join(session)[-6000:]
    orig = call_raw(
        url,
        model,
        "You are a senior UI developer. Follow the user's marketplace specifications. /no_think",
        f"{sliding_prompt}\n\n{TASK_PROMPT}",
    )
    orig_html = extract_html(orig["text"])
    (OUT_DIR / "ggsel_orig.html").write_text(orig_html, encoding="utf-8")

    # Mode B: Qwen3-8B + nexus_simple (IntentBuffer + BPCN 4-bit + SQLite compression)
    with tempfile.TemporaryDirectory() as tmp:
        with NexusMemory(
            save_dir=tmp,
            local_backend="lmstudio",
            llm_url=url,
            llm_model=model,
            llm_ctx_tokens=4096,
            llm_max_tokens=1600,
            llm_temperature=0.1,
            disable_thinking=True,
            embed_provider="hash_offline",
            vector_sqlite_compression=True,
            use_bpcn=True,
            bpcn_compact_recurrence=True,
            bpcn_packed_bits=4,
            top_k=8,
            min_score=0.10,
            max_context_chars=2600,
        ) as mem:
            for wish in USER_WISHES:
                mem.pin_intent(wish, priority=2.0)
            mem.ingest_many(CATALOG_FACTS + NOISE)
            ctx = mem.ask_context("GGMarket ggsel catalog Elden Ring ChatGPT Xbox Windows 11 prices", top_k=8, min_score=0.10, max_chars=2600)
            reply = mem.llm.chat(
                "You are a senior UI developer. Follow [USER INTENT BUFFER] and [MEMORY] strictly. /no_think",
                f"{ctx.prompt_context}\n\n{TASK_PROMPT}",
            )
            nexus_html = extract_html(reply.text)
            (OUT_DIR / "ggsel_nexus.html").write_text(nexus_html, encoding="utf-8")

    report = {
        "orig": {
            "prompt_tokens": orig["prompt_tokens"],
            "completion_tokens": orig["completion_tokens"],
            "wall_ms": orig["wall_ms"],
            **score_html(orig_html),
        },
        "nexus": {
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "wall_ms": reply.wall_ms,
            **score_html(nexus_html),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
