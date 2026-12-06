"""A/B test: Generate a 5-page VK-style social network site (Original Qwen3-8B vs nexus_simple + IntentBuffer)."""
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

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO_ROOT / "scratch_vk5")

PAGES = [
    ("feed.html", "News Feed", "VK-style news feed with 2 posts, like buttons, and right trends widget."),
    ("profile.html", "Profile", "User profile page for Alexey Volkov with status, 128 friends counter, and wall posts."),
    ("messages.html", "Messages", "Two-column VK messenger with chat list on left and active conversation on right."),
    ("friends.html", "Friends", "Friends directory with online badges, friend count, and search input."),
    ("music.html", "Music", "VK audio player bar at top and playlist of 4 tracks below."),
]

VK_WISHES = [
    "Brand must be VSeti (VK-style social network).",
    "VK palette must be #edeef0 page background, #ffffff cards (border-radius: 12px), #0077ff primary blue buttons/header.",
    "Left navigation sidebar on EVERY page must link to feed.html, profile.html, messages.html, friends.html, music.html.",
    "Footer on EVERY page must say: VSeti Social 2026 | Local-First Network.",
]

VK_FACTS = [
    "The owner of VSeti-Profile is Alexey Volkov.",
    "The city of VSeti-Profile is Saint Petersburg.",
    "The friends_count of VSeti-Profile is 128.",
    "The status of VSeti-Profile is Building local AI memory.",
]

NOISE = [
    f"Shard telemetry #{i}: feed_cache=hit, ws_latency={3 + (i % 8)}ms, active_conns={100 + i}."
    for i in range(70)
]


def extract_html(text: str) -> str:
    m = re.search(r"<!DOCTYPE html.*</html>", text, re.S | re.I)
    if m:
        return m.group(0)
    return re.sub(r"^```html\s*|^```\s*|```$", "", text.strip(), flags=re.M).strip()


def call_raw(url: str, model: str, system: str, user: str, max_tokens: int = 900) -> tuple[str, int, float]:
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
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    pt = int((data.get("usage") or {}).get("prompt_tokens") or 0)
    return text.strip(), pt, wall_ms


def evaluate_vk_site(site_dir: Path) -> dict:
    expected_nav = {"feed.html", "profile.html", "messages.html", "friends.html", "music.html"}
    page_results = []
    for fname, _, _ in PAGES:
        html = (site_dir / fname).read_text(encoding="utf-8", errors="ignore")
        low = html.lower()
        links = set(re.findall(r'href=["\']([a-z0-9_-]+\.html)["\']', low))
        broken = sorted(links - expected_nav)
        checks = {
            "valid_html": "<html" in low and "</html>" in low,
            "has_brand_vseti": "vseti" in low,
            "has_vk_bg_edeef0": "#edeef0" in low,
            "has_vk_blue": "#0077ff" in low or "#4a76a8" in low,
            "has_all_5_nav_links": expected_nav.issubset(links),
            "has_owner_alexey": "alexey volkov" in low,
            "has_footer": "local-first network" in low,
            "no_broken_links": not broken,
        }
        page_results.append({
            "page": fname,
            "score_8": sum(checks.values()),
            "checks": checks,
            "broken_links": broken,
        })
    return {
        "pages": len(page_results),
        "perfect_pages": sum(1 for p in page_results if p["score_8"] == 8),
        "avg_score_8": round(sum(p["score_8"] for p in page_results) / len(page_results), 2),
        "pages_with_all_5_nav": sum(1 for p in page_results if p["checks"]["has_all_5_nav_links"]),
        "pages_with_vk_palette": sum(1 for p in page_results if p["checks"]["has_vk_bg_edeef0"] and p["checks"]["has_vk_blue"]),
        "pages_with_owner": sum(1 for p in page_results if p["checks"]["has_owner_alexey"]),
        "total_broken_links": sum(len(p["broken_links"]) for p in page_results),
        "details": page_results,
    }


def main() -> int:
    url = "http://127.0.0.1:1234/v1/chat/completions"
    model = "qwen3-8b"
    refined_only = "--refined-only" in sys.argv
    orig_dir = OUT_DIR / "orig"
    nexus_dir = OUT_DIR / ("nexus_refined" if refined_only else "nexus")
    orig_dir.mkdir(parents=True, exist_ok=True)
    nexus_dir.mkdir(parents=True, exist_ok=True)

    orig_tokens = 0
    orig_ms = 0.0
    if not refined_only:
        # Mode A: Original Qwen3-8B (wishes/facts buried before noise, 5500-char sliding window)
        history = VK_WISHES + VK_FACTS + NOISE
        for i, (fname, title, desc) in enumerate(PAGES):
            window = "\n".join(history)[-5500:]
            prompt = (
                f"{window}\n\n"
                f"Build page {i+1}/5 of the VK-style site: filename='{fname}', title='{title}', content='{desc}'. "
                "Include top blue header with search & Alexey Volkov, left 5-link sidebar, white cards on #edeef0, and footer. "
                "Output ONLY raw HTML starting with <!DOCTYPE html>."
            )
            raw, pt, ms = call_raw(url, model, "You are a frontend engineer. Follow all site specs strictly. /no_think", prompt)
            (orig_dir / fname).write_text(extract_html(raw), encoding="utf-8")
            orig_tokens += pt
            orig_ms += ms
            history.append(f"Built {fname} ({title}).")

    # Mode B: Qwen3-8B + refactored nexus_simple (IntentBuffer + adaptive_budget + BPCN 4-bit)
    nexus_tokens = 0
    nexus_ms = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        with NexusMemory(
            save_dir=tmp,
            local_backend="lmstudio",
            llm_url=url,
            llm_model=model,
            llm_ctx_tokens=4096,
            llm_max_tokens=900,
            llm_temperature=0.1,
            disable_thinking=True,
            embed_provider="hash_offline",
            vector_sqlite_compression=True,
            use_bpcn=True,
            bpcn_compact_recurrence=True,
            bpcn_packed_bits=4,
            max_context_chars=2800,
        ) as mem:
            for w in VK_WISHES:
                mem.pin_intent(w, priority=2.0)
            mem.ingest_many(VK_FACTS + NOISE)
            repair_rounds_total = 0
            for i, (fname, title, desc) in enumerate(PAGES):
                q = (
                    f"Build VSeti-Profile VK page {fname} ({title}): {desc}; "
                    "need owner, city, friends_count, status, palette, sidebar links, footer. "
                    "Output ONLY raw HTML starting with <!DOCTYPE html> and ending with </html>."
                )
                if refined_only:
                    reply_dict = mem.ask_refined(
                        q,
                        required_terms=("Alexey Volkov", "VSeti", "Local-First Network"),
                        max_repairs=1,
                        model_ctx_tokens=4096,
                    )
                    repair_rounds_total += reply_dict["repair_rounds"]
                    html_text = extract_html(reply_dict["answer"])
                    nexus_tokens += reply_dict["prompt_tokens"]
                    nexus_ms += reply_dict["wall_ms"]
                else:
                    dyn = mem.ask_context_dynamic(q, model_ctx_tokens=4096, reserve_reply_tokens=900)
                    ctx = dyn["context"]
                    reply = mem.llm.chat(
                        "You are a frontend engineer. Strictly obey ALL [USER INTENT BUFFER] rules and [MEMORY] facts. /no_think",
                        f"{ctx.prompt_context}\n\n"
                        f"Build page {i+1}/5: filename='{fname}', title='{title}', content='{desc}'. "
                        "Include top blue header with search & Alexey Volkov, left 5-link sidebar, white cards on #edeef0, and footer. "
                        "Output ONLY raw HTML starting with <!DOCTYPE html>.",
                    )
                    html_text = extract_html(reply.text)
                    nexus_tokens += reply.prompt_tokens
                    nexus_ms += reply.wall_ms
                (nexus_dir / fname).write_text(html_text, encoding="utf-8")
                mem.ingest(f"Built {fname} ({title}).")

    if refined_only:
        res_refined = {
            "mode": "nexus_simple_ask_refined",
            "total_prompt_tokens": nexus_tokens,
            "total_wall_ms": round(nexus_ms, 2),
            "repair_rounds_total": repair_rounds_total,
            **evaluate_vk_site(nexus_dir),
        }
        (OUT_DIR / "report_vk5_refined.json").write_text(json.dumps(res_refined, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in res_refined.items() if k != "details"}, ensure_ascii=False, indent=2))
        return 0

    report = {
        "model": model,
        "pages": len(PAGES),
        "original_llm": {
            "total_prompt_tokens": orig_tokens,
            "total_wall_ms": round(orig_ms, 2),
            **evaluate_vk_site(orig_dir),
        },
        "nexus_simple_llm": {
            "total_prompt_tokens": nexus_tokens,
            "total_wall_ms": round(nexus_ms, 2),
            **evaluate_vk_site(nexus_dir),
        },
    }
    report["comparison"] = {
        "prompt_token_reduction_x": round(orig_tokens / max(1, nexus_tokens), 2),
        "speedup_x": round(orig_ms / max(0.01, nexus_ms), 2),
    }
    (OUT_DIR / "report_vk5.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {
        "model": model,
        "original_llm": {k: v for k, v in report["original_llm"].items() if k != "details"},
        "nexus_simple_llm": {k: v for k, v in report["nexus_simple_llm"].items() if k != "details"},
        "comparison": report["comparison"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
