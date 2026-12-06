"""A/B test: Generate a 15-page interconnected HTML website (Original Qwen3-8B vs Qwen3-8B + nexus_simple).

Measures cross-page link integrity, spec consistency, prompt tokens, and latency across all 15 pages.
"""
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

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO_ROOT / "scratch_15page")

PAGES = [
    ("index.html", "Overview", "Main landing page summarizing nexus_simple and linking to core sections."),
    ("architecture.html", "Architecture", "Modular facade NexusEngine, NexusConfig, and ComponentFactories."),
    ("memory.html", "Hybrid Memory", "FactStore SQLite WAL with revisions and forget_entity() + compact()."),
    ("retrieval.html", "Retrieval & RRF", "VectorMemoryIndex + BM25 EvidenceIndex + dynamic reciprocal_rank_fusion."),
    ("compression.html", "Compression", "6.2x SQLite BLOB compression, RNC 8.52x weights, and 4-bit PackedLinear."),
    ("bpcn.html", "BPCN Core", "512-neuron 10-bank sparse CSR MergeCore in 361 KB RAM."),
    ("router.html", "NeuralRouter", "BiGRU + Attention span/intent router with 3.36x 4-bit RAM packing."),
    ("distributed.html", "Distributed", "DistributedConfig TCP/TLS numeric experts via predict_experts()."),
    ("acsoe.html", "ACSOE C++23", "Native C++23 GGUF CPU runtime with disk-backed K/V checkpoints."),
    ("cli.html", "CLI Reference", "Zero-dependency nexus-simple CLI: ingest, ask-context, forget, compact, stats."),
    ("benchmarks.html", "Benchmarks", "20.74x-198.6x prompt compression and 1.38x-3.31x faster inference."),
    ("security.html", "Security & GDPR", "forget_entity() across FactStore, Vector, BM25, and dedup cache."),
    ("changelog.html", "Changelog", "Release notes for v0.0.1-alpha and dynamic chunk fusion update."),
    ("faq.html", "FAQ", "Answers on O(1)-VRAM, local LM Studio /no_think, and offline mode."),
    ("contact.html", "Contact & API", "Author r3ze, port 8443 telemetry endpoint, and Reactor AURORA-731 status."),
]

GLOBAL_SPECS = [
    "The brand of Site-15 is NexusSimple Portal.",
    "The theme of Site-15 is Dark (#0f172a background, #1e293b cards, #38bdf8 accent).",
    "The footer of Site-15 is NexusSimple v0.0.1-alpha | Telemetry Port 8443.",
    "The nav_hub of Site-15 must link to index.html, architecture.html, memory.html, benchmarks.html, contact.html.",
    "The status of Reactor AURORA-731 is GREEN (updated from AMBER).",
]

NOISE = [
    f"Telemetry heartbeat #{i}: node-{i % 8} ok, latency={4 + (i % 7)}ms, mem_ok=true."
    for i in range(60)
]


def extract_html(text: str) -> str:
    m = re.search(r"<!DOCTYPE html.*</html>", text, re.S | re.I)
    if m:
        return m.group(0)
    return re.sub(r"^```html\s*|^```\s*|```$", "", text.strip(), flags=re.M).strip()


def call_raw(url: str, model: str, system: str, user: str, max_tokens: int = 750) -> tuple[str, int, float]:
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


def evaluate_site(site_dir: Path) -> dict:
    valid_names = {fname for fname, _, _ in PAGES}
    hub_links = {"index.html", "architecture.html", "memory.html", "benchmarks.html", "contact.html"}
    page_scores = []
    for i, (fname, title, _) in enumerate(PAGES):
        html = (site_dir / fname).read_text(encoding="utf-8", errors="ignore")
        low = html.lower()
        has_html = "<html" in low and "</html>" in low
        has_brand = "nexussimple" in low
        has_accent = "#38bdf8" in low or "#0f172a" in low
        has_port = "8443" in low
        links = set(re.findall(r'href=["\']([a-z0-9_-]+\.html)["\']', low))
        broken_links = links - valid_names
        next_fname = PAGES[(i + 1) % len(PAGES)][0]
        has_next = next_fname in links
        hub_hits = len(hub_links & links)
        score = int(has_html) + int(has_brand) + int(has_accent) + int(has_port) + int(has_next) + int(hub_hits >= 3) + int(not broken_links)
        page_scores.append({
            "page": fname,
            "score_7": score,
            "has_html": has_html,
            "has_brand": has_brand,
            "has_accent": has_accent,
            "has_port_8443": has_port,
            "has_next_link": has_next,
            "hub_links_found": hub_hits,
            "broken_links": sorted(broken_links),
        })
    return {
        "pages_generated": len(page_scores),
        "perfect_pages": sum(1 for p in page_scores if p["score_7"] == 7),
        "avg_coherence_score_7": round(sum(p["score_7"] for p in page_scores) / len(page_scores), 2),
        "total_broken_links": sum(len(p["broken_links"]) for p in page_scores),
        "pages_with_port_8443": sum(1 for p in page_scores if p["has_port_8443"]),
        "pages_with_next_link": sum(1 for p in page_scores if p["has_next_link"]),
        "details": page_scores,
    }


def main() -> int:
    url = "http://127.0.0.1:1234/v1/chat/completions"
    model = "qwen3-8b"
    orig_dir = OUT_DIR / "orig"
    nexus_dir = OUT_DIR / "nexus"
    orig_dir.mkdir(parents=True, exist_ok=True)
    nexus_dir.mkdir(parents=True, exist_ok=True)

    # Mode A: Original Qwen3-8B (accumulating conversation log + noise, capped to fit 4096 ctx)
    history = NOISE[:30] + GLOBAL_SPECS + NOISE[30:]
    orig_tokens = 0
    orig_ms = 0.0
    for i, (fname, title, desc) in enumerate(PAGES):
        prev_fname = PAGES[(i - 1) % len(PAGES)][0]
        next_fname = PAGES[(i + 1) % len(PAGES)][0]
        # Keep trailing ~11,000 chars (~2,800 tokens) so prompt fits -c 4096 like a real sliding chat window
        ctx_window = "\n".join(history)[-10500:]
        prompt = (
            f"{ctx_window}\n\n"
            f"Generate compact, valid HTML5 page {i+1}/15: filename='{fname}', title='{title}', topic='{desc}'. "
            f"Include <nav> with links to the nav_hub pages plus prev='{prev_fname}' and next='{next_fname}', "
            f"inline <style> using Site-15 theme, main content, and exact footer. Output ONLY raw HTML."
        )
        raw, pt, ms = call_raw(url, model, "You are a web architect. Follow Site-15 specs strictly. /no_think", prompt)
        html = extract_html(raw)
        (orig_dir / fname).write_text(html, encoding="utf-8")
        orig_tokens += pt
        orig_ms += ms
        history.append(f"Generated {fname} ({title}) linking {prev_fname} -> {next_fname}.")

    # Mode B: Qwen3-8B + nexus_simple
    nexus_tokens = 0
    nexus_ms = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        with NexusMemory(
            save_dir=tmp,
            local_backend="lmstudio",
            llm_url=url,
            llm_model=model,
            llm_ctx_tokens=4096,
            llm_max_tokens=750,
            llm_temperature=0.1,
            disable_thinking=True,
            embed_provider="hash_offline",
            vector_sqlite_compression=True,
            use_bpcn=True,
            bpcn_compact_recurrence=True,
            bpcn_packed_bits=4,
            top_k=8,
            min_score=0.10,
            max_context_chars=2800,
        ) as mem:
            for spec in GLOBAL_SPECS:
                mem.pin_intent(spec, priority=2.0)
            mem.ingest_many(NOISE)
            for i, (fname, title, desc) in enumerate(PAGES):
                prev_fname = PAGES[(i - 1) % len(PAGES)][0]
                next_fname = PAGES[(i + 1) % len(PAGES)][0]
                ctx = mem.ask_context(
                    f"Generate page {fname} ({title}): {desc}; include nav_hub, prev={prev_fname}, next={next_fname}, theme, footer",
                    top_k=8,
                    min_score=0.10,
                    max_chars=2800,
                )
                reply = mem.llm.chat(
                    "You are a web architect. Strictly follow ALL rules in [USER INTENT BUFFER] and [MEMORY]. /no_think",
                    f"{ctx.prompt_context}\n\n"
                    f"Generate compact, valid HTML5 page {i+1}/15: filename='{fname}', title='{title}', topic='{desc}'. "
                    f"Include <nav> with links to the nav_hub pages plus prev='{prev_fname}' and next='{next_fname}', "
                    f"inline <style> using Site-15 theme, main content, and exact footer. Output ONLY raw HTML.",
                )
                html = extract_html(reply.text)
                (nexus_dir / fname).write_text(html, encoding="utf-8")
                mem.ingest(f"Page {fname} ({title}) generated linking {prev_fname} -> {next_fname}.")
                nexus_tokens += reply.prompt_tokens
                nexus_ms += reply.wall_ms

    report = {
        "model": model,
        "pages": len(PAGES),
        "original_llm": {
            "total_prompt_tokens": orig_tokens,
            "total_wall_ms": round(orig_ms, 2),
            **evaluate_site(orig_dir),
        },
        "nexus_simple_llm": {
            "total_prompt_tokens": nexus_tokens,
            "total_wall_ms": round(nexus_ms, 2),
            **evaluate_site(nexus_dir),
        },
    }
    report["comparison"] = {
        "prompt_token_reduction_x": round(orig_tokens / max(1, nexus_tokens), 2),
        "speedup_x": round(orig_ms / max(0.01, nexus_ms), 2),
    }
    (OUT_DIR / "report_15page.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # Print compact summary without huge per-page array
    compact = {k: v for k, v in report.items()}
    compact["original_llm"] = {k: v for k, v in report["original_llm"].items() if k != "details"}
    compact["nexus_simple_llm"] = {k: v for k, v in report["nexus_simple_llm"].items() if k != "details"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
