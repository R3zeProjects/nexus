"""Global A/B test: Generate a VS Code-styled HTML page using Original Qwen3-8B vs Qwen3-8B + nexus_simple."""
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

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO_ROOT / "scratch_ab")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPEC_TURNS = [
    "The theme of VSCode-UI is Dark+ (#1e1e1e editor, #252526 sidebar, #333333 activity bar, #007acc status bar).",
    "The title of VSCode-UI is nexus_simple — VS Code Workspace.",
    "The sidebar_files of VSCode-UI are memory.py, engine.py, packed_layers.py, cli.py, README.md.",
    "The active_tab of VSCode-UI is engine.py.",
    "The terminal_output of VSCode-UI is Ran 69 tests in 13.518s — OK (skipped=2).",
    "The status_bar of VSCode-UI is main* | Python 3.12.10 | UTF-8 | BPCN 4-bit: 361 KB.",
]

NOISE_TURNS = [
    f"Build log #{i}: module_{i % 12}.py compiled in {10 + (i % 9)}ms, cache_hit=true, warnings=0."
    for i in range(70)
]

TASK_QUESTION = (
    "Generate a single complete self-contained HTML5 page (with inline <style>) in VS Code Dark+ style "
    "using the exact VSCode-UI specifications from memory/logs: "
    "1) top titlebar, 2) left activity bar with SVG icons, 3) explorer sidebar listing the exact sidebar_files, "
    "4) editor area with active_tab open and realistic Python code snippet for NexusEngine, "
    "5) bottom integrated terminal showing the exact terminal_output, "
    "6) bottom status_bar showing the exact status_bar text. "
    "Output ONLY raw HTML starting with <!DOCTYPE html> and nothing else."
)


def extract_html(text: str) -> str:
    m = re.search(r"<!DOCTYPE html.*</html>", text, re.S | re.I)
    if m:
        return m.group(0)
    text = re.sub(r"^```html\s*|^```\s*|```$", "", text.strip(), flags=re.M).strip()
    return text


def call_raw_llm(url: str, model: str, system: str, user: str, max_tokens: int = 1200) -> dict:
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


def main() -> int:
    url = "http://127.0.0.1:1234/v1/chat/completions"
    model = "qwen3-8b"
    all_lines = NOISE_TURNS[:35] + SPEC_TURNS[:3] + NOISE_TURNS[35:] + SPEC_TURNS[3:]
    full_log = "\n".join(all_lines)

    # 1. Original Qwen3-8B (full log in prompt)
    orig = call_raw_llm(
        url,
        model,
        "You are a frontend engineer. Use ONLY the specifications in the session log. /no_think",
        f"{full_log}\n\n{TASK_QUESTION}",
        max_tokens=1400,
    )
    orig_html = extract_html(orig["text"])
    (OUT_DIR / "vscode_orig.html").write_text(orig_html, encoding="utf-8")

    # 2. Qwen3-8B + modified nexus_simple
    with tempfile.TemporaryDirectory() as tmp:
        with NexusMemory(
            save_dir=tmp,
            local_backend="lmstudio",
            llm_url=url,
            llm_model=model,
            llm_ctx_tokens=4096,
            llm_max_tokens=1400,
            llm_temperature=0.1,
            disable_thinking=True,
            embed_provider="hash_offline",
            vector_sqlite_compression=True,
            use_bpcn=True,
            bpcn_compact_recurrence=True,
            bpcn_packed_bits=4,
            top_k=6,
            max_context_chars=2400,
        ) as mem:
            mem.ingest_many(all_lines)
            # Retrieve all VSCode-UI specs via dynamic context
            ctx = mem.ask_context("VSCode-UI theme title sidebar_files active_tab terminal_output status_bar", top_k=8, min_score=0.20, max_chars=2400)
            reply = mem.llm.chat(
                "You are a frontend engineer. Use ONLY the [MEMORY] records below. /no_think",
                f"{ctx.prompt_context}\n\n{TASK_QUESTION}",
            )
            nexus_html = extract_html(reply.text)
            (OUT_DIR / "vscode_nexus.html").write_text(nexus_html, encoding="utf-8")
            bpcn_bytes = mem.bpcn_status()["weight_bytes"]

    summary = {
        "orig": {
            "prompt_tokens": orig["prompt_tokens"],
            "completion_tokens": orig["completion_tokens"],
            "wall_ms": orig["wall_ms"],
            "html_bytes": len(orig_html.encode("utf-8")),
            "has_all_files": all(f in orig_html for f in ("memory.py", "engine.py", "packed_layers.py", "cli.py")),
            "has_terminal": "69 tests" in orig_html,
        },
        "nexus": {
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "wall_ms": reply.wall_ms,
            "html_bytes": len(nexus_html.encode("utf-8")),
            "bpcn_ram_bytes": bpcn_bytes,
            "has_all_files": all(f in nexus_html for f in ("memory.py", "engine.py", "packed_layers.py", "cli.py")),
            "has_terminal": "69 tests" in nexus_html,
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
