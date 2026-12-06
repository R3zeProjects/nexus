"""Real-world example: Persistent Local Documentation & Operations Memory Assistant.

Demonstrates:
1. Ingesting real project documentation (README.md, CHANGELOG.md, ALPHA_RESULTS.md).
2. Tracking & updating operational facts with FactStore chronology.
3. Dynamic context budgeting (`ask_context_dynamic`) with latency & token telemetry.
4. Full entity decommissioning (`forget_entity` + `compact`).
5. Optional live Local LLM Q&A (`--live --backend lmstudio|ollama|llama_server|vllm`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nexus_simple import NexusMemory


def run_demo(*, live: bool = False, backend: str = "lmstudio", model: str = "local-model", save_dir: str | None = None) -> dict:
    docs = [REPO_ROOT / "README.md", REPO_ROOT / "CHANGELOG.md", REPO_ROOT / "ALPHA_RESULTS.md"]

    with tempfile.TemporaryDirectory() as tmp:
        mem_dir = save_dir or tmp
        with NexusMemory(
            save_dir=mem_dir,
            namespace="ops_assistant",
            local_backend=backend,
            llm_model=model,
            llm_ctx_tokens=4096,
            embed_provider="hash_offline" if not live else "local_http",
            use_bpcn=False,
        ) as mem:
            t0 = time.perf_counter()
            ingested_docs = []
            for doc in docs:
                if doc.exists():
                    info = mem.ingest_document(doc.name, doc.read_text(encoding="utf-8"))
                    ingested_docs.append(info)

            # Operational facts with update chronology
            mem.ingest("The port of Gateway-A is 8080.")
            mem.ingest("The port of Gateway-A is 9090.")
            mem.ingest("The status of Primary-DB is HEALTHY.")
            ingest_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # Query 1: Operational fact (expects latest revision 9090)
            q1 = "What is the port of Gateway-A?"
            r1 = mem.ask_context_dynamic(q1, model_ctx_tokens=4096)

            # Query 2: Documentation retrieval
            q2 = "What is ACSOE 0.2.0 native GGUF runtime?"
            r2 = mem.ask_context_dynamic(q2, model_ctx_tokens=4096)

            live_answer = None
            if live:
                live_answer = mem.ask(q2)["answer"]

            # Decommission Gateway-A completely
            deleted_facts = mem.forget_entity("Gateway-A")
            compacted = mem.compact()
            after_forget = mem.ask_context_dynamic(q1, model_ctx_tokens=4096)

            return {
                "ingested_docs": ingested_docs,
                "ingest_ms": ingest_ms,
                "stats_before_forget": {
                    "q1_mode": r1["context"].mode,
                    "q1_value": r1["context"].retrieved_value,
                    "q1_est_tokens": r1["est_context_tokens"],
                    "q2_mode": r2["context"].mode,
                    "q2_est_tokens": r2["est_context_tokens"],
                    "q2_preview": r2["context"].prompt_context[:220],
                },
                "forget_and_compact": {
                    "deleted_facts": deleted_facts,
                    "compacted": compacted,
                    "q1_after_forget_mode": after_forget["context"].mode,
                    "q1_after_forget_has_9090": "9090" in after_forget["context"].prompt_context,
                },
                "final_stats": mem.stats(),
                "live_answer": live_answer,
            }


def main() -> int:
    parser = argparse.ArgumentParser(description="NexusMemory Real-World Assistant Demo")
    parser.add_argument("--live", action="store_true", help="Query a running local LLM server")
    parser.add_argument("--backend", default="lmstudio", choices=("lmstudio", "ollama", "llama_server", "vllm"))
    parser.add_argument("--model", default="local-model")
    parser.add_argument("--save-dir", default=None)
    args = parser.parse_args()
    report = run_demo(live=args.live, backend=args.backend, model=args.model, save_dir=args.save_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
