"""Controlled A/B benchmark: Original LLM (full-history prompt) vs Modified nexus_simple."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from nexus_simple import NexusMemory
from nexus_simple.memory_core.neural import Router
from nexus_simple.runtimes.packed_layers import module_tensor_bytes, pack_module


FACTS = [
    ("The access code of Unit-A1 is K9M2.", "What is the access code of Unit-A1?", "K9M2"),
    ("The frequency of Sensor Zorb is 73 MHz.", None, None),
    ("The frequency of Sensor Zorb was updated: The frequency of Sensor Zorb is 91 MHz.", "What is the frequency of Sensor Zorb?", "91"),
    ("The status of Cooling Loop 4 is STANDBY.", "What is the status of Cooling Loop 4?", "STANDBY"),
    ("The port of Telemetry-GW is 8443.", "What is the port of Telemetry-GW?", "8443"),
    ("The threshold of Valve-X7 is 42 bar.", "What is the threshold of Valve-X7?", "42"),
]

NOISE = [
    f"Diagnostic log #{i}: subsystem bus-{i % 9} voltage={(3.2 + (i % 5) * 0.01):.2f}V, crc=OK, temp={24 + (i % 8)}C, packet_loss=0%."
    for i in range(60)
]


def call_openai_chat(url: str, model: str, system: str, user: str, max_tokens: int = 48) -> tuple[str, int, int, float]:
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), wall_ms


def bench_neural_router() -> dict:
    router_fp32 = Router().eval()
    fp32_bytes = module_tensor_bytes(router_fp32)
    x = torch.randint(0, 4096, (32, 16, 10), dtype=torch.long)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            router_fp32(x)
    fp32_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    pack_module(router_fp32, bits=4)
    p4_bytes = module_tensor_bytes(router_fp32)
    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            router_fp32(x)
    p4_ms = (time.perf_counter() - t1) * 1000.0 / 20.0

    return {
        "fp32_bytes": fp32_bytes,
        "packed_4bit_bytes": p4_bytes,
        "ram_compression_x": round(fp32_bytes / p4_bytes, 2),
        "fp32_batch32_ms": round(fp32_ms, 2),
        "packed_4bit_batch32_ms": round(p4_ms, 2),
    }


def run_ab(url: str, model: str) -> dict:
    session_lines = NOISE[:30] + [f for f, _, _ in FACTS[:3]] + NOISE[30:] + [f for f, _, _ in FACTS[3:]]
    full_history = "\n".join(session_lines)
    qa_pairs = [(q, exp) for _, q, exp in FACTS if q is not None]

    # Mode A: Original LLM with full history in prompt
    sys_a = "Answer concisely using ONLY the session log. If a fact is updated later, use the latest value. /no_think"
    orig_results = []
    for q, exp in qa_pairs:
        ans, pt, ct, ms = call_openai_chat(url, model, sys_a, f"{full_history}\n\nQuestion: {q}")
        orig_results.append({
            "question": q,
            "expected": exp,
            "answer": ans,
            "correct": exp.lower() in ans.lower(),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "wall_ms": round(ms, 2),
        })

    # Mode B: Modified nexus_simple (compressed SQLite + sparse/4-bit BPCN + dynamic retrieval)
    with tempfile.TemporaryDirectory() as tmp:
        with NexusMemory(
            save_dir=tmp,
            local_backend="lmstudio",
            llm_url=url,
            llm_model=model,
            llm_ctx_tokens=2048,
            llm_max_tokens=48,
            disable_thinking=True,
            embed_provider="hash_offline",
            vector_sqlite_compression=True,
            use_bpcn=True,
            bpcn_compact_recurrence=True,
            bpcn_packed_bits=4,
        ) as mem:
            t_ing = time.perf_counter()
            mem.ingest_many(session_lines)
            ingest_ms = round((time.perf_counter() - t_ing) * 1000.0, 2)
            mod_results = []
            for q, exp in qa_pairs:
                res = mem.ask(q)
                mod_results.append({
                    "question": q,
                    "expected": exp,
                    "answer": res["answer"],
                    "correct": exp.lower() in res["answer"].lower(),
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "retrieve_ms": res["retrieve_ms"],
                    "wall_ms": round(res["wall_ms"], 2),
                    "mode": res["mode"],
                })
            bpcn_bytes = mem.bpcn_status()["weight_bytes"]
            db_bytes = (Path(tmp) / "vectors_default.db").stat().st_size

    orig_tokens = sum(r["prompt_tokens"] for r in orig_results)
    mod_tokens = sum(r["prompt_tokens"] for r in mod_results)
    orig_ms = sum(r["wall_ms"] for r in orig_results)
    mod_ms = sum(r["wall_ms"] for r in mod_results)

    return {
        "model": model,
        "history_chars": len(full_history),
        "history_lines": len(session_lines),
        "original_llm": {
            "accuracy": f"{sum(r['correct'] for r in orig_results)}/{len(orig_results)}",
            "total_prompt_tokens": orig_tokens,
            "avg_prompt_tokens": round(orig_tokens / len(orig_results), 1),
            "total_wall_ms": round(orig_ms, 2),
            "avg_wall_ms": round(orig_ms / len(orig_results), 2),
            "details": orig_results,
        },
        "modified_nexus_simple": {
            "accuracy": f"{sum(r['correct'] for r in mod_results)}/{len(mod_results)}",
            "total_prompt_tokens": mod_tokens,
            "avg_prompt_tokens": round(mod_tokens / len(mod_results), 1),
            "total_wall_ms": round(mod_ms, 2),
            "avg_wall_ms": round(mod_ms / len(mod_results), 2),
            "ingest_ms": ingest_ms,
            "bpcn_ram_bytes": bpcn_bytes,
            "sqlite_compressed_bytes": db_bytes,
            "details": mod_results,
        },
        "comparison": {
            "prompt_token_reduction_x": round(orig_tokens / max(1, mod_tokens), 2),
            "speedup_x": round(orig_ms / max(0.01, mod_ms), 2),
        },
        "neural_router_ab": bench_neural_router(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    parser.add_argument("--model", default="qwen3-8b")
    args = parser.parse_args()
    print(json.dumps(run_ab(args.url, args.model), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
