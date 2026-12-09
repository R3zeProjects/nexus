"""Воспроизводимый замер retrieval без внешней LLM.

Режим retrieval работает офлайн: используется детерминированный эмбеддер
hash_offline из пакета nexus_simple, поэтому результат не зависит от наличия
GPU, локального сервера и скачанных моделей.

Режим llm дополнительно вызывает mem.ask(), если поднят OpenAI-совместимый
сервер; при неудаче фиксируется причина в отчёте, а не падение скрипта.

Пример:
    python benchmarks/repro/run.py --mode retrieval --repeats 3 --out repro.json

Выход: JSON с полями commit, python, platform, hardware, mode, repeats,
queries, hit_rate, p50_ms, p95_ms, per_query, failures.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

FACTS: list[str] = [
    "Sensor Zorb transmits at 73 MHz.",
    "Sensor Zorb was retuned to 91 MHz on the second run.",
    "The access code of Unit-C9 is Z8Q2.",
    "Unit-C9 is located in the north vault.",
    "Backup Reactor B is offline since the maintenance window.",
    "Reactor Alpha switched to active mode at 14:20.",
    "Coolant loop three runs at 4.2 bar.",
    "Operator badge for the north vault is NC-4411.",
    "The primary coolant is a lithium-bromide mixture.",
    "Sensor Kestrel reports humidity at 38 percent.",
    "Maintenance window for Unit-C9 is every second Tuesday.",
    "Reactor Alpha nominal output is 320 megawatts.",
    "Control room channel four handles emergency paging.",
    "Spare valve V-17 is stored in the south depot.",
    "The south depot keeps a two-week supply of filters.",
    "Calibration sheet for Sensor Kestrel was signed by Operator NC-4411.",
    "Backup Reactor B last ran in March.",
    "Coolant loop three shares a pump with loop two.",
    "Emergency paging on channel four was tested last Friday.",
    "Reactor Alpha output was derated to 280 megawatts during the test.",
]

QUERIES: list[tuple[str, str]] = [
    ("At what frequency does Sensor Zorb transmit?", "91 mhz"),
    ("What is the access code of Unit-C9?", "z8q2"),
    ("Where is Unit-C9 located?", "north vault"),
    ("What is the status of Backup Reactor B?", "offline"),
    ("What is the status of Reactor Alpha?", "active"),
    ("What pressure does coolant loop three run at?", "4.2 bar"),
    ("What is the operator badge for the north vault?", "nc-4411"),
    ("What is the nominal output of Reactor Alpha?", "320 megawatts"),
    ("Which channel handles emergency paging?", "channel four"),
    ("Where is spare valve V-17 stored?", "south depot"),
]


def git_commit() -> str:
    """Короткий хеш текущего коммита или строка с причиной отсутствия."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return "no-git"
    if completed.returncode != 0:
        return "no-git"
    return completed.stdout.strip() or "no-git"


def hardware_info() -> dict[str, Any]:
    """Снимок окружения, влияющего на результат."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": None,
        "torch": None,
        "cuda": None,
    }
    try:
        import os

        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch"] = "not-installed"
    return info


def percentile(values: list[float], fraction: float) -> float:
    """Простой перцентиль без внешних зависимостей."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = int(round(fraction * (len(ordered) - 1)))
    index = max(0, min(index, len(ordered) - 1))
    return ordered[index]


def run_retrieval(repeats: int, llm_mode: bool) -> dict[str, Any]:
    """Основной замер: ingestion плюс выборка контекста по вопросам."""
    from nexus_simple import NexusMemory

    timings: list[float] = []
    per_query: list[dict[str, Any]] = []
    failures: list[str] = []

    for run_index in range(repeats):
        with tempfile.TemporaryDirectory(prefix="nexus-repro-") as tmp_dir:
            kwargs: dict[str, Any] = {
                "save_dir": Path(tmp_dir) / "memory",
                "namespace": f"repro_{run_index}",
                "embed_provider": "hash_offline",
            }
            if llm_mode:
                kwargs.update(
                    {
                        "local_backend": "llama_server",
                        "llm_model": "qwen3-8b",
                        "llm_ctx_tokens": 2048,
                        "disable_thinking": True,
                    }
                )

            try:
                memory = NexusMemory(**kwargs)
            except Exception as error:
                failures.append(f"инициализация NexusMemory: {error}")
                break

            with memory:
                memory.ingest_many(FACTS)

                for question, needle in QUERIES:
                    started = time.perf_counter()
                    try:
                        context = memory.ask_context_dynamic(question)
                    except Exception as error:
                        failures.append(f"ask_context_dynamic: {error}")
                        continue
                    elapsed_ms = (time.perf_counter() - started) * 1000.0

                    if isinstance(context, dict):
                        text = json.dumps(context, ensure_ascii=False, default=str)
                    else:
                        text = str(context)

                    hit = needle in text.lower()
                    timings.append(elapsed_ms)
                    per_query.append(
                        {
                            "run": run_index,
                            "question": question,
                            "hit": hit,
                            "ms": round(elapsed_ms, 3),
                            "context_chars": len(text),
                        }
                    )

                if llm_mode:
                    try:
                        started = time.perf_counter()
                        answer = memory.ask(QUERIES[0][0])
                        elapsed_ms = (time.perf_counter() - started) * 1000.0
                        per_query.append(
                            {
                                "run": run_index,
                                "question": QUERIES[0][0],
                                "llm": True,
                                "ms": round(elapsed_ms, 3),
                                "answer_preview": str(answer)[:200],
                            }
                        )
                    except Exception as error:
                        failures.append(f"ask: {error}")

    hits = [item for item in per_query if item.get("hit") is not None]
    hit_rate = (
        sum(1 for item in hits if item["hit"]) / len(hits) if hits else 0.0
    )
    return {
        "hit_rate": round(hit_rate, 4),
        "p50_ms": round(statistics.median(timings), 3) if timings else 0.0,
        "p95_ms": round(percentile(timings, 0.95), 3) if timings else 0.0,
        "per_query": per_query,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Воспроизводимый замер nexus retrieval")
    parser.add_argument("--mode", choices=["retrieval", "llm"], default="retrieval")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", default=None, help="путь к JSON-файлу результата")
    args = parser.parse_args()

    if args.repeats < 1:
        print("--repeats должен быть >= 1", file=sys.stderr)
        return 2

    result: dict[str, Any] = {
        "commit": git_commit(),
        "mode": args.mode,
        "repeats": args.repeats,
        "queries": len(QUERIES),
        "hardware": hardware_info(),
    }

    try:
        result.update(run_retrieval(args.repeats, args.mode == "llm"))
    except ImportError as error:
        result["failures"] = [f"импорт nexus_simple: {error}"]
    except Exception as error:
        result["failures"] = [f"непредвиденная ошибка: {error}"]

    payload = json.dumps(result, ensure_ascii=False, indent=2)
    print(payload)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
        print(f"\nРезультат сохранён: {out_path}", file=sys.stderr)

    if result.get("failures"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
