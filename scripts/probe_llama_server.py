"""Проверка совместимости клиента nexus_simple с запущенным llama-server.

Скрипт ничего не меняет на сервере: читает /props и /health, затем делает один
обычный и один потоковый чат через nexus_simple.LocalLLMClient. Печатает
возможности шаблона (chat_template_caps), фактический контекст слота и
тайминги, чтобы по ним, а не по догадке, решать, что клиенту нужно слать.

Запуск:
    python scripts/probe_llama_server.py --url http://127.0.0.1:8099
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus_simple.runtimes.local_llm import LocalLLMClient, LocalLLMConfig  # noqa: E402

def _get_json(url: str, *, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))

def _base_url(endpoint: str) -> str:
    """Принимает и голый хост, и полный /v1/chat/completions."""
    url = endpoint.strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/v1", "/chat/completions"):
        if url.endswith(suffix):
            return url[: -len(suffix)]
    return url

def _chat_url(endpoint: str) -> str:
    """Всегда возвращает полный путь к чату: клиент не дописывает его сам."""
    return f"{_base_url(endpoint)}/v1/chat/completions"

def describe_server(endpoint: str) -> dict:
    base = _base_url(endpoint)
    report: dict = {"base_url": base, "chat_url": _chat_url(endpoint)}

    try:
        health = _get_json(f"{base}/health", timeout=5.0)
        report["health"] = health
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        report["health_error"] = f"{type(exc).__name__}: {exc}"

    try:
        props = _get_json(f"{base}/props", timeout=10.0)
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        report["props_error"] = f"{type(exc).__name__}: {exc}"
        return report

    defaults = props.get("default_generation_settings") or {}
    caps = props.get("chat_template_caps") or {}
    report["model"] = props.get("model_path") or props.get("model_alias")
    report["build_info"] = props.get("build_info")
    report["total_slots"] = props.get("total_slots")
    report["n_ctx"] = defaults.get("n_ctx")
    report["chat_template_caps"] = caps
    report["supports_reasoning_effort"] = bool(caps.get("supports_reasoning_effort"))
    report["supports_tools"] = bool(caps.get("supports_tools"))
    report["endpoints"] = {
        "slots": props.get("endpoint_slots"),
        "metrics": props.get("endpoint_metrics"),
        "props": props.get("endpoint_props"),
    }
    template = props.get("chat_template") or ""
    report["template_has_thinking"] = "think" in template.lower()
    report["template_has_tools"] = "tools" in template.lower()
    return report

def probe_chat(endpoint: str, prompt: str, *, max_tokens: int) -> dict:
    cfg = LocalLLMConfig(
        endpoint_url=_chat_url(endpoint),
        model="local-model",
        ctx_tokens=2048,
        max_tokens=max_tokens,
        temperature=0.0,
        disable_thinking=True,
        timeout_s=180.0,
    )
    client = LocalLLMClient(cfg)

    started = time.perf_counter()
    reply = client.chat("Answer in one short sentence.", prompt, max_tokens=max_tokens, stream=False)
    plain_ms = (time.perf_counter() - started) * 1000.0

    deltas: list[str] = []
    started = time.perf_counter()
    streamed = client.stream_chat(
        "Answer in one short sentence.",
        prompt,
        max_tokens=max_tokens,
        on_token=deltas.append,
    )
    stream_ms = (time.perf_counter() - started) * 1000.0

    return {
        "plain": {
            "text": reply.text,
            "thinking_chars": len(reply.thinking),
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "tok_per_sec": reply.tok_per_sec,
            "wall_ms_reported": reply.wall_ms,
            "wall_ms_measured": round(plain_ms, 1),
            "reasoning_mode": reply.reasoning_mode,
        },
        "stream": {
            "text": streamed.text,
            "delta_count": len(deltas),
            "ttft_ms": streamed.ttft_ms,
            "completion_tokens": streamed.completion_tokens,
            "wall_ms_measured": round(stream_ms, 1),
        },
        "stream_matches_plain": streamed.text.strip() == reply.text.strip(),
    }

def main() -> int:
    parser = argparse.ArgumentParser(description="Проба совместимости с llama-server")
    parser.add_argument("--url", default="http://127.0.0.1:8099/v1/chat/completions")
    parser.add_argument("--prompt", default="Reply with the single word: ready")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--json", action="store_true", help="печатать только JSON-отчёт")
    args = parser.parse_args()

    report = describe_server(args.url)
    if "props_error" not in report:
        try:
            report["chat"] = probe_chat(args.url, args.prompt, max_tokens=args.max_tokens)
        except Exception as exc:  # noqa: BLE001 - диагностический скрипт
            report["chat_error"] = f"{type(exc).__name__}: {exc}"

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if "chat_error" not in report and "props_error" not in report else 1

    print(f"server:   {report.get('base_url')}")
    print(f"chat url: {report.get('chat_url')}")
    print(f"model:    {report.get('model')}")
    print(f"build:    {report.get('build_info')}")
    print(f"slots:    {report.get('total_slots')}  ctx/slot: {report.get('n_ctx')}")
    print(f"caps:     reasoning_effort={report.get('supports_reasoning_effort')} "
          f"tools={report.get('supports_tools')}")
    print(f"template: thinking={report.get('template_has_thinking')} tools={report.get('template_has_tools')}")
    if "props_error" in report:
        print(f"props_error: {report['props_error']}", file=sys.stderr)
        return 1
    chat = report.get("chat")
    if chat is None:
        print(f"chat_error: {report.get('chat_error')}", file=sys.stderr)
        return 1
    plain, stream = chat["plain"], chat["stream"]
    print(f"plain:    {plain['text']!r}  tokens={plain['prompt_tokens']}/{plain['completion_tokens']} "
          f"tps={plain['tok_per_sec']} wall={plain['wall_ms_measured']}ms mode={plain['reasoning_mode']}")
    print(f"stream:   {stream['text']!r} deltas={stream['delta_count']} ttft={stream['ttft_ms']}ms "
          f"wall={stream['wall_ms_measured']}ms")
    print(f"match:    plain == stream -> {chat['stream_matches_plain']}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
