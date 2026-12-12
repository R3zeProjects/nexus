"""A resident llama-server replaces launching llama-cli and guessing token counts."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from nexus_simple.engine_rewriting import chat_endpoint
from nexus_simple.runtimes.local_llm import LocalLLMClient, LocalLLMConfig
from nexus_simple.verify_rewrite import TESTS, main


@dataclass
class Qwen4Config:
    endpoint_url: str = "http://127.0.0.1:8080"
    model: str = "local-model"
    context_size: int = 2048
    temperature: float = 0.0
    top_p: float = 0.95
    timeout_sec: int = 180


class Qwen4ManagerCLI:
    """Compatibility interface for a running local server. Use main for managed startup."""

    def __init__(self, config: Qwen4Config):
        self.config = config
        self.client = LocalLLMClient(
            LocalLLMConfig(
                endpoint_url=chat_endpoint(config.endpoint_url),
                model=config.model,
                ctx_tokens=config.context_size,
                temperature=config.temperature,
                top_p=config.top_p,
                timeout_s=config.timeout_sec,
                stream=True,
                max_retries=0,
                reasoning_mode="fast",
            )
        )

    def inference(self, prompt, max_tokens=256, temperature=None, **kwargs):
        if not 0 < max_tokens < self.config.context_size or not prompt.strip():
            raise ValueError("invalid input or output budget")
        start = perf_counter()
        reply = self.client.chat(
            "Answer the request directly.", prompt, max_tokens=max_tokens, temperature=temperature, **kwargs
        )
        elapsed = (perf_counter() - start) * 1000
        if not reply.text or reply.finish_reason not in (None, "stop", "eos"):
            raise RuntimeError(f"incomplete response: {reply.finish_reason}")
        return {
            "output": reply.text,
            "tokens_in": reply.prompt_tokens,
            "tokens_out": reply.completion_tokens if reply.usage_reported else None,
            "elapsed_ms": elapsed,
            "speed_tps": reply.completion_tokens * 1000 / elapsed if reply.usage_reported else None,
        }

    def benchmark(self, num_runs=5):
        if num_runs < 1:
            raise ValueError("num_runs must be positive")
        rows = [self.inference("Rewrite concisely: " + TESTS[i % len(TESTS)][0]) for i in range(num_runs)]
        elapsed = sum(x["elapsed_ms"] for x in rows)
        metered = all(x["tokens_out"] for x in rows)
        return {
            "runs": rows,
            "avg_elapsed_ms": elapsed / num_runs,
            "avg_speed_tps": sum(x["tokens_out"] for x in rows) * 1000 / elapsed if metered else None,
        }


if __name__ == "__main__":
    raise SystemExit(main())
