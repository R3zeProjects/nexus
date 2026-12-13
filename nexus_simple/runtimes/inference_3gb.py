"""Compatibility adapter for constrained machines. All calls use the shared engine."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from ..engine_rewriting import RewritingEngine, RewritingEngineConfig, chat_endpoint
from .local_llm import LocalLLMClient, LocalLLMConfig


@dataclass
class InferenceProfile3GB:
    endpoint_url: str = "http://127.0.0.1:8080/v1/chat/completions"
    model: str = "local-model"
    ctx_tokens: int = 2048
    max_tokens: int = 256
    temperature: float = 0.7
    disable_thinking: bool = True
    reasoning_mode: str = "fast"
    max_retries: int = 1
    timeout_s: float = 60.0
    stream: bool = True

    @classmethod
    def for_fast_rewrite(cls):
        return cls(ctx_tokens=2048, max_tokens=256, temperature=0.5)

    @classmethod
    def for_quality_rewrite(cls):
        return cls(ctx_tokens=4096, max_tokens=512, temperature=0.7)

    @classmethod
    def for_batch_processing(cls):
        return cls(temperature=0.6, stream=False)

    def to_local_llm_config(self):
        return LocalLLMConfig(**{**vars(self), "endpoint_url": chat_endpoint(self.endpoint_url)})


@dataclass
class RewriteTask:
    text: str
    style: str = "default"
    max_tokens: int | None = None
    output: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    elapsed_ms: float = 0.0
    ttft_ms: float | None = None
    tps: float = 0.0
    success: bool = False
    error: str = ""
    usage_reported: bool = False
    memory_error: str | None = None

    @property
    def throughput_ok(self) -> bool:
        return self.success and self.usage_reported and self.tps >= 10.0


class InferenceOptimizer:
    """Estimates only. Pass real bytes/token for the selected KV geometry."""

    @staticmethod
    def estimate_vram_usage(
        context_tokens=2048, batch_size=1, model_size_gb=2.5, *, kv_bytes_per_token=102400
    ):
        if context_tokens < 0 or batch_size < 1 or kv_bytes_per_token < 1 or model_size_gb < 0:
            raise ValueError("invalid memory dimensions")
        return model_size_gb + context_tokens * batch_size * kv_bytes_per_token / 2**30

    @staticmethod
    def recommend_context_for_memory(
        available_vram_gb=3.0, model_size_gb=2.5, *, kv_bytes_per_token=102400, batch_size=1, headroom_gb=0.3
    ):
        if min(available_vram_gb, model_size_gb, headroom_gb) < 0 or min(kv_bytes_per_token, batch_size) < 1:
            raise ValueError("invalid memory geometry")
        budget = max(0, available_vram_gb - model_size_gb - headroom_gb)
        tokens = math.floor(budget * 2**30 / (kv_bytes_per_token * batch_size))
        return min(4096, (tokens // 256) * 256)

    @staticmethod
    def check_memory_headroom(current_usage_gb, total_available_gb=3.0, min_headroom_gb=0.3):
        return total_available_gb - current_usage_gb >= min_headroom_gb

    @staticmethod
    def parse_inference_metrics(reply):
        return {
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "tokens_per_sec": reply.tok_per_sec,
            "ttft_ms": reply.ttft_ms,
            "wall_ms": reply.wall_ms,
        }


class RewritingEngineOptimized:
    def __init__(
        self,
        profile: InferenceProfile3GB | None = None,
        endpoint_url: str | None = None,
        enable_memory: bool = True,
        enable_metrics: bool = True,
    ):
        self.profile = p = replace(profile) if profile is not None else InferenceProfile3GB()
        p.endpoint_url = chat_endpoint(endpoint_url or p.endpoint_url)
        self.client = LocalLLMClient(p.to_local_llm_config())
        self.enable_metrics = enable_metrics
        self._engine = RewritingEngine(
            RewritingEngineConfig(
                model_endpoint=p.endpoint_url,
                model_name=p.model,
                ctx_tokens=p.ctx_tokens,
                max_tokens=p.max_tokens,
                temperature=p.temperature,
                timeout_s=p.timeout_s,
                max_retries=p.max_retries,
                enable_streaming=p.stream,
                use_nexus_memory=enable_memory,
                use_nexus_retrieval=False,
                collect_metrics=enable_metrics,
                cache_similar_rewrites=False,
                batch_size=1,
            ),
            client=self.client,
        )
        self.memory = self._engine.get_nexus_memory()
        self.metrics: deque[RewriteTask] = deque(maxlen=self._engine.config.history_size)

    async def rewrite(
        self,
        text: str,
        style: str = "default",
        system_prompt: str | None = None,
        track_in_memory: bool = True,
    ) -> RewriteTask:
        task = RewriteTask(text, style, self.profile.max_tokens)
        try:
            result = await self._engine.rewrite_result(
                text, style, system_prompt=system_prompt, track_in_memory=track_in_memory
            )
            m = result.metrics
            task.output = result.output
            task.tokens_in, task.tokens_out = m.tokens_in, m.tokens_out
            task.ttft_ms, task.elapsed_ms, task.tps = m.ttft_ms, m.elapsed_ms, m.tps or 0
            task.success, task.usage_reported, task.memory_error = True, m.usage_reported, m.memory_error
        except Exception as exc:  # noqa: BLE001 - the legacy API returns failed tasks
            task.error = str(exc)
        if self.enable_metrics:
            self.metrics.append(replace(task, text="", output=""))
        return task

    async def rewrite_batch(
        self,
        texts: list[str],
        style: str = "default",
        progress_callback: Callable[[int, int], None] | None = None,
    ):
        out = []
        for text in texts:
            out.append(await self.rewrite(text, style))
            if progress_callback:
                progress_callback(len(out), len(texts))
        return out

    def get_metrics_summary(self):
        data = self._engine.get_metrics_summary()
        data["avg_output_tokens"] = data["tokens_out"] / max(1, data["successful"])
        data["error_rate"] = data["failed"] / max(1, data["count"])
        data["meets_10tps_target"] = (
            not data["failed"] and not data["unmetered"] and (data["avg_tokens_per_sec"] or 0) >= 10
        )
        return data

    def print_metrics_report(self):
        print(json.dumps(self.get_metrics_summary(), indent=2))

    def save_metrics(self, filepath: Path | str):
        data = {
            "summary": self.get_metrics_summary(),
            "tasks": [
                {k: v for k, v in vars(t).items() if k not in {"text", "output", "error"}}
                for t in self.metrics
            ],
        }
        Path(filepath).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")

    def close(self):
        self._engine.close()
        close_client = getattr(self.client, "close", None)
        if callable(close_client):
            close_client()
