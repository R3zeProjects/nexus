"""A single bounded async execution path for text and image-prompt rewriting."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .engine import NexusEngine
from .runtimes.local_llm import LocalLLMClient, LocalLLMConfig


def chat_endpoint(value: str) -> str:
    """Accept an origin, /v1, a proxy prefix or the complete chat URL."""
    url = urlsplit(value.strip())
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
        raise ValueError("Provide an HTTP(S) endpoint without embedded credentials")
    path = url.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions" if path.endswith("/v1") else "/v1/chat/completions"
    return urlunsplit((url.scheme, url.netloc, path, url.query, ""))


@dataclass
class RewritingEngineConfig:
    use_nexus_memory: bool = True
    use_nexus_retrieval: bool = True
    model_endpoint: str = "http://127.0.0.1:8080/v1/chat/completions"
    model_name: str = "local-model"
    ctx_tokens: int = 2048
    max_tokens: int = 256
    inference_profile: str = "balanced"
    temperature: float = 0.7
    top_p: float = 0.9
    disable_thinking: bool = True
    batch_size: int = 1
    enable_streaming: bool = False
    collect_metrics: bool = True
    cache_similar_rewrites: bool = True
    cache_ttl_seconds: float = 3600
    # Retained for source compatibility. Device KV caching belongs to the server.
    use_vram_cache: bool = False
    kv_cache_pool_size: int = 2
    prefetch_embeddings: bool = False
    style_presets: dict[str, str] = field(
        default_factory=lambda: {
            "default": "Improve clarity while preserving tone.",
            "formal": "Use professional, grammatically correct language.",
            "casual": "Use friendly, conversational language.",
            "technical": "Use precise technical terminology.",
            "creative": "Use vivid, original phrasing.",
            "simplified": "Use simple, accessible language.",
            "concise": "Convert each message to a brief direct sentence in its original language, at most half the original length if possible. Delete all greetings and introductory phrases. Keep facts and dates. Only output the rewritten sentence.",
            "expanded": "Explain the existing ideas in more detail.",
            "professional": "Use professional business language suitable for workplace communication.",
        }
    )
    max_cache_size: int = 128
    cache_bytes: int = 4 << 20
    history_size: int = 512
    timeout_s: float = 60.0
    max_retries: int = 1
    seed: int | None = None

    def __post_init__(self):
        if self.batch_size < 1 or self.history_size < 1:
            raise ValueError("batch_size and history_size must be positive")
        if min(self.cache_bytes, self.max_cache_size, self.cache_ttl_seconds) < 0:
            raise ValueError("cache bounds must be non-negative")
        if not 0 < self.max_tokens < self.ctx_tokens:
            raise ValueError("reserve a positive part of the context for input")
        if self.inference_profile not in {"fast", "balanced", "quality"}:
            raise ValueError("unknown inference_profile")
        if not 0 < self.top_p <= 1 or self.timeout_s <= 0 or self.max_retries < 0:
            raise ValueError("invalid sampler or transport settings")

    def to_local_llm_config(self, *, stream: bool | None = None) -> LocalLLMConfig:
        """Build the LocalLLMConfig matching this engine configuration."""
        return LocalLLMConfig(
            endpoint_url=chat_endpoint(self.model_endpoint),
            model=self.model_name,
            ctx_tokens=self.ctx_tokens,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stream=self.enable_streaming if stream is None else stream,
            reasoning_mode="fast",
            disable_thinking=self.disable_thinking,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            seed=self.seed,
        )


@dataclass
class RewriteMetrics:
    text_length: int = 0
    output_length: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    elapsed_ms: float = 0.0
    ttft_ms: float | None = None
    cache_hit: bool = False
    quality_score: float | None = None
    tps: float | None = None
    usage_reported: bool = False
    finish_reason: str | None = None
    error: str | None = None
    memory_error: str | None = None


@dataclass(frozen=True)
class RewriteResult:
    output: str
    metrics: RewriteMetrics


class RewriteError(RuntimeError):
    """No complete rewrite was produced; the input was not cached as an answer."""


class RewritingEngine:
    """Use one engine per event loop. Caller-owned NexusEngine instances stay open."""

    def __init__(
        self,
        config: RewritingEngineConfig | None = None,
        nexus_engine: NexusEngine | None = None,
        llm_client=None,
        *,
        client=None,
    ):
        if llm_client is not None and client is not None:
            raise ValueError("Pass either llm_client or client, not both")
        supplied_client = client if client is not None else llm_client
        cfg = self.config = replace(config) if config is not None else RewritingEngineConfig()
        self._own_client = supplied_client is None
        self.llm_client = (
            supplied_client if supplied_client is not None else LocalLLMClient(cfg.to_local_llm_config())
        )
        self._own_nexus = cfg.use_nexus_memory and nexus_engine is None
        self.nexus = nexus_engine
        if self._own_nexus:
            self.nexus = NexusEngine(embed_provider="hash_offline", use_bpcn=False, vector_backend="memory")
        self._slots = asyncio.Semaphore(cfg.batch_size)
        self._pool = ThreadPoolExecutor(max_workers=cfg.batch_size, thread_name_prefix="nexus-rewrite")
        self._closed = False
        self._cache: OrderedDict[bytes, tuple[float, str, int]] = OrderedDict()
        self._bytes = 0
        self.max_cache_size = cfg.max_cache_size
        self.history: deque[RewriteMetrics] = deque(maxlen=cfg.history_size)
        self.total_rewrites = self.total_tokens_in = self.total_tokens_out = self.cache_hits = self.failed = 0
        self.total_time_ms = self._metered_ms = 0.0
        self._metered_tokens = 0
        self._unmetered = 0
        self._ttft_count = 0
        self._ttft_sum = 0.0

    def _record(self, m: RewriteMetrics) -> None:
        if not self.config.collect_metrics:
            return
        self.history.append(replace(m))
        self.total_rewrites += 1
        self.total_time_ms += m.elapsed_ms
        if m.cache_hit:
            self.cache_hits += 1
        elif m.error:
            self.failed += 1
        else:
            self.total_tokens_in += m.tokens_in
            self.total_tokens_out += m.tokens_out
            if m.usage_reported:
                self._metered_ms += m.elapsed_ms
                self._metered_tokens += m.tokens_out
            else:
                self._unmetered += 1
            if m.ttft_ms is not None:
                self._ttft_count += 1
                self._ttft_sum += m.ttft_ms

    def _lookup(self, key: bytes) -> str | None:
        hit = self._cache.get(key)
        if hit is None:
            return None
        when, text, cost = hit
        if time.monotonic() - when >= self.config.cache_ttl_seconds:
            self._bytes -= cost
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        return text

    def _store(self, key: bytes, text: str) -> None:
        cost = len(key) + len(text.encode("utf-8"))
        if cost > self.config.cache_bytes or self.max_cache_size <= 0:
            return
        old = self._cache.pop(key, None)
        if old is not None:
            self._bytes -= old[2]
        while self._cache and (
            len(self._cache) >= self.max_cache_size or self._bytes + cost > self.config.cache_bytes
        ):
            self._bytes -= self._cache.popitem(last=False)[1][2]
        self._cache[key] = (time.monotonic(), text, cost)
        self._bytes += cost

    def _instruction(self, style: str) -> str:
        cfg = self.config
        tone = cfg.style_presets.get(style, f"Use the following style: {style}.")
        if style == "concise" and cfg.inference_profile == "balanced":
            return tone
        detail = {
            "fast": "Be concise.",
            "balanced": "",
            "quality": "Check names, numbers, grammar and consistency before answering.",
        }[cfg.inference_profile]
        return (
            "Rewrite the supplied text. Preserve meaning, names, facts and language. "
            f"{tone} {detail} Return only the rewritten text."
        ).strip()

    async def rewrite_result(
        self,
        text: str,
        style: str = "default",
        max_tokens: int | None = None,
        stream: bool | None = None,
        *,
        system_prompt: str | None = None,
        track_in_memory: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> RewriteResult:
        """Return the answer and per-call observations. on_token runs on the event loop."""
        if self._closed:
            raise RuntimeError("rewriting engine is closed")
        cfg = self.config
        limit = cfg.max_tokens if max_tokens is None else max_tokens
        if not text.strip() or not 0 < limit < cfg.ctx_tokens:
            raise ValueError("nonempty text and 0 < max_tokens < ctx_tokens are required")
        live = (cfg.enable_streaming if stream is None else stream) or on_token is not None
        loop = asyncio.get_running_loop()
        start = time.perf_counter()
        m = RewriteMetrics(text_length=len(text))
        async with self._slots:
            if self._closed:
                raise RuntimeError("rewriting engine is closed")
            try:
                instruction = system_prompt or self._instruction(style)
                user = "Text to rewrite:\n" + text
                memory = self.get_nexus_memory() if cfg.use_nexus_memory else None
                if memory is not None and cfg.use_nexus_retrieval:
                    context = memory.ask_context(
                        text, max_chars=min(800, cfg.ctx_tokens // 3), check_cold=False, promote_cold=False
                    )
                    if context.mode != "miss" and context.prompt_context:
                        user = (
                            "Terminology reference only:\n"
                            + context.prompt_context
                            + "\n\nText to rewrite:\n"
                            + text
                        )
                key = hashlib.sha256(
                    json.dumps(
                        [
                            instruction,
                            user,
                            style,
                            limit,
                            cfg.model_name,
                            cfg.temperature,
                            cfg.top_p,
                            cfg.seed,
                        ],
                        ensure_ascii=False,
                    ).encode()
                ).digest()
                cacheable = cfg.cache_similar_rewrites and cfg.cache_ttl_seconds > 0
                hit = self._lookup(key) if cacheable else None
                if hit is not None:
                    if on_token:
                        on_token(hit)
                    m.cache_hit = True
                    answer = hit
                else:
                    active = True
                    first_ms = None
                    callback_error = None

                    def emit(delta: str):
                        nonlocal first_ms
                        if delta and first_ms is None:
                            first_ms = (time.perf_counter() - start) * 1000
                        if on_token and active:
                            loop.call_soon_threadsafe(deliver, delta)

                    def deliver(delta: str):
                        nonlocal callback_error
                        if active and callback_error is None:
                            try:
                                on_token(delta)
                            except Exception as exc:  # noqa: BLE001 - re-raised on the awaiting task
                                callback_error = exc

                    call = partial(
                        self.llm_client.chat,
                        instruction,
                        user,
                        max_tokens=limit,
                        stream=live,
                        on_token=emit if live else None,
                    )
                    try:
                        reply = await loop.run_in_executor(self._pool, call)
                    finally:
                        active = False
                    if callback_error is not None:
                        raise callback_error
                    answer = reply.text.strip()
                    m.finish_reason = getattr(reply, "finish_reason", None)
                    if not answer or m.finish_reason not in (None, "stop", "eos"):
                        raise RewriteError(f"empty or incomplete reply (finish_reason={m.finish_reason})")
                    m.ttft_ms = first_ms
                    m.usage_reported = getattr(reply, "usage_reported", True) and reply.completion_tokens > 0
                    m.tokens_in = reply.prompt_tokens
                    m.tokens_out = reply.completion_tokens if m.usage_reported else 0
                if self._closed:
                    raise RuntimeError("engine closed while generating")
                if memory is not None and track_in_memory:
                    # Cold history is searchable but must not overwrite exact user facts.
                    try:
                        memory.tiered.record_cold(
                            json.dumps(
                                {"source": text, "rewrite": answer, "style": style}, ensure_ascii=False
                            ),
                            source="rewrite",
                            doc_id=key.hex(),
                        )
                    except Exception as exc:  # noqa: BLE001 - the optional memory sink cannot invalidate an answer
                        m.memory_error = type(exc).__name__
                if cacheable and hit is None:
                    self._store(key, answer)
                m.output_length = len(answer)
            except (Exception, asyncio.CancelledError) as exc:
                m.error = type(exc).__name__
                raise
            finally:
                m.elapsed_ms = (time.perf_counter() - start) * 1000
                if m.usage_reported and m.elapsed_ms > 0:
                    m.tps = m.tokens_out * 1000 / m.elapsed_ms
                self._record(m)
            return RewriteResult(answer, m)

    async def rewrite(
        self,
        text: str,
        style: str = "default",
        max_tokens: int | None = None,
        stream: bool | None = None,
        **kwargs,
    ) -> str:
        return (await self.rewrite_result(text, style, max_tokens, stream, **kwargs)).output

    async def stream_rewrite(
        self,
        text: str,
        style: str = "default",
        max_tokens: int | None = None,
        *,
        system_prompt: str | None = None,
        track_in_memory: bool = True,
    ) -> AsyncIterator[str]:
        """Yield answer deltas on the event loop using the unified bounded execution path."""
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def _run():
            try:
                await self.rewrite_result(
                    text,
                    style,
                    max_tokens,
                    stream=True,
                    system_prompt=system_prompt,
                    track_in_memory=track_in_memory,
                    on_token=queue.put_nowait,
                )
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(_run())
        try:
            while True:
                delta = await queue.get()
                if delta is None:
                    break
                yield delta
            await task
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def rewrite_batch(
        self, texts: list[str], style: str = "default", max_tokens: int | None = None
    ) -> list[str]:
        # Only batch_size tasks are ever queued. Preserve input order.
        out = [""] * len(texts)
        queue = iter(enumerate(texts))

        async def worker():
            for i, text in queue:
                out[i] = await self.rewrite(text, style, max_tokens)

        workers = [asyncio.create_task(worker()) for _ in range(min(len(texts), self.config.batch_size))]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        return out

    def get_metrics_summary(self) -> dict:
        return {
            "count": self.total_rewrites,
            "successful": self.total_rewrites - self.failed,
            "failed": self.failed,
            "cache_hits": self.cache_hits,
            "cache_entries": len(self._cache),
            "cached_payload_bytes": self._bytes,
            "tokens_in": self.total_tokens_in,
            "tokens_out": self.total_tokens_out,
            "avg_tokens_per_sec": self._metered_tokens * 1000 / self._metered_ms
            if self._metered_ms
            else None,
            "unmetered": self._unmetered,
            "avg_ttft_ms": self._ttft_sum / self._ttft_count if self._ttft_count else None,
        }

    def save_metrics(self, filepath: Path | str) -> None:
        payload = {"summary": self.get_metrics_summary(), "tasks": [asdict(m) for m in self.history]}
        Path(filepath).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    def print_metrics_report(self):
        print(json.dumps(self.get_metrics_summary(), indent=2))

    def get_nexus_memory(self):
        return None if self.nexus is None else self.nexus.memory

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._cache.clear()
        self._bytes = 0
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self._own_client:
            close_client = getattr(self.llm_client, "close", None)
            if callable(close_client):
                close_client()
        if self._own_nexus:
            self.nexus.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


async def rewrite_text_simple(text: str, style: str = "formal") -> str:
    with RewritingEngine() as engine:
        return await engine.rewrite(text, style)
