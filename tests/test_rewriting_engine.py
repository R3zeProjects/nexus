"""Regression tests for RewritingEngine (Nexus Anchor bounded async contract)."""

from __future__ import annotations

import asyncio
import pytest

from nexus_simple import (
    RewriteError,
    RewriteResult,
    RewritingEngine,
    RewritingEngineConfig,
)
from nexus_simple.runtimes.local_llm import LocalLLMReply


class _FakeClient:
    """Synchronous client matching LocalLLMClient.chat signature."""

    def __init__(
        self,
        answer: str = "rewritten",
        fail: bool = False,
        finish_reason: str | None = "stop",
        chunks: tuple[str, ...] = ("re", "writ", "ten"),
    ):
        self.answer = answer
        self.fail = fail
        self.finish_reason = finish_reason
        self.chunks = chunks
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    def chat(self, system_prompt, user_prompt, *, max_tokens=None, stream=None, on_token=None, **kwargs):
        self.calls.append((system_prompt, user_prompt))
        if self.fail:
            raise RuntimeError("backend unavailable")
        if stream and on_token is not None:
            for piece in self.chunks:
                on_token(piece)
        return LocalLLMReply(
            text=self.answer,
            prompt_tokens=11,
            completion_tokens=7,
            wall_ms=12.5,
            ttft_ms=3.0,
            tok_per_sec=42.0,
            usage_reported=True,
            finish_reason=self.finish_reason,
        )

    def close(self):
        self.closed = True


class _FakeNexus:
    memory = None

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _engine(client, nexus=None, *, use_client_kwarg: bool = False, **config_kwargs):
    cfg = RewritingEngineConfig(**config_kwargs)
    if use_client_kwarg:
        return RewritingEngine(config=cfg, nexus_engine=nexus or _FakeNexus(), client=client)
    return RewritingEngine(config=cfg, nexus_engine=nexus or _FakeNexus(), llm_client=client)


def test_engine_constructs_with_injected_client_aliases():
    client = _FakeClient()
    engine1 = _engine(client, use_client_kwarg=False)
    engine2 = _engine(client, use_client_kwarg=True)
    assert engine1.llm_client is client
    assert engine2.llm_client is client
    engine1.close()
    engine2.close()


def test_rewrite_returns_model_text_and_metrics():
    client = _FakeClient(answer="formal text")
    with _engine(client) as engine:
        res = asyncio.run(engine.rewrite_result("raw text", style="formal"))
        assert isinstance(res, RewriteResult)
        assert res.output == "formal text"
        assert len(client.calls) == 1
        assert res.metrics.tokens_in == 11
        assert res.metrics.tokens_out == 7
        assert res.metrics.usage_reported is True
        assert res.metrics.tps is not None and res.metrics.tps > 0
        summary = engine.get_metrics_summary()
        assert summary["count"] == 1
        assert summary["successful"] == 1
        assert summary["failed"] == 0


def test_second_call_served_from_cache():
    client = _FakeClient()
    with _engine(client) as engine:
        asyncio.run(engine.rewrite("same text", style="formal"))
        asyncio.run(engine.rewrite("same text", style="formal"))
        assert len(client.calls) == 1
        assert engine.cache_hits == 1


def test_cache_can_be_disabled():
    client = _FakeClient()
    with _engine(client, cache_similar_rewrites=False) as engine:
        asyncio.run(engine.rewrite("text", style="formal"))
        asyncio.run(engine.rewrite("text", style="formal"))
        assert len(client.calls) == 2


def test_backend_failure_propagates_and_not_cached():
    client = _FakeClient(fail=True)
    with _engine(client) as engine:
        with pytest.raises(RuntimeError, match="backend unavailable"):
            asyncio.run(engine.rewrite("keep me", style="formal"))
        assert engine.failed == 1
        assert engine.get_metrics_summary()["cache_entries"] == 0


def test_incomplete_reply_raises_rewrite_error():
    client = _FakeClient(answer="cut off", finish_reason="length")
    with _engine(client) as engine:
        with pytest.raises(RewriteError):
            asyncio.run(engine.rewrite("some input", style="formal"))
        assert engine.failed == 1
        assert engine.get_metrics_summary()["cache_entries"] == 0


def test_unknown_style_is_passed_to_model():
    client = _FakeClient()
    with _engine(client) as engine:
        asyncio.run(engine.rewrite("text", style="pirate"))
        system_prompt, _ = client.calls[0]
        assert "pirate" in system_prompt


def test_close_does_not_close_injected_dependencies():
    client = _FakeClient()
    nexus = _FakeNexus()
    engine = _engine(client, nexus=nexus)
    engine.close()
    assert client.closed is False
    assert nexus.closed is False


def test_stream_rewrite_yields_deltas():
    client = _FakeClient(answer="rewritten", chunks=("re", "writ", "ten"))

    async def collect():
        with _engine(client) as engine:
            chunks = []
            async for delta in engine.stream_rewrite("text", style="formal"):
                chunks.append(delta)
            return chunks

    assert "".join(asyncio.run(collect())) == "rewritten"
    assert len(client.calls) == 1


def test_batch_preserves_order():
    client = _FakeClient(answer="out")
    with _engine(client, batch_size=3) as engine:
        results = asyncio.run(engine.rewrite_batch(["a", "b", "c"], style="formal"))
        assert results == ["out", "out", "out"]
