import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nexus_simple import RewriteError, RewritingEngine, RewritingEngineConfig
from nexus_simple.engine_rewriting import chat_endpoint
from nexus_simple.runtimes.inference_3gb import InferenceOptimizer, RewritingEngineOptimized
from nexus_simple.runtimes.local_llm import LocalLLMReply
from nexus_simple.verify_rewrite import assess, budget


def run(coro):
    return asyncio.run(coro)


def config(**kwargs):
    return RewritingEngineConfig(use_nexus_memory=False, **kwargs)


class Client:
    def __init__(self):
        self.calls = []
        self.reason = "stop"
        self.meter = True
        self.busy = self.peak = 0

    def chat(self, system, user, *, max_tokens, stream, on_token):
        self.calls.append((system, user, max_tokens))
        self.busy += 1
        self.peak = max(self.peak, self.busy)
        try:
            time.sleep(0.005)
            if self.reason == "error":
                raise TimeoutError("no response")
            output = user.splitlines()[-1].upper()
            if stream:
                on_token(output[:1])
                on_token(output[1:])
            return LocalLLMReply(output, 11, 3, 10.0, finish_reason=self.reason, usage_reported=self.meter)
        finally:
            self.busy -= 1


def test_endpoint_and_input_limits():
    for path in ["", "/v1/", "/v1/chat/completions"]:
        assert chat_endpoint("http://localhost:7123" + path) == "http://localhost:7123/v1/chat/completions"
    with pytest.raises(ValueError):
        chat_endpoint("file:///example")
    with pytest.raises(ValueError):
        config(ctx_tokens=256, max_tokens=256)
    with RewritingEngine(config()) as e, pytest.raises(ValueError):
        run(e.rewrite(" "))


def test_stream_and_metering(tmp_path):
    async def case():
        owner = threading.get_ident()
        pieces = []

        def accept(token):
            pieces.append((threading.get_ident(), token))

        with RewritingEngine(config(), client=Client()) as e:
            a = await e.rewrite_result("a secret", on_token=accept)
            b = await e.rewrite_result("a secret")
            assert pieces == [(owner, "A"), (owner, " SECRET")]
            assert a.metrics.ttft_ms > 0 and not a.metrics.cache_hit
            assert b.metrics.cache_hit and not b.metrics.tokens_out and not b.metrics.tps
            assert b.output == a.output
            assert e.get_metrics_summary()["tokens_out"] == 3
            f = tmp_path / "report.json"
            e.save_metrics(f)
            assert "secret" not in f.read_text().lower()
            assert json.loads(f.read_text())["summary"]["cache_hits"] == 1
        with pytest.raises(RuntimeError):
            await e.rewrite("closed")

    run(case())


def test_cache_eviction_ttl_and_scope():
    async def case():
        client = Client()
        with RewritingEngine(
            config(cache_bytes=66, max_cache_size=2, cache_ttl_seconds=1), client=client
        ) as e:
            for t in ("a", "b", "a", "c", "b"):
                await e.rewrite(t)
            assert len(client.calls) == 4 and e.get_metrics_summary()["cached_payload_bytes"] == 66
            await e.rewrite("b", style="creative")
            await e.rewrite("b", style="creative", max_tokens=12)
            assert len(client.calls) == 6
            with patch("nexus_simple.engine_rewriting.time.monotonic", return_value=time.monotonic() + 3):
                assert not (await e.rewrite_result("b", style="creative", max_tokens=12)).metrics.cache_hit
            await e.rewrite("x" * 40)
            assert e.get_metrics_summary()["cached_payload_bytes"] <= 66

    run(case())


@pytest.mark.parametrize("reason,exc", [("length", RewriteError), ("error", TimeoutError)])
def test_no_fallback_or_cache_on_failure(reason, exc):
    c = Client()
    c.reason = reason
    with RewritingEngine(config(), client=c) as e:
        with pytest.raises(exc):
            run(e.rewrite("a"))
        assert e.failed == 1 and not e.get_metrics_summary()["cache_entries"]
        c.reason, c.meter = "stop", False
        x = run(e.rewrite_result("a"))
        assert x.output == "A" and x.metrics.tps is None and x.metrics.tokens_out == 0
        assert e.get_metrics_summary()["unmetered"] == 1


def test_batch_order_and_concurrency():
    c = Client()
    with RewritingEngine(config(batch_size=2, history_size=3), client=c) as e:
        items = [f"word {i}" for i in range(12)]
        assert run(e.rewrite_batch(items)) == [t.upper() for t in items]
        assert c.peak == 2 and len(e.history) == 3
        assert e.total_rewrites == 12


def test_cancelled_job_cannot_emit_or_cache():
    async def case():
        started, go, done = threading.Event(), threading.Event(), threading.Event()

        def chat(*args, **kwargs):
            started.set()
            go.wait(1)
            kwargs["on_token"]("late")
            done.set()
            return LocalLLMReply("late", 3, 1, 1000)

        events = []
        with RewritingEngine(config(), client=SimpleNamespace(chat=chat)) as e:
            task = asyncio.create_task(e.rewrite("test", on_token=events.append))
            assert await asyncio.to_thread(started.wait, 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            go.set()
            assert await asyncio.to_thread(done.wait, 1)
            await asyncio.sleep(0)
            assert not events and not e.get_metrics_summary()["cache_entries"]

    run(case())


def test_memory_is_borrowed_and_optional():
    owner = Mock()
    owner.memory.ask_context.return_value = SimpleNamespace(mode="hit", prompt_context="Tea means Assam")
    client = Client()
    with RewritingEngine(RewritingEngineConfig(), owner, client=client) as e:
        run(e.rewrite("tea"))
        assert "Assam" in client.calls[0][1]
        owner.memory.tiered.record_cold.assert_called_once()
    owner.close.assert_not_called()
    with RewritingEngine(config(), owner, client=client) as e:
        run(e.rewrite("tea"))
    owner.memory.ask_context.assert_called_once()
    owner.memory.tiered.record_cold.assert_called_once()


def test_legacy_task_adapter_is_metered():
    e = RewritingEngineOptimized(enable_memory=False)
    try:
        with patch.object(e.client, "chat", side_effect=Client().chat):
            task = run(e.rewrite("ok"))
            assert task.output == "OK" and task.tokens_out == 3 and task.usage_reported
            assert task.success and e.metrics[0].text == ""
    finally:
        e.close()
    assert InferenceOptimizer.recommend_context_for_memory(2.5, 2.5) == 0
    assert InferenceOptimizer.estimate_vram_usage(1024, 2, 1, kv_bytes_per_token=1 << 19) == 2


def test_budgets_and_fail_closed_assessment():
    assert budget("target", {"free_mib": 16384}) == 12288
    assert budget("target", {"free_mib": 12000}) == 8416
    assert budget("reference", {"free_mib": 12000}) == 6144
    with pytest.raises(RuntimeError):
        budget("3gb", None)
    with pytest.raises(RuntimeError):
        budget("target", {"free_mib": 4000})
    r = {
        "profile": "target",
        "wall_s": 3700,
        "samples": [{"usage_reported": False, "tokens_out": 50000, "ttft_ms": 10, "checks": {"ok": True}}],
    }
    assess(r)
    assert r["wall_output_tokens_s"] is None
    assert not r["target_technical_checks_passed"]


def test_callback_error_is_reported_not_cached():
    with RewritingEngine(config(), client=Client()) as e:
        with pytest.raises(ValueError):
            run(e.rewrite("a", on_token=Mock(side_effect=ValueError("handler stopped"))))
        assert not e.get_metrics_summary()["cache_entries"]


def test_small_profile_does_not_inherit_the_16gb_budget():
    assert budget("3gb", {"total_mib": 3072, "free_mib": 2800}) == 2032
    assert budget("3gb", {"total_mib": 16384, "free_mib": 15000}) == 920
