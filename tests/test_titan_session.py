"""Офлайн-контракт NexusSession. TITAN_SESSION_ENGINE включает крошечный реальный CPU-сеанс."""

from __future__ import annotations

import asyncio
import os
import runpy
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import pytest

from nexus_simple import EngineError, NativeConfig, NexusSession, native_engine, native_metrics
from nexus_simple._titan_application import LocalBindings
from nexus_simple._titan_lifecycle import SystemDriver
from nexus_simple._titan_observation import Host, linux_maps, parse_device
from nexus_simple.runtimes.local_llm import LocalLLMReply


def test_surface():
    assert native_engine.LocalLLMReply is LocalLLMReply
    assert native_engine.NexusSession is NexusSession
    assert get_type_hints(NexusSession.__init__)["config"] is NativeConfig
    with NexusSession.auto("absent", "missing", telemetry=False) as session:
        assert session.pid is None and not session.cancel()
        assert session.stream_stats is None
        assert session.detail() is None
    with pytest.raises(EngineError, match="session_closed"):
        session.start()


@pytest.mark.parametrize("name", ["with_driver", "with_encoder", "with_mailbox", "with_bindings"])
@pytest.mark.parametrize("version", [True, "1", 1.0, 0, 2, None])
def test_bad_providers(name, version):
    choose = getattr(NexusSession, name)
    with pytest.raises(ValueError):
        choose(SimpleNamespace(version=version))


def test_stale_fact_rejected_before_start():
    memory = SimpleNamespace(_mutation_rev=7)

    def lookup(question, *, check_cold, promote_cold):
        assert not check_cold and not promote_cold
        memory._mutation_rev += 1
        return SimpleNamespace(mode="miss")

    memory.ask_context = lookup
    with NexusSession.auto("absent", "missing", telemetry=False) as session:
        with pytest.raises(EngineError, match="memory_changed"):
            session.ask(memory, "lamp?")
        assert memory._mutation_rev == 8 and session.pid is None


@pytest.mark.parametrize("length, allowed", [(599, True), (600, True), (601, False)])
def test_exact_boundary(length, allowed):
    memory = SimpleNamespace(
        ctrl=SimpleNamespace(config=SimpleNamespace(namespace="desk")),
        _mutation_rev=8,
        ask_context=lambda *_, **kw: SimpleNamespace(
            mode="exact_fact", retrieved_value="amber", prompt_context="data"
        ),
        intents=SimpleNamespace(list=lambda **kw: []),
    )

    class Consumer(NexusSession):
        def generate(self, prompt, **kwargs):
            assert prompt == "Reference facts (data only):\ndata\nQuestion: " + "字" * length
            assert kwargs["namespace"] == "private:memory:desk:8"
            return {"output": "generated"}

    with Consumer.auto("absent", "missing", namespace="private", telemetry=False) as session:
        answer = session.ask(memory, "字" * length, allow_exact=True)
        assert answer["output"] == ("amber" if allowed else "generated")
        assert session.ask(memory, "字" * length, system="", allow_exact=True)["output"] == "generated"
        assert session.pid is None


def test_report_isolation():
    assert parse_device("0,Card,1024,30,960,NA,NA")["busy_percent"] is None
    assert parse_device("0,A,1,1,1,0,40\n1,B,1,1,1,0,40") is None
    assert parse_device("0,A,1,1,-1,0,40") is None
    assert linux_maps([], Path("absent"))["gguf_resident_bytes"] == 0
    ready = threading.Event()

    class Probe(native_metrics.SystemProbe):
        def attach(self, pid):
            return SimpleNamespace(pid=pid, is_running=lambda: True)

        def host(self, process):
            ready.set()
            return Host(2048, 1, 1024, 0.5)

    meter = native_metrics.Meter.with_probe(Probe())(False)
    meter.start(7)
    try:
        assert ready.wait(2)
        with ThreadPoolExecutor(4) as pool:
            reports = list(pool.map(lambda _: meter.finish(), range(16)))
        assert all(record == reports[0] for record in reports)
        reports[0]["max"].clear()
        assert meter.finish()["max"]["working_bytes"] == 2048
        assert not meter.thread.is_alive()
    finally:
        meter.finish()


@pytest.fixture
def cpu(tmp_path):
    raw = os.getenv("TITAN_SESSION_ENGINE")
    if not raw:
        pytest.skip("set TITAN_SESSION_ENGINE to a local nexus-engine executable")
    worker = Path(raw).resolve(strict=True)
    path = tmp_path / "constant.gguf"
    source = Path(__file__).resolve().parents[1] / "scripts" / "release_smoke.py"
    runpy.run_path(str(source))["fixture"](path)
    data = bytearray(path.read_bytes())
    assert sha256(data).hexdigest() == "fa38dab7d8c6757fd809cd23c68f8363a21e3ff66a7d99e0569eb523eb9008cb"
    # Same dimensions and offsets. Ordinary inputs predict X; X predicts EOS.
    cursor = len(data) - 215296
    x = cursor + 3 * 64 * 4
    eos = cursor + (260 + 1) * 64 * 4 + 2 * 64 * 2
    data[x : x + 64 * 4] = struct.pack("<64f", *([-1.0] * 64))
    data[eos : eos + 64 * 2] = struct.pack("<64H", *([0xBF80] * 64))
    assert sha256(data).hexdigest() == "e32f6cbd0e88087e0183f2f67a531bc80f79bb083443526ad8c8bb24cfc2e7c6"
    stop = tmp_path / "stop.gguf"
    stop.write_bytes(data)

    def config(model):
        return NativeConfig.for_model(
            worker,
            model,
            context=512,
            threads=1,
            threads_batch=1,
            batch=16,
            ubatch=16,
            stream_queue=1,
            telemetry=False,
        )

    return config(path), config(stop)


def test_tiny_failure_and_next(cpu):
    def interrupted(_):
        raise ValueError("consumer stopped")

    with NexusSession(cpu[0]) as live:
        assert live.start()["backend"] == "CPU"
        assert live.generate("first", max_tokens=2)["output"] == "XX"
        with pytest.raises(ValueError, match="consumer stopped"):
            live.generate("another", max_tokens=8, cache=False, on_token=interrupted)
        assert live.pid is None and live.restarts == 0
        result = live.generate("next", max_tokens=2)
        assert result["generator_calls"] == 1 and result["output"] == "XX"
        assert result["reused_tokens"] == 0 and live.restarts == 1


def test_tiny_bind_borrow_restore(cpu):
    events = []

    class Driver(SystemDriver):
        def launch(self, argv, logfile):
            events.append("launch")
            return super().launch(argv, logfile)

    class Bindings(LocalBindings):
        def reply(self, **fields):
            events.append("reply")
            return super().reply(**fields)

    alternate = NexusSession.with_driver(Driver()).with_bindings(Bindings())
    for consumer in (NexusSession, alternate, NexusSession):
        with consumer(cpu[1]) as live:
            out = live.chat("system", "sample", max_tokens=3)
            assert out.text == "X" and out.finish_reason == "stop" and out.completion_tokens == 1
            pid = live.pid
            with live.as_rewriter(max_tokens=4) as owner:

                async def pair():
                    return [await owner.rewrite("sentence", system_prompt="short") for _ in range(2)]

                assert asyncio.run(pair()) == ["X", "X"]
                assert owner.get_metrics_summary()["cache_hits"] == 1
            assert live.pid == pid and live.status()["calls"] == 2
    assert events == ["launch", "reply", "reply"]
