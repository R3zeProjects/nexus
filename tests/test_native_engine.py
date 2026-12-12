"""Live tests use the documented 0.5B Qwen CPU fixture, never a mocked generator."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from nexus_simple import EngineError, NativeConfig, NexusMemory, NexusSession

QUESTION = "What is the frequency of Sensor Zorb?"
READY = "Reply with the single word Ready."


@pytest.fixture
def config():
    if not os.getenv("NEXUS_ENGINE") or not os.getenv("NEXUS_GGUF"):
        pytest.skip("set NEXUS_ENGINE and NEXUS_GGUF to the documented CPU fixture")
    pytest.importorskip("psutil")
    return NativeConfig(
        Path(os.environ["NEXUS_ENGINE"]),
        Path(os.environ["NEXUS_GGUF"]),
        context=512,
        threads=3,
        threads_batch=3,
        snapshots_mib=64,
        stride=16,
    )


def ready(s, **kwargs):
    r = s.generate(READY, chat=True, max_tokens=8, **kwargs)
    assert r["output"].strip().casefold().rstrip(".") == "ready"
    return r


def test_lazy_memory_without_worker():
    cfg = NativeConfig(Path("does-not-exist"), Path("missing.gguf"), telemetry=False)
    with (
        NexusMemory(embed_provider="hash_offline", use_bpcn=False, vector_backend="memory") as mem,
        NexusSession(cfg) as s,
    ):
        mem.ingest("The frequency of Sensor Zorb is 91 MHz.")
        rows = [s.ask(mem, QUESTION, allow_exact=True) for _ in range(5)]
        assert all(r["generator_calls"] == 0 and r["output"] == "91 MHz" for r in rows)
        assert s.pid is None
        with pytest.raises(FileNotFoundError):
            s.ask(mem, QUESTION, allow_exact=True, system="Use a complete sentence.")


def test_native_config_safety():
    cfg = NativeConfig(Path("engine"), Path("model"))
    with pytest.raises(ValueError):
        replace(cfg, moe_cache_mib=100)
    with pytest.raises(ValueError):
        replace(cfg, split_experts=True)
    with pytest.raises(ValueError):
        replace(cfg, cpu_share_percent=20)
    with pytest.raises(ValueError):
        replace(cfg, batch=10, ubatch=11)
    assert cfg.lower_pressure().ubatch == cfg.ubatch // 2


def test_measurement_unknown_is_not_a_pass():
    pytest.importorskip("psutil")
    from nexus_simple.native_verify import gates

    meter = {
        "max": {"process_dedicated_bytes": 1, "private_commit_bytes": 64},
        "process_gpu_samples": 3,
        "device_samples": 4,
    }
    record = {"name": "nexus", "meter": meter, "status": {"peak_working_bytes": 6 << 30}}
    report = {"runs": [record]}
    assert gates(report)["peak_working_set_le_5gib"] is False
    assert gates(report)["sampled_process_dedicated_le_5gib"] is None
    meter["process_gpu_samples"] = 4
    assert gates(report)["sampled_process_dedicated_le_5gib"] is True
    meter["max"]["process_dedicated_bytes"] = 6 << 30
    assert gates(report)["sampled_process_dedicated_le_5gib"] is False


def test_stream_and_namespace(config):
    with NexusSession(config) as s:
        chunks = []
        a = ready(s, on_token=chunks.append)
        assert a["generator_calls"] == 1 and "".join(chunks) == a["output"]
        b = ready(s)
        assert (
            b["path"] == "answer_cache"
            and b["generated_tokens"] == b["generator_calls"] == 0
            and b["ttft_ms"] is None
        )
        assert b["token_ids"] == a["token_ids"]
        assert ready(s, namespace="other")["generator_calls"] == 1
        assert s.reset()["answer_bytes"] == 0
        assert ready(s)["generator_calls"] == 1
        assert s.ready["gpu_model_buffer_bytes"] == 0 and s.ready["layers"]
        assert s.detail()["working_bytes"] > 0
    assert s.telemetry["host_samples"] > 0


def test_checkpoint_and_divergence(config):
    with NexusSession(config) as s:
        p = "a blue boat " * 30
        s.generate(p + "amber", chat=True, max_tokens=3, cache=False)
        b = s.generate(p + "green", chat=True, max_tokens=3, cache=False, restore_only=True)
        assert b["path"] == "checkpoint" and 0 < b["reused_tokens"] < b["input_tokens"]
        assert 0 < b["snapshot_bytes"] <= config.snapshots_mib * (1 << 20)
        assert 0 < b["snapshots"] <= config.slots
        d = s.generate("orange or apple?", max_tokens=4, cache=False, restore_only=True)
        assert d["reused_tokens"] == 0
        cold = s.generate(p + "green", chat=True, max_tokens=3, reuse=False)
        assert cold["token_ids"] == b["token_ids"]


def test_deadline_cancel_context_and_recovery(config):
    with NexusSession(config) as s:
        s.start()
        p = "a blue boat " * 88
        with pytest.raises(EngineError, match="deadline"):
            s.generate(p, max_tokens=128, cache=False, timeout=0.001)
        timer = threading.Timer(0.05, s.cancel)
        timer.start()
        try:
            with pytest.raises(EngineError, match="cancelled"):
                s.generate(p, max_tokens=128, cache=False)
        finally:
            timer.join()
        assert s.status()["snapshots"] == s.status()["answer_bytes"] == 0
        with pytest.raises(EngineError, match="context_exceeded"):
            s.generate(p * 4, max_tokens=2)
        assert ready(s)["generator_calls"] == 1 and s.restarts == 0


def test_worker_death_recovery_and_suspension(config):
    with NexusSession(config) as s:
        s.start()
        s._process.kill()
        s._process.wait(timeout=10)
        assert ready(s)["generator_calls"] == 1 and s.restarts == 1
        s.recover(lower_pressure=True)
        assert s.config.snapshots_mib == 0 and not s.ready["repack"]
        assert s.ready["n_ubatch"] == config.ubatch // 2
        assert ready(s)["generator_calls"] == 1
        s.suspend()
        assert s.pid is None
        assert ready(s)["generator_calls"] == 1
        assert s.restarts == 3


def test_memory_admission(config):
    with NexusSession(replace(config, working_mib=1)) as s:
        with pytest.raises(EngineError, match="working_set_limit") as problem:
            s.start()
        assert problem.value.stage == "startup" and s.pid is None


@pytest.mark.skipif(sys.platform != "linux", reason="Linux RLIMIT_AS only")
def test_constrained_address_space(config):
    # The limit affects *only* this child. Never exhaust RAM or a GPU to test failure.
    wrapper = """import os,resource,sys
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_AS,(300*1024*1024,)*2)
os.execv(sys.argv[1],sys.argv[1:])
"""
    proc = subprocess.run(
        [sys.executable, "-c", wrapper, str(config.executable), "--model", str(config.model)],
        check=False,
        input=b"",
        capture_output=True,
        timeout=40,
    )
    assert proc.returncode != 0
    assert (
        b"allocat" in proc.stderr.lower()
        or b"mmap" in proc.stderr.lower()
        or b"failed to map" in proc.stderr.lower()
    )
    if proc.stdout:
        assert json.loads(proc.stdout.splitlines()[0])["event"] == "fatal"
    with NexusSession(config) as s:
        ready(s)


def test_rewriting_live_and_borrowed(config):
    with NexusSession(config) as s:
        with s.as_rewriter(max_tokens=64, cache=False) as rew:
            prompt = "Please be advised that the meeting has been postponed until Friday."
            text = asyncio.run(rew.rewrite(prompt, style="concise"))
            assert text and rew.get_metrics_summary()["tokens_out"] > 0
        assert s.status()["calls"] == 1


def test_incomplete_stream_discarded(config):
    def fail(_):
        raise ValueError("callback failed")

    with NexusSession(config) as s:
        with pytest.raises(ValueError, match="callback failed"):
            ready(s, on_token=fail)
        assert s.pid is None
        assert ready(s)["generator_calls"] == 1 and s.restarts == 1
